#include "models.h"
#include "llama-fork.h"   // fork API
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "../llama-dsplit-fork.h"

void          llama_moe_side_set_fork(ggml_tensor * t);   // llama-graph.cpp (no header edit): run t inside the bell's window
ggml_tensor * llama_moe_side_take_fork();

// fork (llama-graph.cpp): a decode state read in place when its cell already holds it; nullptr = the gather as before
llm_graph_get_rows_fn llama_rs_inplace_getter_fork(llm_graph_input_rs * inp, const llama_ubatch & ub, uint32_t n_rs_seq);

void llama_lm_window_fork(int n_layer, int & lo, int & hi);   // fork: layer-major window (llama-graph.cpp)
bool llama_lm_split_fork();                                    // fork: --moe lm-split (llama-graph.cpp)
int  llama_lm_phase_fork();                                    // fork: which half of the window's layer (llama-graph.cpp)


#include "lm-half-fork.h"

extern thread_local bool g_attn_kv_only_fork;   // llama-graph.cpp: build_attn builds the K and V stores only

#include <algorithm>
#include <atomic>
#include <vector>
#include <cinttypes>
#include <cstring>

// fork (llama-graph.cpp), declared here so that no shared header changes: the index in ds_r of the expert card's range (where it sits in token order
// is ds_plan's choice: the first)
size_t llama_ds_xr_fork(const std::vector<llm_graph_context::ds_range_fork> & r);

// fork (llama-dsplit-fork.cpp), declared here so that no shared header changes: the order of the ranges' attention over a layer's cache, the cache's card last
std::vector<size_t> llama_dsplit_attn_order_fork(const std::vector<ggml_backend_dev_t> & range_devs, const ggml_tensor * cache);

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
// fork: the MTP layer folded into the target's graph (--moe mtp-fold=1): a call that makes logits also picks each output row's token on the card, runs
// the MTP layer on (that token, the row's h) and picks the draft for the token after it. One captured graph a round, no draft context, no call between
// the draft and its verify. The MTP layer's cells live in the target's memory, in the row's own cell (its attention is relative: the shift by one cell
// against a draft context changes nothing). Exact for greedy requests; a sampled token that is not the row's top one gets no draft that round.
// shortcut: depth 1, one sequence, no layer-major walk and no dense split (those passes leave the MTP layer's cells unwritten: drafts degrade after them).
bool llama_mtp_fold_on_fork(const llama_model * model);
LLAMA_API bool llama_mtp_fold_on_fork(const llama_model * model) {
    const char * o = llama_moe_get_opt("mtp-fold");   // read each time: common.cpp sets it after its dry runs
    return o && atoi(o) != 0 && model->arch == LLM_ARCH_QWEN4EXP && model->hparams.n_layer_nextn == 1;
}
// this request drafts (--moe draft-req, set by the server at the request's start; unset: every request does). A request that runs without the draft builds
// no MTP layer: folded, it ran in every call anyway, its 256 experts on the CPU (the 8 GB laptop 4060, Qwen4 35B IQ4_XS llama-cli: 9 t/s against 32-43 with spec-auto=0).
// llama_context builds the graph again when this changes (a reused graph keeps the old choice).
// shortcut: the MTP cells of an answer without the draft stay unwritten; a later drafting request whose prompt comes from the cache drafts worse over them.
bool llama_mtp_fold_req_fork();
LLAMA_API bool llama_mtp_fold_req_fork() {
    const char * o = llama_moe_get_opt("draft-req");
    return !o || atoi(o) > 0;
}
// the PLE depthwise causal conv as im2col + batched mul_mat (upstream #33380): padded is [hist + n, hc_dim, n_seqs] (tokens on ne[0]), w is
// [kern, 1, hc_dim]; returns [hc_dim, n, n_seqs]. The earlier sum of kern shifted copies lost record 19 of the Qwen4 recall check (58-59/60) on
// stock and ours alike whenever the prompt ran in more than one pass; this form holds 60/60 (stock 11-27 + this change)
// direct: the direct depthwise conv (upstream #34164), where the fused-op probe found the backend has it (CUDA: F16 / F32 kernels): each channel is an
// image of one row, one op does the whole convolution (no im2col copy of kern times the input)
static ggml_tensor * ple_dwconv_fork(ggml_context * ctx0, ggml_tensor * padded, ggml_tensor * w, int64_t kern, int64_t dil, int64_t hc_dim, int64_t n, int64_t n_seqs,
                                     bool direct, llm_graph_result * res, int il) {
    if (direct) {
        ggml_tensor * img = ggml_reshape_4d(ctx0, padded, padded->ne[0], 1, hc_dim, n_seqs);
        ggml_tensor * knl = ggml_reshape_4d(ctx0, w, kern, 1, 1, hc_dim);
        ggml_tensor * y   = ggml_conv_2d_dw_direct(ctx0, knl, img, 1, 1, 0, 0, (int) dil, 1);
        res->add_fused_node({LLM_FUSED_OP_CONV_2D_DW, y, il});
        return ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_3d(ctx0, y, n, hc_dim, n_seqs)));   // [n, hc_dim, n_seqs] -> [hc_dim, n, n_seqs]
    }
    ggml_tensor * p2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
    ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);   // im2col reads only its shape
    ggml_tensor * im = ggml_im2col(ctx0, kshape, p2, 1, 0, 0, 0, (int) dil, 0, false, GGML_TYPE_F32);
    ggml_tensor * y  = ggml_mul_mat(ctx0, w, ggml_reshape_4d(ctx0, im, kern, n, hc_dim, n_seqs));
    return ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3)), hc_dim, n, n_seqs);
}

static std::atomic<llama_token> g_mtp_fold_next { -1 };   // the token after the call's last one when the caller knows it (a prompt cut into calls), else -1
void llama_mtp_fold_next_fork(llama_token t);
void llama_mtp_fold_next_fork(llama_token t) { g_mtp_fold_next.store(t, std::memory_order_relaxed); }

// each row's next token: the batch's own (row i + 1), the last row's from the caller. A row with logits takes the card's pick instead.
class llm_graph_input_mtp_fold_next : public llm_graph_input_i {
public:
    ggml_tensor * next = nullptr;   // I32 [n_tokens]
    void set_input(const llama_ubatch * ubatch) override {
        if (!next || !ubatch->token) { return; }
        const int64_t n = ubatch->n_tokens;
        std::vector<llama_token> v((size_t) n, 0);
        for (int64_t i = 0; i + 1 < n; ++i) { v[i] = ubatch->token[i + 1]; }
        const llama_token last = g_mtp_fold_next.load(std::memory_order_relaxed);
        if (n > 0) { v[n - 1] = last >= 0 ? last : 0; }
        ggml_backend_tensor_set(next, v.data(), 0, (size_t) n * sizeof(llama_token));
    }
    // its tensor depends on the call's token count only (the outputs and the rows are compared by the graph's own reuse check). Without this the
    // default (false) made every folded call build its graph again: "graphs reused = 0" over 1100 rounds, about 75 ms of host time a round before the
    // card's wait (Qwen4 14k + --moe mtp-fold=1, the 8 GB laptop limits)
    bool can_reuse(const llm_graph_params & params) override {
        return next != nullptr && next->ne[0] == (int64_t) params.ubatch.n_tokens;
    }
};

static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_nextn_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        const uint64_t ple_n_heads = (uint64_t)(hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        if (ple_n_heads == 0 || ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %" PRIu64 " is out of range", ple_n_heads));
        }
        hparams.ple_n_heads  = (uint32_t) ple_n_heads;
        hparams.ple_head_dim = hparams.n_embd_per_layer;

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }

        // each head owns its own rows; overlap means corrupt metadata (e.g. values rounded to bf16 by the converter)
        for (uint32_t a = 0; a < hparams.ple_n_heads; ++a) {
            for (uint32_t b = a + 1; b < hparams.ple_n_heads; ++b) {
                if (head_offsets[a] < head_offsets[b] + head_vocab_sizes[b] &&
                    head_offsets[b] < head_offsets[a] + head_vocab_sizes[a]) {
                    throw std::runtime_error(format(
                        "PLE heads %u and %u have overlapping row ranges [%" PRIu64 ", %" PRIu64 ") and [%" PRIu64 ", %" PRIu64 "); "
                        "the PLE metadata is corrupt (integers rounded through a float type during conversion?)",
                        a, b, head_offsets[a], head_offsets[a] + head_vocab_sizes[a],
                        head_offsets[b], head_offsets[b] + head_vocab_sizes[b]));
                }
            }
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    // a draft head may ship without the embeddings and the LM head and borrow the target's at graph build (ctx_other)
    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, trunk_flags);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    if (has_lm_head()) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
        if (output == NULL && tok_embd != NULL) {   // a borrowing draft has neither, do not tie its head to a missing token_embd
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
        }
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // one RMS over the whole hc*n_embd trunk residual, not per hc stream (as in the reference MTP; upstream #33778)
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { n_embd * hc }, mtp_flags);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
    }
}

llama_model::memory_layers llama_model_qwen4exp::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // fork (--moe mtp-fold=1): the target runs the MTP layer in its own graph: its cells beside the trunk's
    if (params.ctx_type != LLAMA_CONTEXT_TYPE_MTP && llama_mtp_fold_on_fork(this)) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer() || !hparams.is_recr(il); };
        if (res.idx) { res.idx = [this](uint32_t il) { return il >= hparams.n_layer() ? hparams.dsv4_compress_ratios[il] > 0 : !hparams.is_recr(il); }; }
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        // fork: an indexer cache only for MTP layers that run QSA (compress ratio above 0). Qwen3.8's MTP layer 48 runs dense
        // attention: its indexer rows (512 B a cell) were kept and the k-pool state was built at every draft step for nothing
        bool mtp_qsa = false;
        for (uint32_t il = hparams.n_layer(); il < hparams.n_layer_all; ++il) { mtp_qsa = mtp_qsa || hparams.dsv4_compress_ratios[il] > 0; }
        if (res.idx && mtp_qsa) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer() && hparams.dsv4_compress_ratios[il] > 0; };
        } else {
            res.idx = nullptr;   // llama_memory_hybrid_idx without an indexer cache (as a GGUF without indexer tensors)
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (mctx == nullptr) {
            set_input_no_mem(ubatch);
            return;
        }
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos);
    }

    // the cells are the ubatch tokens, the blocks are kpool consecutive tokens of one sequence
    void set_input_no_mem(const llama_ubatch * ubatch) {
        const int64_t n_tokens = ubatch->n_tokens;
        const int64_t n_pool   = pool_mask->ne[0];

        GGML_ASSERT(n_kv >= n_tokens && pool_mask->ne[1] == n_tokens);

        std::vector<int32_t> pidx(kpool*n_pool, n_kv);
        std::vector<int32_t> tidx((kpool - 1)*n_tokens, n_kv);
        std::vector<int32_t> ppos(4*n_pool, 0);

        std::vector<llama_seq_id> pool_seq;
        std::vector<int32_t>      pool_last; // a block is visible from its last member on

        std::map<llama_seq_id, std::vector<int32_t>> open;
        for (int32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            auto & members = open[s];
            members.push_back(i);

            if ((int64_t) members.size() < kpool) {
                std::copy(members.begin(), members.end(), tidx.begin() + i*(kpool - 1));
                continue;
            }

            const int64_t b = pool_seq.size();
            GGML_ASSERT(b < n_pool);
            std::copy(members.begin(), members.end(), pidx.begin() + b*kpool);
            for (int64_t k = 0; k < 4; ++k) {
                ppos[k*n_pool + b] = ubatch->pos[k*n_tokens + members[0]];
            }
            pool_seq.push_back(s);
            pool_last.push_back(i);
            members.clear();
        }

        std::vector<ggml_fp16_t> mask(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t i = 0; i < n_tokens; ++i) {
            for (size_t b = 0; b < pool_seq.size(); ++b) {
                if (pool_seq[b] == ubatch->seq_id[i][0] && pool_last[b] <= i) {
                    mask[i*n_pool + b] = ggml_fp32_to_fp16(0.0f);
                }
            }
        }

        ggml_backend_tensor_set(pool_mask,    mask.data(), 0, ggml_nbytes(pool_mask));
        ggml_backend_tensor_set(pool_idxs,    pidx.data(), 0, ggml_nbytes(pool_idxs));
        ggml_backend_tensor_set(tail_idxs,    tidx.data(), 0, ggml_nbytes(tail_idxs));
        ggml_backend_tensor_set(new_pool_pos, ppos.data(), 0, ggml_nbytes(new_pool_pos));
    }

    bool can_reuse(const llm_graph_params & params) override {
        // without memory, the shapes depend only on n_tokens
        if (mctx == nullptr) {
            return params.mctx == nullptr && pool_mask->ne[1] == params.ubatch.n_tokens;
        }

        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= pool_cells->ne[0] == mctx->get_n_kpool();
        res &= pool_mask->ne[1]  == params.ubatch.n_tokens;
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();

        return res;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
};

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    // "norm" keeps the first op of the layer on the layer's device, so only the residual crosses a device boundary
    cb(xn, "norm", il);
    xn = ggml_mul(ctx0, xn, w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
        // fork: into the graph here, so the normalized streams xn die before the block (attention or the experts): its only other reader comes after the
        // block (build_hc_combine), and xn ([n_embd, hc] a token) stayed alive across it, 0.039 MiB a token at a Qwen3.8 stream pass's peak (8 GB 4060)
        // --moe hc-inject-early: 1 (default) prompt passes only (the peak that needed it), 2 every graph, 0 never. Decode keeps the old order: with it on every
        // graph Qwen3.8 decoded 3% slower (gate: 78.0-78.9 against 80.4-81.6 o/s, two cards)
        static const int early = [] { const char * e = llama_moe_get_opt("hc-inject-early"); return e ? atoi(e) : 1; }();
        if (early == 2 || (early == 1 && n_tokens > 1)) { ggml_build_forward_expand(gf, inject); }
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    // fork (layer-major, --moe lm-experts=1): the FFN half of the window's layer over a super-chunk of the call's tokens: the state rows after the layer's
    // attention in, the FFN's hc mix, the experts (each streamed once for all these tokens), the combine, the state rows out. No memory, no attention inputs
    const int lm_phase = llama_lm_phase_fork();
    if (lm_phase == 2) {
        int lo = 0, hi = n_layer;
        llama_lm_window_fork(n_layer, lo, hi);
        const int il = lo;
        GGML_ASSERT(il < n_layer && hi == il + 1 && "layer-major: the FFN half runs one layer");
        // --moe lm-split=1 (research): the FFN half over both cards, each a token range of the super-chunk with its copies of the dense
        // weights (hc mix, router, shared expert, hc combine); the routed experts for all tokens on the layer's home card, where the walk holds the layer
        if (llama_lm_split_fork() && ds_plan(64)) {
            ggml_tensor * h = lm_rows_input_fork(*this, n_embd * hc);
            const size_t NR = ds_r.size();
            size_t xr = NR - 1;
            for (size_t r = 0; r < NR; ++r) { if (ds_r[r].dev == model.dev_layer(il)) { xr = r; } }
            std::vector<llama_layer> L;
            for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, model.layers[il], ds_r[r].dev)); }
            std::vector<ggml_tensor *> rh(NR), cr(NR), inj(NR), lg(NR), y(NR);
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                ggml_tensor * xr_rows = ggml_cont(ctx0, ds_rows(h, r));
                rh[r] = ggml_reshape_3d(ctx0, xr_rows, n_embd, hc, xr_rows->ne[1]);
                hc_mix m = build_hc_mix(rh[r], L[r].hc_ffn_norm, L[r].hc_ffn_down, L[r].hc_ffn_up, L[r].hc_ffn_inject, L[r].hc_ffn_down_inject, il);
                cr[r] = m.cur; inj[r] = m.inject;
                lg[r] = build_lora_mm(L[r].ffn_gate_inp, cr[r]);
                ds_pin(ds_r[r].b);
            }
            ds_skip();
            ggml_tensor * logits = lg[0], * call = cr[0];
            for (size_t r = 1; r < NR; ++r) { logits = ggml_concat(ctx0, logits, lg[r], 1); call = ggml_concat(ctx0, call, cr[r], 1); }
            ds_pin(ds_r[xr].b);
            moe_ranges.clear();
            for (size_t r = 0; r < NR; ++r) { moe_ranges.push_back({ ds_r[r].b, ds_r[r].t0, ds_r[r].t1, cr[r], nullptr }); }
            build_moe_ffn(call, llama_dsplit_mirror_fork(model, model.layers[il].ffn_gate_inp, ds_r[xr].dev),
                    model.layers[il].ffn_up_exps, model.layers[il].ffn_gate_exps, model.layers[il].ffn_down_exps, nullptr,
                    n_expert, n_expert_used, LLM_FFN_SILU, true, hparams.expert_weights_scale, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
                    logits, model.layers[il].ffn_gate_up_exps);
            for (size_t r = 0; r < NR; ++r) { y[r] = moe_ranges[r].out; }
            moe_ranges.clear();
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                ggml_tensor * f = y[r];
                if (L[r].ffn_up_shexp != nullptr) {
                    ggml_tensor * sh = build_ffn(cr[r], L[r].ffn_up_shexp, NULL, L[r].ffn_gate_shexp, NULL,
                            L[r].ffn_down_shexp, NULL, NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                    f = ggml_add(ctx0, f, ggml_mul(ctx0, sh, ggml_sigmoid(ctx0, build_lora_mm(L[r].ffn_gate_inp_shexp, cr[r]))));
                }
                ggml_tensor * o = build_hc_combine(rh[r], f, inj[r], il);
                y[r] = ggml_reshape_2d(ctx0, o, n_embd * hc, o->ne[2]);
                ds_pin(ds_r[r].b);
            }
            ggml_tensor * out = ds_join(y, 1, ds_backend(model.dev_layer(il)));
            ggml_set_output(out);
            cb(out, "lm_state_out", -1);
            res->t_embd = out;
            ggml_build_forward_expand(gf, out);
            return;
        }
        // the experts' intermediates per sub-chunk (lm-half-fork.h): the rows parked, the experts run once over all of them
        lm_ffn_half_fork(*this, n_embd * hc, [&](ggml_tensor * x, int64_t nt) {
            ggml_tensor * rh = ggml_reshape_3d(ctx0, x, n_embd, hc, nt);
            hc_mix m = build_hc_mix(rh, model.layers[il].hc_ffn_norm, model.layers[il].hc_ffn_down, model.layers[il].hc_ffn_up,
                    model.layers[il].hc_ffn_inject, model.layers[il].hc_ffn_down_inject, il);
            ggml_tensor * c = build_layer_ffn(m.cur, il);
            cb(c, "ffn_out", il);
            return build_hc_combine(rh, c, m.inject, il);
        });
        return;
    }

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    int lm_lo = 0, lm_hi = n_layer;   // fork (layer-major): the layers [lm_lo, lm_hi) of this group
    llama_lm_window_fork(n_layer, lm_lo, lm_hi);
    const bool lm_win = lm_lo > 0 || lm_hi < n_layer;
    bool lm_ple = false;
    for (int il = lm_lo; il < lm_hi; ++il) { lm_ple = lm_ple || hparams.is_ple(il); }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0 && (!lm_win || lm_ple)) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    const int64_t hc_w = n_embd * hc;
    ggml_tensor * inpL = nullptr;
    ggml_tensor * lm_h = nullptr;   // a later group: the residual stream rows of the group before
    if (lm_lo > 0) {
        lm_h = lm_rows_input_fork(*this, hc_w);
    } else {
        inpL = build_inp_embd(model.tok_embd);
        cb(inpL, "model.input_embed", -1);
        ggml_build_forward_expand(gf, inpL);
    }

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = lm_hi == n_layer && lm_phase == 0 ? build_inp_out_ids() : nullptr;   // an unused input asserts in set_input
    bool cropped = false;   // fork: the rows were cut to the outputs (in the last layer, or below for a head-only group)
    // fork (--moe mtp-fold=1): this call also runs the MTP layer. Only a token call of one sequence whose outputs are every row (a verify call) or the last
    // row alone (a prompt call), or none (a prompt call before the last)
    const int64_t fold_no = n_outputs;
    const bool fold = llama_mtp_fold_on_fork(&model) && llama_mtp_fold_req_fork() && lm_phase == 0 && lm_lo == 0 && lm_hi == n_layer && ubatch.token && ubatch.n_seqs_unq == 1 &&
            cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP && model.layers[n_layer].nextn.eh_proj &&
            (fold_no == 0 || fold_no == n_tokens || (fold_no == 1 && ubatch.output && ubatch.output[n_tokens - 1]));
    // fork: a prompt call's next-token rows are gathered here, in the graph's first CPU split beside the input embedding, and uploaded to the first layer's card
    // there. Gathered at the MTP layer (the old place), the gather was a CPU split behind the last card's layers and its rows went up to that card at the tail
    // of its stream: the next pass's host-input wait (inputs settle / h2d_pending) waited for that upload, so the next pass was queued only after this one had
    // ended and the two cards of a layer split took the passes in turn (Qwen4 16k, 2 x 3090: 977 against 1542 t/s, main thread ~2 s a pass in
    // cuEventSynchronize at the pass head). A verify call (fold_no == n_tokens) embeds the card's picks: that gather stays behind them.
    // --moe mtp-fold-early=0: the old place.
    // shortcut: built before ds_done is known; a dense-split pass skips the fold and this gather runs unused (16 MiB at 2048 tokens), gate it if fold + dense split ever run together.
    llm_graph_input_mtp_fold_next * fold_in = nullptr;
    ggml_tensor * fold_e = nullptr;
    if (fold && fold_no != n_tokens && [] { const char * o = llama_moe_get_opt("mtp-fold-early"); return !(o && atoi(o) == 0); }()) {
        auto fin = std::make_unique<llm_graph_input_mtp_fold_next>();
        fin->next = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(fin->next);
        fold_e = ggml_get_rows(ctx0, model.tok_embd, fin->next);
        ggml_backend_t b0 = ds_backend(model.dev_layer(0));
        if (b0 && ggml_backend_dev_type(model.dev_layer(0)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            fold_e = ggml_cont(ctx0, fold_e);   // its upload sits with the input embedding's at the start of the pass, not behind the last card
            ggml_backend_sched_set_tensor_backend(sched, fold_e, b0);
        }
        ggml_build_forward_expand(gf, fold_e);
        fold_in = fin.get();
        res->add_input(std::move(fin));
    }

    // the wide residual starts as hc identical copies of the embedding (a later layer-major group: the state rows)
    ggml_tensor * res_hc = lm_h ? ggml_reshape_3d(ctx0, lm_h, n_embd, hc, n_tokens) : ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);

    // ---- fork: dense split (token ranges, one per card; the shared kit in llama-graph.cpp, the reasoning in llama-dsplit-fork.cpp) ---------------------------
    // The dense part of this model is small in bytes (3.5 GiB of 84: 72 MiB per layer against 1 GiB of routed experts) but it is most of the compute of a
    // token: the two hyper-connection mixers, the attention or linear-attention projections, the router and the shared expert read about 72 MiB of weights
    // per token and layer, the 10 routed experts about 20. So every card computes its token range of every layer with its own copy of the dense weights:
    //   mixers, projections, router logits, shared expert   per token: per range, nothing crosses
    //   PLE layers        the gate and value are per token; the dilated conv reads (kernel - 1) x n-gram earlier tokens: the history is handed from range
    //                     to range (ds_conv_chain), the last range writes it to the memory
    //   linear attention  the conv window and the recurrent state of a range are the start of the next range's; the last range writes both to the memory
    //   attention         every range writes its K / V (and its raw indexer keys) to the caches, then attends over the whole cache with its rows of the
    //                     mask. Block-sparse layers (QSA): the pooled keys of the blocks this pass completes are computed once, where the indexer cache
    //                     is (blocks span the ranges); scoring, top blocks and the selection mask are per query, so per range on its card
    //   routed experts    shared by id range as before (build_moe_ffn in range mode)
    // The last layer is not cropped to the output rows here (a crop cuts across the ranges): the rows are taken after the ranges are joined.
    bool ds_done = false;
    {
        auto * ia = inp->get_attn();
        // --moe rot-ranges=0: a rotated KV (a quantized cache) with block-sparse layers runs on one card, as before the branch below rotated
        static const bool rot_ranges = [] { const char * o = llama_moe_get_opt("rot-ranges"); return !o || atoi(o) != 0; }();
        const bool ds_rot_qsa = !rot_ranges && inp_kpool != nullptr && std::any_of(ia->self_k_rot.begin(), ia->self_k_rot.end(), [](ggml_tensor * t) { return t != nullptr; });
        bool ds_ok = !lm_win && cparams.flash_attn && !ds_rot_qsa &&
                     std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool b) { return b; });
        // the replay layout (rollback for a draft, cparams.rs_replay) runs in ranges only for a pass that commits all its tokens: one sequence, more tokens
        // than a rollback can take back (rs_replay_keep in delta-net-base.cpp); a short verify pass keeps its inputs pending and runs on one card
        const bool ds_rep = cparams.rs_replay;
        if (ds_rep) { ds_ok = ds_ok && ubatch.n_seqs == 1 && (int64_t) ubatch.n_seq_tokens > (int64_t) cparams.n_rs_seq + 1; }
        if (ds_ok && ds_plan(64)) {
            const size_t NR = ds_r.size();
            auto * inp_rs = inp->get_recr();
            const auto * mctx_rs   = inp_rs->mctx;
            const auto * mctx_attn = ia->mctx;
            const auto   kv_head   = mctx_rs->get_head();
            const int64_t hc_dim   = hc * n_embd;
            const auto n_of = [&](size_t r) { return ds_r[r].t1 - ds_r[r].t0; };

            std::vector<ggml_tensor *> x(NR), cr(NR), inj(NR), ple_r(NR, nullptr);
            // block-sparse attention (QSA): each range's rows of the attention mask as 2-D, ONE tensor for all layers. A reshape made per layer is a new input
            // tensor every layer, and the scheduler sent each card its rows again for every QSA layer: 12.5 copies per pass, 24 GB into the x4 card in one pass
            // of Qwen3.8-Flash-Next at 63k cells. One tensor goes to each card once per graph (ggml_backend_sched_copy_input).
            std::vector<ggml_tensor *> kq_mask2d(NR, nullptr);
            const auto pos_r = ds_pos(inp_pos);
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                ggml_tensor * e = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ds_rows(inpL, r)), n_embd, 1, n_of(r));
                x[r] = ggml_repeat_4d(ctx0, e, n_embd, hc, n_of(r), 1);
                if (ple_emb) { ple_r[r] = ggml_cont(ctx0, ds_rows(ple_emb, r)); }
                ds_pin(ds_r[r].b);
            }
            // the stored history of a recurrent row, read once (like build_conv_state_at)
            const auto hist_rows = [&](ggml_tensor * states_all) {
                auto it = rs_rows.find(states_all);
                if (it == rs_rows.end()) {
                    ds_skip();
                    it = rs_rows.emplace(states_all, build_rs(inp_rs, states_all, states_all->ne[0], 1, llama_rs_inplace_getter_fork(inp_rs, ubatch, cparams.n_rs_seq))).first;
                    ds_skip();   // the memory reads run where the memory is
                }
                return it->second;
            };
            const auto row_off = [&](ggml_tensor * states_all) { return (size_t) kv_head * ggml_row_size(states_all->type, states_all->ne[0]); };
            // replay layout (ds_rep): a conv row is [window | pending] with the channels first (build_conv_state_replay). The first range starts from the
            // window behind the kept pending tokens (rep_cols), time first as the chain reads it; the last range commits its last cols columns as the window
            const auto rep_window = [&](ggml_tensor * rows, int64_t cols, int64_t channels) {
                ggml_tensor * win_cols = cols == inp_rs->rep_cols_r->ne[0] ? inp_rs->rep_cols_r : inp_rs->rep_cols_p;
                GGML_ASSERT(win_cols && win_cols->ne[0] == cols && rows->ne[0] == channels * (cols + (int64_t) cparams.n_rs_seq + 1));
                ggml_tensor * hist = ggml_reshape_3d(ctx0, rows, channels, cols + (int64_t) cparams.n_rs_seq + 1, 1);
                return ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, hist, win_cols), channels, cols))), cols, channels, 1);
            };
            const auto rep_commit = [&](ggml_tensor * in, int64_t nr, int64_t cols, int64_t channels, ggml_tensor * states_all) {
                ggml_tensor * w = ggml_transpose(ctx0, ggml_view_2d(ctx0, in, cols, channels, in->nb[1], (size_t) nr * in->nb[0]));   // [channels, cols]
                return ggml_cpy(ctx0, w, ggml_view_2d(ctx0, states_all, channels, cols, ggml_row_size(states_all->type, channels), row_off(states_all)));
            };
            const auto conv_chain = [&](ggml_tensor * rows, ggml_tensor * states_all, const std::vector<ggml_tensor *> & xs, int64_t cols, int64_t channels) {
                if (!ds_rep) { return ds_conv_chain(rows, states_all, row_off(states_all), xs, cols, channels); }
                std::vector<ggml_tensor *> out(NR);
                ds_skip();
                ggml_tensor * tail = rep_window(rows, cols, channels);
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    ggml_tensor * in = ggml_concat(ctx0, tail, ggml_transpose(ctx0, xs[r]), 0);
                    out[r] = in;
                    ds_pin(ds_r[r].b);
                    if (r + 1 == NR) {
                        ggml_build_forward_expand(gf, rep_commit(in, n_of(r), cols, channels, states_all));
                        ds_skip();   // the write runs where the memory is
                    } else {
                        tail = ggml_cont(ctx0, ggml_view_3d(ctx0, in, cols, channels, 1, in->nb[1], in->nb[2], (size_t) n_of(r) * in->nb[0]));
                    }
                }
                return out;
            };
            // LLAMA_DS_JOIN=bits (debug): a part of the layer runs for all tokens on the layer's own card with the builder the one-card path uses, the
            // ranges gathered there and cut again behind it. 1 the PLE block, 2 linear attention, 4 attention, 8 the feed-forward block. A wrong result
            // that turns right with one bit set names the part whose range path is wrong.
            static const int join_bits = [] { const char * e = getenv("LLAMA_DS_JOIN"); return e ? atoi(e) : 0; }();
            const auto gather = [&](const std::vector<ggml_tensor *> & v, int dim, ggml_backend_t b) {
                ds_skip();
                ggml_tensor * t = v[0];
                for (size_t r = 1; r < NR; ++r) { t = ggml_concat(ctx0, t, v[r], dim); }
                ds_pin(b);
                return t;
            };
            const auto cut = [&](ggml_tensor * t, int dim, std::vector<ggml_tensor *> & v) {
                for (size_t r = 0; r < NR; ++r) {
                    int64_t ne[4] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
                    ne[dim] = n_of(r);
                    ds_skip();
                    v[r] = ggml_cont(ctx0, ggml_view_4d(ctx0, t, ne[0], ne[1], ne[2], ne[3], t->nb[1], t->nb[2], t->nb[3], (size_t) ds_r[r].t0 * t->nb[dim]));
                    ds_pin(ds_r[r].b);
                }
            };

            // --moe split-pieces=1 (research, off): the experts as one piece per range (see the experts below); off: one expert op over all ranges
            static const bool pieces = [] { const char * e = llama_moe_get_opt("split-pieces"); return e && atoi(e) != 0; }();
            // --moe state-late=1 (research, off): without pieces too, the helper's final conv history and state are written to the memory card at the end of the layer, behind
            // the experts, instead of where they are computed. Measured slower (Qwen3.8 60k: 1645 against 1694 t/s); kept to compare pass traces.
            static const int state_late = [] { const char * e = llama_moe_get_opt("state-late"); return e ? atoi(e) : 0; }();   // 2: behind the attention residual, not behind the experts
            const auto put = [&](std::vector<ggml_tensor *> & late, ggml_tensor * w) { if (pieces || state_late > 0) { late.push_back(w); } else { ggml_build_forward_expand(gf, w); } };
            for (int il = 0; il < n_layer; ++il) {
                std::vector<llama_layer> L;
                std::vector<ggml_tensor *> late;   // with pieces: memory writes of the last range, put in the graph at the end of the layer (see the experts below)
                static const bool no_mirror = getenv("LLAMA_DS_NOMIRROR") != nullptr;   // debug: every range reads the layer's own weights (copied over per pass)
                for (size_t r = 0; r < NR; ++r) { L.push_back(no_mirror ? model.layers[il] : llama_dsplit_layer_fork(model, model.layers[il], ds_r[r].dev)); }

                ggml_backend_t bl = ds_backend(model.dev_layer(il));
                if (hparams.is_ple(il) && (join_bits & 1)) {
                    ggml_tensor * all = gather(x, 2, bl);
                    ds_skip();
                    ggml_tensor * out = build_ple(inp_rs, ple_emb, all, il);
                    ds_pin(bl);
                    cut(out, 2, x);
                } else if (hparams.is_ple(il)) {
                    const int64_t kern = hparams.ple_conv_kernel;
                    const int64_t dil  = hparams.ple_ngram_size;
                    const int64_t hist = (kern - 1) * dil;
                    std::vector<ggml_tensor *> gated(NR), norm3(NR);
                    for (size_t r = 0; r < NR; ++r) {
                        const int64_t nr = n_of(r);
                        ds_skip();
                        const auto grouped_norm = [&](ggml_tensor * t, ggml_tensor * w) {
                            return ggml_mul(ctx0, ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, t, n_embd, hc, nr), hparams.f_norm_rms_eps), w);
                        };
                        ggml_tensor * key   = grouped_norm(build_lora_mm(L[r].ple_key, ple_r[r]), L[r].ple_norm_key);
                        ggml_tensor * value = build_lora_mm(L[r].ple_value, ple_r[r]);
                        ggml_tensor * query = grouped_norm(x[r], L[r].ple_norm_query);
                        ggml_tensor * sc    = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query)), 1.0f / sqrtf((float) n_embd));
                        ggml_tensor * mag   = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, sc), 1e-6f, INFINITY));
                        ggml_tensor * gate  = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, sc), mag));
                        ggml_tensor * v3    = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, value, n_embd, 1, nr), n_embd, hc, nr, 1);
                        gated[r] = ggml_mul(ctx0, v3, gate);
                        ggml_tensor * normalized = grouped_norm(ggml_reshape_2d(ctx0, gated[r], hc_dim, nr), L[r].ple_norm_conv);
                        norm3[r] = ggml_reshape_3d(ctx0, normalized, hc_dim, nr, 1);
                        ds_pin(ds_r[r].b);
                    }
                    ggml_tensor * p_all = mctx_rs->get_p_l(il);
                    const auto padded = conv_chain(hist_rows(p_all), p_all, norm3, hist, hc_dim);
                    for (size_t r = 0; r < NR; ++r) {
                        const int64_t nr = n_of(r);
                        ds_skip();
                        ggml_tensor * conv_out = ple_dwconv_fork(ctx0, padded[r], L[r].ple_conv1d, kern, dil, hc_dim, nr, 1, cparams.fused_conv_2d_dw, res, il);
                        conv_out = ggml_reshape_3d(ctx0, ggml_silu(ctx0, conv_out), n_embd, hc, nr);
                        x[r] = ggml_add(ctx0, x[r], ggml_add(ctx0, gated[r], conv_out));
                        ds_pin(ds_r[r].b);
                    }
                }

                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    { hc_mix m = build_hc_mix(x[r], L[r].hc_attn_norm, L[r].hc_attn_down, L[r].hc_attn_up, L[r].hc_attn_inject, L[r].hc_attn_down_inject, il); cr[r] = m.cur; inj[r] = m.inject; }
                    ds_pin(ds_r[r].b);
                }

                if ((hparams.is_recr(il) && (join_bits & 2)) || (!hparams.is_recr(il) && (join_bits & 4))) {
                    ggml_tensor * all = gather(cr, 1, bl);
                    ds_skip();
                    ggml_tensor * out = hparams.is_recr(il) ? build_layer_attn_linear(inp_rs, all, il)
                                                            : build_layer_attn(ia, mctx_hyb, inp_kpool, all, inp_pos, il);
                    ds_pin(bl);
                    cut(out, 1, cr);
                } else if (hparams.is_recr(il)) {
                    const int64_t head_k_dim  = hparams.ssm_d_state;
                    const int64_t num_k_heads = hparams.ssm_n_group;
                    const int64_t num_v_heads = hparams.ssm_dt_rank;
                    const int64_t head_v_dim  = hparams.ssm_d_state;
                    const int64_t channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
                    ggml_tensor * conv_all = mctx_rs->get_r_l(il);
                    ggml_tensor * ssm_all  = mctx_rs->get_s_l(il);
                    const int64_t k_conv   = model.layers[il].ssm_conv1d->ne[0];
                    std::vector<ggml_tensor *> qkv(NR), z(NR), beta(NR), gate(NR);
                    for (size_t r = 0; r < NR; ++r) {
                        const int64_t nr = n_of(r);
                        ds_skip();
                        // fused weights (wqkv_z, ssm_beta_alpha_cat) as the one-card path reads them: the split ones are null then (Qwen4 GGUF: the dense split
                        // crashed in ggml_mul_mat on a null wqkv / ssm_beta)
                        if (L[r].wqkv_z) {
                            ggml_tensor * qkvz = build_lora_mm(L[r].wqkv_z, cr[r]);
                            const int64_t n_z = hparams.ssm_d_state * hparams.ssm_dt_rank, n_qkv = qkvz->ne[0] - n_z;
                            qkv[r] = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, qkvz, n_qkv, nr, qkvz->nb[1], 0)), channels, nr, 1);
                            z[r]   = ggml_cont(ctx0, ggml_view_2d(ctx0, qkvz, n_z, nr, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv)));
                        } else {
                            qkv[r]  = ggml_reshape_3d(ctx0, build_lora_mm(L[r].wqkv, cr[r]), channels, nr, 1);
                            z[r]    = build_lora_mm(L[r].wqkv_gate, cr[r]);
                        }
                        ggml_tensor * alpha = nullptr;
                        if (L[r].ssm_beta_alpha_cat) {
                            ggml_tensor * ba = build_lora_mm(L[r].ssm_beta_alpha_cat, cr[r]);
                            beta[r] = ggml_sigmoid(ctx0, ggml_view_4d(ctx0, ba, 1, num_v_heads, nr, 1, ggml_element_size(ba), ba->nb[1], ba->nb[1] * nr, 0));
                            alpha   = ggml_view_3d(ctx0, ba, num_v_heads, nr, 1, ba->nb[1], ba->nb[1] * nr, ggml_row_size(ba->type, num_v_heads));
                        } else {
                            beta[r] = ggml_sigmoid(ctx0, ggml_reshape_4d(ctx0, build_lora_mm(L[r].ssm_beta, cr[r]), 1, num_v_heads, nr, 1));
                            alpha   = ggml_reshape_3d(ctx0, build_lora_mm(L[r].ssm_alpha, cr[r]), num_v_heads, nr, 1);
                        }
                        gate[r] = ggml_reshape_4d(ctx0, ggml_mul(ctx0, ggml_softplus(ctx0, ggml_add(ctx0, alpha, L[r].ssm_dt)), L[r].ssm_a), 1, num_v_heads, nr, 1);
                        if (ggml_nbytes(z[r]) <= ((size_t) 4 << 20)) {
                            // a decode-sized graph (the CUDA two-stream planner takes graphs whose nodes are all within 4 MiB): the projections enter the graph
                            // here, ahead of the conv chain, so z's matmul (20 us on Qwen3.8 IQ3_S) runs beside the chain's small kernels. In the order the
                            // output pulls them in it came after the delta net, and the gated norm waited for it (trace)
                            ggml_build_forward_expand(gf, qkv[r]);
                            ggml_build_forward_expand(gf, z[r]);
                            ggml_build_forward_expand(gf, beta[r]);
                            ggml_build_forward_expand(gf, gate[r]);
                        }
                        ds_pin(ds_r[r].b);
                    }
                    // the conv window chain (ds_conv_chain), with the last range's write to the memory issued at the end of the layer: issued here it pulls
                    // the last range's projections into the graph in front of the earlier ranges' experts
                    std::vector<ggml_tensor *> conv_in(NR), convs(NR);
                    {
                        ggml_tensor * rows = hist_rows(conv_all);
                        ds_skip();
                        ggml_tensor * tail = ds_rep ? rep_window(rows, k_conv - 1, channels) : ggml_reshape_3d(ctx0, rows, k_conv - 1, channels, 1);   // the stored history, where the memory is
                        for (size_t r = 0; r < NR; ++r) {
                            ds_skip();
                            ggml_tensor * in  = ggml_concat(ctx0, tail, ggml_transpose(ctx0, qkv[r]), 0);
                            ggml_tensor * wv  = ggml_view_3d(ctx0, in, k_conv - 1, channels, 1, in->nb[1], in->nb[2], (size_t) n_of(r) * in->nb[0]);
                            conv_in[r] = in;
                            ds_pin(ds_r[r].b);
                            if (r + 1 == NR) {
                                // the store copies the strided view itself (no CONT): CPY(VIEW(concat), VIEW(state)) is the conv state fuser's pattern
                                // (a CONT in between left CONCAT and CPY alone in every delta-net layer, Qwen4 decode fuse-why)
                                // over several cards the stored window comes from the projection: the join then has one reader, the conv, and both run in one launch
                                const bool apart = NR > 1 && !ds_rep && llama_ds_conv_apart_fork();
                                put(late, ds_rep ? rep_commit(in, n_of(r), k_conv - 1, channels, conv_all)
                                                 : ggml_cpy(ctx0, apart ? llama_ds_conv_tail_fork(ctx0, qkv[r], in, k_conv - 1) : wv,
                                                            ggml_view_2d(ctx0, conv_all, (k_conv - 1) * channels, 1, conv_all->nb[1], row_off(conv_all))));
                                ds_skip();   // the write runs where the memory is
                            } else {
                                tail = llama_ds_conv_tail_fork(ctx0, qkv[r], in, k_conv - 1);
                                ggml_build_forward_expand(gf, tail);
                                // this range's conv before the last range's store: the first one reads the stored window, and nothing else orders the two since the
                                // next range's window comes from the projection (the first 3 tokens of every split pass read the new window)
                                ds_skip();
                                convs[r] = ggml_silu(ctx0, ggml_ssm_conv(ctx0, in, L[r].ssm_conv1d));
                                ggml_build_forward_expand(gf, convs[r]);
                                ds_pin(ds_r[r].b);
                            }
                        }
                    }
                    // the convs before the state read: CONCAT, the store, SSM_CONV, SILU in a row is the conv state fuser's pattern (the state read in between
                    // left CONCAT and CPY alone in every delta-net layer, Qwen4 decode fuse-why)
                    ds_skip();
                    convs[NR - 1] = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_in[NR - 1], L[NR - 1].ssm_conv1d));
                    ggml_build_forward_expand(gf, convs[NR - 1]);
                    ds_pin(ds_r[NR - 1].b);
                    ds_skip();
                    ggml_tensor * state = ggml_reshape_4d(ctx0, build_rs(inp_rs, ssm_all, hparams.n_embd_s(), 1, llama_rs_inplace_getter_fork(inp_rs, ubatch, cparams.n_rs_seq)), head_v_dim, head_v_dim, num_v_heads, 1);
                    // replay layout: the pending inputs the rollback kept (k, v, gates then betas), read as copies like build_recurrent_attn_replay
                    ggml_tensor * pk = nullptr, * pv = nullptr, * pgb = nullptr;
                    if (ds_rep) {
                        const int64_t n_pend = (int64_t) cparams.n_rs_seq + 1;
                        const auto pend = [&](ggml_tensor * rows, int64_t a, int64_t h, int64_t n) {
                            return ggml_reshape_4d(ctx0, build_rs(inp_rs, rows, rows->ne[0], 1, nullptr, true), a, h, n, 1);
                        };
                        pk  = pend(mctx_rs->get_spk_l(il),  head_k_dim, num_k_heads, n_pend);
                        pv  = pend(mctx_rs->get_spv_l(il),  head_v_dim, num_v_heads, n_pend);
                        pgb = pend(mctx_rs->get_spgb_l(il), 1,          num_v_heads, 2 * n_pend);
                    }
                    ds_skip();   // the memory read runs where the memory is
                    for (size_t r = 0; r < NR; ++r) {
                        const int64_t nr = n_of(r);
                        ds_skip();
                        ggml_tensor * conv = convs[r];
                        const size_t nb1 = ggml_row_size(conv->type, channels);
                        ggml_tensor * qc = ggml_view_4d(ctx0, conv, head_k_dim, num_k_heads, nr, 1, ggml_row_size(conv->type, head_k_dim), nb1, nb1 * nr, 0);
                        ggml_tensor * kc = ggml_view_4d(ctx0, conv, head_k_dim, num_k_heads, nr, 1, ggml_row_size(conv->type, head_k_dim), nb1, nb1 * nr,
                                head_k_dim * num_k_heads * ggml_element_size(conv));
                        ggml_tensor * vc = ggml_view_4d(ctx0, conv, head_v_dim, num_v_heads, nr, 1, ggml_row_size(conv->type, head_v_dim), nb1, nb1 * nr,
                                ggml_row_size(conv->type, 2 * head_k_dim * num_k_heads));
                        qc = build_gdn_l2_norm(ctx0, qc, hparams.f_norm_rms_eps);
                        kc = build_gdn_l2_norm(ctx0, kc, hparams.f_norm_rms_eps);
                        if (num_k_heads != num_v_heads && false /* upstream #32078: GDN is always fused */) {
                            qc = ggml_repeat_4d(ctx0, qc, head_k_dim, num_v_heads, nr, 1);
                            kc = ggml_repeat_4d(ctx0, kc, head_k_dim, num_v_heads, nr, 1);
                        }
                        std::pair<ggml_tensor *, ggml_tensor *> os;
                        if (!(ds_rep && r == 0 && !inp_rs->rs_plain)) {   // nothing pending: the fast kernel
                            os = build_delta_net(qc, kc, vc, gate[r], beta[r], state);
                        } else {   // the first range replays the kept tokens first, as the one-card op does (keep off: all tokens commit)
                            ggml_tensor * res = ggml_gated_delta_net_ext(ctx0, qc, kc, vc, gate[r], beta[r], state, pk, pv, pgb, inp_rs->rep_n, false);
                            os.first  = ggml_view_4d(ctx0, res, head_v_dim, num_v_heads, nr, 1, ggml_row_size(res->type, head_v_dim),
                                                     ggml_row_size(res->type, head_v_dim * num_v_heads), ggml_row_size(res->type, head_v_dim * num_v_heads * nr), 0);
                            os.second = ggml_view_4d(ctx0, res, head_v_dim, head_v_dim, num_v_heads, 1, ggml_row_size(res->type, head_v_dim),
                                                     ggml_row_size(res->type, head_v_dim * head_v_dim), ggml_row_size(res->type, head_v_dim * head_v_dim * num_v_heads),
                                                     ggml_row_size(res->type, head_v_dim * num_v_heads * nr));
                        }
                        if (r + 1 == NR) {   // with pieces issued at the end of the layer, like the conv write
                            put(late, ggml_cpy(ctx0, os.second, ggml_view_2d(ctx0, ssm_all, hparams.n_embd_s(), 1, ssm_all->nb[1],
                                    (size_t) kv_head * hparams.n_embd_s() * ggml_element_size(ssm_all))));
                        } else {
                            state = ggml_cont(ctx0, os.second);   // the next range continues from here
                        }
                        ggml_tensor * o = build_norm_gated(os.first, L[r].ssm_norm, ggml_reshape_4d(ctx0, z[r], head_v_dim, num_v_heads, nr, 1), il);
                        cr[r] = ggml_reshape_2d(ctx0, build_lora_mm(L[r].ssm_out, ggml_reshape_3d(ctx0, o, head_v_dim * num_v_heads, nr, 1)), n_embd, nr);
                        ds_pin(ds_r[r].b);
                    }
                } else {
                    const int64_t n_embd_head = hparams.n_embd_head_v();
                    const bool    qsa         = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;
                    const float   kq_scale    = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;
                    const int64_t idx_dim     = hparams.indexer_head_size;
                    const int64_t n_idx_h     = hparams.indexer_n_head;
                    std::vector<ggml_tensor *> q(NR), k(NR), v(NR), g(NR), iq(NR), att(NR);
                    for (size_t r = 0; r < NR; ++r) {
                        const int64_t nr = n_of(r);
                        ds_skip();
                        ggml_tensor * Qf = build_lora_mm(L[r].wq, cr[r]);   // query + gate, [(n_embd_head * 2) * n_head, tokens]
                        const size_t  es = ggml_element_size(Qf);
                        ggml_tensor * Qc = ggml_view_3d(ctx0, Qf, n_embd_head, n_head, nr, es * n_embd_head * 2, es * n_embd_head * 2 * n_head, 0);
                        Qc = build_norm(Qc, L[r].attn_q_norm, nullptr, LLM_NORM_RMS, il);
                        ggml_tensor * Kc = ggml_reshape_3d(ctx0, build_lora_mm(L[r].wk, cr[r]), n_embd_head, n_head_kv, nr);
                        Kc   = build_norm(Kc, L[r].attn_k_norm, nullptr, LLM_NORM_RMS, il);
                        v[r] = ggml_reshape_3d(ctx0, build_lora_mm(L[r].wv, cr[r]), n_embd_head, n_head_kv, nr);
                        g[r] = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, Qf, n_embd_head, n_head, nr, es * n_embd_head * 2, es * n_embd_head * 2 * n_head, es * n_embd_head),
                                n_embd_head * n_head, nr);
                        q[r] = build_rope(Qc, pos_r[r], il);
                        k[r] = build_rope(Kc, pos_r[r], il);
                        ggml_tensor * packed = nullptr;
                        if (qsa) {
                            // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
                            ggml_tensor * k_raw = build_lora_mm(L[r].index_k_proj, cr[r]);
                            ggml_tensor * pzero = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, nr), 0.0f);
                            packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2 * idx_dim, 1, nr);
                            ggml_tensor * qi = ggml_reshape_3d(ctx0, build_lora_mm(L[r].index_q_proj, cr[r]), idx_dim, n_idx_h, nr);
                            qi    = build_norm(qi, L[r].index_q_norm, nullptr, LLM_NORM_RMS, il);
                            iq[r] = build_rope(qi, pos_r[r], il);
                            // a quantized cache stores its rows rotated (build_attn_qsa on one card; ds_attn_cache rotates for the other layers)
                            if (ia->self_k_rot[il]) { q[r] = llama_mul_mat_hadamard(ctx0, q[r], ia->self_k_rot[il]); k[r] = llama_mul_mat_hadamard(ctx0, k[r], ia->self_k_rot[il]); }
                            if (ia->self_v_rot[il]) { v[r] = llama_mul_mat_hadamard(ctx0, v[r], ia->self_v_rot[il]); }
                        }
                        ds_pin(ds_r[r].b);
                        if (packed) {
                            ggml_build_forward_expand(gf, mctx_hyb->get_idx()->cpy_k(ctx0, packed, ds_rows(inp_kpool->k_idxs, r), il));
                            ds_skip();   // the cache write runs where the cache is
                        }
                    }
                    if (!qsa) {
                        att = ds_attn_cache(mctx_attn, ia->get_k_idxs(), ia->get_v_idxs(), ia->self_attn_mask.raw, q, k, v, {}, ia->self_k_rot[il], ia->self_v_rot[il], kq_scale, il);
                    } else {
                        const int64_t kpool  = inp_kpool->kpool;
                        const int64_t n_pool = inp_kpool->pool_cells->ne[0];
                        const int64_t n_new  = inp_kpool->n_new;
                        const int64_t n_kv   = inp_kpool->n_kv;
                        ggml_tensor * kq_mask = ia->self_attn_mask.raw;
                        GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);
                        // 1. every range's K / V into the attention cache, before anything reads it
                        ds_skip();
                        for (size_t r = 0; r < NR; ++r) {
                            ggml_build_forward_expand(gf, mctx_attn->cpy_k(ctx0, k[r], ds_rows(ia->get_k_idxs(), r), il));
                            ggml_build_forward_expand(gf, mctx_attn->cpy_v(ctx0, v[r], ds_rows(ia->get_v_idxs(), r), il));
                        }
                        // 2. the pooled keys of the blocks this pass completes or regroups, once, where the indexer cache is (a block spans the ranges)
                        auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);
                        ggml_tensor * rows = kpool_cache.gather_key_gate(inp_kpool->new_pool_flat);
                        rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);
                        ggml_tensor * pooled_new = nullptr;
                        for (int64_t i = 0; i < kpool; ++i) {
                            ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i * rows->nb[1]);
                            pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
                        }
                        pooled_new = ggml_scale(ctx0, pooled_new, 1.0f / (float) kpool);
                        pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);
                        pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
                        pooled_new = build_rope(pooled_new, inp_kpool->new_pool_pos, il);
                        pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, n_new);
                        ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep));
                        ggml_tensor * pooled = ggml_reshape_3d(ctx0, kpool_cache.gather_pooled(inp_kpool->pool_cells), idx_dim, 1, n_pool);
                        ggml_build_forward_expand(gf, pooled);
                        ds_skip();
                        // 3. per range on its card: block scores, top blocks, selection mask, attention over the cache
                        const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
                        std::vector<ggml_backend_dev_t> rdev;
                        for (const auto & rr : ds_r) { rdev.push_back(rr.dev); }
                        for (size_t r : llama_dsplit_attn_order_fork(rdev, mctx_attn->get_k(ctx0, il))) {   // the range on the cache's own card last (see there)
                            const int64_t nr = n_of(r);
                            ds_skip();
                            ggml_tensor * tail_r  = ds_rows(inp_kpool->tail_idxs, r);
                            ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, nr), 1.0f / sqrtf((float) idx_dim));
                            ggml_tensor * score   = ggml_lightning_indexer(ctx0, iq[r], pooled, weights, ds_rows(inp_kpool->pool_mask, r));   // [n_pool, tokens]
                            ggml_tensor * top_k   = ggml_top_k(ctx0, score, n_top_pool);
                            ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs, ggml_reshape_1d(ctx0, top_k, n_top_pool * nr));
                            sel_idx = ggml_concat(ctx0, ggml_reshape_2d(ctx0, sel_idx, kpool * n_top_pool, nr), tail_r, 0);
                            const int64_t n_sel = sel_idx->ne[0];
                            GGML_ASSERT(n_sel == inp_kpool->n_sel);
                            ggml_tensor * mask_all = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, kq_mask->type, n_kv + n_sel, 1, 1, 1), -INFINITY);
                            mask_all = ggml_reshape_3d(ctx0, ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, nr, 1, 1), 1, n_kv + n_sel, nr);
                            ggml_tensor * zeros = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, kq_mask->type, n_sel, 1, 1, 1), 0.0f);
                            zeros = ggml_reshape_3d(ctx0, ggml_repeat_4d(ctx0, zeros, n_sel, nr, 1, 1), 1, n_sel, nr);
                            // every dead slot to its own dump row (see build_qsa_sel): a picked block is live when visible, a tail cell unless it is the n_kv sentinel
                            ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, nr), top_k);
                            ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
                            live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, nr, 1), kpool * n_top_pool, nr);
                            ggml_tensor * live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, ggml_cast(ctx0, tail_r, GGML_TYPE_F32), -1.0f, (float) n_kv), 0.0f, 1.0f);
                            ggml_tensor * live  = ggml_concat(ctx0, live_pool, live_tail, 0);
                            ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
                            ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
                            idx_f = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
                            ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, ggml_cast(ctx0, idx_f, GGML_TYPE_I32), n_sel, nr, 1));
                            if (kq_mask2d[r] == nullptr) { kq_mask2d[r] = ggml_reshape_2d(ctx0, ds_rows(kq_mask, r), n_kv, nr); }
                            sel = ggml_add(ctx0, ggml_view_2d(ctx0, sel, n_kv, nr, sel->nb[2], 0), kq_mask2d[r]);
                            ggml_tensor * mask = ggml_reshape_4d(ctx0, sel, n_kv, nr, 1, 1);   // the selection mask carries the causal mask
                            att[r] = build_attn_mha(q[r], mctx_attn->get_k(ctx0, il), mctx_attn->get_v(ctx0, il), mask, nullptr, nullptr, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
                            if (ia->self_v_rot[il]) { att[r] = llama_mul_mat_hadamard(ctx0, att[r], ia->self_v_rot[il]); }   // its own inverse
                            ds_pin(ds_r[r].b);
                        }
                    }
                    for (size_t r = 0; r < NR; ++r) {
                        ds_skip();
                        cr[r] = build_lora_mm(L[r].wo, ggml_mul(ctx0, att[r], ggml_sigmoid(ctx0, g[r])));
                        ds_pin(ds_r[r].b);
                    }
                }

                // attention residual, then the mixer in front of the feed-forward block
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    x[r]  = build_hc_combine(x[r], cr[r], inj[r], il);
                    { hc_mix m = build_hc_mix(x[r], L[r].hc_ffn_norm, L[r].hc_ffn_down, L[r].hc_ffn_up, L[r].hc_ffn_inject, L[r].hc_ffn_down_inject, il); cr[r] = m.cur; inj[r] = m.inject; }
                    ds_pin(ds_r[r].b);
                }
                if (state_late == 2 && !pieces) {   // the memory card's own attention residual and mixer are in the graph before the write that waits for the helper's scan
                    for (ggml_tensor * t : late) { ggml_build_forward_expand(gf, t); }
                    late.clear();
                }
                if (join_bits & 8) {
                    ggml_tensor * all = gather(cr, 1, bl);
                    ds_skip();
                    ggml_tensor * out = build_layer_ffn(all, il);   // its expert chains are pinned inside; the rest follows its inputs
                    ds_skip();
                    std::vector<ggml_tensor *> f(NR);
                    cut(out, 1, f);
                    for (size_t r = 0; r < NR; ++r) {
                        ds_skip();
                        x[r] = build_hc_combine(x[r], f[r], inj[r], il);
                        ds_pin(ds_r[r].b);
                        ggml_build_forward_expand(gf, x[r]);
                    }
                    for (ggml_tensor * t : late) { ggml_build_forward_expand(gf, t); }
                    continue;
                }
                if (!pieces) {
                    // router logits per range on its card; the selection runs on the expert card's range for all tokens (the logits cross, not the hidden state)
                    std::vector<ggml_tensor *> lg(NR), mo(NR);
                    for (size_t r = 0; r < NR; ++r) { ds_skip(); lg[r] = build_lora_mm(L[r].ffn_gate_inp, cr[r]); ds_pin(ds_r[r].b); }
                    ds_skip();
                    ggml_tensor * logits = lg[0], * call = cr[0];
                    for (size_t r = 1; r < NR; ++r) { logits = ggml_concat(ctx0, logits, lg[r], 1); call = ggml_concat(ctx0, call, cr[r], 1); }
                    ds_pin(ds_r[llama_ds_xr_fork(ds_r)].b);
                    moe_ranges.clear();
                    for (size_t r = 0; r < NR; ++r) { moe_ranges.push_back({ ds_r[r].b, ds_r[r].t0, ds_r[r].t1, cr[r], nullptr }); }
                    // the shared expert inside the bell's window (NR == 1: the one card serves the layer): built here, run after the picks are published
                    ggml_tensor * sh_side = nullptr;
                    static const bool beside = [] { const char * e = llama_moe_get_opt("shared-beside"); return !e || atoi(e) != 0; }();   // --moe shared-beside=0: behind the routed experts
                    if (beside && NR == 1 && L[0].ffn_up_shexp != nullptr) {
                        sh_side = build_ffn(cr[0], L[0].ffn_up_shexp, NULL, L[0].ffn_gate_shexp, NULL,
                                L[0].ffn_down_shexp, NULL, NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                        sh_side = ggml_mul(ctx0, sh_side, ggml_sigmoid(ctx0, build_lora_mm(L[0].ffn_gate_inp_shexp, cr[0])));
                        llama_moe_side_set_fork(sh_side);
                    }
                    build_moe_ffn(call, llama_dsplit_mirror_fork(model, model.layers[il].ffn_gate_inp, ds_r[llama_ds_xr_fork(ds_r)].dev),
                            model.layers[il].ffn_up_exps, model.layers[il].ffn_gate_exps, model.layers[il].ffn_down_exps, nullptr,
                            n_expert, n_expert_used, LLM_FFN_SILU, true, hparams.expert_weights_scale, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
                            logits, model.layers[il].ffn_gate_up_exps);
                    for (size_t r = 0; r < NR; ++r) { mo[r] = moe_ranges[r].out; }
                    moe_ranges.clear();
                    llama_moe_side_take_fork();   // not taken (no bell this pass): it joins the graph through its use below
                    ds_skip();   // the router's selection follows its input (the logits, on the expert card's range); the expert chains are pinned inside
                    for (size_t r = 0; r < NR; ++r) {
                        ds_skip();
                        ggml_tensor * f = mo[r];
                        if (sh_side != nullptr) {
                            f = ggml_add(ctx0, f, sh_side);
                        } else if (L[r].ffn_up_shexp != nullptr) {
                            ggml_tensor * sh = build_ffn(cr[r], L[r].ffn_up_shexp, NULL, L[r].ffn_gate_shexp, NULL,
                                    L[r].ffn_down_shexp, NULL, NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                            sh = ggml_mul(ctx0, sh, ggml_sigmoid(ctx0, build_lora_mm(L[r].ffn_gate_inp_shexp, cr[r])));
                            f  = ggml_add(ctx0, f, sh);
                        }
                        x[r] = build_hc_combine(x[r], f, inj[r], il);
                        ds_pin(ds_r[r].b);
                        ggml_build_forward_expand(gf, x[r]);
                    }
                    for (ggml_tensor * t : late) { ggml_build_forward_expand(gf, t); }   // state-late: the memory writes, behind the experts
                    continue;
                }
                // The router and the experts PER RANGE, the ranges in token order (dense only: every expert stays on the expert card). One expert
                // op over all ranges made every card wait, each layer, for every range's dense part and then the whole op, so the cards ran in turn: Qwen3.8-Flash-Next
                // 60k prompt on x4 + x16, the x4 card idle 73-84% of every pass and the expert card waiting 28-45% (it waits for the x4 card's dense part, the x4
                // card for the op). Per range, the expert card computes a range's experts as soon as that range arrives, and that range's card goes on to its next
                // layer while the expert card computes its own dense part and the later ranges' experts. N cards: N pieces, in token order. The graph order below
                // is what the cards' streams run: range r whole (router on its card, experts on the expert card, shared expert, combine), then range r+1, then the
                // last range's memory writes (late). The linear-attention state still passes from range to range. Cost: in the cache path every piece stages the
                // layer's expert tensors, once per range instead of once per layer.
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    ggml_tensor * lg = build_lora_mm(L[r].ffn_gate_inp, cr[r]);
                    ds_pin(ds_r[r].b);
                    moe_ranges.clear();
                    moe_ranges.push_back({ ds_r[r].b, 0, n_of(r), cr[r], nullptr });
                    build_moe_ffn(cr[r], llama_dsplit_mirror_fork(model, model.layers[il].ffn_gate_inp, ds_r[llama_ds_xr_fork(ds_r)].dev),
                            model.layers[il].ffn_up_exps, model.layers[il].ffn_gate_exps, model.layers[il].ffn_down_exps, nullptr,
                            n_expert, n_expert_used, LLM_FFN_SILU, true, hparams.expert_weights_scale, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
                            lg, model.layers[il].ffn_gate_up_exps);
                    ggml_tensor * f = moe_ranges[0].out;
                    moe_ranges.clear();
                    ds_skip();   // the router's selection follows its input (the logits, on the range's card); the expert chain is pinned inside
                    if (L[r].ffn_up_shexp != nullptr) {
                        ggml_tensor * sh = build_ffn(cr[r], L[r].ffn_up_shexp, NULL, L[r].ffn_gate_shexp, NULL,
                                L[r].ffn_down_shexp, NULL, NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                        sh = ggml_mul(ctx0, sh, ggml_sigmoid(ctx0, build_lora_mm(L[r].ffn_gate_inp_shexp, cr[r])));
                        f  = ggml_add(ctx0, f, sh);
                    }
                    x[r] = build_hc_combine(x[r], f, inj[r], il);
                    ds_pin(ds_r[r].b);
                    ggml_build_forward_expand(gf, x[r]);
                }
                for (ggml_tensor * t : late) { ggml_build_forward_expand(gf, t); }
            }
            // the ranges back together for the output head, on the output card; the output rows are taken here
            res_hc = ds_join(x, 2, ds_backend(model.dev_output()));
            if (inp_out_ids && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
                res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
                res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
                res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
                cropped = true;   // cut a second time below, rows 512 to 1023 were read of the 512 that were left: perplexity 18 million against 1.22
            }
            ds_done = true;
        }
    }

    // make sure hc_init is in the same graph split as the first layer (-sm tensor). Not in a dense split pass: its ranges build their own, and expanded before the
    // split was decided it sat in the graph with no reader to the end (640 MiB at 16384 tokens on Qwen3.8, named by the graph planner's check)
    if (!ds_done) { ggml_build_forward_expand(gf, res_hc); }
    for (int il = lm_lo; il < lm_hi && !ds_done; ++il) {
        const bool tap_layer_inp = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];

        if (tap_layer_inp && !cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;

        if (tap_layer_inp && cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = cur;
            cb(res->t_layer_inp[il], "layer_inp", il);
        }

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        }

        if (il == n_layer - 1 && lm_phase == 0 && !fold && crop_before_nextn(inp_out_ids)) {
            // everything below is per token, so drop the rows that produce no output
            cropped = true;
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);
        if (lm_phase == 1) { continue; }   // fork (layer-major): the attention half: its FFN half runs over the super-chunk (lm_phase 2)

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);
        cur = ffn_mix.cur;

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

        res_hc = build_cvec(res_hc, il);
        cb(res_hc, "l_last", il);
    }

    if (lm_hi < n_layer || lm_phase == 1) {   // fork (layer-major): a group before the last (or an attention half): the hc-wide residual is its output, no head
        ggml_tensor * st = ggml_reshape_2d(ctx0, res_hc, hc_w, res_hc->ne[2]);
        ggml_set_output(st);
        cb(st, "lm_state_out", -1);
        res->t_embd = st;
        ggml_build_forward_expand(gf, st);
        return;
    }

    // fork (layer-major, lm-experts): the head-only group runs no layer, so the crop above never ran: without it the head made logits for every token of
    // the chunk (5184 x 262144 vocab, a 9.9 GiB graph the pool refused, which restarted the whole call; Qwen3.8 14k)
    if (!cropped && !fold && crop_before_nextn(inp_out_ids)) {
        GGML_ASSERT(res_hc->ne[2] == n_tokens && "the output rows are taken twice");
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    ggml_tensor * fold_h = res_hc;   // every row's h (the fold reads it)
    if (crop_after_nextn(inp_out_ids) || (fold && inp_out_ids && !cropped)) {
        GGML_ASSERT(res_hc->ne[2] == n_tokens && "the output rows are taken twice");
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    if (fold && !ds_done) {
        const int il = n_layer;
        const auto & layer = model.layers[il];
        std::unique_ptr<llm_graph_input_mtp_fold_next> fin;
        if (!fold_in) {
            fin = std::make_unique<llm_graph_input_mtp_fold_next>();
            fin->next = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
            ggml_set_input(fin->next);
        }
        ggml_tensor * next = fold_in ? fold_in->next : fin->next;
        ggml_tensor * e = nullptr;   // [n_embd, n_tokens]: each row's next token, embedded
        ggml_tensor * pick = nullptr;
        if (fold_no > 0) {
            // the MTP layer drafts behind the token the answer goes on with: with backend sampling (-bs) that is the sampled one, else the card's top token.
            // A sampled answer drafted behind the top token: every round the sampler took another token had no draft but paid the layer (the 8 GB laptop Qwen4:
            // 140 of 375 calls). A row without a backend-sampled token (a CPU sampler in the chain) keeps the top token.
            if (!samplers.empty() && [] { const char * o = llama_moe_get_opt("mtp-fold-sampled"); return !(o && atoi(o) == 0); }()) {
                build_sampling();
                if ((int64_t) res->t_sampled.size() >= fold_no &&
                    std::all_of(res->t_sampled.begin(), res->t_sampled.begin() + fold_no, [](ggml_tensor * t) { return t != nullptr; })) {
                    pick = ggml_reshape_1d(ctx0, res->t_sampled[0], 1);
                    for (int64_t r = 1; r < fold_no; ++r) { pick = ggml_concat(ctx0, pick, ggml_reshape_1d(ctx0, res->t_sampled[r], 1), 0); }
                }
            }
            if (!pick) { pick = ggml_argmax(ctx0, res->t_logits); }   // I32 [n_out]
            ggml_set_name(pick, "mtp_fold_pick");
            ggml_set_output(pick);
            ggml_build_forward_expand(gf, pick);
        }
        if (fold_no == n_tokens) {
            e = ggml_get_rows(ctx0, model.tok_embd, pick);
            ggml_build_forward_expand(gf, next);   // an input of the graph either way (set_input fills it)
        } else {
            e = fold_e ? fold_e : ggml_get_rows(ctx0, model.tok_embd, next);
            if (fold_no == 1 && n_tokens > 1) {
                ggml_tensor * head_rows = ggml_cont(ctx0, ggml_view_2d(ctx0, e, e->ne[0], n_tokens - 1, e->nb[1], 0));
                e = ggml_concat(ctx0, head_rows, ggml_get_rows(ctx0, model.tok_embd, pick), 1);
            } else if (fold_no == 1) {
                e = ggml_get_rows(ctx0, model.tok_embd, pick);
            }
        }
        if (fin) { res->add_input(std::move(fin)); }
        cb(e, "mtp_tok_embd", il);

        ggml_tensor * h_norm = build_norm(ggml_is_contiguous(fold_h) ? ggml_reshape_2d(ctx0, fold_h, n_embd * hc, n_tokens) : ggml_cont_2d(ctx0, fold_h, n_embd * hc, n_tokens),
                layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
        h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
        ggml_tensor * e_norm = build_norm(e, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
        e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
        // one matmul over all hc*n_tokens rows: a 3D input runs as n_tokens matmuls of hc columns each (upstream #33702)
        ggml_tensor * m_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, ggml_concat(ctx0, e_norm, h_norm, 0), 2*n_embd, hc*n_tokens));
        m_hc = ggml_reshape_3d(ctx0, m_hc, n_embd, hc, n_tokens);
        cb(m_hc, "mtp_eh_proj", il);

        hc_mix m_attn = build_hc_mix(m_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
        g_attn_kv_only_fork = fold_no == 0;   // a prompt call before the last: only the layer's cells are written, nothing reads its output (the combine
        ggml_tensor * mc = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, m_attn.cur, inp_pos, il);   // expanded here stayed unread: 485 MiB,
        g_attn_kv_only_fork = false;                                                                           // then the attention: 242 MiB at 15.5k rows)
        if (fold_no == 0) {
            return;
        }
        m_hc = build_hc_combine(m_hc, mc, m_attn.inject, il);
        if (inp_out_ids) {   // the FFN and the head for the rows with logits only
            auto rows = [&](ggml_tensor * t, int64_t d0, int64_t d1) {
                ggml_tensor * f = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, t, d0 * d1, n_tokens), inp_out_ids);
                return d1 > 1 ? ggml_reshape_3d(ctx0, f, d0, d1, f->ne[1]) : f;
            };
            m_hc = rows(m_hc, n_embd, hc);
        }
        hc_mix m_ffn = build_hc_mix(m_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
        mc   = build_layer_ffn(m_ffn.cur, il);
        m_hc = build_hc_combine(m_hc, mc, m_ffn.inject, il);
        hc_mix m_head = build_hc_mix(m_hc, layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up, nullptr, nullptr, il);
        ggml_tensor * draft = ggml_argmax(ctx0, build_lora_mm(model.output, m_head.cur));   // I32 [n_out]
        ggml_set_name(draft, "mtp_fold_draft");
        ggml_set_output(draft);
        ggml_build_forward_expand(gf, draft);
    }
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_nextn() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_nextn());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_nextn());

    // a shared draft has no embeddings or LM head of its own: it borrows the target's (the context it drafts for)
    const llama_model * shared = &model;
    if (model.tok_embd == nullptr || model.output == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr && "qwen4exp MTP draft without token_embd/output: load it with -md beside its target");
        shared = llama_get_model(cparams.ctx_other);
        GGML_ASSERT(shared->tok_embd && shared->output && shared->hparams.n_embd == model.hparams.n_embd &&
                "qwen4exp MTP: draft and target disagree on the embedding shape");
    }

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = ggml_get_rows(ctx0, model.tok_embd ? model.tok_embd : shared->tok_embd, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    // fork: only when the MTP layer itself is a QSA layer. The draft file carries the target's whole ratio array (kpool 4 from layers 3, 7, ..., 47 on
    // Qwen3.8), but its layer 48 has ratio 0 and runs dense attention: the k-pool inputs were built, filled and uploaded at every draft step and read by nothing
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0 && hparams.dsv4_compress_ratios[il] > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    // fork: a call with no output rows (the catch-up after a verify, the prompt's kept rows: every row output=false) only fills the layer's KV; with the
    // h rows masked nothing reads what follows attention. Before, it ran the layer's MoE and head on every row: up to 16k rows of layer 40's experts on
    // the CPU, and galloc flagged ffn_moe_weighted-40 and ffn_moe_gate-40 (152 MiB) as computed for nothing (Qwen4 14k + MTP)
    const bool kv_only = cparams.embeddings_nextn_masked && n_outputs == 0;
    ggml_tensor * inp_out_ids = kv_only ? nullptr : build_inp_out_ids();   // an input no node reads asserts in set_input
    if (kv_only) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) { LLAMA_LOG_WARN("%s: MTP draft call with no output rows (%d): attention only, its KV is all it leaves\n", __func__, (int) n_tokens); }
    }

    ggml_tensor * h_norm = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // one matmul over all hc*n_tokens rows: a 3D input runs as n_tokens matmuls of hc columns each
    ggml_tensor * eh_in  = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens]
    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, eh_in, 2*n_embd, hc*n_tokens));
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;
    g_attn_kv_only_fork = kv_only;
    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    g_attn_kv_only_fork = false;
    if (kv_only) {
        return;   // a QSA layer or a split layer computed its attention all the same (nullptr: the K and V stores only); nothing after it is built
    }
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = ffn_mix.cur;
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = model.output ? build_lora_mm(model.output, cur) : build_lora_mm(shared->output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                    int64_t   n_seq_tokens,
                    int64_t   n_seqs,
                        int   il) {
    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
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

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    // the gate in rows of all heads of a token: z is a view into the qkvz rows (heads packed, a qkvz row a token), which the fused sigmoid*mul
    // (one row stride) takes as [heads * head_dim, tokens]; 4D it has two strides and ran as SIGMOID and MUL alone (Qwen4 decode fuse-why)
    const size_t es = ggml_element_size(gate);
    if (gate->nb[0] == es && gate->nb[1] == gate->ne[0] * es && gate->nb[3] == gate->nb[2] * gate->ne[2] && ggml_is_contiguous(normalized)) {
        const int64_t w = gate->ne[0] * gate->ne[1], n = gate->ne[2] * gate->ne[3];
        ggml_tensor * g2 = ggml_view_2d(ctx0, gate, w, n, gate->nb[2], 0);
        return ggml_mul(ctx0, ggml_reshape_2d(ctx0, normalized, w, n), ggml_sigmoid(ctx0, g2));
    }
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);

    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    ggml_set_input(inp->pool_cells);
    ggml_set_input(inp->pool_idxs);
    ggml_set_input(inp->pool_mask);
    ggml_set_input(inp->tail_idxs);

    // set_input fills them all, so keep them allocated even when no op reads them
    // fork: k_idxs too: the MTP draft's graph of a few tokens reads none of it, it stayed unallocated and set_input_k_idxs hit GGML_ASSERT(buffer)
    // (Qwen3.8 Flash Next + its MTP draft, every draft cell)
    ggml_build_forward_expand(gf, inp->k_idxs);
    ggml_build_forward_expand(gf, inp->pool_cells);
    ggml_build_forward_expand(gf, inp->pool_idxs);
    ggml_build_forward_expand(gf, inp->pool_mask);
    ggml_build_forward_expand(gf, inp->tail_idxs);

    inp->n_kv  = mctx_idx->get_n_kv();
    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);
    // fork: set_input_kpool fills these too: kept allocated when no op reads them (the MTP draft's few-token graph)
    ggml_build_forward_expand(gf, inp->new_pool_idxs);
    ggml_build_forward_expand(gf, inp->new_pool_rep);
    ggml_build_forward_expand(gf, inp->new_pool_pos);

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// same inputs without memory: one block per kpool tokens, new_pool_pos holds the position of each block
llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool_no_mem() {
    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = std::max<uint32_t>(n_tokens / kpool, 1);

    auto inp = std::make_unique<llm_graph_input_kpool>(nullptr, kpool);

    inp->pool_idxs    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask    = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_pool);
    for (ggml_tensor * t : { inp->pool_idxs, inp->pool_mask, inp->tail_idxs, inp->new_pool_pos }) {
        ggml_set_input(t);
        ggml_build_forward_expand(gf, t);
    }

    // padded as build_attn_inp_no_cache() does, the padded cells are never selected
    inp->n_kv  = GGML_PAD(n_tokens, 256);
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// the top blocks of the scores [n_pool, n_tokens] and the tail as the attention mask [n_kv, n_tokens]; shared by the paths with and without memory
// with sel_rows and K/V in the --kv-offload-dir file: each token's cells as a list in *sel_rows [n_sel, n_tokens] and the mask of the list's slots, where the lists
// are shorter than the window (few tokens): build_attn_gather_file_kv reads just those rows. A prompt pass keeps the mask and reads the window
static ggml_tensor * qsa_sel_from_score(llama_model_qwen4exp::graph & g, llama_model_qwen4exp::llm_graph_input_kpool * inp_kpool,
        ggml_tensor * score, int64_t n_pool, ggml_tensor ** sel_rows, int il) {
    auto & ctx0 = g.ctx0; auto & gf = g.gf; auto & res = g.res; const auto & cparams = g.cparams; const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t kpool    = inp_kpool->kpool;

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered
    g.cb(top_k, "indexer_top_k", il);

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    const bool as_rows = sel_rows != nullptr && !cparams.kv_offload_dir.empty() && cparams.flash_attn && (cparams.kv_unified || cparams.n_seq_max == 1) &&
        ggml_backend_sched_get_n_backends(g.sched) > 1 && (int64_t) inp_kpool->n_sel*n_tokens < inp_kpool->n_kv;

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (cparams.fused_top_k_mask && !as_rows) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs); // [n_kv, n_tokens]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        g.cb(sel, "indexer_sel", il);

        return sel;
    }

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    const int64_t n_kv = inp_kpool->n_kv;

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]

    if (as_rows) {
        // in cell order (top_k gives none, and the order of the rows is the order of the attention's sums), dead slots first: cell -1, masked
        ggml_tensor * cell  = ggml_scale_bias(ctx0, ggml_mul(ctx0, ggml_scale_bias(ctx0, ggml_cast(ctx0, sel_idx, GGML_TYPE_F32), 1.0f, 1.0f), live), 1.0f, -1.0f);
        ggml_tensor * order = ggml_argsort(ctx0, cell, GGML_SORT_ORDER_ASC);
        cell = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, cell, 1, n_sel, n_tokens), order); // [1, n_sel, n_tokens]
        ggml_tensor * sel = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale_bias(ctx0, cell, 1.0f, 1.0f), 0.0f, 1.0f)); // log(1) = 0, log(0) = -inf
        sel = ggml_cast(ctx0, ggml_reshape_2d(ctx0, sel, n_sel, n_tokens), type_mask);
        g.cb(sel, "indexer_sel", il);
        *sel_rows = ggml_cast(ctx0, ggml_reshape_2d(ctx0, cell, n_sel, n_tokens), GGML_TYPE_I32);
        g.cb(*sel_rows, "indexer_sel_rows", il);
        return sel;
    }

    // TODO: figure out to reduce the large copmute buffer that this creates

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    g.cb(sel, "indexer_sel", il);

    return sel;
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor **                          sel_rows,
        int                                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    // the raw keys and the persistent pooled slots, see llama_kv_cache_kpool::stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);
    // the raw key into the raw half of its row in place: the pooled half is read only through pool_cells (rep rows the scatter below writes), so no zero
    // pad (FILL + CONCAT + a full-row SET_ROWS were 3 kernels an attention layer)
    ggml_build_forward_expand(gf, kpool_cache.store_key_gate(k_raw, inp_kpool->k_idxs));

    // pool only the blocks this ubatch completes or regroups
    ggml_tensor * rows = kpool_cache.gather_key_gate(inp_kpool->new_pool_flat);
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

    // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
    }
    // the rope's shape before the norm and a view (not a reshape) after it: norm, mul, rope, view and the store below run as one kernel (a reshape
    // between them broke the backend's rms_norm+mul+rope+set_rows match: 3 lone kernels an attention layer fuse-why)
    pooled_new = ggml_scale(ctx0, ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new), 1.0f/(float) kpool);
    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);
    pooled_new = build_rope(pooled_new, inp_kpool->new_pool_pos, il);
    pooled_new = ggml_view_2d(ctx0, pooled_new, idx_dim, n_new, pooled_new->nb[2], 0);
    cb(pooled_new, "indexer_pool_k_new", il);

    // scatter the fresh pooled keys into their rep rows, then gather all n_pool of them by cell:
    // the older pools come from the rows earlier ubatches wrote
    ggml_tensor * written = kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep);
    ggml_build_forward_expand(gf, written);

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    // the pooled keys read in place by cell (no f32 gather of all n_pool rows)
    ggml_tensor * score = kpool_cache.index_pooled(q, weights, inp_kpool->pool_mask, inp_kpool->pool_cells, written); // [n_pool, n_tokens]
    cb(score, "indexer_score", il);

    return qsa_sel_from_score(*this, inp_kpool, score, n_pool, sel_rows, il);
}

// same as build_qsa_sel, without memory: the ubatch holds the whole sequence
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel_no_mem(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        int                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_mask->ne[0];

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // zero rows up to the n_kv sentinel of the padded blocks
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    k_raw = ggml_pad(ctx0, k_raw, 0, inp_kpool->n_kv + 1 - n_tokens, 0, 0);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * rows = ggml_get_rows(ctx0, k_raw, ggml_reshape_1d(ctx0, inp_kpool->pool_idxs, kpool*n_pool));
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_pool);

    ggml_tensor * pooled = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_pool, rows->nb[2], i*rows->nb[1]);
        pooled = pooled ? ggml_add(ctx0, pooled, slice) : ggml_cont(ctx0, slice);
    }
    pooled = ggml_scale(ctx0, pooled, 1.0f/(float) kpool);
    pooled = build_norm(pooled, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    pooled = build_rope(pooled, inp_kpool->new_pool_pos, il);
    cb(pooled, "indexer_k", il);

    return build_qsa_mask(inp_kpool, pooled, cur, inp_pos, nullptr, il);
}

// score the pooled keys [idx_dim, 1, n_pool], keep the top blocks and the tail
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_mask(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           pooled,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        ggml_tensor **          sel_rows,
        int                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t n_pool  = pooled->ne[2];

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    ggml_tensor * score = ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask); // [n_pool, n_tokens]
    cb(score, "indexer_score", il);

    return qsa_sel_from_score(*this, inp_kpool, score, n_pool, sel_rows, il);
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        ggml_tensor *             sel_rows,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    if (!g_attn_kv_only_fork) {
        ggml_build_forward_expand(gf, q_cur);
    }
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    // finish the selection on the device before cpy_k/cpy_v so store + host gather stay in one CPU split
    if (sel_rows && !g_attn_kv_only_fork) {
        ggml_build_forward_expand(gf, sel_rows);
        ggml_build_forward_expand(gf, sel);
    }

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }
    if (g_attn_kv_only_fork) {
        return nullptr;   // the K and V stores only (llama-graph.cpp, g_attn_kv_only_fork); the indexer's own stores were built by build_qsa_sel
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    if (sel_rows) {
        // one slice per token over its own list of cells
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], 1, 1, sel->ne[1]);
    } else {
        // the selection replaces the kq_mask: split it into the streams of the K view
        const int64_t n_stream = k->ne[3];
        GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
    }
    cb(sel, "kq_mask_qsa", il);

    ggml_tensor * cur = build_attn_mha(q, k, v, sel, sel_rows, nullptr, nullptr, nullptr, nullptr, sel_rows ? 0 : n_sel, kq_scale, il);
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    ggml_tensor * sel_rows = nullptr;
    ggml_tensor * sel = nullptr;
    if (qsa) {
        sel = mctx_hyb ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, &sel_rows, il) : build_qsa_sel_no_mem(inp_kpool, cur, inp_pos, il);
    }
    if (qsa && g_attn_kv_only_fork) {
        // only the K and V stores (and the indexer's own, above) run: the selection is not built. Its inputs stay in the graph by a one-element view each
        // (no compute), set_input_kpool fills every one of them; a graph whose only QSA layer is this one (the MTP draft) would leave them unallocated
        for (ggml_tensor * t : { inp_kpool->pool_cells, inp_kpool->pool_idxs, inp_kpool->pool_mask, inp_kpool->tail_idxs, inp_kpool->new_pool_idxs,
                                 inp_kpool->new_pool_rep, inp_kpool->new_pool_pos }) {
            if (t) { ggml_build_forward_expand(gf, ggml_view_1d(ctx0, t, 1, 0)); }
        }
    }

    // Qwen3Next uses a single Q projection that outputs query + gate; a file with one fused QKV weight goes through build_qkv (upstream #33853:
    // the separate wq/wk/wv are null there)
    ggml_tensor * Qcur_full = nullptr, * Kcur = nullptr, * Vcur = nullptr;
    if (model.layers[il].wqkv) {
        auto qkv = build_qkv(model.layers[il], cur, n_embd_head * 2, n_head, n_embd_head, n_head_kv, n_embd_head, n_head_kv, il, false);
        Qcur_full = qkv.q; Kcur = qkv.k; Vcur = qkv.v;
    } else {
        Qcur_full = build_lora_mm(model.layers[il].wq, cur); // [ (n_embd_head * 2) * n_head, n_tokens ]
        Kcur      = build_lora_mm(model.layers[il].wk, cur);
        Vcur      = build_lora_mm(model.layers[il].wv, cur);
    }
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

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

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (inp == nullptr) {
        // no memory: the selection is the mask over the tokens of the ubatch, padded to n_kv
        GGML_ASSERT(sel != nullptr);
        const int64_t n_kv_pad = sel->ne[0] - Kcur->ne[2];
        Kcur = ggml_pad(ctx0, Kcur, 0, 0, n_kv_pad, 0);
        Vcur = ggml_pad(ctx0, Vcur, 0, 0, n_kv_pad, 0);
        cur = build_attn_mha(Qcur, Kcur, Vcur, sel, nullptr, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
    } else if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, sel_rows, inp_kpool->n_sel, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    if (cur == nullptr) {
        return nullptr;   // g_attn_kv_only_fork (llama-graph.cpp): only the K and V stores were built
    }
    cb(cur, "attn_pregate", il);

    // the sigmoid reads the strided gate view in place: gate the attention output per head
    cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp ? inp->mctx : nullptr;

    // without memory, the ubatch is one sequence that starts from a zero state
    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(!inp || ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, n_seq_tokens, n_seqs, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;
    if (ggml_nbytes(z) <= ((size_t) 4 << 20)) {
        // a decode-sized graph (the CUDA two-stream planner takes graphs whose nodes are all within 4 MiB): z enters the graph right behind qkv, so
        // the plan puts it on the side stream while qkv holds the main one, and it runs beside the conv and delta-net kernels. In the order the
        // output pulls it in it came after the delta net and the gated norm waited for it (18 us a GDN layer, Qwen3.8 IQ3_S trace)
        ggml_build_forward_expand(gf, qkv_mixed);
        ggml_build_forward_expand(gf, z);
    }

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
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

    if (ggml_nbytes(z) <= ((size_t) 4 << 20)) {
        // the delta-net gates enter the graph here too, ahead of the conv chain, as in the dense split's builder. Pulled in by the delta net they came
        // after the conv chain: the alpha matvec ran at once on a side stream, but its add, softplus and the beta matvec waited there for buffers the
        // allocator had handed the conv chain before them (the plan keeps two units that touch the same memory in graph order), and the delta net
        // started ~6 us after its q/k norms (Qwen3.8 IQ3_S one card, 36 GDN layers trace q1tr4k)
        ggml_build_forward_expand(gf, beta);
        ggml_build_forward_expand(gf, gate);
    }

    ggml_tensor * conv_states_all = mctx_cur ? mctx_cur->get_r_l(il) : nullptr;
    ggml_tensor * ssm_states_all  = mctx_cur ? mctx_cur->get_s_l(il) : nullptr;

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    ggml_tensor * state = nullptr;
    if (inp) {
        state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs, llama_rs_inplace_getter_fork(inp, ubatch, cparams.n_rs_seq));
    } else {
        state = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, hparams.n_embd_s()*n_seqs), 0.0f);
    }
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);


    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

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

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = nullptr;
    if (inp) {
        output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    } else {
        output = build_delta_net(q_conv, k_conv, v_conv, gate, beta, state).first;
    }

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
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

    // shared experts, as in the Qwen3Next reference
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

bool llama_rowread_has_fork(const ggml_tensor * t);   // llama-rowread-fork.cpp: the table is read straight from the file (not through the mapping)
std::vector<int32_t> llama_rowread_fill_fork(const ggml_tensor * t, ggml_tensor * tab, const int32_t * ids, size_t n);   // the pass's distinct rows into tab, returned ascending

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = params.mctx ? static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn() : nullptr;
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens &&
               (tab != nullptr) == llama_rowread_has_fork(model.per_layer_tok_embd);
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]
    ggml_tensor * tab  = nullptr;   // fork: this pass's PLE rows, each once, read from the file; the gather indexes it (llama-rowread-fork.cpp)

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok), or in the ubatch if there is no memory
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

// the PLE rows of a ubatch (ple_n_heads per token, token by token): what set_input gathers and what the read-ahead reads beside the graph build
// M: whatever names a ubatch's predecessors from the cells (the pass's memory context, or the cache itself for tokens not decoded yet)
template <class M> static void qwen4exp_ple_ids(const llama_model & model, const M * mctx, const llama_ubatch * ubatch, std::vector<llama_token> & prev, std::vector<int32_t> & idx) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    idx.assign(n_heads * n_tokens, 0);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    if (mctx) {
        // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
        mctx->get_prev_tokens(*ubatch, n_prev, prev);
    } else {
        // the ubatch holds the whole sequences, in order
        prev.assign(n_tokens*n_prev, LLAMA_TOKEN_NULL);
        std::map<llama_seq_id, std::vector<llama_token>> hist;
        for (int64_t i = 0; i < n_tokens; ++i) {
            auto & h = hist[ubatch->seq_id[i][0]];
            std::copy(h.begin(), h.end(), prev.begin() + i*n_prev + (n_prev - (int64_t) h.size()));
            h.push_back(tok_of(i));
            if ((int64_t) h.size() > n_prev) {
                h.erase(h.begin());
            }
        }
    }

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }
}

void llama_rowread_ahead_fork(const ggml_tensor * t, int part, const int32_t * ids, size_t n);   // llama-rowread-fork.cpp: rows of gather `part` read on the row reader from now
bool llama_rowread_ahead_register_fork(int arch, void (*fn)(const llama_model &, llama_memory_context_i *, const llama_ubatch &));

// fork: a pass's PLE rows, asked for right after the memory apply (llama_context::process_ubatch), so the reads run beside the graph build and the copy fill
static void qwen4exp_ple_ahead(const llama_model & model, llama_memory_context_i * mctx, const llama_ubatch & ubatch) {
    const auto * hyb = dynamic_cast<const llama_memory_hybrid_idx_context *>(mctx);
    if (!hyb || model.hparams.ple_n_heads <= 0 || !llama_rowread_has_fork(model.per_layer_tok_embd)) {
        return;
    }
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.n_seq_id[i] != 1) { return; }   // set_input refuses these; no read-ahead for them
    }
    std::vector<llama_token> prev;
    std::vector<int32_t> idx;
    qwen4exp_ple_ids(model, hyb->get_attn(), &ubatch, prev, idx);
    llama_rowread_ahead_fork(model.per_layer_tok_embd, 0, idx.data(), idx.size());
}
static const bool g_qwen4exp_ple_ahead = llama_rowread_ahead_register_fork((int) LLM_ARCH_QWEN4EXP, &qwen4exp_ple_ahead);

// fork: the PLE rows of tokens that may come next (llama_context::synchronize: the backend sampler's pick or its likeliest candidates, one position past the
// token just decoded), read while the caller samples: the next pass's fill finds them in the job instead of reading them with the card idle
bool llama_rowread_next_register_fork(int arch, void (*fn)(const llama_model &, llama_memory_i *, const llama_ubatch &));
static void qwen4exp_ple_next(const llama_model & model, llama_memory_i * mem, const llama_ubatch & nxt) {
    const auto * hyb = dynamic_cast<const llama_memory_hybrid *>(mem);
    const llama_kv_cache * kv = hyb ? hyb->get_mem_attn() : nullptr;
    if (!kv || model.hparams.ple_n_heads <= 0 || !llama_rowread_has_fork(model.per_layer_tok_embd)) {
        return;
    }
    std::vector<llama_token> prev;
    std::vector<int32_t> idx;
    qwen4exp_ple_ids(model, kv, &nxt, prev, idx);
    llama_rowread_ahead_fork(model.per_layer_tok_embd, 0, idx.data(), idx.size());
}
static const bool g_qwen4exp_ple_next = llama_rowread_next_register_fork((int) LLM_ARCH_QWEN4EXP, &qwen4exp_ple_next);

// fork: the PLE rows of a whole prompt call, asked for in front of its first pass. The call's tokens are their own predecessors; the first few also have some in the
// cells, which the hash here does not see: those rows are read by their pass
bool llama_rowread_call_register_fork(int arch, void (*fn)(const llama_model &, llama_memory_i *, const llama_ubatch &));
void llama_rowread_call_fork(const ggml_tensor * t, const int32_t * ids, size_t n);
static void qwen4exp_ple_call(const llama_model & model, llama_memory_i * mem, const llama_ubatch & call) {
    GGML_UNUSED(mem);
    if (model.hparams.ple_n_heads <= 0 || !llama_rowread_has_fork(model.per_layer_tok_embd)) { return; }
    std::vector<llama_token> prev;
    std::vector<int32_t> idx;
    qwen4exp_ple_ids(model, (const llama_kv_cache *) nullptr, &call, prev, idx);
    llama_rowread_call_fork(model.per_layer_tok_embd, idx.data(), idx.size());
}
static const bool g_qwen4exp_ple_call = llama_rowread_call_register_fork((int) LLM_ARCH_QWEN4EXP, &qwen4exp_ple_call);

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    std::vector<int32_t> idx;
    qwen4exp_ple_ids(model, mctx, ubatch, prev, idx);

    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        if (tab && tab->buffer) {
            // fork: the pass's distinct rows straight from the file into the compact table; the ids become its row numbers
            const std::vector<int32_t> u = llama_rowread_fill_fork(ple, tab, idx.data(), idx.size());
            for (auto & x : idx) { x = (int32_t) (std::lower_bound(u.begin(), u.end(), x) - u.begin()); }
        } else if (model.can_prefetch.count(ple)) {
            llama_prefetch_rows(ple, idx.data(), idx.size());
        }
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    // without memory, the history is zero
    if (inp == nullptr) {
        ggml_tensor * state = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, state_cols, channels, x->ne[2]), 0.0f);
        return ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);
    }

    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs, llama_rs_inplace_getter_fork(inp, ubatch, cparams.n_rs_seq))).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb ? mctx_hyb->get_attn() : nullptr);

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    // fork: with the table read straight from the file the gather indexes a compact table of this pass's rows (filled in set_input), not the mapping
    if (llama_rowread_has_fork(model.per_layer_tok_embd)) {
        ple_inp->tab = ggml_new_tensor_2d(ctx0, model.per_layer_tok_embd->type, model.per_layer_tok_embd->ne[0], n_heads * n_tokens);
        ggml_set_name(ple_inp->tab, "ple_tab");
        ggml_set_input(ple_inp->tab);
    }
    ggml_tensor * tab = ple_inp->tab;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, tab ? tab : model.per_layer_tok_embd, rows);
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    // without memory, the ubatch is one sequence
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp ? inp->mctx->get_p_l(il) : nullptr,
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * conv_out = ple_dwconv_fork(ctx0, padded, model.layers[il].ple_conv1d, kern, dil, hc_dim, n_seq_tokens, n_seqs, cparams.fused_conv_2d_dw, res, il);

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
