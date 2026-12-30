#include "models.h"
#include "llama-fork.h"   // fork API
#include "../llama-dsplit-fork.h"
#include "../llama-liveopt-fork.h"
#include "../llama-dsv41-prune-fork.h"
#include <atomic>
#include "llama-impl.h"

#include "llama-kv-cache-dsv4.h"
#include "lm-half-fork.h"

// fork (llama-graph.cpp): the index in ds_r of the expert card's range (as ergo.cpp)
size_t llama_ds_xr_fork(const std::vector<llm_graph_context::ds_range_fork> & r);
std::vector<size_t> llama_dsplit_attn_order_fork(const std::vector<ggml_backend_dev_t> & range_devs, const ggml_tensor * cache);   // llama-dsplit-fork.cpp
ggml_tensor * llama_ds_k_on_card_fork(ggml_context * ctx, ggml_tensor * k, ggml_backend_dev_t dev);   // llama-graph.cpp

void llama_lm_window_fork(int n_layer, int & lo, int & hi);   // fork: layer-major window (llama-graph.cpp)
bool llama_lm_split_fork();   // fork: --moe lm-split (llama-graph.cpp)
int  llama_lm_phase_fork();                                    // fork: which half of the window's layer (llama-graph.cpp)

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

extern "C" bool ggml_backend_host_ask_fork(size_t size);   // ggml-backend.cpp: the RAM pool's door for a kept host allocation
extern "C" void ggml_pheap_lent_fork(bool on);            // ggml-malloc-track-fork.cpp

// ref: deepseek-ai/DeepSeek-V4.1-Flash-1017 inference/model.py, engram.py
// LLAMA_DSV41_SPARSE=0 disables the sparse attention path (see build_attention41)

static constexpr int64_t DSV41_ENGRAM_DEAD = -1;

bool llama_rowread_has_fork(const ggml_tensor * t);   // llama-rowread-fork.cpp: the table is read straight from the file (not through the mapping)
bool llama_rowread_fill_rows_fork(const ggml_tensor * t, int part, const int32_t * u, size_t nu, uint8_t * dst);   // rows u (ascending) of gather `part` into dst
const char * llama_moe_get_opt(const char * key);   // llama-moestate-fork.cpp

// fork (--moe engram-input=1): a call of at most DSV41_ENGRAM_INPUT_MAX tokens gets each Engram layer's compact table as a graph input, filled in set_input
// from the row reader, not by a CPU op inside the graph: the op cut a decode graph at every Engram layer (14 scheduler splits a token where MiMo has 3)
static constexpr uint32_t DSV41_ENGRAM_INPUT_MAX = 16;
static bool dsv41_engram_input_on() {
    static const bool on = [] { const char * o = llama_moe_get_opt("engram-input"); return o && atoi(o) != 0; }();
    return on;
}

static bool dsv41_env_on(const char * name) {
    const char * v = getenv(name);
    return !v || atoi(v) != 0;
}

void llama_model_deepseek41::load_arch_hparams(llama_model_loader & ml) {
    llama_model_deepseek4::load_arch_hparams(ml);

    hparams.n_embd_nextn_impl = 0; // no hc_head
    if (hparams.indexer_top_k == 0) {
        throw std::runtime_error("DeepSeek-V4.1 indexer top_k must be > 0");
    }

    // each compressed layer reads the KV / top-k of the latest source layer at or before it
    std::vector<uint32_t> kv_src;
    std::vector<uint32_t> idx_src;
    ml.get_arr(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,      kv_src);
    ml.get_arr(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS, idx_src);

    const uint32_t n_layer = hparams.n_layer();
    const auto out_of_range = [&](const std::vector<uint32_t> & v) {
        return std::any_of(v.begin(), v.end(), [&](uint32_t il) { return il >= n_layer; });
    };
    if (out_of_range(kv_src) || out_of_range(idx_src)) {
        throw std::runtime_error("DeepSeek-V4.1 kv/index source layer out of range");
    }
    hparams.dsv41_kv_src.fill(-1);
    hparams.dsv41_topk_src.fill(-1);
    int32_t last_kv  = -1;
    int32_t last_idx = -1;
    for (uint32_t il = 0; il < n_layer; ++il) {
        const uint32_t ratio = hparams.dsv4_compress_ratios[il];
        const bool is_kv  = std::find(kv_src.begin(),  kv_src.end(),  il) != kv_src.end();
        const bool is_idx = std::find(idx_src.begin(), idx_src.end(), il) != idx_src.end();
        if ((is_kv || is_idx) && ratio == 0) {
            throw std::runtime_error(format("DeepSeek-V4.1 source layer %u has compress ratio 0", il));
        }
        last_kv  = is_kv  ? (int32_t) il : last_kv;
        last_idx = is_idx ? (int32_t) il : last_idx;
        if (ratio == 0) {
            continue;
        }
        if (ratio > 2 || last_kv < 0 || last_idx < last_kv ||
                hparams.dsv4_compress_ratios[last_kv] != ratio || hparams.dsv4_compress_ratios[last_idx] != ratio) {
            throw std::runtime_error(format("DeepSeek-V4.1 layer %u: ratio %u without a matching kv/index source", il, ratio));
        }
        hparams.dsv41_kv_src[il]   = last_kv;
        hparams.dsv41_topk_src[il] = last_idx;
    }

    ml.get_key(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, hparams.dsv41_cand_src, false);
    if (hparams.dsv41_cand_src >= 0) {
        ml.get_key(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, hparams.dsv41_cand_topk_blocks);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   hparams.dsv41_cand_block_size);
        const int32_t cs = hparams.dsv41_cand_src;
        if ((uint32_t) cs >= n_layer || hparams.dsv41_topk_src[cs] != cs || hparams.dsv41_cand_block_size == 0 ||
                hparams.dsv41_cand_topk_blocks == 0) {
            throw std::runtime_error("DeepSeek-V4.1 invalid candidate selection (source must be an index source, block size and top-k blocks > 0)");
        }
        for (uint32_t il = cs + 1; il < n_layer; ++il) {
            if (hparams.dsv41_topk_src[il] == (int32_t) il && hparams.dsv4_compress_ratios[il] != hparams.dsv4_compress_ratios[cs]) {
                throw std::runtime_error("DeepSeek-V4.1 candidate consumers must share the source's compress ratio");
            }
        }
    }

    // Engram: the PLE n-gram hash of qwen4exp with one set of hash constants per Engram layer, stored back to back
    std::vector<uint32_t> e_layers;
    ml.get_arr(LLM_KV_PLE_LAYERS, e_layers, false);
    if (!e_layers.empty()) {
        std::vector<uint64_t> mult;
        std::vector<uint64_t> offsets;
        std::vector<uint64_t> primes;
        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,             hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM,        hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.ple_head_dim);
        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS,      mult);
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,           offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES,       primes);
        ml.get_key(LLM_KV_ENGRAM_PAD_TOKEN_ID,        hparams.engram_pad_id);
        ml.get_arr(LLM_KV_ENGRAM_TOKEN_MAP,           engram_token_map);

        const size_t n_e    = e_layers.size();
        const size_t n_gram = hparams.ple_ngram_size;
        const size_t n_cols = n_gram >= 2 ? (n_gram - 1)*hparams.ple_heads_per_ngram : 0;
        if (n_cols == 0 || hparams.ple_head_dim == 0 ||
                mult.size() != n_e*n_gram || primes.size() != n_e*n_cols || offsets.size() != n_e*n_cols ||
                mult.size() > LLAMA_MAX_PLE_NGRAM || primes.size() > LLAMA_MAX_PLE_HEADS ||
                hparams.engram_pad_id >= engram_token_map.size()) {
            throw std::runtime_error("DeepSeek-V4.1 engram metadata is inconsistent");
        }
        for (size_t e = 0; e < n_e; ++e) {
            // module e belongs to the e-th Engram layer
            if (e_layers[e] >= n_layer || (e > 0 && e_layers[e] <= e_layers[e - 1])) {
                throw std::runtime_error(format("DeepSeek-V4.1 engram layer %u is out of range or out of order", e_layers[e]));
            }
            hparams.is_ple_impl.set(e_layers[e]);
        }
        for (size_t c = 0; c < n_e*n_cols; ++c) {
            // a bucket count of 0 traps in the hash; row ids are int32
            if (primes[c] < 2 || offsets[c] + primes[c] > (uint64_t) INT32_MAX) {
                throw std::runtime_error(format("DeepSeek-V4.1 engram head %zu: bucket range out of range", c));
            }
            hparams.ple_head_offsets[c]     = (uint32_t) offsets[c];
            hparams.ple_head_vocab_sizes[c] = (uint32_t) primes[c];
        }
        std::copy(mult.begin(), mult.end(), hparams.ple_layer_multipliers.begin());
        hparams.ple_n_heads   = (uint32_t) n_cols;
        hparams.ple_n_modules = (uint32_t) n_e;
    }
}

void llama_model_deepseek41::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t q_lora_rank     = hparams.n_lora_q;
    const int64_t n_ff_exp        = hparams.n_ff_exp();
    const int64_t n_expert_shared = hparams.n_expert_shared;
    const int64_t n_embd_head     = hparams.n_embd_head_k();
    const int64_t o_groups        = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank     = hparams.dsv4_o_lora_rank;
    const int64_t hc_mult         = hparams.dsv4_hc_mult;
    const int64_t hc_dim          = hc_mult * n_embd;
    const int64_t hc_mix_dim      = (2 + hc_mult) * hc_mult;
    const int64_t n_idx_embd      = hparams.indexer_head_size;
    const int64_t n_idx_head      = hparams.indexer_n_head;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    // all Engram tables in one lazily read tensor, like the qwen4exp n-gram table
    if (hparams.ple_n_heads > 0) {
        int64_t n_rows = 0;
        for (size_t c = 0; c < (size_t) hparams.ple_n_modules*hparams.ple_n_heads; ++c) {
            n_rows = std::max(n_rows, (int64_t) hparams.ple_head_offsets[c] + hparams.ple_head_vocab_sizes[c]);
        }
        const std::string name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * w = ml.get_weight(name.c_str())) {
            if (w->tensor->ne[1] < n_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the Engram heads (%" PRId64 ")",
                                                name.c_str(), w->tensor->ne[1], n_rows));
            }
            n_rows = w->tensor->ne[1];
        }
        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"), {(int64_t) hparams.ple_head_dim, n_rows}, TENSOR_READ_LAZY);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
        layer.attn_sinks    = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,    "weight", i), {n_head}, 0);
        layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, q_lora_rank}, 0);
        layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, 0);
        layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {q_lora_rank, n_head * n_embd_head}, 0);
        layer.wkv           = create_tensor(tn(LLM_TENSOR_ATTN_KV,       "weight", i), {n_embd, n_embd_head}, 0);
        layer.attn_kv_norm  = create_tensor(tn(LLM_TENSOR_ATTN_KV_NORM,  "weight", i), {n_embd_head}, 0);
        layer.wo_a          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A,    "weight", i), {n_head * n_embd_head / o_groups, o_lora_rank, o_groups}, TENSOR_ALLOW_RESHAPE);
        layer.wo_b          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B,    "weight", i), {o_groups * o_lora_rank, n_embd}, 0);

        layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc_dim, hc_mix_dim}, 0);
        layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix_dim}, 0);
        layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, 0);
        layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc_dim, hc_mix_dim}, 0);
        layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix_dim}, 0);
        layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, 0);

        if (hparams.dsv41_kv_src[i] == i) {
            layer.attn_comp_wkv  = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_WKV,  "weight", i), {n_embd, n_embd_head}, 0);
            layer.attn_comp_norm = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_NORM, "weight", i), {n_embd_head}, 0);
            if (hparams.dsv4_compress_ratios[i] > 1) {
                layer.attn_comp_wgate = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_WGATE, "weight", i), {n_embd, n_embd_head}, 0);
            }
            layer.indexer_attn_k = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K, "weight", i), {n_embd_head, n_idx_embd}, 0);
            layer.indexer_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", i), {n_idx_embd}, 0);
        }
        if (hparams.dsv41_topk_src[i] == i) {
            layer.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {q_lora_rank, n_idx_head * n_idx_embd}, 0);
            layer.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, n_idx_head}, 0);
        }

        if (engram_index(i) >= 0) {
            layer.engram_kv   = create_tensor(tn(LLM_TENSOR_ENGRAM_KV,   "weight", i), {(int64_t) hparams.ple_n_heads * hparams.ple_head_dim, n_embd * (hc_mult + 1)}, 0);
            layer.engram_gate = create_tensor(tn(LLM_TENSOR_ENGRAM_GATE, "weight", i), {n_embd, hc_mult}, 0);
        }

        layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
        // the reference computes the router in F32: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/inference/model.py#L813
        prec_policy.set_acc(layer.ffn_gate_inp, GGML_PREC_F32);
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
        layer.ffn_exp_probs_b_vl = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B_VL, "bias", i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM,        "weight", i), {n_embd}, 0);

        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd,   n_expert}, 0);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);

        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_exp * n_expert_shared}, 0);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_exp * n_expert_shared, n_embd}, 0);
        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_exp * n_expert_shared}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_deepseek41::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        throw std::runtime_error("DeepSeek-V4.1 has no MTP graph: its DSpark draft is a separate DFLASH GGUF "
                "(convert_hf_to_gguf.py --dspark), used with --spec-type draft-dspark");
    }
    return std::make_unique<graph>(params);
}

// Engram n-gram hash (engram.py NgramHashState.forward)
int llama_model_deepseek41::engram_index(int il) const {
    if (hparams.ple_n_heads == 0 || !hparams.is_ple(il)) {
        return -1;
    }
    int e = 0;
    for (int j = 0; j < il; ++j) {
        e += hparams.is_ple(j);
    }
    return e;
}

void llama_model_deepseek41::engram_hash(int e, const llama_ubatch & ubatch, const std::vector<llama_token> & prev, std::vector<int32_t> & out) const {
    const int64_t n_gram = hparams.ple_ngram_size;
    const int64_t n_prev = n_gram - 1;
    const int64_t n_head = hparams.ple_heads_per_ngram;
    const int64_t n_cols = hparams.ple_n_heads;

    const uint64_t * mult   = hparams.ple_layer_multipliers.data() + (size_t) e*n_gram;
    const uint32_t * primes = hparams.ple_head_vocab_sizes.data()  + (size_t) e*n_cols;
    const int64_t    pad    = engram_token_map[hparams.engram_pad_id];
    const uint32_t * offs   = hparams.ple_head_offsets.data()      + (size_t) e*n_cols;

    const auto cid = [&](llama_token t) -> int64_t {
        return t < 0 || t >= (llama_token) engram_token_map.size() ? DSV41_ENGRAM_DEAD : engram_token_map[t];
    };

    out.resize(ubatch.n_tokens*n_cols);
    std::vector<uint64_t> toks(n_gram);
    for (int64_t i = 0; i < ubatch.n_tokens; ++i) {
        // shift 0 is the token itself; once a shift is blocked (sequence start or dead token) every longer one is too
        const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);
        int64_t c = is_embd ? DSV41_ENGRAM_DEAD : cid(ubatch.token[i]);
        bool blocked = c == DSV41_ENGRAM_DEAD;
        toks[0] = blocked ? pad : c;
        for (int64_t s = 1; s < n_gram; ++s) {
            c = ubatch.pos[i] - s < 0 ? DSV41_ENGRAM_DEAD : cid(prev[i*n_prev + (n_prev - s)]);
            blocked = blocked || c == DSV41_ENGRAM_DEAD;
            toks[s] = blocked ? pad : c;
        }

        uint64_t rolling = toks[0]*mult[0];
        for (int64_t o = 1; o < n_gram; ++o) {
            rolling ^= toks[o]*mult[o];
            for (int64_t h = 0; h < n_head; ++h) {
                const int64_t col = (o - 1)*n_head + h;
                out[i*n_cols + col] = (int32_t) (rolling % primes[col] + offs[col]);
            }
        }
    }
}

// fork (prompt pruning, llama-dsv41-prune-fork.h): this ubatch writes all its tokens and none lies within the last window of its sequence's output
// returns the rows at the end of the ubatch the upper layers run (ubatch.n_tokens: no pruning, 0: the whole pass stops after prune_layer)
static std::atomic<int>     g_dsv41_prune_layer{-1};
static std::atomic<int>     g_dsv41_prune_n_layer{0};
static std::atomic<int64_t> g_dsv41_prune_window{0};
void llama_dsv41_prune_set_fork(int prune_layer, int n_layer, int64_t keep_window) {
    g_dsv41_prune_n_layer = n_layer; g_dsv41_prune_window = keep_window; g_dsv41_prune_layer = prune_layer;
}
bool llama_dsv41_prune_get_fork(int * prune_layer, int * n_layer, int64_t * keep_window) {
    *prune_layer = g_dsv41_prune_layer; *n_layer = g_dsv41_prune_n_layer; *keep_window = g_dsv41_prune_window;
    return *prune_layer >= 0;
}

static int dsv41_ubatch_keep_rows_fork(const llama_hparams & hparams, int prune_layer, const llama_ubatch & ubatch, const llama_kv_cache_dsv4_context * mctx) {
    const auto & output_pos = mctx->get_output_pos();
    if (!ubatch.pos || output_pos.empty() || mctx->get_raw()->get_n_write() != ubatch.n_tokens) {
        return (int) ubatch.n_tokens;
    }
    // a pass the planner splits over the cards keeps every row: the stream planner prices each layer as a split of the whole pass, and an upper half
    // trimmed or left out kept those layers' home entries off the pass order while their blocks stayed held (cstream abort "layer 0 finds too few
    // blocks", DeepSeek 12k; shortcut: one-card passes only, until the split planner prices a pruned pass)
    if (llama_dsplit_cur_fork() != 0) {
        return (int) ubatch.n_tokens;
    }
    for (uint32_t t = 0; t < ubatch.n_tokens; ++t) {   // one sequence: one stream, its rows in position order
        if (ubatch.n_seq_id[t] != 1 || ubatch.seq_id[t][0] != ubatch.seq_id[0][0]) {
            return (int) ubatch.n_tokens;
        }
    }
    std::vector<int32_t> out_pos(ubatch.n_tokens, INT32_MAX);
    for (uint32_t t = 0; t < ubatch.n_tokens; ++t) {
        for (int k = 0; k < ubatch.n_seq_id[t]; ++k) {
            const llama_seq_id s = ubatch.seq_id[t][k];
            if (s >= 0 && (size_t) s < output_pos.size() && output_pos[s] != INT32_MAX) {
                out_pos[t] = out_pos[t] == INT32_MAX ? output_pos[s] : std::min(out_pos[t], output_pos[s]);
            }
        }
    }
    const int64_t keep_window = dsv41_keep_window_fork(prune_layer, (int) hparams.n_layer(), hparams.n_swa, mctx->get_n_rs_seq());
    return dsv41_keep_rows_fork(ubatch.pos, out_pos.data(), (int) ubatch.n_tokens, keep_window);
}

// cand_pin: +1e30 on the block with the newest compressed row of each query, so a partly filled block is always kept; the reference uses +inf, but a finite pin keeps fully masked blocks at -inf instead of NaN
class llm_graph_input_dsv41 : public llm_graph_input_i {
public:
    llm_graph_input_dsv41(const llama_model_deepseek41 & model, const llama_kv_cache_dsv4_context * mctx) :
        model(model), mctx(mctx) {}

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    std::vector<ggml_tensor *> engram_ids;
    // fork: per Engram layer, the pass's rows of the table read straight from the file, each once and ascending; a CPU op right before the layer fills a compact
    // table of them that the layer's gather indexes (llama-rowread-fork.cpp), so the reads of layer 14's rows run beside layers 0-13
    struct engram_late {
        const ggml_tensor * t = nullptr;
        int part = 0;
        std::vector<int32_t> u;
        ggml_tensor * tab = nullptr;   // --moe engram-input: the compact table as a graph input (set_input fills it), nullptr: the CPU op fills it
    };
    std::vector<engram_late> engram_lates;
    ggml_tensor * engram_keep = nullptr;    // 0 for embedding (image) tokens; only in mixed ubatches
    ggml_tensor * cand_pin = nullptr;
    bool cand_csa = false;
    bool prune_ok   = false;   // fork (prompt pruning): this graph could prune rows in the layers after the last KV-source layer
    int  keep_rows  = 0;       // the rows at the end of the ubatch those layers run
    int  prune_layer = -1;

    const llama_model_deepseek41 & model;
    const llama_kv_cache_dsv4_context * mctx;

private:
    const llama_kv_cache_dsv4_context::comp_plan & cand_plan(const llama_ubatch & ubatch) const {
        return cand_csa ? mctx->get_csa_plan(ubatch) : mctx->get_hca_plan(ubatch);
    }
};

void llm_graph_input_dsv41::set_input(const llama_ubatch * ubatch) {
    if (!engram_ids.empty()) {
        // a token shared by several sequences has the same history in each, so its first sequence resolves it
        std::vector<llama_token> prev;
        mctx->get_raw()->get_prev_tokens(*ubatch, model.hparams.ple_ngram_size - 1, prev);
        // hash all Engram layers first so a lazily read table gets one batched readahead before the first gather
        std::vector<std::vector<int32_t>> ids(engram_ids.size());
        std::vector<int32_t> all;
        for (size_t e = 0; e < engram_ids.size(); ++e) {
            if (!engram_ids[e]->buffer) { continue; }   // fork (layer-major): a layer outside this group's window
            model.engram_hash((int) e, *ubatch, prev, ids[e]);
            all.insert(all.end(), ids[e].begin(), ids[e].end());
        }
        if (!engram_lates.empty()) {
            // fork: each layer's rows of this pass, each once and in file order; the ids become row numbers of the layer's compact table, filled by its CPU op
            // (DS 12k-token request: 648k row reads, about 272k distinct rows = 37 MiB, against 1.2 GiB of page cache through the mapping)
            for (size_t e = 0; e < engram_ids.size(); ++e) {
                if (!engram_ids[e]->buffer) { continue; }
                auto & u = engram_lates[e].u;
                u.assign(ids[e].begin(), ids[e].end());
                std::sort(u.begin(), u.end());
                u.erase(std::unique(u.begin(), u.end()), u.end());
                for (auto & x : ids[e]) { x = (int32_t) (std::lower_bound(u.begin(), u.end(), x) - u.begin()); }
                if (ggml_tensor * tab = engram_lates[e].tab; tab && tab->buffer) {   // the table as an input: its rows now (the read-ahead of this pass started at the memory apply)
                    GGML_ASSERT((int64_t) u.size() <= tab->ne[1]);
                    const size_t rs = ggml_row_size(tab->type, tab->ne[0]);
                    static thread_local std::vector<uint8_t> tmp;   // kept per thread: no fresh pages every token
                    if (tmp.size() < u.size()*rs) {   // asked of the RAM pool's door (bug-log 63: 2.5 MiB outside the account)
                        const bool asked = ggml_backend_host_ask_fork(u.size()*rs);
                        tmp.resize(u.size()*rs);
                        if (asked) { ggml_pheap_lent_fork(false); }
                    }
                    llama_rowread_fill_rows_fork(engram_lates[e].t, engram_lates[e].part, u.data(), u.size(), tmp.data());
                    ggml_backend_tensor_set(tab, tmp.data(), 0, u.size()*rs);
                }
            }
        } else if (model.can_prefetch.count(model.per_layer_tok_embd)) {
            llama_prefetch_rows(model.per_layer_tok_embd, all.data(), all.size());
        }
        for (size_t e = 0; e < engram_ids.size(); ++e) {
            if (engram_ids[e]->buffer) {
                ggml_backend_tensor_set(engram_ids[e], ids[e].data(), 0, ids[e].size()*sizeof(int32_t));
            }
        }
    }

    // embedding (image) tokens are hashed DEAD and get no Engram contribution (gate 0)
    if (engram_keep && engram_keep->buffer) {
        std::vector<float> keep(ubatch->n_tokens);
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[i]);
            keep[i] = is_embd ? 0.0f : 1.0f;
        }
        ggml_backend_tensor_set(engram_keep, keep.data(), 0, keep.size()*sizeof(float));
    }

    if (cand_pin && cand_pin->buffer) {
        const auto & plan = cand_plan(*ubatch);
        const int64_t n_blk = cand_pin->ne[0];
        const int64_t bs    = model.hparams.dsv41_cand_block_size;
        GGML_ASSERT((int64_t) plan.n_visible.size() == (int64_t) ubatch->n_tokens);
        std::vector<float> pin(n_blk*ubatch->n_tokens, 0.0f);
        for (int64_t i = 0; i < (int64_t) ubatch->n_tokens; ++i) {
            const int64_t nv = plan.n_visible[i];
            if (nv > 0) {
                GGML_ASSERT((nv - 1)/bs < n_blk);
                pin[i*n_blk + (nv - 1)/bs] = 1e30f;
            }
        }
        ggml_backend_tensor_set(cand_pin, pin.data(), 0, pin.size()*sizeof(float));
    }
}

void llama_rowread_ahead_fork(const ggml_tensor * t, int part, const int32_t * ids, size_t n);   // llama-rowread-fork.cpp: rows of gather `part` read on the row reader from now
bool llama_rowread_ahead_register_fork(int arch, void (*fn)(const llama_model &, llama_memory_context_i *, const llama_ubatch &));

// fork: a pass's Engram rows (each Engram layer's as its own part, in layer order, hashed as set_input does), asked for right after the memory apply
// (llama_context::process_ubatch), so their reads run beside the graph build and the layers before each Engram layer (DS 12k-token pass: about 272k distinct rows)
static void dsv41_engram_ahead(const llama_model & model, llama_memory_context_i * mctx, const llama_ubatch & ubatch) {
    const auto * m  = dynamic_cast<const llama_model_deepseek41 *>(&model);
    const auto * kv = dynamic_cast<const llama_kv_cache_dsv4_context *>(mctx);
    if (!m || !kv || m->hparams.ple_n_heads <= 0 || !llama_rowread_has_fork(m->per_layer_tok_embd)) {
        return;
    }
    std::vector<llama_token> prev;
    kv->get_raw()->get_prev_tokens(ubatch, m->hparams.ple_ngram_size - 1, prev);
    std::vector<int32_t> ids;
    int e = 0;
    int lo = 0, hi = (int) m->hparams.n_layer();   // fork (layer-major): only the group's Engram layers (an FFN half reads none)
    llama_lm_window_fork(hi, lo, hi);
    const bool ffn_half = llama_lm_phase_fork() == 2;
    for (int il = 0; il < (int) m->hparams.n_layer(); ++il) {
        if (!m->hparams.is_ple(il)) {
            continue;
        }
        if (ffn_half || il < lo || il >= hi) { e++; continue; }
        m->engram_hash(e, ubatch, prev, ids);
        llama_rowread_ahead_fork(m->per_layer_tok_embd, e, ids.data(), ids.size());
        e++;
    }
}

// fork: the CPU op that fills one Engram layer's compact table (its output) with the pass's rows of that layer, right before the layer runs
static void dsv41_engram_fill(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    const auto * l = (const llm_graph_input_dsv41::engram_late *) userdata;
    GGML_ASSERT((int64_t) l->u.size() <= dst->ne[1]);
    llama_rowread_fill_rows_fork(l->t, l->part, l->u.data(), l->u.size(), (uint8_t *) dst->data);
}
static const bool g_dsv41_engram_ahead = llama_rowread_ahead_register_fork((int) LLM_ARCH_DEEPSEEK41, &dsv41_engram_ahead);

bool llm_graph_input_dsv41::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx);

    bool res = true;
    for (auto * t : engram_ids) {
        res &= t->ne[0] == (int64_t) model.hparams.ple_n_heads*params.ubatch.n_tokens;
    }
    res &= !engram_lates.empty() == (!engram_ids.empty() && llama_rowread_has_fork(model.per_layer_tok_embd));
    res &= (engram_keep != nullptr) == (!engram_ids.empty() && params.ubatch.has_embd());
    if (engram_keep) {
        res &= engram_keep->ne[2] == (int64_t) params.ubatch.n_tokens;
    }
    if (cand_pin) {
        const auto & plan = cand_plan(params.ubatch);
        const int64_t bs = model.hparams.dsv41_cand_block_size;
        res &= plan.n_kv > 0 && cand_pin->ne[0] == (plan.n_kv + bs - 1)/bs;
        res &= cand_pin->ne[1]*cand_pin->ne[3] == (int64_t) params.ubatch.n_tokens;
    }
    res &= keep_rows == (prune_ok ? dsv41_ubatch_keep_rows_fork(model.hparams, prune_layer, params.ubatch, mctx) : (int) params.ubatch.n_tokens);   // pruned rows change the graph
    return res;
}

ggml_tensor * llama_model_deepseek41::graph::build_engram(
        const llama_model_deepseek41 & model,
        ggml_tensor * x,
        ggml_tensor * rows,
        ggml_tensor * keep,
        int il) const {
    const auto & layer = model.layers[il];
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];

    GGML_ASSERT(rows->ne[0] == (int64_t) (hparams.ple_head_dim*hparams.ple_n_heads) && rows->ne[1] == nt);

    ggml_tensor * kv = build_lora_mm(layer.engram_kv, rows);
    cb(kv, "engram_kv", il);

    ggml_tensor * key   = ggml_cont(ctx0, ggml_view_3d(ctx0, kv, n_embd, hc, nt, ggml_row_size(kv->type, n_embd), kv->nb[1], 0));
    ggml_tensor * value = ggml_cont(ctx0, ggml_view_3d(ctx0, kv, n_embd, 1,  nt, ggml_row_size(kv->type, n_embd), kv->nb[1],
            ggml_row_size(kv->type, hc*n_embd)));

    // quantized copy has no binary-op kernel
    ggml_tensor * egate = ggml_is_quantized(layer.engram_gate->type) ? ggml_cast(ctx0, layer.engram_gate, GGML_TYPE_F32) : layer.engram_gate;
    ggml_tensor * dot = ggml_mul(ctx0, ggml_mul(ctx0, ggml_rms_norm(ctx0, x, norm_rms_eps), ggml_rms_norm(ctx0, key, norm_rms_eps)), egate);
    dot = ggml_scale(ctx0, ggml_sum_rows(ctx0, dot), 1.0f/sqrtf((float) n_embd));
    cb(dot, "engram_dot", il);

    // sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)); sign(0) = +1 as in copysign
    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, dot), 1e-6f, INFINITY));
    ggml_tensor * sign = ggml_scale_bias(ctx0, ggml_step(ctx0, ggml_neg(ctx0, dot)), -2.0f, 1.0f);
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, mag, sign));
    if (keep) {
        gate = ggml_mul(ctx0, gate, keep);
    }
    cb(gate, "engram_gate", il);

    return ggml_add(ctx0, x, ggml_mul(ctx0, ggml_repeat_4d(ctx0, value, n_embd, hc, nt, 1), gate));
}

// fork (layer-major, llama-lmcarry-fork.h): a layer that reads the top-k (dsv41_topk_src) or the candidate blocks (dsv41_cand_src) of a layer in an
// earlier group gets them as carried rows; the source layer's group writes them when a layer from its group's end on reads them
static const char * dsv41_carry_name(int kind, int il) {   // kind 0: top-k of layer il, 1: candidate blocks
    static std::array<std::array<std::string, LLAMA_MAX_LAYERS>, 2> names;
    std::string & n = names[kind][il];
    if (n.empty()) { n = (kind == 0 ? "dsv41_topk_" : "dsv41_cand_") + std::to_string(il); }
    return n.c_str();
}

ggml_tensor * llama_model_deepseek41::graph::rope41(ggml_tensor * t, ggml_tensor * pos, int64_t n_nope, int il, bool back) const {
    const int64_t ratio            = hparams.dsv4_compress_ratios[il];
    const int64_t n_embd_head_rope = hparams.n_rot();
    const bool    comp_rope     = ratio != 0;
    const float   freq_base_l   = comp_rope ? hparams.dsv4_compress_rope_base : freq_base;
    const float   freq_scale_l  = comp_rope ? freq_scale : 1.0f;
    const float   ext_factor_l  = comp_rope ? ext_factor : 0.0f;
    const float   attn_factor_l = dsv4_rope_attn_factor(freq_scale_l, ext_factor_l);
    const float   beta_fast_l   = comp_rope ? beta_fast : 0.0f;
    const float   beta_slow_l   = comp_rope ? beta_slow : 0.0f;
    const int32_t n_ctx_orig_l  = comp_rope ? n_ctx_orig : 0;

    t = (back ? ggml_rope_ext_back : ggml_rope_ext)(ctx0, t, pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig_l,
            freq_base_l, freq_scale_l, ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
    return ggml_rope_set_offset(t, n_nope);
}

// the queries and the window's K = V rows of the tokens of `a`
void llama_model_deepseek41::graph::att41_project(att41 & a, int il) const {
    const llama_layer & layer = *a.layer;
    const int64_t n_embd_head = hparams.n_embd_head_k();
    const int64_t nt          = a.cur->ne[1];

    a.qr = build_norm(build_lora_mm(layer.wq_a, a.cur), layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(a.qr, "qr_norm", il);

    a.q = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq_b, a.qr), n_embd_head, n_head, nt);
    a.q = rope41(a.q, a.pos, n_embd_head - n_rot, il);
    cb(a.q, "q", il);

    a.kv = build_norm(build_lora_mm(layer.wkv, a.cur), layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
    a.kv = rope41(ggml_reshape_3d(ctx0, a.kv, n_embd_head, 1, nt), a.pos, n_embd_head - n_rot, il);
    cb(a.kv, "kv", il);
}

// the compressed rows this pass completes, and the compressor's running state: for all tokens at once, where the cache is
void llama_model_deepseek41::graph::att41_compress(
        const llama_model_deepseek41 & model, llm_graph_input_dsv4 * inp_dsv4,
        const std::function<ggml_tensor * (ggml_tensor * llama_layer::* w)> & of_input, int il) {
    const auto & layer = model.layers[il];
    const int64_t n_embd_head = hparams.n_embd_head_k();
    const int64_t n_idx_embd  = hparams.indexer_head_size;
    const int64_t ratio       = hparams.dsv4_compress_ratios[il];

    const auto & ci         = ratio == 2 ? inp_dsv4->get_csa()             : inp_dsv4->get_hca();
    const auto * comp_ctx   = ratio == 2 ? inp_dsv4->mctx->get_csa()       : inp_dsv4->mctx->get_hca();
    const auto * comp_state = ratio == 2 ? inp_dsv4->mctx->get_csa_state() : inp_dsv4->mctx->get_hca_state();

    const int32_t rd = inp_dsv4->mctx->get_comp_read_layer(il);

    if (ratio != 0) {
        GGML_ASSERT(hparams.dsv41_kv_src[il] >= 0 && (int64_t) comp_state->get_ratio() == ratio);

        if (hparams.dsv41_kv_src[il] == il && ci.state_pos) {
            ggml_tensor * state_kv    = of_input(&llama_layer::attn_comp_wkv);
            ggml_tensor * state_score = ratio > 1 ? of_input(&llama_layer::attn_comp_wgate) : ggml_fill(ctx0, state_kv, 0.0f);

            ggml_tensor * restored_kv    = comp_state->get_kv_all(ctx0, il);
            ggml_tensor * restored_score = comp_state->get_score_all(ctx0, il);
            if (ci.state_restore_src_idxs && ci.state_restore_dst_idxs) {
                restored_kv    = comp_state->cpy_kv   (ctx0, ggml_get_rows(ctx0, restored_kv,    ci.state_restore_src_idxs), ci.state_restore_dst_idxs, il);
                restored_score = comp_state->cpy_score(ctx0, ggml_get_rows(ctx0, restored_score, ci.state_restore_src_idxs), ci.state_restore_dst_idxs, il);
            }

            if (ci.state_write_idxs) {
                const int64_t n_blocks = ci.state_write_pos->ne[0];
                const int64_t n_state  = comp_state->get_n_rows();
                GGML_ASSERT(ci.state_read_idxs->ne[0] == ratio*n_blocks);

                ggml_tensor * src_kv    = ggml_concat(ctx0, ggml_view_2d(ctx0, restored_kv,    restored_kv->ne[0],    n_state, restored_kv->nb[1],    0), state_kv,    1);
                ggml_tensor * src_score = ggml_concat(ctx0, ggml_view_2d(ctx0, restored_score, restored_score->ne[0], n_state, restored_score->nb[1], 0), state_score, 1);

                ggml_tensor * v = ggml_get_rows(ctx0, src_kv,    ci.state_read_idxs);
                ggml_tensor * s = ggml_get_rows(ctx0, src_score, ci.state_read_idxs);
                v = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, v, n_embd_head, ratio, n_blocks), 1, 0, 2, 3));
                s = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, s, n_embd_head, ratio, n_blocks), 1, 0, 2, 3));

                ggml_tensor * comp = ggml_sum_rows(ctx0, ggml_mul(ctx0, v, ggml_soft_max(ctx0, s)));
                comp = ggml_cont(ctx0, ggml_permute(ctx0, comp, 1, 0, 2, 3));
                comp = build_norm(comp, layer.attn_comp_norm, nullptr, LLM_NORM_RMS, il);
                cb(comp, "comp_latent", il);

                // index K from the RoPE-free latent; a latent stands for the first token of its group
                ggml_tensor * ik = build_norm(build_lora_mm(layer.indexer_attn_k, comp), layer.indexer_k_norm, nullptr, LLM_NORM_RMS, il);
                ik = rope41(ik, ci.state_write_pos, n_idx_embd - n_rot, il);
                comp = rope41(comp, ci.state_write_pos, n_embd_head - n_rot, il);

                ggml_tensor * row = ggml_concat(ctx0, comp, ik, 0);
                ggml_build_forward_expand(gf, comp_ctx->cpy_k(ctx0, row, ci.state_write_idxs, il));
                comp_row_of[il] = row;
            }

            if (ci.state_snapshot_src_idxs && ci.state_snapshot_dst_idxs) {
                ggml_tensor * snap_kv    = ggml_concat(ctx0, restored_kv,    state_kv,    1);
                ggml_tensor * snap_score = ggml_concat(ctx0, restored_score, state_score, 1);
                ggml_build_forward_expand(gf, comp_state->cpy_kv   (ctx0, ggml_get_rows(ctx0, snap_kv,    ci.state_snapshot_src_idxs), ci.state_snapshot_dst_idxs, il));
                ggml_build_forward_expand(gf, comp_state->cpy_score(ctx0, ggml_get_rows(ctx0, snap_score, ci.state_snapshot_src_idxs), ci.state_snapshot_dst_idxs, il));
            }
            ggml_build_forward_expand(gf, comp_state->cpy_kv   (ctx0, ggml_get_rows(ctx0, state_kv,    ci.state_persist_src_idxs), ci.state_persist_dst_idxs, il));
            ggml_build_forward_expand(gf, comp_state->cpy_score(ctx0, ggml_get_rows(ctx0, state_score, ci.state_persist_src_idxs), ci.state_persist_dst_idxs, il));
        }

        if (rd == il && hparams.dsv41_kv_src[il] != il && comp_row_of[hparams.dsv41_kv_src[il]]) {
            // first consumer on this device: append the source's new rows to the local mirror
            ggml_build_forward_expand(gf, comp_ctx->cpy_k(ctx0, comp_row_of[hparams.dsv41_kv_src[il]], ci.state_write_idxs, il));
        }
    }
}

ggml_tensor * llama_model_deepseek41::graph::att41_attend(
        const llama_model_deepseek41 & model, llm_graph_input_dsv4 * inp_dsv4, const att41 & a, ggml_tensor * cand_pin, int il) {
    GGML_UNUSED(model);
    const llama_layer & layer = *a.layer;
    llm_graph_input_dsv4_raw * inp_attn = inp_dsv4->get_raw();

    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_nope = n_embd_head - n_rot;
    const int64_t n_groups         = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank      = hparams.dsv4_o_lora_rank;
    const int64_t n_idx_embd       = hparams.indexer_head_size;
    const int64_t n_idx_head       = hparams.indexer_n_head;
    ggml_tensor * cur              = a.cur;
    ggml_tensor * qr               = a.qr;
    ggml_tensor * q                = a.q;
    ggml_tensor * kv               = a.kv;
    const int64_t nt               = cur->ne[1];
    const float   kq_scale         = 1.0f/sqrtf(float(n_embd_head));
    const int64_t ratio            = hparams.dsv4_compress_ratios[il];

    const auto & ci       = ratio == 2 ? inp_dsv4->get_csa()       : inp_dsv4->get_hca();
    const auto * comp_ctx = ratio == 2 ? inp_dsv4->mctx->get_csa() : inp_dsv4->mctx->get_hca();
    const int32_t rd      = inp_dsv4->mctx->get_comp_read_layer(il);

    // a range's own rows of the token-shaped inputs, and its own picks
    ggml_tensor * comp_mask = a.r >= 0 && ci.kq_mask ? ds_rows(ci.kq_mask, a.r) : ci.kq_mask;
    ggml_tensor * pin       = a.r >= 0 && cand_pin   ? ds_rows(cand_pin,   a.r) : cand_pin;
    auto & topk_of     = a.r >= 0 ? rng41[a.r].topk_of     : this->topk_of;
    auto & cand_sel    = a.r >= 0 ? rng41[a.r].cand_sel    : this->cand_sel;
    auto & cand_n_comp = a.r >= 0 ? rng41[a.r].cand_n_comp : this->cand_n_comp;

    ggml_tensor * out = nullptr;
    if (ratio == 0 || !comp_mask) {
        // no compressed row visible yet: window only
        const att_queries aq = { [&](int64_t, int64_t) { return q; }, [](ggml_tensor * o, int64_t, int64_t) { return o; }, nt, false, a.r };
        out = build_window_attention(inp_attn, aq, a.r < 0 ? kv : nullptr, nullptr, nullptr, layer.attn_sinks, 0, kq_scale, il);
    } else {
        const int64_t n_comp = comp_mask->ne[0];

        ggml_tensor * comp_all = comp_ctx->get_k(ctx0, rd);
        if (a.r >= 0) {   // the rows are complete at their first reader: written by the layer that owns them, read by it and the later ones
            ggml_tensor *& held = rng41[a.r].comp_of[rd];
            if (!held) {   // only the rows a mask can show: get_k gives the cache's full length here (524288 rows, 0.6 GiB a copy), what lies behind them belongs to others
                held = llama_ds_k_on_card_fork(ctx0, ggml_view_4d(ctx0, comp_all, comp_all->ne[0], comp_all->ne[1], n_comp, comp_all->ne[3], comp_all->nb[1], comp_all->nb[2], comp_all->nb[3], 0), ds_r[a.r].dev);
            }
            comp_all = held;
        }
        GGML_ASSERT(comp_all->ne[0] == n_embd_head + n_idx_embd && n_comp <= comp_all->ne[2]);
        const int64_t n_stream = comp_all->ne[3];

        int lw_lo = 0, lw_hi = (int) hparams.n_layer();
        llama_lm_window_fork((int) hparams.n_layer(), lw_lo, lw_hi);   // fork (layer-major): this graph's layer group; the whole model otherwise
        const int32_t tk_src = hparams.dsv41_topk_src[il];
        ggml_tensor * top_k = topk_of[tk_src];
        if (!top_k && tk_src >= 0 && tk_src != il && tk_src < lw_lo) {   // fork (layer-major): the source's top-k from its group, as carried rows
            GGML_ASSERT(hparams.dsv4_compress_ratios[tk_src] == hparams.dsv4_compress_ratios[il] && "layer-major: a carried top-k of another compression");
            const int64_t k = std::min<int64_t>(n_comp, hparams.indexer_top_k);
            top_k = ggml_reshape_4d(ctx0, lm_carry_input_fork(*this, dsv41_carry_name(0, tk_src), (size_t) hparams.indexer_top_k * sizeof(int32_t), GGML_TYPE_I32, k),
                                    k, nt/n_stream, 1, n_stream);
            topk_of[tk_src] = top_k;
        }
        if (hparams.dsv41_topk_src[il] == il) {
            ggml_tensor * ik = ggml_view_4d(ctx0, comp_all, n_idx_embd, 1, n_comp, n_stream,
                    comp_all->nb[1], comp_all->nb[2], comp_all->nb[3], ggml_row_size(comp_all->type, n_embd_head));
            // the fused indexer reads the strided view in place, the unfused path needs it contiguous; CUDA has no same-type copy of quantized views, so dequantize them
            const bool fused_idx = sparse && comp_mask->type == GGML_TYPE_F16;
            if (ggml_is_quantized(ik->type) && !fused_idx) {
                ik = ggml_cast(ctx0, ik, GGML_TYPE_F32);
            } else if (!fused_idx) {
                ik = ggml_cont(ctx0, ik);
            }

            ggml_tensor * iq = ggml_reshape_3d(ctx0, build_lora_mm(layer.indexer_attn_q_b, qr), n_idx_embd, n_idx_head, nt);
            iq = rope41(iq, a.pos, n_idx_embd - n_rot, il);
            iq = ggml_view_4d(ctx0, iq, iq->ne[0], iq->ne[1], nt/n_stream, n_stream, iq->nb[1], iq->nb[2], iq->nb[2]*(nt/n_stream), 0);

            ggml_tensor * iw = ggml_scale(ctx0, build_lora_mm(layer.indexer_proj, cur), 1.0f/sqrtf(float(n_idx_embd*n_idx_head)));
            iw = ggml_view_4d(ctx0, iw, iw->ne[0], nt/n_stream, 1, n_stream, iw->nb[1], iw->nb[1]*(nt/n_stream), iw->nb[1]*(nt/n_stream), 0);

            // chunk queries so the [n_ih, tokens, n_comp] scores stay near 2^26 elements (at most 64 chunks); the fused indexer runs as one chunk
            const int64_t n_tok = nt/n_stream;
            GGML_ASSERT(comp_mask->ne[1] == n_tok);
            const int64_t chunk = fused_idx ? n_tok :
                std::max({ (n_tok + 63)/64, (INT64_C(1) << 26)/(n_idx_head*n_comp*n_stream), INT64_C(1) });

            const int32_t cand_src = hparams.dsv41_cand_src;
            if (!cand_sel && cand_src >= 0 && cand_src < il && cand_src < lw_lo &&
                hparams.dsv4_compress_ratios[cand_src] == hparams.dsv4_compress_ratios[il]) {   // fork (layer-major): the candidate blocks from the source's group
                const int64_t n_blk_c = (n_comp + (int64_t) hparams.dsv41_cand_block_size - 1)/(int64_t) hparams.dsv41_cand_block_size;
                const int64_t kb = std::min<int64_t>(hparams.dsv41_cand_topk_blocks, n_blk_c);
                cand_sel = ggml_reshape_4d(ctx0, lm_carry_input_fork(*this, dsv41_carry_name(1, cand_src), (size_t) hparams.dsv41_cand_topk_blocks * sizeof(int32_t), GGML_TYPE_I32, kb),
                                           kb, nt/n_stream, 1, n_stream);
                cand_n_comp = n_comp;
            }
            const bool    pick_blk = cand_src == il && pin;              // level one: pick the candidate blocks
            const bool    use_blk  = cand_src >= 0 && cand_src < il && cand_sel; // level two: score inside them
            const int64_t bs       = hparams.dsv41_cand_block_size;
            const int64_t n_blk    = pick_blk || use_blk ? (n_comp + bs - 1)/bs : 0;
            GGML_ASSERT(!pick_blk || pin->ne[0] == n_blk);
            GGML_ASSERT(!use_blk  || cand_n_comp == n_comp);

            ggml_tensor * ik_p = fused_idx ? nullptr : ggml_permute(ctx0, ik, 0, 2, 1, 3);
            std::vector<ggml_tensor *> parts_top_k;
            std::vector<ggml_tensor *> parts_sel;
            for (int64_t t0 = 0; t0 < n_tok; t0 += chunk) {
                const int64_t nc = std::min(chunk, n_tok - t0);
                const auto rows = [&](ggml_tensor * t) {
                    return ggml_view_4d(ctx0, t, t->ne[0], nc, 1, n_stream, t->nb[1], t->nb[2], t->nb[3], t0*t->nb[1]);
                };
                ggml_tensor * score = nullptr;
                if (fused_idx) {
                    score = ggml_lightning_indexer(ctx0, iq, ik, iw, comp_mask);
                } else {
                    ggml_tensor * iqc = ggml_view_4d(ctx0, iq, iq->ne[0], iq->ne[1], nc, n_stream, iq->nb[1], iq->nb[2], iq->nb[3], t0*iq->nb[2]);

                    ggml_tensor * kq = ggml_mul_mat(ctx0, ik_p, ggml_permute(ctx0, iqc, 0, 2, 1, 3));
                    kq = ggml_cont(ctx0, ggml_permute(ctx0, kq, 2, 1, 0, 3));
                    score = ggml_sum_rows(ctx0, ggml_mul(ctx0, ggml_relu(ctx0, kq), rows(iw)));
                    ggml_tensor * mask  = rows(comp_mask);
                    score = ggml_add(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, score, 2, 1, 0, 3)),
                            mask->type == GGML_TYPE_F32 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F32));
                }
                cb(score, "idx_score", il);

                if (pick_blk) {
                    // best position per block, pin the newest block, keep the top blocks
                    ggml_tensor * s2 = ggml_reshape_2d(ctx0, score, n_comp, nc*n_stream);
                    if (n_blk*bs != n_comp) {
                        s2 = ggml_concat(ctx0, s2, ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_blk*bs - n_comp, nc*n_stream), -INFINITY), 0);
                    }
                    ggml_tensor * bmax = ggml_pool_1d(ctx0, s2, GGML_OP_POOL_MAX, bs, bs, 0);
                    bmax = ggml_add(ctx0, ggml_reshape_4d(ctx0, bmax, n_blk, nc, 1, n_stream), rows(pin));
                    cb(bmax, "cand_block_score", il);
                    parts_sel.push_back(ggml_top_k(ctx0, bmax, std::min<int64_t>(hparams.dsv41_cand_topk_blocks, n_blk)));
                } else if (use_blk) {
                    // own scores, restricted to the source's candidate blocks: 0 inside them, -inf elsewhere
                    ggml_tensor * bsel = ggml_cont(ctx0, rows(cand_sel));
                    const int64_t k_b = bsel->ne[0];
                    ggml_tensor * zeros = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, k_b, nc*n_stream, 1), 0.0f);
                    if (n_blk*bs == n_comp && ggml_is_contiguous(score)) {   // upstream #33495
                        // add the per-block mask with broadcast: no [n_comp, tokens] mask tensor
                        // fill a computed node, not a new leaf: a leaf stays allocated for the whole graph
                        ggml_tensor * bm = ggml_cont(ctx0, ggml_view_3d(ctx0, score, 1, n_blk, nc*n_stream, bs*ggml_element_size(score), score->nb[1], 0));
                        bm = ggml_fill(ctx0, bm, -INFINITY);
                        bm = ggml_set_rows(ctx0, bm, zeros, ggml_reshape_3d(ctx0, bsel, k_b, nc*n_stream, 1));
                        bm = ggml_reshape_4d(ctx0, bm, 1, n_blk, nc, n_stream);
                        cb(bm, "cand_mask", il);
                        score = ggml_add(ctx0, ggml_reshape_4d(ctx0, score, bs, n_blk, nc, n_stream), bm);
                        score = ggml_reshape_4d(ctx0, score, n_comp, nc, 1, n_stream);
                    } else {
                        ggml_tensor * bm = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, n_blk, nc*n_stream, 1), -INFINITY);
                        bm = ggml_set_rows(ctx0, bm, zeros, ggml_reshape_3d(ctx0, bsel, k_b, nc*n_stream, 1));
                        bm = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, bm, bs, n_blk, nc*n_stream, 1), bs*n_blk, nc*n_stream);
                        bm = ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, bm, n_comp, nc*n_stream, bm->nb[1], 0)), n_comp, nc, 1, n_stream);
                        cb(bm, "cand_mask", il);
                        score = ggml_add(ctx0, score, bm);
                    }
                }

                parts_top_k.push_back(ggml_top_k(ctx0, score, std::min<int64_t>(n_comp, hparams.indexer_top_k)));
            }

            const auto join = [&](std::vector<ggml_tensor *> v) {
                while (v.size() > 1) {
                    std::vector<ggml_tensor *> w;
                    for (size_t i = 0; i < v.size(); i += 2) {
                        w.push_back(i + 1 < v.size() ? ggml_concat(ctx0, v[i], v[i + 1], 1) : v[i]);
                    }
                    v.swap(w);
                }
                return v[0];
            };
            if (pick_blk) {
                cand_sel    = ggml_cont(ctx0, join(parts_sel));
                cand_n_comp = n_comp;
                // compute it here: else the scores of this layer stay allocated until the first consumer layer (upstream #33495)
                ggml_build_forward_expand(gf, cand_sel);
                bool read_later = false;   // fork (layer-major): a layer past this group scores inside these blocks
                for (int j = lw_hi; j < (int) hparams.n_layer(); ++j) { read_later = read_later || (j > cand_src && hparams.dsv41_topk_src[j] == j); }
                if (read_later) {
                    lm_carry_output_fork(*this, dsv41_carry_name(1, il), (size_t) hparams.dsv41_cand_topk_blocks * sizeof(int32_t),
                                         ggml_reshape_2d(ctx0, cand_sel, cand_sel->ne[0], nt));
                }
            }
            top_k = ggml_cont(ctx0, join(parts_top_k));
            cb(top_k, "idx_top_k", il);
            topk_of[il] = top_k;
            {   // fork (layer-major): a layer past this group reads this top-k
                std::vector<int> src((size_t) hparams.n_layer());
                for (size_t j = 0; j < src.size(); ++j) { src[j] = hparams.dsv41_topk_src[j]; }
                if (lm_carry_out_fork(src, il, lw_hi)) {
                    lm_carry_output_fork(*this, dsv41_carry_name(0, il), (size_t) hparams.indexer_top_k * sizeof(int32_t), ggml_reshape_2d(ctx0, top_k, top_k->ne[0], nt));
                }
            }
        }
        GGML_ASSERT(top_k && "DeepSeek-V4.1: top-k source layer produced no top-k");

        // a quantized K cache stores the window Hadamard-rotated (as build_window_attention)
        ggml_tensor * k_rot = inp_attn->self_k_rot[il];
        if (k_rot) {
            q  = llama_mul_mat_hadamard(ctx0, q, k_rot);
            if (a.r < 0) { kv = llama_mul_mat_hadamard(ctx0, kv, k_rot); }
        }
        ggml_build_forward_expand(gf, q);
        if (a.r < 0) {   // the ranges' rows are in the cache already (build_attention41_ranges)
            ggml_build_forward_expand(gf, kv);
            ggml_build_forward_expand(gf, inp_attn->mctx->cpy_k(ctx0, kv, inp_attn->get_k_idxs(), il));
        }

        ggml_tensor * raw_k    = inp_attn->mctx->get_k(ctx0, il);
        ggml_tensor * raw_mask = a.r < 0 ? inp_attn->self_attn_mask.raw : ds_rows(inp_attn->self_attn_mask.raw, a.r);
        if (a.r >= 0) { raw_k = llama_ds_k_on_card_fork(ctx0, raw_k, ds_r[a.r].dev); }

        const int32_t topk_src = hparams.dsv41_topk_src[il];
        const int64_t k_sel    = top_k->ne[0];
        const int64_t n_raw    = raw_k->ne[2];

        // few queries per stream: attend over [window | top-k rows of the query], one FA stream per query; same keys and mask as dense, different key order
        const bool gather = a.r < 0 && sparse && cparams.flash_attn && raw_mask->type == GGML_TYPE_F16 && comp_mask->type == GGML_TYPE_F16 &&
                ((n_stream == 1 && nt <= 32) || nt == n_stream);

        if (gather) {
            // ggml_top_k returns the rows in no fixed order and FA sums the keys in that order: sort them so the result is deterministic
            ggml_tensor *& sel = gather_sel_of[topk_src];
            if (!sel) {
                GGML_ASSERT(n_comp <= (INT64_C(1) << 24)); // row ids are exact in F32
                ggml_tensor * ids = ggml_reshape_2d(ctx0, top_k, k_sel, nt);
                ggml_tensor * ord = ggml_argsort(ctx0, ggml_cast(ctx0, ids, GGML_TYPE_F32), GGML_SORT_ORDER_ASC);
                sel = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, ids, 1, k_sel, nt), ord), k_sel, nt);
                cb(sel, "comp_top_k_sorted", il);
            }

            // built once per (storage, top-k) pair
            ggml_tensor *& comp_k = gather_k_of[{rd, topk_src}];
            if (!comp_k) {
                if (n_stream == 1) {
                    ggml_tensor * src_rows = ggml_view_3d(ctx0, comp_all, n_embd_head, n_comp, 1, comp_all->nb[2], comp_all->nb[3], 0);
                    comp_k = ggml_get_rows(ctx0, src_rows, ggml_reshape_1d(ctx0, sel, k_sel*nt));
                } else {
                    ggml_tensor * src_rows = ggml_view_3d(ctx0, comp_all, n_embd_head, n_comp, n_stream, comp_all->nb[2], comp_all->nb[3], 0);
                    comp_k = ggml_get_rows(ctx0, src_rows, sel);
                }
                comp_k = ggml_reshape_4d(ctx0, comp_k, n_embd_head, 1, k_sel, nt); // F32 (get_rows dequantizes)
                if (k_rot) {
                    // quantized K cache: the window is stored rotated, the compressed rows are not
                    comp_k = llama_mul_mat_hadamard(ctx0, comp_k, k_rot);
                }
                if (comp_k->type != raw_k->type) {
                    comp_k = ggml_cast(ctx0, comp_k, raw_k->type); // exact: rows are raw_k->type values
                }
                cb(comp_k, "comp_k_sel", il);
            }

            if (n_stream == 1 && nt > 1) {
                if (ggml_is_quantized(raw_k->type)) {
                    // no REPEAT kernel for quantized types: byte-exact copies by doubling concats
                    ggml_tensor * rep = nullptr;
                    ggml_tensor * pw  = raw_k;
                    for (int64_t n = nt; n > 0; n >>= 1) {
                        if (n & 1) {
                            rep = rep ? ggml_concat(ctx0, rep, pw, 3) : pw;
                        }
                        if (n > 1) {
                            pw = ggml_concat(ctx0, pw, pw, 3);
                        }
                    }
                    raw_k = rep;
                } else {
                    raw_k = ggml_repeat_4d(ctx0, raw_k, n_embd_head, 1, n_raw, nt);
                }
            }
            ggml_tensor * k_all = ggml_concat(ctx0, raw_k, comp_k, 2);

            // window mask, then the comp mask at the selected rows (-inf where top-k picked an invisible row); one per top-k source
            ggml_tensor *& kq_mask = gather_mask_of[topk_src];
            if (!kq_mask) {
                ggml_tensor * sel_mask = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, comp_mask, 1, n_comp, nt), sel);
                sel_mask = ggml_cast(ctx0, ggml_reshape_4d(ctx0, sel_mask, k_sel, 1, 1, nt), GGML_TYPE_F16);
                kq_mask = ggml_concat(ctx0, ggml_reshape_4d(ctx0, raw_mask, raw_mask->ne[0], 1, 1, nt), sel_mask, 0);
                cb(kq_mask, "comp_kq_mask_sel", il);
            }

            out = build_attn_mha(q, k_all, k_all, kq_mask, nullptr, nullptr, nullptr, layer.attn_sinks, nullptr, 0, kq_scale, il);
        } else {
            // dense attention over [window | all compressed rows], selection applied as a mask
            ggml_tensor * comp_k = ggml_view_4d(ctx0, comp_all, n_embd_head, 1, n_comp, n_stream,
                    comp_all->nb[1], comp_all->nb[2], comp_all->nb[3], 0);
            if (k_rot) {
                // compressed rows are stored unrotated: rotate in F32, then cast to the cache type
                comp_k = comp_k->type != GGML_TYPE_F32 ? ggml_cast(ctx0, comp_k, GGML_TYPE_F32) : ggml_cont(ctx0, comp_k);
                comp_k = llama_mul_mat_hadamard(ctx0, comp_k, k_rot);
                if (comp_k->type != raw_k->type) {
                    comp_k = ggml_cast(ctx0, comp_k, raw_k->type);
                }
            } else if (ggml_is_quantized(comp_k->type)) {
                // quantized cache without rotation (LLAMA_ATTN_ROT_DISABLE=1): via F32 for the same reason
                comp_k = ggml_cast(ctx0, ggml_cast(ctx0, comp_k, GGML_TYPE_F32), raw_k->type);
            } else {
                comp_k = comp_k->type != raw_k->type ? ggml_cast(ctx0, comp_k, raw_k->type) : ggml_cont(ctx0, comp_k);
            }
            cb(comp_k, "comp_k", il);
            ggml_tensor * k_all = ggml_concat(ctx0, raw_k, comp_k, 2);

            ggml_tensor * sel_mask = build_top_k_mask(comp_mask, top_k, "comp_top_k_mask", il);
            ggml_tensor * kq_mask  = ggml_concat(ctx0, raw_mask, sel_mask, 0);
            cb(kq_mask, "comp_kq_mask", il);

            // at most window + top-k visible columns per query: lets CUDA FA gather only those
            const int64_t n_kv_max = sparse ? std::min<int64_t>(raw_mask->ne[0], hparams.n_swa) + k_sel : 0;
            out = build_attn_mha(q, k_all, k_all, kq_mask, nullptr, nullptr, nullptr, layer.attn_sinks, nullptr, n_kv_max, kq_scale, il);
        }
        if (k_rot) {
            out = llama_mul_mat_hadamard(ctx0, out, k_rot);
        }
        cb(out, "attn_comp", il);
    }

    out = ggml_reshape_3d(ctx0, out, n_embd_head, n_head, nt);
    out = rope41(out, a.pos, n_embd_head_nope, il, true);
    cb(out, "attn_derope", il);

    out = ggml_permute(ctx0, ggml_reshape_3d(ctx0, out, n_head/n_groups*n_embd_head, n_groups, nt), 0, 2, 1, 3);
    ggml_tensor * oa = ggml_mul_mat(ctx0, layer.wo_a, out);
    cb(oa, "attn_wo_a", il);
    oa = ggml_cont_2d(ctx0, ggml_permute(ctx0, oa, 0, 2, 1, 3), o_lora_rank*n_groups, nt);

    out = build_lora_mm(layer.wo_b, oa);
    cb(out, "attn_out", il);

    return out;
}

ggml_tensor * llama_model_deepseek41::graph::build_attention41(
        const llama_model_deepseek41 & model,
        llm_graph_input_dsv4 * inp_dsv4,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        ggml_tensor * cand_pin,
        int il) {
    att41 a;
    a.layer = &model.layers[il];
    a.cur   = cur;
    a.pos   = inp_pos;
    att41_project(a, il);
    att41_compress(model, inp_dsv4, [&](ggml_tensor * llama_layer::* w) { return build_lora_mm(model.layers[il].*w, cur); }, il);
    return att41_attend(model, inp_dsv4, a, cand_pin, il);
}

// the same in a dense split pass: every range's queries, picks and attention on its card; the rows come together in the caches, the compressor's inputs on the layer's card.
// Whole on the layer's card, the other card waited 38 to 58 % of a 12k prompt
std::vector<ggml_tensor *> llama_model_deepseek41::graph::build_attention41_ranges(
        const llama_model_deepseek41 & model,
        llm_graph_input_dsv4 * inp_dsv4,
        const std::vector<llama_layer> & layer,
        const std::vector<ggml_tensor *> & cur,
        ggml_tensor * inp_pos,
        ggml_tensor * cand_pin,
        int il) {
    const size_t NR = ds_r.size();
    const auto * raw = inp_dsv4->get_raw();
    const int64_t ratio = hparams.dsv4_compress_ratios[il];
    const bool compresses = ratio != 0 && hparams.dsv41_kv_src[il] == il && (ratio == 2 ? inp_dsv4->get_csa() : inp_dsv4->get_hca()).state_pos;
    std::vector<att41> a(NR);
    std::vector<ggml_tensor *> ckv(NR), cgate(NR), out(NR);
    std::vector<ggml_backend_dev_t> cards;
    for (size_t r = 0; r < NR; ++r) {
        a[r].r     = (int) r;
        a[r].layer = &layer[r];
        a[r].cur   = cur[r];
        a[r].pos   = ds_rows(inp_pos, r);
        ds_skip();
        att41_project(a[r], il);
        if (ggml_tensor * k_rot = raw->self_k_rot[il]) { a[r].kv = llama_mul_mat_hadamard(ctx0, a[r].kv, k_rot); }   // a quantized K cache stores its rows rotated
        if (compresses) {
            ckv[r]   = build_lora_mm(layer[r].attn_comp_wkv, cur[r]);
            cgate[r] = ratio > 1 ? build_lora_mm(layer[r].attn_comp_wgate, cur[r]) : nullptr;
        }
        ds_pin(ds_r[r].b);
        for (ggml_tensor * t : { a[r].q, a[r].kv, ckv[r], cgate[r] }) { if (t) { ggml_build_forward_expand(gf, t); } }
        cards.push_back(ds_r[r].dev);
    }
    ds_skip();
    for (size_t r = 0; r < NR; ++r) { ggml_build_forward_expand(gf, raw->mctx->cpy_k(ctx0, a[r].kv, ds_rows(raw->get_k_idxs(), r), il)); }
    ggml_backend_t bl = ds_backend(model.dev_layer(il));
    ggml_tensor * all_kv   = compresses ? ds_join(ckv, 1, bl) : nullptr;
    ggml_tensor * all_gate = compresses && ratio > 1 ? ds_join(cgate, 1, bl) : nullptr;
    ds_skip();
    att41_compress(model, inp_dsv4, [&](ggml_tensor * llama_layer::* w) { return w == &llama_layer::attn_comp_wkv ? all_kv : all_gate; }, il);
    ds_skip();
    for (size_t r : llama_dsplit_attn_order_fork(cards, raw->mctx->get_k(ctx0, il))) {   // the range on the cache's own card last (see there)
        ds_skip();
        out[r] = att41_attend(model, inp_dsv4, a[r], cand_pin, il);
        ds_pin(ds_r[r].b);
        ggml_build_forward_expand(gf, out[r]);
    }
    return out;
}

llama_model_deepseek41::graph::graph(const llm_graph_params & params) :
    llama_model_deepseek4::graph(params, no_build{}) {
    const auto & model = static_cast<const llama_model_deepseek41 &>(this->model);

    static const bool sparse_env = dsv41_env_on("LLAMA_DSV41_SPARSE");
    sparse = sparse_env;

    topk_of.assign(n_layer, nullptr);
    comp_row_of.assign(n_layer, nullptr);

    ggml_tensor * cur;
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t hc_w = n_embd*hc;

    // fork (layer-major prompt, lm-half-fork.h): the layers [lm_lo, lm_hi) of a group; with the FFN halves each layer's attention (lm_phase 1, chunk by
    // chunk with the memory) and its FFN (lm_phase 2, over a super-chunk, no memory); the head alone last. The state rows between them: the hc-wide residual
    // and the hc pre-mix weights the next collapse uses (single-pass mHC lags one sublayer: after an attention half the attention's, after a layer its FFN's)
    int lm_lo = 0, lm_hi = n_layer;
    llama_lm_window_fork(n_layer, lm_lo, lm_hi);
    const int lm_phase = llama_lm_phase_fork();
    const int64_t st_w = hc_w + hc;
    auto st_split = [&](ggml_tensor * x, ggml_tensor *& h, ggml_tensor *& pre) {
        const int64_t nt = x->ne[1];
        h   = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, x, hc_w, nt, x->nb[1], 0)), n_embd, hc, nt);
        pre = ggml_cont(ctx0, ggml_view_2d(ctx0, x, hc, nt, x->nb[1], (size_t) hc_w*ggml_element_size(x)));
    };
    auto st_join = [&](ggml_tensor * h, ggml_tensor * pre) {
        const int64_t nt = h->ne[2];
        return ggml_concat(ctx0, ggml_reshape_2d(ctx0, ggml_cont(ctx0, h), hc_w, nt), ggml_reshape_2d(ctx0, ggml_cont(ctx0, pre), hc, nt), 0);
    };
    // the FFN sublayer of layer il: the stream after the attention, collapsed with the attention's pre-mix (apre); its own pre-mix out for the next collapse
    auto ffn_sub = [&](ggml_tensor * inpL, ggml_tensor * apre, int il, ggml_tensor *& fpre) {
        const auto & layer = model.layers[il];
        ggml_tensor * residual = inpL;
        const hc_mixes ffn_mix = build_hc_mixes(inpL, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, il);
        fpre = ffn_mix.pre;

        ggml_tensor * c = build_hc_pre(inpL, apre, il);
        cb(c, "hc_ffn_pre", il);

        ggml_build_forward_expand(gf, residual);
        ggml_build_forward_expand(gf, ffn_mix.post);
        ggml_build_forward_expand(gf, ffn_mix.comb);

        c = build_norm(c, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(c, "ffn_norm", il);

        ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, c);
        cb(logits, "ffn_moe_logits", il);

        // image (embedding) tokens use the vision router bias, as DeepSeek-V4
        ggml_tensor * exp_probs_b = layer.ffn_exp_probs_b;
        if (ubatch.has_embd() && layer.ffn_exp_probs_b_vl) {
            exp_probs_b = layer.ffn_exp_probs_b_vl;
        }

        // the reference normalizes only when it routes to more than one expert
        ggml_tensor * moe_out = build_moe_ffn(c,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                exp_probs_b,
                n_expert, hparams.n_expert_used(),
                LLM_FFN_SILU, hparams.expert_weights_norm && hparams.n_expert_used() > 1,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il, logits);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * ffn_shexp = build_ffn(c,
                layer.ffn_up_shexp, nullptr,
                layer.ffn_gate_shexp, nullptr,
                layer.ffn_down_shexp, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        c = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(c, "ffn_out", il);

        ggml_tensor * out = build_hc_post(c, residual, ffn_mix.post, ffn_mix.comb, il);
        out = build_cvec(out, il);
        cb(out, "l_out", il);
        return out;
    };
    if (lm_phase == 2) {
        const int il = lm_lo;
        GGML_ASSERT(il < n_layer && lm_hi == il + 1 && "layer-major: the FFN half runs one layer");
        // --moe lm-split (as ernie5-5.cpp): the FFN half over the cards, a token range each with its copies of the dense weights (hc mixes, collapse and merge,
        // norm, router, shared expert); the routed experts for all tokens on the layer's home card, where the walk holds the layer
        if (llama_lm_split_fork() && ds_plan(64) && !ubatch.has_embd()) {
            ggml_tensor * x_all = lm_rows_input_fork(*this, st_w);
            const size_t NR = ds_r.size();
            size_t home = NR - 1;
            for (size_t r = 0; r < NR; ++r) { if (ds_r[r].dev == model.dev_layer(il)) { home = r; } }
            std::vector<llama_layer> L;
            for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, model.layers[il], ds_r[r].dev)); }
            std::vector<ggml_tensor *> h(NR), fpre(NR), post(NR), comb(NR), c(NR), lg(NR), y(NR);
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                ggml_tensor * apre = nullptr;
                st_split(ggml_cont(ctx0, ds_rows(x_all, r)), h[r], apre);
                const hc_mixes m = build_hc_mixes(h[r], L[r].hc_ffn_fn, L[r].hc_ffn_scale, L[r].hc_ffn_base, il);
                fpre[r] = m.pre; post[r] = m.post; comb[r] = m.comb;
                c[r]  = build_norm(build_hc_pre(h[r], apre, il), L[r].ffn_norm, nullptr, LLM_NORM_RMS, il);
                lg[r] = build_lora_mm(L[r].ffn_gate_inp, c[r]);
                ds_pin(ds_r[r].b);
            }
            ds_skip();
            ggml_tensor * logits = lg[0], * call = c[0];
            for (size_t r = 1; r < NR; ++r) { logits = ggml_concat(ctx0, logits, lg[r], 1); call = ggml_concat(ctx0, call, c[r], 1); }
            ds_pin(ds_r[home].b);
            moe_ranges.clear();
            for (size_t r = 0; r < NR; ++r) { moe_ranges.push_back({ ds_r[r].b, ds_r[r].t0, ds_r[r].t1, c[r], nullptr }); }
            const auto & ml = model.layers[il];
            build_moe_ffn(call, llama_dsplit_mirror_fork(model, ml.ffn_gate_inp, ds_r[home].dev), ml.ffn_up_exps, ml.ffn_gate_exps, ml.ffn_down_exps,
                    llama_dsplit_mirror_fork(model, ml.ffn_exp_probs_b, ds_r[home].dev), n_expert, hparams.n_expert_used(),
                    LLM_FFN_SILU, hparams.expert_weights_norm && hparams.n_expert_used() > 1, hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func, il, logits);
            std::vector<ggml_tensor *> mo(NR);
            for (size_t r = 0; r < NR; ++r) { mo[r] = moe_ranges[r].out; }
            moe_ranges.clear();
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                ggml_tensor * sh = build_ffn(c[r], L[r].ffn_up_shexp, nullptr, L[r].ffn_gate_shexp, nullptr, L[r].ffn_down_shexp, nullptr,
                        nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
                ggml_tensor * o = build_cvec(build_hc_post(ggml_add(ctx0, mo[r], sh), h[r], post[r], comb[r], il), il);
                y[r] = st_join(o, fpre[r]);
                ds_pin(ds_r[r].b);
            }
            ggml_tensor * out = ds_join(y, 1, ds_backend(model.dev_layer(il)));
            ggml_set_output(out);
            cb(out, "lm_state_out", -1);
            res->t_embd = out;
            ggml_build_forward_expand(gf, out);
            return;
        }
        lm_ffn_half_fork(*this, st_w, [&](ggml_tensor * x, int64_t nt) {
            GGML_UNUSED(nt);
            ggml_tensor * h, * apre, * fpre;
            st_split(x, h, apre);
            h = ffn_sub(h, apre, il, fpre);
            return st_join(h, fpre);
        });
        return;
    }

    const bool lm_layers = lm_lo < lm_hi;   // a head-only group reads no positions, attention or Engram inputs (an unread input asserts in set_input)
    ggml_tensor * inp = lm_lo == 0 ? build_inp_embd(model.tok_embd) : nullptr;
    ggml_tensor * inp_pos = lm_layers ? build_inp_pos() : nullptr;
    llm_graph_input_dsv4 * inp_dsv4 = lm_layers ? build_inp_dsv4() : nullptr;
    if (inp_dsv4) {
        ggml_build_forward_expand(gf, inp_dsv4->get_raw()->self_attn_mask.raw);
    }

    // fork: prompt pruning (port of upstream efa8709c54, the whole-pass case, llama-dsv41-prune-fork.h): a pass with no token within the last
    // window of its sequence's output stops after the last layer that writes its own KV; the layers after it only read the shared KV
    int  prune_layer = -1;
    bool prune_ok    = false;
    int  keep_rows   = (int) n_tokens;
    if (inp_dsv4 && lm_lo == 0 && lm_hi == n_layer && lm_phase == 0 && !cparams.embeddings && !cparams.embeddings_nextn) {
        prune_layer = dsv41_prune_layer_fork(hparams.dsv41_kv_src.data(), n_layer);
        std::vector<bool> ple(n_layer);
        for (int il = 0; il < n_layer; ++il) { ple[il] = hparams.is_ple(il); }
        bool ok = dsv41_prune_allowed_fork(prune_layer, n_layer, hparams.dsv41_cand_src, ple);
        for (int il = prune_layer + 1; ok && il < (int) cparams.embeddings_layer_inp.size(); ++il) {
            ok = !cparams.embeddings_layer_inp[il];   // a draft's read-outs of the upper layers need every token
        }
        prune_ok  = ok;
        llama_dsv41_prune_set_fork(ok ? prune_layer : -1, n_layer, dsv41_keep_window_fork(prune_layer, n_layer, hparams.n_swa, inp_dsv4->mctx->get_n_rs_seq()));
        keep_rows = ok ? dsv41_ubatch_keep_rows_fork(hparams, prune_layer, ubatch, inp_dsv4->mctx) : (int) n_tokens;
    }
    const bool skip_upper = keep_rows == 0;
    const bool trim_upper = keep_rows > 0 && keep_rows < (int) n_tokens;
    ggml_tensor * inp_out_ids = lm_hi == n_layer && lm_phase == 0 && !skip_upper ? build_inp_out_ids() : nullptr;
    bool lm_eng = false;   // an Engram layer in this group
    for (int il = lm_lo; il < lm_hi; ++il) { lm_eng = lm_eng || model.engram_index(il) >= 0; }

    std::unique_ptr<llm_graph_input_dsv41> inp41 = lm_layers ? std::make_unique<llm_graph_input_dsv41>(model, inp_dsv4->mctx) : nullptr;
    if (inp41) { inp41->prune_ok = prune_ok; inp41->keep_rows = keep_rows; inp41->prune_layer = prune_layer; }
    // embedding input has no token ids: it skips Engram, like the reference's masked (image) positions
    // the gathers go right after the token embeddings, so they share the first graph split (the table stays on the host)
    std::vector<ggml_tensor *> engram_rows;
    // fork: with the table read straight from the file each Engram layer gathers from a compact table of the pass's rows, filled by a CPU op right before the
    // layer (built in the layer loop below), not from the mapped 103 GiB tensor
    if (lm_eng && ubatch.token && hparams.ple_n_heads > 0 && llama_rowread_has_fork(model.per_layer_tok_embd)) {
        int64_t n_e = 0;
        for (int il = 0; il < n_layer; ++il) { n_e += hparams.is_ple(il) ? 1 : 0; }
        inp41->engram_lates.resize(n_e);
        for (int64_t e = 0; e < n_e; ++e) {
            inp41->engram_lates[e].t    = model.per_layer_tok_embd;
            inp41->engram_lates[e].part = (int) e;
        }
    }
    llm_graph_input_dsv41::engram_late * engram_lates = !inp41 || inp41->engram_lates.empty() ? nullptr : inp41->engram_lates.data();   // fork (layer-major): a head-only group has no inp41   // stays put: the input owns them
    for (int il = 0; lm_eng && ubatch.token && hparams.ple_n_heads > 0 && il < n_layer; ++il) {
        if (!hparams.is_ple(il)) {
            continue;
        }
        ggml_tensor * ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) hparams.ple_n_heads*n_tokens);
        ggml_set_name(ids, ("engram_ids-" + std::to_string(il)).c_str());
        ggml_set_input(ids);
        inp41->engram_ids.push_back(ids);

        if (engram_lates) {
            engram_rows.push_back(ids);   // the ids for now; the layer loop puts its gather there
            continue;
        }
        ggml_tensor * rows = ggml_get_rows(ctx0, model.per_layer_tok_embd, ids);
        rows = ggml_reshape_2d(ctx0, rows, hparams.ple_head_dim*hparams.ple_n_heads, n_tokens);
        cb(rows, "engram_rows", il);
        if (il >= lm_lo && il < lm_hi) { ggml_build_forward_expand(gf, rows); }   // fork (layer-major): only this group's tables are read
        engram_rows.push_back(rows);
    }
    ggml_tensor * engram_keep = nullptr;
    if (lm_eng && hparams.ple_n_heads > 0 && ubatch.token && ubatch.has_embd()) {
        engram_keep = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
        ggml_set_input(engram_keep);
        ggml_set_name(engram_keep, "engram_keep");
        inp41->engram_keep = engram_keep;
    }
    ggml_tensor * cand_pin = nullptr;
    if (lm_layers && hparams.dsv41_cand_src >= 0) {
        inp41->cand_csa = hparams.dsv4_compress_ratios[hparams.dsv41_cand_src] == 2;
        const auto & ci = inp41->cand_csa ? inp_dsv4->get_csa() : inp_dsv4->get_hca();
        if (ci.kq_mask) {
            const int64_t bs = hparams.dsv41_cand_block_size;
            cand_pin = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, (ci.kq_mask->ne[0] + bs - 1)/bs, ci.kq_mask->ne[1], 1, ci.kq_mask->ne[3]);
            ggml_set_input(cand_pin);
            ggml_set_name(cand_pin, "cand_pin");
            inp41->cand_pin = cand_pin;
        }
    }
    if (inp41) { res->add_input(std::move(inp41)); }

    // single-pass mHC: the pre-mix used to collapse the stream lags one sublayer
    ggml_tensor * pre_prev = nullptr;
    ggml_tensor * inpL;
    if (lm_lo > 0) {   // fork (layer-major): a later group: the state rows of the group before
        st_split(lm_rows_input_fork(*this, st_w), inpL, pre_prev);
    } else {
        inpL = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, inp, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    }
    cb(inpL, "hc_init", -1);

    // ---- fork: dense split (token ranges, one per card; as deepseek4.cpp) --------------------------------------------------------------------------------
    // Per layer every card runs, for its token range with its own copies of the dense weights: the Engram mix, the hc mixes and collapses (single-pass mHC:
    // a sublayer collapses with the pre-mix of the one before, per range), the norms, the hc merges, the router, the shared expert and the attention
    // (build_attention41_ranges, on request); its compressors, which keep a running state over the tokens, run for all tokens on the layer's card.
    // The routed experts are shared by id range (build_moe_ffn in range mode). Not in a layer-major window, for embeddings or a draft's read-outs.
    bool ds_done = false;
    const bool lm_win = lm_lo > 0 || lm_hi < n_layer || lm_phase != 0;
    // a draft's layer-input read-outs (DSpark) are taken in the ranges too: the ranges' hc means joined on the layer's card (below)
    if (!lm_win && !ubatch.has_embd() && !cparams.embeddings_nextn && ds_plan(64)) {
        const size_t NR = ds_r.size();
        const size_t xr = llama_ds_xr_fork(ds_r);
        rng41.assign(NR, range41());
        // the attention per range too: --moe dense-split-attn=1. Off: a 13.5k prompt over two cards ends in NaN logits, right when the cards are drained after every step
        const bool att_ranges = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("dense-split-attn"); return e && atoi(e) != 0; });
        for (auto & g : rng41) { g.topk_of.assign(n_layer, nullptr); }
        std::vector<ggml_tensor *> x(NR), pre(NR, nullptr), h(NR), apre(NR), cc(NR), lg(NR), fpost(NR), fcomb(NR);
        for (size_t r = 0; r < NR; ++r) { ds_skip(); x[r] = ggml_cont(ctx0, ds_rows(inpL, r)); ds_pin(ds_r[r].b); }
        for (int il = 0; il < (skip_upper || trim_upper ? prune_layer + 1 : n_layer); ++il) {
            const auto & layer = model.layers[il];
            std::vector<llama_layer> L;
            for (size_t r = 0; r < NR; ++r) { L.push_back(llama_dsplit_layer_fork(model, layer, ds_r[r].dev)); }
            ggml_backend_t bl = ds_backend(model.dev_layer(il));

            const int e = model.engram_index(il);
            if (e >= 0 && !engram_rows.empty()) {
                if (engram_lates) {   // the layer's rows for all tokens, as the one-card path (a CPU split right before the layer)
                    ggml_tensor * ids = engram_rows[e];
                    const ggml_tensor * t = model.per_layer_tok_embd;
                    ggml_tensor * tab = nullptr;
                    if (dsv41_engram_input_on() && n_tokens <= DSV41_ENGRAM_INPUT_MAX) {
                        tab = ggml_new_tensor_2d(ctx0, t->type, t->ne[0], ids->ne[0]);
                        ggml_set_input(tab);
                        engram_lates[e].tab = tab;
                    } else {
                        tab = ggml_custom_4d(ctx0, t->type, t->ne[0], ids->ne[0], 1, 1, &ids, 1, dsv41_engram_fill, 1, &engram_lates[e]);
                    }
                    ggml_set_name(tab, ("engram_tab-" + std::to_string(il)).c_str());
                    engram_rows[e] = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, tab, ids), hparams.ple_head_dim*hparams.ple_n_heads, n_tokens);
                }
                for (size_t r = 0; r < NR; ++r) {
                    ds_skip();
                    // shortcut: the Engram weights stay the layer's own (build_engram reads model.layers[il]); a split pass copies them to the range card
                    x[r] = build_engram(model, x[r], ggml_cont(ctx0, ds_rows(engram_rows[e], r)), engram_keep ? ggml_cont(ctx0, ds_rows(engram_keep, r)) : nullptr, il);
                    ds_pin(ds_r[r].b);
                }
            }
            // DSpark target features in ranges: each range's mean over the hc copies of its layer input, joined in token order on the layer's card (the
            // one-card path's build_hc_mean(inpL) below)
            if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
                std::vector<ggml_tensor *> mr(NR);
                for (size_t r = 0; r < NR; ++r) { ds_skip(); mr[r] = build_hc_mean(x[r]); ds_pin(ds_r[r].b); }
                ds_skip();
                ggml_tensor * m = mr[0];
                for (size_t r = 1; r < NR; ++r) { m = ggml_concat(ctx0, m, mr[r], 1); }
                ds_pin(bl);
                res->t_layer_inp[il] = m;
                cb(res->t_layer_inp[il], "layer_inp", il);
                ggml_build_forward_expand(gf, res->t_layer_inp[il]);
            }

            std::vector<ggml_tensor *> post(NR), comb(NR);
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                const hc_mixes m = build_hc_mixes(x[r], L[r].hc_attn_fn, L[r].hc_attn_scale, L[r].hc_attn_base, il);
                apre[r] = m.pre; post[r] = m.post; comb[r] = m.comb;
                ggml_tensor * c = pre[r] ? build_hc_pre(x[r], pre[r], il) : ggml_cont(ctx0, ggml_view_2d(ctx0, x[r], n_embd, x[r]->ne[2], x[r]->nb[2], 0));
                cc[r] = build_norm(c, L[r].attn_norm, nullptr, LLM_NORM_RMS, il);
                ds_pin(ds_r[r].b);
            }
            std::vector<ggml_tensor *> att(NR);
            if (att_ranges) {
                att = build_attention41_ranges(model, inp_dsv4, L, cc, inp_pos, cand_pin, il);
            } else {   // the ranges together on the layer's card, the one-card builder, cut again
                ggml_tensor * all = ds_join(cc, 1, bl);
                ds_skip();
                ggml_tensor * whole = build_attention41(model, inp_dsv4, all, inp_pos, cand_pin, il);
                ds_pin(bl);
                for (size_t r = 0; r < NR; ++r) { ds_skip(); att[r] = ggml_cont(ctx0, ds_rows(whole, r)); ds_pin(ds_r[r].b); }
            }
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                h[r] = build_hc_post(att[r], x[r], post[r], comb[r], il);
                const hc_mixes fm = build_hc_mixes(h[r], L[r].hc_ffn_fn, L[r].hc_ffn_scale, L[r].hc_ffn_base, il);
                pre[r] = fm.pre; fpost[r] = fm.post; fcomb[r] = fm.comb;
                cc[r] = build_norm(build_hc_pre(h[r], apre[r], il), L[r].ffn_norm, nullptr, LLM_NORM_RMS, il);
                lg[r] = build_lora_mm(L[r].ffn_gate_inp, cc[r]);
                ds_pin(ds_r[r].b);
            }
            ds_skip();
            ggml_tensor * logits = lg[0], * call = cc[0];
            for (size_t r = 1; r < NR; ++r) { logits = ggml_concat(ctx0, logits, lg[r], 1); call = ggml_concat(ctx0, call, cc[r], 1); }
            ds_pin(ds_r[xr].b);
            moe_ranges.clear();
            for (size_t r = 0; r < NR; ++r) { moe_ranges.push_back({ ds_r[r].b, ds_r[r].t0, ds_r[r].t1, cc[r], nullptr }); }
            build_moe_ffn(call, llama_dsplit_mirror_fork(model, layer.ffn_gate_inp, ds_r[xr].dev), layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps,
                    llama_dsplit_mirror_fork(model, layer.ffn_exp_probs_b, ds_r[xr].dev), n_expert, hparams.n_expert_used(),
                    LLM_FFN_SILU, hparams.expert_weights_norm && hparams.n_expert_used() > 1, hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func, il, logits);
            std::vector<ggml_tensor *> mo(NR);
            for (size_t r = 0; r < NR; ++r) { mo[r] = moe_ranges[r].out; }
            moe_ranges.clear();
            ds_skip();
            for (size_t r = 0; r < NR; ++r) {
                ds_skip();
                ggml_tensor * sh = build_ffn(cc[r], L[r].ffn_up_shexp, nullptr, L[r].ffn_gate_shexp, nullptr, L[r].ffn_down_shexp, nullptr,
                        nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
                x[r] = build_cvec(build_hc_post(ggml_add(ctx0, mo[r], sh), h[r], fpost[r], fcomb[r], il), il);
                ds_pin(ds_r[r].b);
                ggml_build_forward_expand(gf, x[r]);
            }
        }
        // the ranges back together on the output card (the hc stack is [n_embd, hc, tokens], the pre-mix [hc, tokens]); the tail takes the output rows
        ggml_backend_t bo = ds_backend(model.dev_output());
        inpL     = ds_join(x, 2, bo);
        pre_prev = ds_join(pre, 1, bo);
        if (trim_upper) {   // the layers above run for the last rows on one card and read the picks of the layers below
            const auto join = [&](const std::function<ggml_tensor * (range41 &)> & of) {
                std::vector<ggml_tensor *> v;
                for (auto & g : rng41) { v.push_back(of(g)); }
                return v[0] ? ds_join(v, 1, bo) : nullptr;
            };
            for (int j = prune_layer + 1; j < n_layer; ++j) {
                const int32_t src = hparams.dsv41_topk_src[j];
                if (src >= 0 && src <= prune_layer && !topk_of[src]) { topk_of[src] = join([&](range41 & g) { return g.topk_of[src]; }); }
            }
            if (att_ranges) {
                cand_sel    = join([](range41 & g) { return g.cand_sel; });
                cand_n_comp = rng41[0].cand_n_comp;
            }
        }
        ds_done  = true;
    }

    std::unique_ptr<llm_graph_input_dsv4> inp_dsv4_trim;   // fork (prompt pruning): the upper layers' views of the attention inputs
    const int il_first = ds_done ? prune_layer + 1 : lm_lo;   // fork (prompt pruning): after the dense split's lower layers the upper ones run here
    if (ds_done && trim_upper) { ds_done = false; }
    for (int il = il_first; il < (skip_upper ? prune_layer + 1 : lm_hi) && !ds_done; ++il) {
        if (trim_upper && il == prune_layer + 1) {
            // fork (prompt pruning): the upper layers run only the last keep_rows rows (one stream): views of the token-shaped inputs, the
            // per-layer caches built for all rows dropped; the pruned rows' window cells stay unwritten, beyond the output's window chain
            const int64_t off = (int64_t) n_tokens - keep_rows;
            auto tail = [&](ggml_tensor * t) -> ggml_tensor * {   // rows [off, n_tokens) of a [ne0, tokens, 1, 1] tensor
                return t ? ggml_cont(ctx0, ggml_view_4d(ctx0, t, t->ne[0], keep_rows, t->ne[2], t->ne[3], t->nb[1], t->nb[2], t->nb[3], off*t->nb[1])) : nullptr;
            };
            auto raw_t = std::make_unique<llm_graph_input_dsv4_raw>(*inp_dsv4->get_raw());
            raw_t->self_attn_mask.raw = tail(raw_t->self_attn_mask.raw);
            raw_t->self_k_idxs = ggml_view_1d(ctx0, raw_t->self_k_idxs, keep_rows, off*raw_t->self_k_idxs->nb[0]);
            inp_dsv4_trim = std::make_unique<llm_graph_input_dsv4>(inp_dsv4->cparams, std::move(raw_t), inp_dsv4->mctx);
            inp_dsv4_trim->inp_csa = inp_dsv4->inp_csa;
            inp_dsv4_trim->inp_hca = inp_dsv4->inp_hca;
            inp_dsv4_trim->inp_lid = inp_dsv4->inp_lid;
            inp_dsv4_trim->inp_csa.kq_mask = tail(inp_dsv4->inp_csa.kq_mask);
            inp_dsv4_trim->inp_hca.kq_mask = tail(inp_dsv4->inp_hca.kq_mask);
            inp_dsv4 = inp_dsv4_trim.get();
            for (auto *& t : topk_of) { t = tail(t); }
            cand_sel = tail(cand_sel);
            gather_k_of.clear();
            gather_sel_of.clear();
            gather_mask_of.clear();
            inpL     = ggml_cont(ctx0, ggml_view_3d(ctx0, inpL, n_embd, inpL->ne[1], keep_rows, inpL->nb[1], inpL->nb[2], off*inpL->nb[2]));
            pre_prev = ggml_cont(ctx0, ggml_view_2d(ctx0, pre_prev, pre_prev->ne[0], keep_rows, pre_prev->nb[1], off*pre_prev->nb[1]));
            inp_pos  = ggml_view_1d(ctx0, inp_pos, keep_rows, off*inp_pos->nb[0]);
            LLAMA_LOG_DEBUG("%s: prompt pruning: layers %d-%d run the last %d of %d rows\n", __func__, prune_layer + 1, n_layer - 1, keep_rows, (int) n_tokens);
        }
        const auto & layer = model.layers[il];

        const int e = model.engram_index(il);
        if (e >= 0 && !engram_rows.empty()) {
            if (engram_lates) {
                // fork: the layer's rows land in its compact table on the CPU here, so their reads run beside the layers before (one CPU split, no GPU input)
                ggml_tensor * ids = engram_rows[e];
                const ggml_tensor * t = model.per_layer_tok_embd;
                ggml_tensor * tab = nullptr;
                if (dsv41_engram_input_on() && n_tokens <= DSV41_ENGRAM_INPUT_MAX) {
                    tab = ggml_new_tensor_2d(ctx0, t->type, t->ne[0], ids->ne[0]);
                    ggml_set_input(tab);
                    engram_lates[e].tab = tab;
                } else {
                    tab = ggml_custom_4d(ctx0, t->type, t->ne[0], ids->ne[0], 1, 1, &ids, 1, dsv41_engram_fill, 1, &engram_lates[e]);
                }
                ggml_set_name(tab, ("engram_tab-" + std::to_string(il)).c_str());
                ggml_tensor * rows = ggml_get_rows(ctx0, tab, ids);
                rows = ggml_reshape_2d(ctx0, rows, hparams.ple_head_dim*hparams.ple_n_heads, n_tokens);
                cb(rows, "engram_rows", il);
                engram_rows[e] = rows;
            }
            inpL = build_engram(model, inpL, engram_rows[e], engram_keep, il);
            cb(inpL, "engram_out", il);
        }

        // DSpark target features: mean over the hc copies of the layer input
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = build_hc_mean(inpL);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        ggml_tensor * residual = inpL;
        const hc_mixes attn_mix = build_hc_mixes(inpL, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, il);

        // the first layer's attention collapses with the identity pre-mix: copy 0
        cur = pre_prev ? build_hc_pre(inpL, pre_prev, il) : ggml_cont(ctx0, ggml_view_2d(ctx0, inpL, n_embd, n_tokens, inpL->nb[2], 0));
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_attention41(model, inp_dsv4, cur, inp_pos, cand_pin, il);

        inpL = build_hc_post(cur, residual, attn_mix.post, attn_mix.comb, il);
        cb(inpL, "hc_attn_post", il);

        if (lm_phase == 1) {   // fork (layer-major): the attention half; its FFN half runs over the super-chunk with the attention's pre-mix
            pre_prev = attn_mix.pre;
            continue;
        }
        inpL = ffn_sub(inpL, attn_mix.pre, il, pre_prev);
    }

    if (skip_upper) {   // fork (prompt pruning): the upper layers' compressed-KV mirrors still take the source's new rows, nothing else runs
        for (int jl = prune_layer + 1; jl < n_layer; ++jl) {
            const int64_t ratio  = hparams.dsv4_compress_ratios[jl];
            const int32_t kv_src = hparams.dsv41_kv_src[jl];
            if (ratio != 0 && kv_src >= 0 && kv_src != jl && inp_dsv4->mctx->get_comp_read_layer(jl) == jl && comp_row_of[kv_src]) {
                const auto & ci       = ratio == 2 ? inp_dsv4->get_csa()       : inp_dsv4->get_hca();
                const auto * comp_ctx = ratio == 2 ? inp_dsv4->mctx->get_csa() : inp_dsv4->mctx->get_hca();
                ggml_build_forward_expand(gf, comp_ctx->cpy_k(ctx0, comp_row_of[kv_src], ci.state_write_idxs, jl));
            }
        }
        LLAMA_LOG_DEBUG("%s: prompt pruning: %d tokens stop after layer %d of %d\n", __func__, (int) n_tokens, prune_layer, n_layer);
        return;
    }

    if (lm_hi < n_layer || lm_phase == 1) {   // fork (layer-major): a group before the head (or an attention half): the state rows are its output
        ggml_tensor * st = st_join(inpL, pre_prev);
        ggml_set_output(st);
        cb(st, "lm_state_out", -1);
        res->t_embd = st;
        ggml_build_forward_expand(gf, st);
        return;
    }

    if (trim_upper) {   // fork (prompt pruning): back to all rows (the pruned ones zero) so the output ids index as before
        const int64_t off = (int64_t) n_tokens - keep_rows;
        inpL     = ggml_pad_ext(ctx0, inpL,     0, 0, 0, 0, (int) off, 0, 0, 0);
        pre_prev = ggml_pad_ext(ctx0, pre_prev, 0, 0, (int) off, 0, 0, 0, 0, 0);
    }
    // no hc_head: collapse with the last FFN's pre-mix
    if (inp_out_ids) {
        inpL     = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, inpL, n_embd*hc, n_tokens), inp_out_ids), n_embd, hc, inp_out_ids->ne[0]);
        pre_prev = ggml_get_rows(ctx0, pre_prev, inp_out_ids);
    }
    cur = build_hc_pre(inpL, pre_prev, -1);
    cb(cur, "hc_out", -1);

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = ggml_mul_mat(ctx0, model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
