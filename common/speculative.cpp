#include "speculative.h"
#include "llama-fork.h"   // fork API
#include "spec-depth-fork.h"
#include "spec-nprev-fork.h"
#include "spec-cum-fork.h"
#include "spec-mtp-fork.h"   // common_spec_mtp_arch_runs_fork
#include "spec-rest-fork.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "../src/llama-ext.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"
#include "../src/llama-ext.h" // fork: llama_set_embeddings_layer_inp_last (DSpark prompt ring)
#include "draft-ubatch-fork.h"
#include "spec-auto-fork.h"   // spec_auto_all_mtp
#include "draft-arch-fork.h"
#include "../src/llama-nextnrows-fork.h"   // fork: h_nextn_tail_row (the target keeps the tail rows of a call)
#include "llama-fork-hooks.h"   // fork: llama_set_embeddings_nextn_tail_fork
bool        llama_mtp_fold_on_fork(const llama_model * model);                                         // src/models/qwen4exp.cpp (no header edit): --moe mtp-fold=1
llama_token llama_mtp_fold_draft_fork(const llama_context * ctx, llama_pos pos, llama_token tok);     // src/llama-context.cpp: the folded MTP layer's draft behind tok
bool llama_layer_inp_recorded_fork(llama_context * ctx, const int32_t * ids, uint32_t n);   // src/llama-context.cpp (no header edit): does the target's graph record these layers' inputs
// a draft that reads its target's layer inputs is refused when the target's graph records none: thrown before anything on the target changes, the server
// goes on without the draft (it was a GGML_ASSERT in the target's first graph: Kimi K3.1 with its DSpark draft)
static void spec_layer_inp_refuse_fork(llama_context * ctx_tgt, const char * draft) {
    char arch[64] = "?";
    llama_model_meta_val_str(llama_get_model(ctx_tgt), "general.architecture", arch, sizeof(arch));
    throw std::runtime_error(string_format("the graph of the target's architecture '%s' does not record the layer inputs a %s draft reads (res->t_layer_inp in its file in src/models): serving without this draft",
            arch, draft));
}
void llama_layer_inp_per_pass_fork(llama_context * ctx, void (*cb)(void *, const llama_pos *, llama_seq_id, int32_t), void * user);   // src/llama-context.cpp (no header edit): the target hands each pass's features to the draft
bool llama_prompt_wants_draft_out_fork(const llama_context * ctx);   // src/llama-context.cpp (no header edit)
void llama_draft_lend_ok_fork(bool on);   // src/llama-context.cpp (no header edit): a prompt may take the draft's part of the pool
void llama_draft_area_shrink_fork(llama_context * ctx);   // src/llama-context.cpp (no header edit): the draft's area back to its decode calls
ggml_backend_dev_t llama_model_layer_dev_fork(const llama_model * model, int32_t il);   // src/llama-model.cpp (no header edit): the card of a layer
bool llama_kv_shared_fork(const llama_context * ctx);      // src/llama-context.cpp (no header edit): the draft's KV is the target's (Gemma4Assistant)

#include <atomic>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <thread>
#include <cinttypes>
static void spec_conf_push_fork(llama_seq_id s, float p);   // fork: below, beside g_spec_match_fork

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  1024   // fork: MiMo vs Qwen differ by 512 added tokens; the text check below is the real guard
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dfly",     COMMON_SPECULATIVE_TYPE_DRAFT_DFLY},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            // fork: the added tokens at the end of a vocab (tool tags, unused slots) differ between otherwise identical vocabs (MiMo, Qwen) and a draft does not depend on them
            if (!(llama_vocab_get_attr(vocab_tgt, i) & LLAMA_TOKEN_ATTR_NORMAL) || !(llama_vocab_get_attr(vocab_dft, i) & LLAMA_TOKEN_ATTR_NORMAL)) { continue; }

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
// fork: what the draft adds to the prompts (us, over the process): its passes over the prompt's rows, each timed alone, after the target's own work and to its end
// (the target waits for that read anyway). spec_window_fork::pays weighs it. Calls of up to 16 rows are answer steps, which the rounds time
static std::atomic<int64_t> g_spec_prompt_us{0};
struct spec_prompt_timer_fork {
    llama_context * dft = nullptr;
    int64_t         t0  = 0;
    spec_prompt_timer_fork(llama_context * tgt, llama_context * dft, int32_t n_rows) {
        if (!tgt || !dft || n_rows <= 16) { return; }
        llama_synchronize(tgt);
        this->dft = dft;
        t0 = ggml_time_us();
    }
    ~spec_prompt_timer_fork() { if (dft) { llama_synchronize(dft); g_spec_prompt_us += ggml_time_us() - t0; } }
};
int64_t common_speculative_prompt_us_fork() { return g_spec_prompt_us.load(); }

struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits
    int32_t n_round = 0; // fork: the longest proposal of any implementation beside this one: a round's batch has up to n_round + 1 rows (spec_answer_step_fork)

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // fork: the model draft rests (common/spec-joint-fork.h): the rows it would follow the target with are kept and go in many at a time. false: all of them now
    virtual void rest(bool /*on*/) {}

    // fork, --moe draft-overlap=1: draft work that runs beside the target's verify decode (started right before it, joined right after it)
    virtual void overlap_start() {}
    virtual void overlap_join() {}

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}
};

struct common_speculative_impl_draft_dfly final : public common_speculative_impl {
    common_params_speculative_draft params;

    common_speculative_impl_draft_dfly(const common_params_speculative & config, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_DFLY, n_seq, config.draft.n_max)
        , params(config.draft) {
        if (!params.ctx_dft || !params.ctx_tgt || params.probabilistic) {
            throw std::runtime_error("draft-dfly requires an HY4 Flash DFly2 sidecar and greedy drafting");
        }
        char buf[32];
        const auto * model = llama_get_model(params.ctx_dft);
        if (llama_model_meta_val_str(model, "hy_v4_next_dfly.block_size", buf, sizeof(buf)) < 0) {
            throw std::runtime_error("missing DFly2 block size");
        }
        const int32_t limit = std::atoi(buf) - 1;
        if (n_max > limit) {
            LOG_WRN("%s: limiting DFly2 to %d proposals for this sidecar\n", __func__, limit);
            n_max = limit;
            params.n_min = std::min(params.n_min, n_max);
        }
    }

    void begin(llama_seq_id, const llama_tokens &) override {}
    void accept(llama_seq_id, uint16_t, bool) override {}
    bool process(const common_batch &) override { return true; }

    void draft(common_speculative_draft_params_vec & dparams) override {
        std::vector<llama_dfly_request> requests;
        int32_t width = 0;
        for (llama_seq_id seq = 0; seq < (llama_seq_id) dparams.size(); ++seq) {
            const auto & dp = dparams[seq];
            if (dp.drafting && dp.n_max != 0 && n_max > 0) {
                requests.push_back({seq, dp.id_last, dp.pos0, {}, {}});
                width = std::max(width, dp.n_max < 0 ? n_max : std::min(dp.n_max, n_max));
            }
        }
        if (requests.empty()) {
            return;
        }
        if (!llama_dfly_draft(params.ctx_dft, requests, width)) {
            LOG_ERR("%s: DFly2 draft failed\n", __func__);
            return;
        }
        for (const auto & r : requests) {
            auto & result = *dparams[r.seq_id].result;
            for (size_t i = 0; i < r.tokens.size() && r.confidence[i] >= params.p_min; ++i) {
                result.push_back(r.tokens[i]);
            }
            if ((int) result.size() < params.n_min) {
                result.clear();
            }
        }
    }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                if (same_width && t.source) {
                    batch.add_embd(*t.source, t.source_row, n_embd, t.pos.data(), t.seq_id, output);
                    continue;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);
                spec_conf_push_fork(seq_id, cur_p->data[0].p);   // fork: the draft's confidence of this token (common_speculative_last_conf_fork)

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);
        {   // the layer of id n_layer_tgt is the target's last hidden state, read another way below
            std::vector<int32_t> ids;
            for (uint32_t k = 0; k < target_layer_ids_n; ++k) { if (target_layer_ids[k] < n_layer_tgt) { ids.push_back(target_layer_ids[k]); } }
            if (!llama_layer_inp_recorded_fork(ctx_tgt, ids.data(), (uint32_t) ids.size())) { spec_layer_inp_refuse_fork(ctx_tgt, "EAGLE3"); }
        }

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);
                spec_conf_push_fork(seq_id, cur_p->data[0].p);   // fork: the draft's confidence of this token (common_speculative_last_conf_fork)

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    // fork: the DeepSeek-V4 DSpark backbone attends only to a sliding window of n_keep positions in every stage (the draft KV ring,
    // src/models/dflash.cpp), so of a prompt only its last n_keep rows ever reach a draft. The prompt runs no draft and costs it nothing:
    // its passes only keep their last rows in a ring here (the target copies out only those, llama_set_embeddings_layer_inp_last, so its
    // prompt passes hold no extra VRAM or pinned RAM for the draft either), and they go into the draft's K/V cache when the answer starts
    // (begin()). The answer's steps go in at once, as before. Injecting every prompt row instead copied all of them through host RAM and ran
    // the draft over them (DeepSeek-V4.1, 16k prompt: ~0.8 GB of target features gathered per pass and a 16k-row draft pass).
    // 0: every row is injected at once (drafts with full or interleaved attention).
    int32_t n_keep = 0;
    struct kept_rows {
        std::vector<float>     feat;   // n_keep x n_embd_enc, a ring: row (head + i) % n_keep is the i-th oldest
        std::vector<llama_pos> pos;
        int32_t                head = 0;
        int32_t                n    = 0;
    };
    std::vector<kept_rows> kept;          // [n_seq] the last prompt rows, waiting for the answer
    std::vector<uint8_t>   answering;     // [n_seq] begin() ran: batches of answer steps go into the draft's cache at once
    std::vector<llama_pos> answer_pos0;   // [n_seq] the answer's first position
    // the proof for the log at the answer's start: what a prompt cost the draft (passes and rows of it, and the draft's own calls in that time: 0)
    int64_t              n_dft_calls = 0;   // llama_process calls on the draft context
    std::vector<int32_t> prompt_passes;     // [n_seq] prompt passes since the last answer start
    std::vector<int64_t> prompt_rows;       // [n_seq] their rows
    std::vector<int64_t> prompt_dft0;       // [n_seq] n_dft_calls at the prompt's first pass

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;
    bool    per_pass       = false;   // the target hands the draft each pass's features (feed_pass), not the whole call's after it
    bool    pass_failed    = false;
    int64_t pass_rows_fed  = 0;

    // fork, --moe draft-overlap=1: the lagged block. The draft runs one round behind, on its own thread,
    // while the target verifies: overlap_start() (right before the verify decode) injects the rows of the rounds before into the draft's
    // cache and drafts the whole block from the newest known anchor; draft() of the next round verifies the block's guesses after the tokens
    // the verify confirmed, when they match them (else the round runs without a draft). The target never waits for the draft: a draft on the
    // CPU (-ngld 0) costs no VRAM and no time beside the verify. Only for a draft without the Markov head (it needs the target's state of
    // the token right before the block, known only after the verify) and with the prompt ring (its rows carry the answer steps here).
    bool                     lagged = false;
    std::thread              lag_th;
    bool                     lag_pending      = false;   // draft() asked for a block from (lag_anchor at lag_pos0)
    llama_seq_id             lag_seq          = 0;
    llama_token              lag_anchor       = -1;
    llama_pos                lag_pos0         = -1;
    std::vector<llama_token> lag_block;                  // the guesses of the last block: lag_block[j] is the token at lag_block_pos0 + 1 + j
    llama_token              lag_block_anchor = -1;
    llama_pos                lag_block_pos0   = -1;
    std::vector<float>       lag_feat;                   // the ring rows the thread injects (a copy: process() fills the ring meanwhile)
    std::vector<llama_pos>   lag_pos;
    int64_t                  lag_rounds = 0, lag_hits = 0;

    void overlap_join() override {
        if (lag_th.joinable()) {
            lag_th.join();
        }
    }

    // when positive, use SWA Bounded Replay
    // ref: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf
    int32_t swa_bound = 0;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");
        if (!llama_layer_inp_recorded_fork(ctx_tgt, target_layer_ids, target_layer_ids_n)) { spec_layer_inp_refuse_fork(ctx_tgt, "DFlash or DSpark"); }

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        {
            // the DSV4 backbone (hyper-connections) makes every stage a sliding window; another draft keeps its window when all its layers have one, else every row
            char buf[16] = {};
            const bool ring = llama_model_meta_val_str(model_dft, "dflash.hyper_connection.count", buf, sizeof(buf)) >= 0 && std::atoi(buf) > 0;
            // fork, --moe draft-prompt-rows=N: a draft without the DSV4 window keeps only the last N prompt rows too (no draft work while the prompt runs)
            const char * o = llama_moe_get_opt("draft-prompt-rows");
            n_keep = spec_dft_keep_rows_fork(ring, llama_model_n_swa(model_dft), llama_model_n_layer(model_dft), llama_model_n_layer_swa(model_dft),
                    llama_prompt_wants_draft_out_fork(ctx_tgt), o ? std::atoi(o) : 0);
            kept.assign(n_seq, {});
            answering.assign(n_seq, 0);
            answer_pos0.assign(n_seq, 0);
            prompt_passes.assign(n_seq, 0);
            prompt_rows.assign(n_seq, 0);
            prompt_dft0.assign(n_seq, 0);
            if (n_keep > 0) {
                llama_set_embeddings_layer_inp_last(ctx_tgt, (uint32_t) n_keep);   // before the layers are switched on below
                llama_draft_lend_ok_fork(n_seq == 1);   // the draft sits out the prompt: its part of the pool serves the prompt's passes (DeepSeek's DSpark: 4.9 GB)
            }
        }

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
        if (n_keep > 0) {
            LOG_INF("%s: - the draft sees the last %d positions: a prompt pass runs no draft and keeps only its last %d rows, injected when the answer starts\n",
                    __func__, n_keep, n_keep);
        }
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_swa_dft = llama_model_n_swa(model_dft);

        {
            const bool is_swa_bounded = n_swa_dft > 1 && llama_model_meta_val_str(model_dft, "dflash.hyper_connection.count", nullptr, 0) >= 0;
            if (is_swa_bounded) {
                GGML_ASSERT(llama_model_n_layer(model_dft) == llama_model_n_layer_swa(model_dft));
                swa_bound = n_swa_dft - 1 + (int32_t) llama_n_rs_seq(ctx_tgt);
            }
        }

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && opt.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // the hidden state the draft was trained on: the layer input (default) or the attention input
        {
            char tap[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.target_feature_tap", tap, sizeof(tap)) >= 0 &&
                std::strcmp(tap, "layer_input") != 0) {
                if (std::strcmp(tap, "attn_input") != 0) {
                    throw std::runtime_error(std::string("DFlash: unknown target_feature_tap: ") + tap);
                }
                if (!llama_set_embeddings_layer_inp_attn(ctx_tgt, true)) {
                    throw std::runtime_error("DFlash: the draft reads the attention input, which this target does not expose");
                }
            }
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            // fork: never with the DSpark ring (n_keep > 0): the device buffer replaces the host copies the ring reads. On by default
            // (Inkling 16k: the host copies of every prompt row cost the pass 0.7 s and the catch-up gathered them on the host again); its buffer
            // (target layers x n_embd x n_batch on the target's card) takes the start of the pool (h_nextn_front_fork). LLAMA_DFLASH_DEV=0 turns it off
            use_dev_features = opt.dev_features && n_keep == 0 && ascending && (env == nullptr || atoi(env) != 0);
            // fork: one sequence, no window bound: the target hands the draft each pass's rows right after the pass (feed_pass), so the buffer holds one
            // pass, not n_batch rows (2304 MiB of 65536 rows on Inkling 2 Mini), and a long prompt's catch-up starts after its first pass. --moe draft-per-pass=0: after the call
            const char * pp = llama_moe_get_opt("draft-per-pass");
            per_pass = use_dev_features && n_seq == 1 && swa_bound == 0 && (pp == nullptr || atoi(pp) != 0);
            if (per_pass) {
                llama_layer_inp_per_pass_fork(ctx_tgt, &feed_pass_cb, this);
            }
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            if (per_pass && !use_dev_features) {
                llama_layer_inp_per_pass_fork(ctx_tgt, nullptr, nullptr);
                per_pass = false;
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, !use_dev_features ? "host copies" : per_pass ? "device buffer, pass by pass" : "device buffer");
        }

        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    // LiliCorr and the Inkling2 DSpark keep context features from h_nextn; the other heads only need the KV cache
    // called after the injection of a chunk, while h_nextn still holds the context features of batch_inject
    virtual void store_context_features(llama_seq_id /*seq_id*/, int32_t /*n_chunk*/) {}

    static void feed_pass_cb(void * user, const llama_pos * pos, llama_seq_id seq_id, int32_t n_rows) {
        static_cast<common_speculative_impl_draft_dflash *>(user)->feed_pass(pos, seq_id, n_rows);
    }

    // the draft's K/V cache ends right before `first`, so rows of the target can enter it there (spec_dft_drop_from_fork)
    void dft_cache_ends_before(llama_seq_id seq_id, llama_pos first) {
        llama_memory_t mem = llama_get_memory(params.ctx_dft);
        const int32_t from = spec_dft_drop_from_fork((int32_t) llama_memory_seq_pos_max(mem, seq_id), (int32_t) first);
        if (from == -1 || (from >= 0 && !llama_memory_seq_rm(mem, seq_id, from, -1))) {
            llama_memory_seq_rm(mem, seq_id, -1, -1);
        }
    }

    // one pass of the target's call: its rows sit at rows 0..n_rows-1 of the target's features buffer until the target's next pass (which waits for this read)
    void feed_pass(const llama_pos * pos, llama_seq_id seq_id, int32_t n_rows) {
        pass_rows_fed += n_rows;
        if (pass_failed || n_rows <= 0 || seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (n_rows > 1 && pos[0] == pos[n_rows - 1]) {
            return;   // an M-RoPE image pins its rows to one position (process() skips it too)
        }
        auto * ctx_dft = this->params.ctx_dft;
        const spec_prompt_timer_fork timer(this->params.ctx_tgt, ctx_dft, n_rows);
        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);
        dft_cache_ends_before(seq_id, pos[0]);
        for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
            const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);
            batch_inject.clear();
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos p          = pos[offset + i];
                const llama_pos pos_arr[4] = { p, p, p, 0 };
                batch_inject.add_embd_row(offset + i, pos_arr, seq_id, false);
            }
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
            n_dft_calls++;
            if (rc != 0) {
                LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n", __func__, rc, (int) n_chunk, (int) offset);
                pass_failed = true;
                return;
            }
            store_context_features(seq_id, n_chunk);
        }
    }

public:
    ~common_speculative_impl_draft_dflash() override {
        llama_draft_lend_ok_fork(false);
        overlap_join();
        if (per_pass) {
            llama_layer_inp_per_pass_fork(this->params.ctx_tgt, nullptr, nullptr);
        }
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        // the answer starts: the rows the prompt kept for the draft go into its K/V cache now, and the answer's steps go in as they come
        answering[seq_id]   = 1;
        answer_pos0[seq_id] = N;
        if (n_keep > 0) {
            LOG_INF("%s: prompt of %d tokens: %d passes (%lld rows) ran no draft (draft calls in that time: %lld); its last %d rows go into the draft now\n",
                    __func__, N, prompt_passes[seq_id], (long long) prompt_rows[seq_id],
                    (long long) (prompt_passes[seq_id] > 0 ? n_dft_calls - prompt_dft0[seq_id] : 0), kept[seq_id].n);
            prompt_passes[seq_id] = 0;
            prompt_rows[seq_id]   = 0;
        }
        if (!inject_kept(seq_id)) {
            LOG_WRN("%s: the kept prompt rows could not be injected: drafts may degrade\n", __func__);
        }
        llama_draft_area_shrink_fork(params.ctx_dft);   // fork: the answer starts: the prompt's growth of the draft's area goes back to the experts

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        if (per_pass) {
            const int64_t fed = pass_rows_fed;
            const bool failed = pass_failed;
            pass_rows_fed = 0;
            pass_failed   = false;
            if (failed) {
                return false;
            }
            if (fed != n_tokens) {
                static int n_said = 0;
                if (n_said++ < 4) {
                    LOG_WRN("%s: the target handed over %lld rows pass by pass, the batch has %d\n", __func__, (long long) fed, (int) n_tokens);
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);
        std::vector<const float *> layers;   // the target's extracted layer inputs, fetched once (each fetch synchronizes it)

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            const int32_t beg = i_batch_beg[seq_id];
            if (n_keep > 0) {
                // an answer step (the target checked the sampled token and the drafts: at or after the answer's first position, at most a round's
                // rows) goes into the draft's cache at once, as before. Anything else is a prompt pass: no draft work, its last rows wait in the ring
                const llama_pos p0 = batch_in.tokens[beg].pos[0];
                if (!spec_answer_step_fork(answering[seq_id], p0, answer_pos0[seq_id], n_rows, this->n_max, this->n_round)) {
                    answering[seq_id] = 0;
                    if (prompt_passes[seq_id]++ == 0) {
                        prompt_dft0[seq_id] = n_dft_calls;
                    }
                    prompt_rows[seq_id] += n_rows;
                    ring_drop_from(seq_id, p0);   // rows at or after this pass's start belong to a request or a branch that is gone
                    if (layers.empty()) {
                        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                            layers.push_back(llama_get_embeddings_layer_inp(this->params.ctx_tgt, (uint32_t) target_layer_ids[k]));
                            if (!layers.back()) {
                                GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                            }
                        }
                    }
                    for (int32_t i = std::max(0, n_rows - n_keep); i < n_rows; ++i) {
                        ring_push(seq_id, layers.data(), beg + i, batch_in.tokens[beg + i].pos[0]);
                    }
                    continue;
                }
                if (lagged) {
                    // the lagged block: an answer step waits in the ring too, the next overlap_start() injects it beside a verify
                    ring_drop_from(seq_id, p0);
                    if (layers.empty()) {
                        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                            layers.push_back(llama_get_embeddings_layer_inp(this->params.ctx_tgt, (uint32_t) target_layer_ids[k]));
                            if (!layers.back()) {
                                GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                            }
                        }
                    }
                    for (int32_t i = 0; i < n_rows; ++i) {
                        ring_push(seq_id, layers.data(), beg + i, batch_in.tokens[beg + i].pos[0]);
                    }
                    continue;
                }
            }

            if (per_pass) {
                continue;   // the target handed these rows over pass by pass (feed_pass)
            }

            int32_t start_offset = 0;
            if (swa_bound > 0) {
                const llama_pos pos_max = batch_in.tokens[i_batch_end[seq_id]].pos[0];
                start_offset = n_rows;
                while (start_offset > 0 &&
                        (int64_t) pos_max - (int64_t) batch_in.tokens[i_batch_beg[seq_id] + start_offset - 1].pos[0] < swa_bound) {
                    --start_offset;
                }
                if (start_offset > 0) {
                    const llama_pos p_first = batch_in.tokens[i_batch_beg[seq_id] + start_offset].pos[0];
                    const llama_pos p_last  = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                    if (p_last >= 0 && p_first != p_last + 1) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    }
                }
            }
            for (int32_t offset = start_offset; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                if (use_dev_features) {
                    // the features are the target batch rows in the target's device buffer
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p          = batch_in.tokens[row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    n_dft_calls++;
                    if (rc != 0) {
                        LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    store_context_features(seq_id, n_chunk);
                    continue;
                }

                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                n_dft_calls++;
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_context_features(seq_id, n_chunk);
            }
        }

        return true;
    }

protected:
    // n rows of target features (n x n_embd_enc) at positions pos: the fused decode encodes and injects them into the draft's K/V cache
    bool inject(llama_seq_id seq_id, const float * feat, const llama_pos * pos, int32_t n) {
        auto * ctx_dft = this->params.ctx_dft;
        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t offset = 0; offset < n; offset += n_ubatch) {
            const int32_t n_chunk = std::min(n_ubatch, n - offset);
            batch_inject.clear();
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos p = pos[offset + i];
                const llama_pos pos_arr[4] = { p, p, p, 0 };
                batch_inject.add_embd({ feat + (size_t) (offset + i) * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
            }
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
            n_dft_calls++;
            if (rc != 0) {
                LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n", __func__, rc, (int) n_chunk, (int) offset);
                return false;
            }
            store_context_features(seq_id, n_chunk);
        }
        return true;
    }

    // the ring: rows at or after position p go (the newest first)
    void ring_drop_from(llama_seq_id seq_id, llama_pos p) {
        auto & r = kept[seq_id];
        while (r.n > 0 && r.pos[(r.head + r.n - 1) % n_keep] >= p) {
            r.n--;
        }
    }

    // the ring: the target's features (layers: its extracted inputs per extract layer) of batch row `row` at position p (the oldest row goes
    // when it is full)
    void ring_push(llama_seq_id seq_id, const float * const * layers, int32_t row, llama_pos p) {
        auto & r = kept[seq_id];
        if (r.feat.empty()) {
            r.feat.resize((size_t) n_keep * n_embd_enc);
            r.pos.resize(n_keep);
        }
        int32_t at = 0;
        if (r.n < n_keep) {
            at = (r.head + r.n) % n_keep;
            r.n++;
        } else {
            at = r.head;
            r.head = (r.head + 1) % n_keep;
        }
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            std::memcpy(r.feat.data() + (size_t) at * n_embd_enc + k * (size_t) n_embd_tgt, layers[k] + (size_t) row * n_embd_tgt, (size_t) n_embd_tgt * sizeof(float));
        }
        r.pos[at] = p;
    }

    // the rows the prompt kept for the answer into the draft's K/V cache. The cache has to end right before the first of them (an embeddings batch
    // continues it at its last position or the next one): rows at or after it go, and a gap (the prompt rows that never reached the draft) empties
    // the sequence, since what it held lies outside the draft's window
    bool inject_kept(llama_seq_id seq_id) {
        auto & r = kept[seq_id];
        if (r.n == 0) {
            return true;
        }
        const int32_t n = r.n;
        features_buf.resize((size_t) n * n_embd_enc);
        std::vector<llama_pos> pos(n);
        for (int32_t i = 0; i < n; ++i) {
            const int32_t at = (r.head + i) % n_keep;
            std::memcpy(features_buf.data() + (size_t) i * n_embd_enc, r.feat.data() + (size_t) at * n_embd_enc, (size_t) n_embd_enc * sizeof(float));
            pos[i] = r.pos[at];
        }
        r.n    = 0;
        r.head = 0;
        dft_cache_ends_before(seq_id, pos[0]);
        return inject(seq_id, features_buf.data(), pos.data(), n);
    }

    // rows a prompt kept for the answer, if begin() did not take them already
    void inject_kept_drafting(const common_speculative_draft_params_vec & dparams) {
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (dparams[seq_id].drafting && !inject_kept(seq_id)) {
                LOG_WRN("%s: the kept prompt rows could not be injected: drafts may degrade\n", __func__);
            }
        }
    }

public:

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        inject_kept_drafting(dparams);
        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                common_sampler_sample(smpl, ctx_dft, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                if (cur_p->data[0].p < params.p_min) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
                spec_conf_push_fork(seq_id, cur_p->data[0].p);   // fork: the draft's confidence of this token (common_speculative_last_conf_fork)
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn)
    // it comes back from the injection as h_nextn, kept for the last ctx_rows positions of each sequence
    bool has_markov_context = false;
    // the block attends to itself in both directions, so a shorter one guesses differently: Ling's draft always runs the length it was trained on
    bool whole_block = false;
    size_t ctx_rows = 0;
    std::vector<float>     ctx_embd;
    std::vector<llama_pos> ctx_pos;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
            whole_block = llama_model_meta_val_str(model_dft, "dflash.backbone", buf, sizeof(buf)) >= 0 && std::strcmp(buf, "ling3_mla") == 0;
        }

        if (has_markov_context) {
            ctx_rows = (size_t) block_size + 1;
            ctx_embd.resize((size_t) n_seq * ctx_rows * (size_t) n_embd_dec);
            ctx_pos.assign((size_t) n_seq * ctx_rows, -1);
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        if (this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false");

        if (const char * o = llama_moe_get_opt("draft-overlap"); o && std::atoi(o) > 0) {
            lagged = !has_markov_context && n_keep > 0 && n_seq == 1;
            if (lagged) {
                LOG_INF("%s: - --moe draft-overlap: the draft runs one round behind on its own thread, beside the target's verify\n", __func__);
            } else {
                LOG_WRN("%s: --moe draft-overlap needs a draft without the Markov head, with the prompt ring, one sequence: not used here\n", __func__);
            }
        }

        // anchor-first DSpark yields a full block_size draft tokens
        // the context state is read back from h_nextn at every injected row
        // the markov context head returns its draft tokens in h_nextn, so its block logits are not sampled
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ !has_markov_context,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !has_markov_context,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        if (!has_markov_context) {
            return;
        }
        const float * state = llama_get_embeddings_nextn(params.ctx_dft);
        if (!state) {
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
            std::memcpy(ctx_embd.data() + slot * (size_t) n_embd_dec, state + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            ctx_pos[slot] = pos;
        }
    }

    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
        return ctx_pos[slot] == pos ? ctx_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
        if (has_markov_context && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            draw_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    // the lagged block (lagged): right before the verify decode, on the main thread: the ring rows go to a copy, the thread injects them and
    // drafts the whole block from the anchor draft() named
    void overlap_start() override {
        if (!lagged || !lag_pending) {
            return;
        }
        lag_pending = false;
        overlap_join();
        auto & r = kept[lag_seq];
        ring_drop_from(lag_seq, lag_pos0);   // rows at or after the anchor are not context yet (a rejected draft's row)
        lag_feat.resize((size_t) r.n * n_embd_enc);
        lag_pos.resize(r.n);
        for (int32_t i = 0; i < r.n; ++i) {
            const int32_t at = (r.head + i) % n_keep;
            std::memcpy(lag_feat.data() + (size_t) i * n_embd_enc, r.feat.data() + (size_t) at * n_embd_enc, (size_t) n_embd_enc * sizeof(float));
            lag_pos[i] = r.pos[at];
        }
        r.n    = 0;
        r.head = 0;
        lag_block.clear();
        lag_block_anchor = lag_anchor;
        lag_block_pos0   = lag_pos0;
        lag_th = std::thread([this]() { lag_run(lag_seq, lag_anchor, lag_pos0); });
    }

    // the thread: the cache ends right before the copied rows (or the anchor), the rows go in, then one decode of the block
    // [anchor, mask x (block_size - 1)] at pos0; its guesses go to lag_block, its rows leave the cache again
    void lag_run(llama_seq_id seq_id, llama_token anchor, llama_pos pos0) {
        auto * ctx_dft = params.ctx_dft;
        llama_memory_t mem = llama_get_memory(ctx_dft);
        const int32_t n = (int32_t) lag_pos.size();
        const llama_pos p_from = n > 0 ? lag_pos[0] : pos0;
        const llama_pos p_end  = llama_memory_seq_pos_max(mem, seq_id);
        if (p_end >= p_from) {
            if (!llama_memory_seq_rm(mem, seq_id, p_from, -1)) {
                llama_memory_seq_rm(mem, seq_id, -1, -1);
            }
        } else if (p_end >= 0 && p_end + 1 < p_from) {
            llama_memory_seq_rm(mem, seq_id, -1, -1);
        }
        if (n > 0 && !inject(seq_id, lag_feat.data(), lag_pos.data(), n)) {
            return;
        }
        const int32_t n_tok = block_size;   // the anchor and block_size - 1 masks
        if ((uint64_t) pos0 + n_tok > llama_n_ctx_seq(ctx_dft)) {
            return;
        }
        batch.clear();
        for (int32_t i = 0; i < n_tok; ++i) {
            batch.add(i == 0 ? anchor : mask_token_id, pos0 + i, seq_id, true);
        }
        if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            llama_memory_seq_rm(mem, seq_id, pos0, -1);
            return;
        }
        auto * smpl = smpls[seq_id].get();
        common_sampler_reset(smpl);
        // anchor-first: row i guesses the token at pos0 + 1 + i; else mask row i (from 1) guesses position pos0 + i
        for (int32_t i = sample_from_anchor ? 0 : 1; i < n_tok; ++i) {
            common_sampler_sample(smpl, ctx_dft, i, true);
            const llama_token id = common_sampler_get_candidates(smpl, true)->data[0].id;
            common_sampler_accept(smpl, id, true);
            lag_block.push_back(id);
        }
        llama_memory_seq_rm(mem, seq_id, pos0, -1);   // the block's rows are no context
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        if (lagged) {
            overlap_join();
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                auto & dp = dparams[seq_id];
                if (!dp.drafting) {
                    continue;
                }
                // the tokens confirmed after the last block's anchor (positions P + 1 .. pos0 - 1 in the prompt, then id_last at pos0) against its
                // guesses: when all of them match, the guesses after them are this round's draft
                const llama_pos P = lag_block_pos0;
                const int64_t   m = P >= 0 ? (int64_t) dp.pos0 - P : -1;
                bool ok = m >= 1 && m < (int64_t) lag_block.size() && dp.prompt && (int64_t) dp.prompt->size() >= (int64_t) dp.pos0 &&
                          (*dp.prompt)[P] == lag_block_anchor && lag_block[m - 1] == dp.id_last;
                for (int64_t j = 0; ok && j + 1 < m; ++j) {
                    ok = lag_block[j] == (*dp.prompt)[P + 1 + j];
                }
                lag_rounds++;
                if (ok) {
                    lag_hits++;
                    const int32_t n_want = std::min<int32_t>(dp.n_max > 0 ? dp.n_max : params.n_max, params.n_max);
                    for (int64_t j = m; j < (int64_t) lag_block.size() && (int32_t) dp.result->size() < n_want; ++j) {
                        dp.result->push_back(lag_block[j]);
                    }
                }
                if (lag_rounds % 256 == 0) {
                    LOG_INF("%s: lagged block: %lld of %lld rounds had matching guesses\n", __func__, (long long) lag_hits, (long long) lag_rounds);
                }
                lag_pending = true;
                lag_seq     = seq_id;
                lag_anchor  = dp.id_last;
                lag_pos0    = dp.pos0;
            }
            return;
        }

        inject_kept_drafting(dparams);
        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<bool>    sampled    (n_seq,  false);

        block_state.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                continue;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id] = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f && std::isfinite(dp.temp);
            if (sampled[seq_id] && draw_seed[seq_id] != dp.seed) {
                draw_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = whole_block ? block_size : n_draft + (sample_from_anchor ? 0 : 1);

            // all blocks share one decode: a block that does not fit in the draft context fails every sequence's draft
            if ((uint64_t) dp.pos0 + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, !has_markov_context);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = std::min(n_block[seq_id], params.n_max + (sample_from_anchor ? 0 : 1));

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // bonus-anchor drafts read the mask positions only, like DFlash
            const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;

            if (sampled[seq_id]) {
                // the tokens the graph drew, and the distribution q each one was drawn from
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    const int32_t n_cand = (int32_t) row[1];

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(n_cand);
                    for (int32_t k = 0; k < n_cand; ++k) {
                        const float p = row[2 + n_cand + k];
                        q.push_back({ (llama_token) row[2 + k], std::log(p), p });
                    }
                    result.push_back((llama_token) row[0]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    dp.result_q->clear();
                }
                continue;
            } else if (has_markov_context) {
                // greedy drafts: the tokens the graph drew (argmax), read from h_nextn
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    result.push_back((llama_token) draws[(size_t) (beg + i) * n_embd_dec]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }
                continue;
            }

            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                    break;
                }

                common_sampler_sample(smpl, ctx_dft, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
                spec_conf_push_fork(seq_id, cur_p->data[0].p);   // fork: the draft's confidence of this token (common_speculative_last_conf_fork)
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        inject_kept_drafting(dparams);
        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

            // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
            const bool sample = params.probabilistic && dp.result_q;

            // greedy keeps temperature 1, sampling uses the target's
            const float temp = sample ? dp.temp : 1.0f;

            if (sample && dflash2_seed[seq_id] != dp.seed) {
                dflash2_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            std::vector<float>   probs;
            std::vector<int32_t> sorted_idx;

            int32_t predecessor = 0;
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = selector_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f || sample) {
                    // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                    probs.resize(top_k);
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                        sum += probs[k];
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] /= sum;
                    }
                }
                if (sample) {
                    // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
                    sorted_idx.resize(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        sorted_idx[k] = k;
                    }
                    std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                    // a round-off overshoot keeps the argmax, which has q > 0
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                    for (const int32_t k : sorted_idx) {
                        u -= probs[k];
                        if (u < 0.0) {
                            predecessor = k;
                            break;
                        }
                    }

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        q.push_back({ (llama_token) row[k], scores[k], probs[k] });
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = batch_inject.tokens[i].pos[0];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

public:
    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        inject_kept_drafting(dparams);
        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

            int32_t predecessor = 0;
            for (int32_t i = 1; i < params.n_max + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

uint32_t llama_n_outputs_max_per_seq_fork(const llama_context * ctx);   // src/llama-context.cpp (no header edit): the outputs a sequence may ask of one call
struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]
    // dev (--moe spec-log=1): the probability the draft gave each token of the round, logged with how many the target accepted ("mtp round: .."): the
    // data a window rule is judged on before it is built (job script window.py)
    std::vector<std::vector<float>> round_p;     // [n_seq][drafts of the round]
    bool round_log = false;

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // target h rows on the device (llama_set_embeddings_nextn_dev): the catch-up in process() reads row k - 1 of the last
    // target decode in place, and row n_batch_tgt + seq_id for the first token of seq_id, uploaded from pending_h
    // pending_h stays on the host: process() and accept() fetch it before the next target decode overwrites the rows
    bool    dev_rows    = false;
    int32_t n_batch_tgt = 0;   // fork: the first row the caller owns (row n_batch_tgt + seq_id); n_batch when the target keeps every row
    int32_t n_tail_rows = 0;   // fork: rows of a call the target keeps (n_keep_prompt + 1, llama-nextnrows-fork.h); 0: every row
    int32_t n_call_tgt  = 0;   // fork: tokens of the last target decode, for h_nextn_tail_row
    std::vector<int32_t> verify_row0; // [n_seq] device row of the first verify row, see verify_h_rows

    // fork, --moe draft-prompt-rows=N: a prompt pass runs no draft; its last N rows (token k with the
    // target's h of row k - 1) wait here and go into the draft when the answer starts (begin). The draft then runs no prompt-size graph and takes no
    // pool memory or time while the prompt runs; it attends to those N rows of the prompt only. 0 (default): every prompt row goes into the draft.
    int32_t n_keep_prompt = 0;
    struct kept_row { llama_token id; llama_pos pos; std::vector<float> h; };
    std::vector<std::vector<kept_row>> kept_rows;
    std::vector<char>      mtp_answering;   // the answer of seq has started (begin), its steps go into the draft at once
    std::vector<llama_pos> mtp_answer_pos0;
    spec_cum_fork cum;                              // fork: the drafts a round offers follow their chance and the round's measured time (spec-cum-fork.h)
    std::vector<std::vector<float>> cum_probs;      // [n_seq] the probabilities of the drafts offered this round
    int64_t cum_t_us = 0;                           // the last draft() call (a round = one call to the next), 0: none in this answer
    int     cum_k    = 0;                           // drafts that call offered
    bool fuse_catchup = false;   // fork: an answer step keeps its rows too; draft() decodes them in the call of its first step
    int64_t kept_passes = 0, kept_rows_seen = 0;
    // fork (--moe mtp-fold=1): the target's own graph runs the MTP layer and picks the draft; the draft context is not called
    bool fold = false;

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_nextn(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_nextn(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // fork: ctx_other also lends a draft the target's embeddings and head, so it alone does not say the KV is shared. Taken as shared, the
        // Qwen3.8 MTP draft skipped the prompt catch-up (its layer saw none of the prompt) and put every draft step at one position (the second step
        // failed: 'inconsistent sequence positions', 1143 times in one 2k-token run; acceptance 0.50-0.57)
        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt && llama_kv_shared_fork(ctx_dft);
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        fold = llama_mtp_fold_on_fork(llama_get_model(ctx_tgt)) && n_seq == 1;
        if (fold) {
            chain_heads = false;
            this->params.n_max = 1;
            LOG_WRN("%s: MTP draft: folded into the target's graph (--moe mtp-fold=1): one draft a round, the draft context is not called\n", __func__);
        } else {
            llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
            llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);
        }

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        // fork: the default cap (3) became the bell's room: a verify call of depth + 1 tokens rings each layer once up to
        // llama_bell_max_tok_fork tokens (Qwen3.8 10 picks: 6, depth 5); the server's depth tuner measures which depth is fastest within it.
        // shortcut: an explicit --spec-draft-n-max equal to the default counts as unset.
        if (!chain_heads && !fold) {
            // and within the outputs the target context was created for (spec_depth_cap_fork): the server sizes them for the deepest bell
            // (common_speculative_n_max), another caller may not have
            const int32_t cap = spec_depth_cap_fork(this->params.n_max, this->params.n_max == common_params_speculative_draft{}.n_max,
                    llama_bell_max_tok_fork(ctx_tgt), (int32_t) llama_n_outputs_max_per_seq_fork(ctx_tgt));
            if (cap != this->params.n_max) {
                LOG_INF("%s: MTP draft: depth up to %d (was %d: the verify call's room in the target's bell and the outputs the target has; the server picks within it)\n",
                        __func__, cap, this->params.n_max);
                this->params.n_max = cap;
            }
        }
        this->n_max = this->params.n_max;

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));
        round_p.assign(n_seq, {});
        if (const char * o = llama_moe_get_opt("spec-log")) { round_log = std::atoi(o) > 0; }

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        verify_row0.assign(n_seq, -1);

        // fork: a prompt pass keeps its last rows and runs no draft, by default (Qwen3.8 12k one 3090, same session: the full catch-up
        // 1834/2123 i/s 54.9/57.8 o/s, accepted 78.5/76.1%; the last 512 rows 1929/2224 i/s 55.8/60.2 o/s, 82.0/69.3%). The rows kept: the draft's own
        // catch-up pass (its n_ubatch, the pass its compute area is sized for), so they go into the draft in one call. --moe draft-prompt-rows=N forces N
        // (0: the full catch-up, the test arm). Not for shared memory or several sequences: those keep the full catch-up. Chained heads read the kept rows once a head
        // (MiMo V2.6 Flash: its three heads each read all 2905 rows of the prompt, 280 ms of a 3700 ms prompt)
        {
            const char * o   = llama_moe_get_opt("draft-prompt-rows");
            const bool   can = !is_mem_shared && n_seq == 1 && !fold;
            const int32_t want = o ? std::atoi(o) : (int32_t) llama_n_ubatch(ctx_dft);
            if (o && want > 0 && !can) {
                LOG_WRN("%s: --moe draft-prompt-rows is for one sequence and an MTP draft with its own KV: not used here\n", __func__);
            }
            if (can && want > 0) {
                n_keep_prompt = std::min<int32_t>(want, (int32_t) llama_n_batch(ctx_dft));
                kept_rows.assign(n_seq, {});
                mtp_answering.assign(n_seq, 0);
                mtp_answer_pos0.assign(n_seq, 0);
                llama_draft_lend_ok_fork(true);
                LOG_INF("%s: MTP draft: a prompt pass runs no draft and keeps its last %d rows (%s), they go into the draft when the answer starts\n",
                        __func__, n_keep_prompt, o ? "--moe draft-prompt-rows" : "the draft's catch-up pass, n_ubatch");
            }
        }
        // shared memory and chained heads keep the host rows
        if (!is_mem_shared && !chain_heads && !fold) {
            n_tail_rows = n_keep_prompt > 0 ? n_keep_prompt + 1 : 0;   // + 1: the kept token k pairs with row k - 1
            const int64_t base = llama_set_embeddings_nextn_tail_fork(ctx_tgt, n_tail_rows);
            dev_rows = base >= 0 && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
                n_tail_rows = 0;
            } else {
                n_batch_tgt = (int32_t) base;
                LOG_INF("%s: MTP draft: the target keeps %s of each call on the device (%d rows with its own)\n", __func__,
                        n_tail_rows > 0 ? "the last rows" : "every row", n_batch_tgt + (int32_t) n_seq);
            }
        }
        SPC_TRC("- target h rows on the device: %s\n", dev_rows ? "yes" : "no");
    }

    ~common_speculative_impl_draft_mtp() override {
        llama_draft_lend_ok_fork(false);
        auto * ctx_dft = this->params.ctx_dft;
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        if (cum_t_us > 0) {
            std::string ts, rs;
            for (int k = 0; k < spec_cum_fork::N_T; ++k) {
                if (cum.t[k] > 0.0) { ts += string_format(" %d: %.1f", k, cum.t[k]); }
            }
            for (int b = 0; b < spec_cum_fork::N_BIN; ++b) { rs += string_format(" %.2f", (double) (cum.acc[b] / cum.n[b])); }
            LOG_INF("%s: MTP draft length rule: ms of a round by drafts offered:%s; acceptance by probability bin:%s\n", __func__, ts.c_str(), rs.c_str());
        }
        cum_t_us = 0;   // the prompt is not a round

        if (fold) { return; }
        rest_catch_up();   // the last rows of a prompt may be few enough to have been kept
        auto * ctx_dft = this->params.ctx_dft;
        if (n_keep_prompt > 0 && seq_id < (llama_seq_id) kept_rows.size()) {
            mtp_answering[seq_id]   = 1;
            mtp_answer_pos0[seq_id] = N;
            if (!inject_kept_rows(seq_id, N)) {
                SPC_WRN("%s", "the kept prompt rows could not go into the draft: drafts may degrade\n");
            }
            llama_draft_area_shrink_fork(ctx_dft);   // the answer starts: what the inject grew goes back to the experts
            return;   // the draft holds the prompt's last rows only (by design, no pos_max check)
        }
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
        llama_draft_area_shrink_fork(ctx_dft);   // fork: the answer starts: the prompt catch-up's growth goes back to the experts
    }

    // fork, --moe draft-prompt-rows: a prompt pass keeps its last rows and runs no draft (an answer step and vision rows take the old path)
    bool keep_prompt_rows(const common_batch & batch_in) {
        if (n_keep_prompt <= 0 || i_batch_beg[0] < 0) {
            return false;
        }
        const int32_t   beg    = i_batch_beg[0];
        const int32_t   end    = i_batch_end[0];
        const int32_t   n_rows = end - beg + 1;
        const llama_pos p0     = batch_in.tokens[beg].pos[0];
        if (spec_answer_step_fork(mtp_answering[0], p0, mtp_answer_pos0[0], n_rows, this->n_max, this->n_round)) {
            return false;
        }
        for (int32_t k = beg; k <= end; ++k) {
            if (batch_in.tokens[k].id == LLAMA_TOKEN_NULL) {
                return false;
            }
        }
        mtp_answering[0] = 0;
        auto & kp = kept_rows[0];
        kp.erase(std::remove_if(kp.begin(), kp.end(), [&](const kept_row & r) { return r.pos >= p0; }), kp.end());   // a request or branch that is gone
        const int32_t k0 = std::max(beg, end + 1 - n_keep_prompt);
        const int32_t r0 = std::max(beg, k0 - 1);   // the target rows these need: r0 .. end - 1 (row beg pairs with pending_h)
        const int32_t nr = end - r0;
        std::vector<float> h((size_t) std::max(0, nr) * n_embd);
        if (nr > 0) {
            if (dev_rows) {
                if (!llama_get_embeddings_nextn_rows(this->params.ctx_tgt, h_nextn_tail_row(r0, n_call_tgt, n_tail_rows), nr, h.data())) {
                    return false;
                }
            } else {
                const float * ht = llama_get_embeddings_nextn(this->params.ctx_tgt);
                if (!ht) {
                    return false;
                }
                std::memcpy(h.data(), ht + (size_t) r0 * n_embd, h.size() * sizeof(float));
            }
        }
        for (int32_t k = k0; k <= end; ++k) {
            kept_row r;
            r.id  = batch_in.tokens[k].id;
            r.pos = batch_in.tokens[k].pos[0];
            const float * src = k == beg ? pending_h[0].data() : h.data() + (size_t) (k - 1 - r0) * n_embd;
            r.h.assign(src, src + n_embd);
            kp.push_back(std::move(r));
        }
        if ((int32_t) kp.size() > n_keep_prompt) {
            kp.erase(kp.begin(), kp.end() - n_keep_prompt);
        }
        kept_passes++;
        kept_rows_seen += n_rows;
        return true;
    }

    // fork: the draft rests while several users answer (common/spec-rest-fork.h)
    spec_rest_fork rest_rows;
    bool resting = false;

    void rest(bool on) override {
        resting = on && !is_mem_shared && !fold && n_keep_prompt <= 0;
        if (resting) { rest_rows.most = std::min(llama_n_ubatch(this->params.ctx_dft), llama_n_batch(this->params.ctx_dft)); }
        else         { rest_catch_up(); }
    }
    void rest_catch_up() {
        if (!rest_rows.any()) { return; }
        auto * ctx_dft = this->params.ctx_dft;
        const bool ok = rest_rows.out([&](size_t seq_id, const std::deque<spec_rest_fork::row> & rows, bool empty_first) {
            if (empty_first) { llama_memory_seq_rm(llama_get_memory(ctx_dft), (llama_seq_id) seq_id, -1, -1); }
            return rows.empty() || inject_rows((llama_seq_id) seq_id, rows);
        });
        if (!ok) { SPC_WRN("%s", "the rows kept while the draft rested could not go into it: drafts may degrade\n"); }
        llama_draft_area_shrink_fork(ctx_dft);   // what the call grew goes back to the experts
    }
    // an answer round's rows, kept. false: not kept, the caller runs the draft on them (what was kept before is in it by then)
    bool rest_keep(const common_batch & batch_in) {
        if (!resting) { return false; }
        bool ok = true;
        for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) { ok = ok && i_batch_end[s] - i_batch_beg[s] <= std::max(this->n_max, this->n_round); }   // more: a prompt
        for (int32_t k = 0; ok && k < batch_in.size(); ++k) { ok = batch_in.tokens[k].id != LLAMA_TOKEN_NULL; }
        std::vector<float> h;
        for (llama_seq_id s = 0; ok && s < (llama_seq_id) n_seq; ++s) {   // row k of a user pairs with the target's row k - 1, the first with the round before
            const int32_t beg = i_batch_beg[s], n = beg < 0 ? -1 : i_batch_end[s] - beg;
            if (n < 0) { continue; }
            h.resize((size_t) n * n_embd);
            if (n > 0 && dev_rows) {
                ok = llama_get_embeddings_nextn_rows(this->params.ctx_tgt, h_nextn_tail_row(beg, n_call_tgt, n_tail_rows), n, h.data());
            } else if (n > 0) {
                const float * ht = llama_get_embeddings_nextn(this->params.ctx_tgt);
                ok = ht != nullptr;
                if (ok) { std::memcpy(h.data(), ht + (size_t) beg * n_embd, h.size() * sizeof(float)); }
            }
            rest_rows.from(s, batch_in.tokens[beg].pos[0]);
            for (int32_t k = 0; ok && k <= n; ++k) {
                rest_rows.add(s, batch_in.tokens[beg + k].id, batch_in.tokens[beg + k].pos[0], k == 0 ? pending_h[s].data() : h.data() + (size_t) (k - 1) * n_embd, n_embd);
            }
        }
        if (!ok) {   // the draft reads this call itself, after what waits
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) { if (i_batch_beg[s] >= 0) { rest_rows.from(s, batch_in.tokens[i_batch_beg[s]].pos[0]); } }
            rest_catch_up();
        }
        return ok;
    }

    // the answer starts: the kept rows go into the draft's KV in one call
    bool inject_kept_rows(llama_seq_id seq_id, int32_t n_prompt) {
        auto & kp = kept_rows[seq_id];
        LOG_INF("%s: prompt of %d tokens: %lld passes (%lld rows) ran no draft; its last %zu rows go into the draft now\n", __func__, n_prompt,
                (long long) kept_passes, (long long) kept_rows_seen, kp.size());
        kept_passes = kept_rows_seen = 0;
        if (kp.empty()) {
            return true;
        }
        const bool ok = inject_rows(seq_id, kp);
        kp.clear();
        return ok;
    }
    template <class rows> bool inject_rows(llama_seq_id seq_id, const rows & kp) {
        auto * ctx_dft = this->params.ctx_dft;
        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, kp.front().pos, -1);
        batch.clear();
        for (const auto & r : kp) {
            const int32_t idx = batch.add(r.id, r.pos, seq_id, false);
            batch.set_embd_state(idx, { r.h.data(), 1, (size_t) n_embd });
        }
        int32_t rc = 0;
        for (int head = 0; rc == 0 && head < (chain_heads ? n_mtp_layers : 1); ++head) {
            if (chain_heads) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, kp.front().pos, -1);
                llama_set_nextn_layer_offset(ctx_dft, head);
            }
            rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        }
        if (chain_heads) { llama_set_nextn_layer_offset(ctx_dft, 0); }
        return rc == 0;
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();
        n_call_tgt = n_tokens;   // fork: the target's rows of this call (h_nextn_tail_row)
        if (fold) { return true; }

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared && !rest_keep(batch_in) && !keep_prompt_rows(batch_in)) {
            batch.clear();

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            if (dev_rows) {
                GGML_ASSERT((n_tail_rows > 0 || n_tokens <= n_batch_tgt) && "the target batch exceeds the h_nextn device buffer");
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt + seq_id, 1, pending_h[seq_id].data());
                    }
                }
            }

            const float * h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);

            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;

                // vision tokens carry an embedding instead of an id
                int32_t idx;
                if (t.id != LLAMA_TOKEN_NULL) {
                    idx = batch.add(t.id, t.pos[0], seq_id, false);
                } else if (t.source) {
                    idx = batch.add_embd(*t.source, t.source_row, t.embd.n_embd, t.pos.data(), seq_id, false);
                } else {
                    idx = batch.add_embd(t.embd, t.pos.data(), seq_id, false);
                }

                if (dev_rows) {
                    // fork: with the tail kept, a row before it is gone (a vision prompt pass bigger than the tail): that token pairs with row k - 1 of
                    // the spare row, the draft's KV gets a worse row there; it is the prompt's head, the answer drafts from the tail
                    batch.set_embd_state_row(idx, k == i_batch_beg[seq_id] ? n_batch_tgt + seq_id : (int32_t) h_nextn_tail_row(k - 1, n_call_tgt, n_tail_rows));
                    continue;
                }

                const float * h_row = k == i_batch_beg[seq_id]
                    ? pending_h[seq_id].data()
                    : h_tgt + (size_t) (k - 1) * n_embd;

                batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });
            const int32_t h_rows = is_mem_shared && !all_rows_output ? 1 : n_rows;
            const int32_t h_offset = is_mem_shared && !all_rows_output ? i_batch_end[seq_id] : i_batch_beg[seq_id];

            verify_h_rows[seq_id] = h_rows;

            if (dev_rows) {
                // the rows stay on the device until the next target decode, only the pending row comes to the host
                verify_row0[seq_id] = (int32_t) h_nextn_tail_row(h_offset, n_call_tgt, n_tail_rows);   // fork: a verify call fits the tail: its rows stay in order
                llama_get_embeddings_nextn_rows(ctx_tgt, verify_row0[seq_id] + h_rows - 1, 1, pending_h[seq_id].data());
                continue;
            }

            verify_h[seq_id].resize((size_t) h_rows * n_embd);

            for (int32_t i = 0; i < h_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        if (fold) {   // id_last was sampled from the target's row at pos0 - 1: that row's graph drafted the token behind its own pick
            auto & dp = dparams[0];
            if (dp.drafting) {
                dp.result_q = nullptr;
                const llama_token d = llama_mtp_fold_draft_fork(params.ctx_tgt, dp.pos0 - 1, dp.id_last);
                if (d >= 0) { dp.result->push_back(d); }
            }
            return;
        }

        // rows kept as a prompt's although the answer went on: into the draft now, else its KV has a hole and every call fails until the next answer
        for (llama_seq_id seq_id = 0; n_keep_prompt > 0 && seq_id < (llama_seq_id) std::min<size_t>(n_seq, kept_rows.size()); ++seq_id) {
            auto & kp = kept_rows[seq_id];
            const llama_pos pos0 = dparams[seq_id].pos0;
            if (!dparams[seq_id].drafting || kp.empty()) { continue; }
            kp.erase(std::remove_if(kp.begin(), kp.end(), [&](const kept_row & r) { return r.pos >= pos0; }), kp.end());   // drafts the target refused
            SPC_WRN("%zu rows of the answer were kept as a prompt's: they go into the draft now\n", kp.size());
            mtp_answering[seq_id]   = 1;
            mtp_answer_pos0[seq_id] = pos0;
            (void) inject_kept_rows(seq_id, pos0);
        }

        batch.clear();

        // fork: the round that ends here, timed by the drafts it offered (one sequence: rounds of several overlap)
        if (n_seq == 1) {
            const int64_t now = ggml_time_us();
            if (cum_t_us > 0) {
                cum.observe_round(cum_k, (now - cum_t_us) / 1000.0);
            }
            cum_t_us = now;
            cum_k    = 0;
        }
        cum_probs.resize(n_seq);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            round_p[seq_id].clear();
            cum_probs[seq_id].clear();
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }
                // fork: and only a draft that raises the expected tokens per ms of the round (the first too: a weak one costs the verify call a row).
                // LLAMA_SPEC_CUM=0 (A/B of mtp_cum_window): every draft above p_min is offered up to the depth, as before
                // default off: measured on Qwen3.8 MTP, on loses (pf12k 59-62 vs 67-70 o/s, tetrisc 39-52 vs 92-110); LLAMA_SPEC_CUM=1 turns it on
                static const bool cum_on = [] { const char * e = getenv("LLAMA_SPEC_CUM"); return e && atoi(e) != 0; }();
                if (cum_on) {
                    auto & pr = cum_probs[seq_id];
                    double E = 1.0, ch = 1.0;
                    for (float q : pr) {
                        ch *= cum.rate(q);
                        E  += ch;
                    }
                    if (!cum.offer((int) pr.size(), E, ch * cum.rate(cur_p->data[0].p))) {
                        drafting[seq_id] = false;
                        n_drafting--;
                        continue;
                    }
                    pr.push_back(cur_p->data[0].p);
                    cum_k = (int) pr.size();
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);
                spec_conf_push_fork(seq_id, cur_p->data[0].p);   // fork: the draft's confidence of this token (common_speculative_last_conf_fork)
                if (round_log) { round_p[seq_id].push_back(cur_p->data[0].p); }

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                // fork: the round's own cap too (dp.n_max: the depth the server asked for this round). Only the configured maximum stopped the chain: at depth 1
                // it decoded draft steps up to that maximum (or until a weak one) and the caller cut them off again ("truncating draft"). CUPTI trace,
                // Qwen3.8 Flash Next, depth 1: two draft decodes with a vocabulary-wide head a round where one is read
                if (params.n_max <= (int) result.size() || (dp.n_max > 0 && dp.n_max <= (int) result.size()) || (dp.n_max_model >= 0 && dp.n_max_model <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (round_log && !round_p[seq_id].empty()) {
            std::string ps;
            for (float v : round_p[seq_id]) { ps += string_format(" %.3f", v); }
            LOG_INF("mtp round: accepted %d of %zu:%s\n", (int) n_accepted, round_p[seq_id].size(), ps.c_str());
            round_p[seq_id].clear();
        }
        if (seq_id < (llama_seq_id) cum_probs.size()) {
            auto & pr = cum_probs[seq_id];
            if (!is_other && !pr.empty()) {
                cum.observe(pr.data(), pr.size(), n_accepted);
            }
            pr.clear();
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        rest_rows.refused(seq_id, n_rows - 1 - i_h);
        if (dev_rows) {
            // process() already fetched the last row
            if (i_h != n_rows - 1) {
                llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id] + i_h, 1, pending_h[seq_id].data());
            }
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

// fork: tokens the last lookup proposal of a sequence agreed with the text's end (0: the drafter does not say). The server sizes the verify window by it
static std::vector<int> g_spec_match_fork;
// fork: the draft's own top-1 probability of each token of the last model draft of a sequence (empty: a lookup proposal or a drafter that does not say).
// The server's window tuner learns how often a draft of each confidence holds, and cuts each round's window by it (spec_window_fork::conf)
static std::vector<std::vector<float>> g_spec_conf_fork;
static void spec_conf_push_fork(llama_seq_id s, float p) { if (s >= 0) { if ((size_t) s >= g_spec_conf_fork.size()) { g_spec_conf_fork.resize(s + 1); } g_spec_conf_fork[s].push_back(p); } }
void spec_conf_clear_fork(llama_seq_id s) { if (s >= 0 && (size_t) s < g_spec_conf_fork.size()) { g_spec_conf_fork[s].clear(); } }
const std::vector<float> & common_speculative_last_conf_fork(llama_seq_id s) { static const std::vector<float> none; return s >= 0 && (size_t) s < g_spec_conf_fork.size() ? g_spec_conf_fork[s] : none; }
int common_speculative_last_match_fork(llama_seq_id seq_id) {
    return seq_id >= 0 && (size_t) seq_id < g_spec_match_fork.size() ? g_spec_match_fork[seq_id] : 0;
}

// fork: the server's choice between a lookup proposal and the model draft that comes after it (spec_keep_lookup_fork, common/spec-depth-fork.h).
// Not set: the first source with a proposal ends the round's drafting, as before
static bool (*g_spec_keep_fork)(void * ud, llama_seq_id seq_id, int n_prop, int match) = nullptr;
static void * g_spec_keep_ud = nullptr;
void common_speculative_set_keep_fork(bool (*f)(void *, llama_seq_id, int, int), void * ud) { g_spec_keep_fork = f; g_spec_keep_ud = ud; }
// fork: the lookup gate (common/spec-trigram-fork.h): a lookup proposal is dropped while the slot's monitor says the lookup would not pay; the next
// source (the model draft) drafts instead. nullptr: every lookup proposal goes on
static bool (*g_spec_lookup_gate_fork)(void * ud, llama_seq_id seq_id) = nullptr;
static void * g_spec_lookup_gate_ud = nullptr;
void common_speculative_set_lookup_gate_fork(bool (*f)(void *, llama_seq_id), void * ud) { g_spec_lookup_gate_fork = f; g_spec_lookup_gate_ud = ud; }
bool common_speculative_is_lookup_fork(common_speculative_type t) {
    return t == COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE || t == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K || t == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V ||
           t == COMMON_SPECULATIVE_TYPE_NGRAM_MOD || t == COMMON_SPECULATIVE_TYPE_NGRAM_CACHE;
}

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // fork: --moe spec-nprev=1: the proposal comes from the longest earlier copy of the text's end (common/spec-nprev-fork.h), n_match its shortest
    // match, in place of the n-gram map
    const bool longest = [] { const char * o = llama_moe_get_opt("spec-nprev"); return o && std::atoi(o) > 0; }();
    // --moe spec-nprev=2: every copy found votes for what followed it, weighed by the acceptance its match length earned (spec_nprev_fork::vote)
    const bool vote = [] { const char * o = llama_moe_get_opt("spec-nprev"); return o && std::atoi(o) >= 2; }();
    std::vector<spec_nprev_fork> lookup;
    std::string copy_file;      // --moe spec-copy-file
    uint64_t    vocab_hash = 0;
    spec_nprev_fork past, past_older;   // what earlier requests of every slot had and the current ones do not (--moe spec-copy-past=0: off, each slot reads its own text only)

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
        lookup.resize(n_seq);
        for (auto & x : lookup) { x.configure(this->params.n_match, 64); x.vote = vote; }
        const char * op = llama_moe_get_opt("spec-copy-past");
        if (longest && !(op && std::atoi(op) == 0)) {
            past.configure(this->params.n_match, 64);
            past_older.configure(this->params.n_match, 64);
            past.older = &past_older;
            for (auto & x : lookup) {
                x.past = &past;
                x.others.push_back(&past);
                x.others.push_back(&past_older);
                for (auto & y : lookup) { if (&y != &x) { x.others.push_back(&y); } }
            }
        }
        // --moe spec-copy-file=PATH: that store lives on over a restart (4 bytes a token). Off unless named: it writes the users' prompts and answers to disk
        if (const char * f = llama_moe_get_opt("spec-copy-file"); f && *f && past.older && params.draft.ctx_tgt) {
            const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(params.draft.ctx_tgt));
            copy_file  = f;
            vocab_hash = 1469598103934665603ull;
            for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); ++i) {
                for (const char * c = llama_vocab_get_text(vocab, i); c && *c; ++c) { vocab_hash = (vocab_hash ^ (uint8_t) *c) * 1099511628211ull; }
                vocab_hash = (vocab_hash ^ 0xff) * 1099511628211ull;
            }
            const int64_t t0 = ggml_time_us();
            const int64_t n  = spec_nprev_load_fork(copy_file, vocab_hash, llama_vocab_n_tokens(vocab), past);
            if (n < 0) {
                SPC_WRN("ngram-mod: %s is not a copy store of this model's tokenizer or is damaged: left as it is, nothing is saved\n", copy_file.c_str());
                copy_file.clear();
            } else {
                SPC_WRN("ngram-mod: %lld tokens of earlier requests read from %s in %.1f ms\n", (long long) n, copy_file.c_str(), (ggml_time_us() - t0) / 1e3);
            }
        }
        if (g_spec_match_fork.size() < n_seq) { g_spec_match_fork.resize(n_seq, 0); }
        if (longest) { SPC_WRN("ngram-mod: proposals from the longest earlier copy of the text's end (match of %d tokens or more)\n", lookup.empty() ? 0 : lookup[0].min_match); }
    }

    ~common_speculative_impl_ngram_mod() override {
        if (copy_file.empty()) { return; }
        for (const auto & x : lookup) { if (!x.hist.empty()) { past.add(x.hist.data(), x.hist.size()); } }   // the texts still open go in too, what is known once
        const int64_t n = spec_nprev_save_fork(copy_file, vocab_hash, { &past_older.hist, &past.hist });   // oldest first
        if (n < 0) { SPC_WRN("ngram-mod: could not write %s\n", copy_file.c_str()); }
        else       { SPC_WRN("ngram-mod: %lld tokens of earlier requests saved to %s\n", (long long) n, copy_file.c_str()); }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        if (longest) {
            lookup[seq_id].sync(prompt.data(), prompt.size());
            return;
        }

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;
        g_spec_match_fork[seq_id] = 0;

        if (longest) {
            auto & x = lookup[seq_id];
            x.sync(prompt.data(), prompt.size());
            int match = 0;
            result.resize(std::max(0, (int) params.n_max));
            const int k = x.propose(dparams.id_last, (int) result.size(), result.data(), &match);
            result.resize(k < params.n_min ? 0 : k);
            if (!result.empty()) { g_spec_match_fork[seq_id] = match; }
            sinfo.n_draft_last = result.size();
            return;
        }

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }
        if (longest) {   // fork: the nprev index is the text itself, nothing to reset; the vote learns its trust from the verify
            lookup[seq_id].observe((int) sinfos[seq_id].n_draft_last, n_accepted);
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;

    llama_context * ctx_tgt = nullptr, * ctx_dft = nullptr;   // fork: for spec_prompt_timer_fork
    bool rest = false;   // fork: no model draft this round, copies only (common_speculative_rest_fork)
};

// fork: off: the model drafts make no draft until this says otherwise. keep: nor do they follow the target every round
void common_speculative_rest_fork(common_speculative * spec, bool off, bool keep) {
    spec->rest = off;
    for (auto & impl : spec->impls) { impl->rest(off && keep); }
}
// what a resting draft has not read yet goes into it now: before a user's text is saved, copied, shifted or cut
void common_speculative_catch_up_fork(common_speculative * spec) {
    for (auto & impl : spec->impls) { impl->rest(false); }
}
// this user's round holds rows nobody drafted (common/spec-pad-fork.h): no drafter is told how they held
void common_speculative_filled_fork(common_speculative * spec, llama_seq_id seq_id) { spec->impl_last[seq_id] = nullptr; }

// fork: a request ended: the copier takes the whole text. It reads the text only when asked for a proposal, so what was written while copying rested was
// never kept: the same answer again had 99 of its 480 tokens to copy from, 19.8 o/s against 45.5 (DeepSeek V4.1)
void common_speculative_remember_fork(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & text) {
    for (auto & impl : spec->impls) {
        if (auto * m = dynamic_cast<common_speculative_impl_ngram_mod *>(impl.get()); m && m->longest) { m->lookup[seq_id].sync(text.data(), text.size()); }
    }
}

// fork: 0 no lookup drafter, 1 only lookup drafters, 2 lookup and model drafters (the server's lookup gate: with lookups only, a closed gate skips the round's drafting)
int common_speculative_lookup_kind_fork(const common_speculative * spec) {
    if (!spec) { return 0; }
    int n_look = 0;
    for (const auto & impl : spec->impls) { n_look += common_speculative_is_lookup_fork(impl->type); }
    return n_look == 0 ? 0 : n_look == (int) spec->impls.size() ? 1 : 2;
}

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLY:     return "draft-dfly";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch == "hy_v4_next_dfly") {
        return { COMMON_SPECULATIVE_TYPE_DRAFT_DFLY };
    }

    if (arch != "dflash") {
        if (!common_spec_mtp_arch_runs_fork(arch.c_str())) { return {}; }   // fork: MTP layers the engine cannot run are no draft (spec-mtp-fork.h)
        // fork: a gguf without <arch>.block_count (an mmproj beside the model: arch clip) has no MTP head; reading key -1 aborted the server at start
        const int64_t bc_id = gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str());
        if (bc_id < 0 || gguf_get_kv_type(gguf_ctx.get(), bc_id) != GGUF_TYPE_UINT32) {
            return {};
        }
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), bc_id);

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }
        const int64_t nx_id = gguf_find_key(gguf_ctx.get(), (arch + ".nextn_predict_layers").c_str());   // fork: Gemma 4's assistant has no eh_proj
        if (nx_id >= 0 && gguf_get_kv_type(gguf_ctx.get(), nx_id) == GGUF_TYPE_UINT32 && spec_auto_all_mtp(block_count, gguf_get_val_u32(gguf_ctx.get(), nx_id))) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

// fork: the cap of an MTP head before the target exists: the configured one, or the most any bell takes when nobody set it
static int32_t spec_mtp_n_max_sized(const common_params_speculative_draft & dft) {
    return spec_depth_cap_fork(std::max(0, dft.n_max), dft.n_max == common_params_speculative_draft{}.n_max, llama_bell_max_tok_fork(nullptr), 0);
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
                // fork: an MTP head whose cap nobody set drafts as deep as the target's bell allows (common_speculative_impl_draft_mtp), which is known
                // only once the target exists: what is sized from this cap before (the target's outputs, the draft's call shape) takes the deepest bell
                n_max = std::max(n_max, spec_mtp_n_max_sized(spec->draft));
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLY:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

bool common_fit_made_ts_fork();   // common/common.cpp

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;
        // fork: a tensor split that fit made for the target is not the draft's: fit measured the draft at its own layout (all on CUDA0 for Inkling 2's
        // DSpark), the inherited 11/37 split put its 1.8 GiB KV on the card fit had filled (release build, 2 cards: cudaMalloc failed)
        if (common_fit_made_ts_fork()) {
            std::fill(std::begin(result.tensor_split), std::end(result.tensor_split), 0.0f);
        }
        // the mapped K/V file is for the target model (and its MTP head)
        result.kv_offload_dir.clear();

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.n_moe_cache_slots = 0; // the expert cache belongs to the target context
    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;
    result.moe_cache_fit  = false;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

// fork: the largest call the draft makes while answering; the draft's area in the target's pool is sized for it (src/llama-context.cpp draft_area_fork)
void llama_draft_decode_shape_fork(const llama_model * model, uint32_t n_tok, uint32_t n_out);   // src/llama-context.cpp (no header edit)
static void common_speculative_decode_shape(const llama_model * model_dft, const common_params & params, const llama_context_params & cparams, bool block_draft) {
    const bool mtp = std::find(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    const uint32_t n_max = (uint32_t) std::max(1, mtp ? spec_mtp_n_max_sized(params.speculative.draft) : params.speculative.draft.n_max);
    uint32_t n_tok = n_max + 1;   // MTP: the catch-up after a verify (n_max + 1 rows); a draft step is 1 row
    char buf[32] = {};
    if (block_draft) {
        const int bs = llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0 ? std::atoi(buf) : 16;   // the impl's own default
        n_tok = std::max<uint32_t>(n_tok, (uint32_t) std::max(1, bs));   // a block draft decodes its whole block in one pass
    }
    if (llama_model_meta_val_str(model_dft, "dflash.hyper_connection.count", buf, sizeof(buf)) >= 0 && std::atoi(buf) > 0) {
        n_tok = std::max<uint32_t>(n_tok, (uint32_t) llama_model_n_swa(model_dft) + 64);   // DSV4 prompt ring: its window and a block when the answer starts
    }
    n_tok *= (uint32_t) std::max(1, params.n_parallel);
    llama_draft_decode_shape_fork(model_dft, n_tok, std::max<uint32_t>(1, cparams.n_outputs_max));
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        std::string arch;
        {
            gguf_context_ptr g(gguf_init_from_file(model_path.c_str(), { /* .no_alloc = */ true, /* .ctx = */ nullptr }));
            const int64_t id = g ? gguf_find_key(g.get(), "general.architecture") : -1;
            if (id >= 0 && gguf_get_kv_type(g.get(), id) == GGUF_TYPE_STRING) { arch = gguf_get_val_str(g.get(), id); }
        }
        const int nl = llama_model_n_layer(model_tgt);
        ggml_backend_dev_t one[2] = { nullptr, nullptr };   // read while the draft loads
        if (common_arch_shares_kv_fork(arch) && nl >= 2) {
            one[0] = (ggml_backend_dev_t) common_draft_card_fork(arch, !params.speculative.draft.devices.empty(), llama_model_n_devices(model_tgt),
                                                                llama_model_layer_dev_fork(model_tgt, nl - 2), llama_model_layer_dev_fork(model_tgt, nl - 1));
        }
        if (one[0] && ggml_backend_dev_type(one[0]) != GGML_BACKEND_DEVICE_TYPE_CPU && mparams.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
            mparams.devices      = one;
            mparams.tensor_split = nullptr;
            LOG_INF("%s: the draft reads the target's KV: all of it goes to %s, the card that holds those layers\n", __func__, ggml_backend_dev_name(one[0]));
        }

        llama_moe_set_opt("draft-loading", "1");   // no room on the card for the whole draft: its weights go to host memory first (src/llama-model.cpp)
        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        llama_moe_set_opt("draft-loading", "0");
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        const auto & types = params.speculative.types;
        const bool dfly = std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DFLY) != types.end();
        const bool dfly_model = arch == "hy_v4_next_dfly";
        if (dfly != dfly_model) {
            LOG_ERR("%s: draft-dfly and a hy_v4_next_dfly sidecar must be used together\n", __func__);
            return;
        }

        // the draft's compute buffer grows with ubatch x its vocab (logits, markov rows): with the target's ubatch (4096 on Inkling 2 Mini,
        // vocab 200k) it asked 6.3 GiB for a 0.5 GB draft and failed. Its ubatch: the largest power of two <= the target's whose vocab-wide
        // rows (8 bytes a vocab entry a token) stay within the draft's own weight size, at least 64 (a draft block batch); prompt features
        // go in chunks of n_ubatch (process()).
        {
            const uint32_t ub = common_speculative_draft_ubatch(model_dft, cparams.n_ubatch, /* catch_up_rows = */ true);
            if (ub < cparams.n_ubatch) {
                LOG_INF("%s: draft ubatch %u (target %u, draft weights %.0f MiB): %s\n", __func__, ub, cparams.n_ubatch, llama_model_size(model_dft) / 1048576.0,
                        ub != common_speculative_draft_ubatch(model_dft, cparams.n_ubatch)
                            ? "sized by its prompt catch-up rows, which make no logits"
                            : "sized by vocab-wide rows");
                cparams.n_ubatch = ub;
            }
        }

        {
            const bool block_draft = std::any_of(params.speculative.types.begin(), params.speculative.types.end(), [](common_speculative_type t) {
                return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH || t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
                       t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 || t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
            });
            common_speculative_decode_shape(model_dft, params, cparams, block_draft);
        }
        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create draft context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        common_speculative_decode_shape(model_tgt, params, cparams, false);
        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 14);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLY,     params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLY: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dfly>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                switch (llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft))) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    {   // fork: a round's batch is as long as the longest proposal of any of them
        int32_t n_round = 0;
        for (const auto & impl : impls) { n_round = std::max(n_round, impl->n_max); }
        for (auto & impl : impls) { impl->n_round = n_round; }
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
    });

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    result->ctx_tgt = params.draft.ctx_tgt;
    result->ctx_dft = params.draft.ctx_dft;
    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    const spec_prompt_timer_fork timer(spec->ctx_tgt, spec->ctx_dft, (int32_t) batch.size());
    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

// fork, --moe draft-overlap=1: the server starts a draft's side work right before the target's verify decode and joins it right after
void common_speculative_overlap_start_fork(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }
    for (auto & impl : spec->impls) {
        impl->overlap_start();
    }
}

void common_speculative_overlap_join_fork(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }
    for (auto & impl : spec->impls) {
        impl->overlap_join();
    }
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
        void spec_conf_clear_fork(llama_seq_id s);
        for (llama_seq_id s = 0; s < (llama_seq_id) dparams.size(); ++s) { if (dparams[s].drafting) { spec_conf_clear_fork(s); } }   // fork: this round's confidences only
    }

    for (auto & impl : spec->impls) {
        if (spec->rest && !common_speculative_is_lookup_fork(impl->type)) { continue; }
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // fork: a lookup proposal while the slot's lookup gate is off is dropped; the sequence stays drafting and the next source drafts
            if (dp.drafting && !result.empty() && g_spec_lookup_gate_fork && common_speculative_is_lookup_fork(impl->type) &&
                !g_spec_lookup_gate_fork(g_spec_lookup_gate_ud, seq_id)) {
                result.clear();
                if (dp.result_q) { dp.result_q->clear(); }
            }

            // fork: a lookup proposal with a model drafter after it is kept only when its window is expected to pay at least as well as the model's;
            // dropped, the sequence stays drafting and the next source drafts
            if (dp.drafting && !result.empty() && g_spec_keep_fork && impl.get() != spec->impls.back().get() && common_speculative_is_lookup_fork(impl->type) &&
                !g_spec_keep_fork(g_spec_keep_ud, seq_id, (int) result.size(), impl->type == COMMON_SPECULATIVE_TYPE_NGRAM_MOD ? common_speculative_last_match_fork(seq_id) : 0)) {
                result.clear();
                if (dp.result_q) { dp.result_q->clear(); }
            }

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;
                dp.drafted_by = (int32_t) impl->type;   // fork: which drafter (the server keeps a window policy per kind)

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(dp.n_max);
                        }
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        // fork: nobody drafted, the round was filled up to another user's length (common/spec-pad-fork.h): each drafter learns which row the answer goes on from
        for (auto & o : spec->impls) { o->accept(seq_id, n_accepted, true); }
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}
