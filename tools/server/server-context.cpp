#include "server-pictures-fork.h"
#include "../../ggml/src/ggml-evlog-fork.h"
#include "llama-fork.h"   // fork API
bool llama_mtp_fold_on_fork(const llama_model * model);   // fork: src/models/qwen4exp.cpp (the MTP layer folded into the target graph)
// ggml-backend.cpp: host memory asks the RAM pool first (bug-log 30); declared here, no header edit
extern "C" bool ggml_backend_host_ask_fork(size_t size);
LLAMA_API int llama_state_seq_can_part_fork(const llama_context * ctx);   // src/llama-context.cpp
extern "C" void ggml_pheap_lent_fork(bool on);
#include "server-call-fork.h"
#include "server-pause-fork.h"
#include "../mtmd/gen-music-text-fork.h"
#include "server-context.h"
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <atomic>
#include <thread>
#include "base64.hpp"
#include "server-chat.h"
#include "server-common.h"
#include "server-decision.h"
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-realtime.h"
#include "server-schema.h"
#include "server-slot-sched.h"
#include "server-stream.h"

#include "build-info.h"
#include "common.h"
#include "cpu-topo-fork.h"
#include "fit.h"
#include "llama.h"
#include "llama-fork-hooks.h"
#include "../../src/llama-kvtier-fork.h"     // --prefer (kvx_prefer_parse)
#include "../../src/llama-passplan-fork.h"   // ppx_cut_last: the checkpoint cut (pure, tests/test-pass-fork.cpp)
#include "../../src/llama-ext.h" // staging API: llama_get_embeddings_pool_span
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "spec-depth-fork.h"
#include "spec-pad-fork.h"
#include "spec-joint-fork.h"
void common_speculative_rest_fork(common_speculative * spec, bool off, bool keep);   // common/speculative.cpp
void common_speculative_catch_up_fork(common_speculative * spec);
void common_speculative_filled_fork(common_speculative * spec, llama_seq_id seq_id);
#include "spec-start-text-fork.h"
#include "spec-trigram-fork.h"
#include "spec-auto-fork.h"
#include "ctx-grow-fork.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "base64.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <set>
#include <cinttypes>
#include <deque>
#include <exception>
#include <memory>
#include <filesystem>
#include <random>
#include <utility>
#include <fstream>

extern "C" LLAMA_API const char * llama_var_get(const char * name);   // fork: src/llama-moestate-fork.cpp (no header edit)

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

// fork (common/speculative.cpp, no header edits): a draft's side work beside the target's verify decode (--moe draft-overlap)
void common_speculative_overlap_start_fork(common_speculative * spec);
void common_speculative_overlap_join_fork(common_speculative * spec);

LLAMA_API void llama_kv_fit_out_fork(uint32_t n_out);   // fork: llama-context.cpp (no header edit), the answer tokens of the next llama_kv_fit_select

LLAMA_API bool llama_prompts_share_call_fork(const llama_context * ctx);   // fork: llama-context.cpp (no header edit)
LLAMA_API int64_t llama_graph_built_us_fork();   // fork: llama-context.cpp (no header edit), time spent building the targets' graphs so far
LLAMA_API void llama_dsplit_request_cells_fork(int64_t n);   // llama-dsplit-fork.cpp (no header edit)

constexpr int HTTP_POLLING_SECONDS = 1;

// fork: the marker strings chat templates write around each message's content (role headers and footers, the generation prompt), longest first.
// A /completion prompt that a client formatted with a template contains them; without them what is left is the request's own text, the topic key
// of --moe dynhot. Learned at
// load from probe chats with placeholder contents, through the model's own template and every built-in one (a client may use another one)
static std::vector<std::string> g_fork_marks;

static void fork_marks_learn(const common_chat_templates * tmpls, bool use_jinja) {
    static const char * PH[4]   = { "FORKPHSYSQ", "FORKPHUSRQ", "FORKPHASTQ", "FORKPHUS2Q" };   // system, user, assistant, user again
    static const char * ROLE[4] = { "system", "user", "assistant", "user" };
    static const std::vector<std::vector<int>> probes = { { 1 }, { 0, 1 }, { 1, 2, 3 }, { 0, 1, 2, 3 } };
    std::set<std::string> found;
    auto take = [&](const std::string & r) {   // the text between and around the placeholders
        size_t from = 0;
        while (from <= r.size()) {
            size_t at = std::string::npos, len = 0;
            for (const char * ph : PH) {
                const size_t q = r.find(ph, from);
                if (q < at) { at = q; len = strlen(ph); }
            }
            const std::string piece = r.substr(from, at == std::string::npos ? std::string::npos : at - from);
            if (piece.size() >= 2 && piece.find_first_not_of(" \t\r\n") != std::string::npos) { found.insert(piece); }
            if (at == std::string::npos) { break; }
            from = at + len;
        }
    };
    for (const auto & pr : probes) {
        for (bool think : { true, false }) {   // the model's own template, thinking on and off
            try {
                common_chat_templates_inputs in;
                in.use_jinja           = use_jinja;
                in.add_generation_prompt = true;
                in.enable_thinking     = think;
                for (int k : pr) { common_chat_msg m; m.role = ROLE[k]; m.content = PH[k]; in.messages.push_back(m); }
                take(common_chat_templates_apply(tmpls, in).prompt.str());
            } catch (const std::exception &) {}   // a template without a system role, or without two user turns in a row
        }
        std::vector<const char *> names(256);   // the built-in templates
        names.resize((size_t) std::max(0, llama_chat_builtin_templates(names.data(), names.size())));
        for (const char * nm : names) {
            std::vector<llama_chat_message> msgs;
            for (int k : pr) { msgs.push_back({ ROLE[k], PH[k] }); }
            std::vector<char> buf(4096);
            const int32_t n = llama_chat_apply_template(nm, msgs.data(), msgs.size(), true, buf.data(), (int32_t) buf.size());
            if (n > 0 && n <= (int32_t) buf.size()) { take(std::string(buf.data(), (size_t) n)); }
        }
    }
    g_fork_marks.assign(found.begin(), found.end());
    std::sort(g_fork_marks.begin(), g_fork_marks.end(), [](const std::string & a, const std::string & b) { return a.size() > b.size(); });
    SRV_INF("%s: %zu chat template markers learned for the dynhot topic key\n", __func__, g_fork_marks.size());
}

// the request's own text of a prompt written with a template: the prompt with the markers cut out; none found: empty (the whole prompt is the text)
static std::string fork_own_text(const std::string & prompt) {
    std::string own = prompt;
    size_t cut = 0;
    for (const auto & m : g_fork_marks) {
        for (size_t q = own.find(m); q != std::string::npos; q = own.find(m, q + 1)) { own.replace(q, m.size(), "\n"); cut++; }
    }
    return cut > 0 ? own : std::string();
}


static common_speculative_output_limits server_output_limits(const common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    auto result = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
static std::vector<llama_token> server_accept_replay(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        common_sampler_sample(smpl, ctx, idxs[i]);
        common_sampler_accept(smpl, draft[i], true);
        result.push_back(draft[i]);
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, ctx, idxs[i]);
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !llama_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && i + 1 == draft.size();
            common_sampler_accept(smpl, draft[i], is_replay_target);
            result.push_back(draft[i]);
            continue;
        }

        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for the parent or donor slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
    SLOT_STATE_PREEMPTED,  // KV cells freed because the cache was full
};

struct server_slot; // forward declaration

struct server_mbatch {
    std::shared_ptr<mtmd_batch> batch;
    size_t first = 0;
    size_t last = 0;

    bool contains(size_t idx) const {
        return batch && first <= idx && idx <= last;
    }
};

struct server_media : common_batch::embd_source {
    std::shared_ptr<mtmd_batch> batch;
    const mtmd_input_chunk * chunk;
    llama_pos pos;
    const mtmd_image_tokens * image;

    server_media(const server_mbatch & src, const mtmd_input_chunk * chunk, llama_pos pos, bool mrope) :
        batch(src.batch), chunk(chunk), pos(pos), image(mrope ? mtmd_input_chunk_get_tokens_image(chunk) : nullptr) {}

    int32_t transfer(llama_batch_ext * dst, llama_seq_id seq_id, int32_t offset, int32_t n) const override {
        return mtmd_batch_transfer_output(batch.get(), chunk, dst, seq_id, pos, offset, n);
    }

    void add(common_batch & dst, int32_t row, size_t width, llama_seq_id seq_id, bool output) const {
        const llama_pos p = pos + row;
        llama_pos positions[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (image) {
            const auto v = mtmd_image_tokens_get_decoder_pos(image, pos, row);
            positions[0] = v.t;
            positions[1] = v.y;
            positions[2] = v.x;
            positions[3] = v.z;
        }
        dst.add_embd(*this, row, width, positions, seq_id, output);
    }
};

struct server_batch {
    common_batch view; // the rendered sub-batch [off, off + n_tokens), see render()

    struct token {
        int32_t id_slot;
        llama_token token;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t span = 0;
        int32_t span_type = 0;
        int32_t attn_scope = 0;
        int32_t i_embd = -1;
        const server_media * media = nullptr;
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row
    std::deque<server_media> media;

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    void init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        view = common_batch(ctx);
        // fork: the batch's rows (2 MiB at -b 16k) live as long as the server: asked of the RAM pool first, as the saved states are (glibc served
        // them outside the pool's account when the pool heap's growth stopped at a block a graph reads: INV pool-owner on rg8g-qwen4-12k)
        const bool asked = ggml_backend_host_ask_fork(sizeof(decltype(tokens)::value_type) * (size_t) n_tokens_alloc);
        tokens.reserve(n_tokens_alloc);
        if (asked) { ggml_pheap_lent_fork(false); }
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
        return true;
    }

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool add_media(int32_t id_slot, const server_media & src, bool output) {
        const size_t n = mtmd_input_chunk_get_n_tokens(src.chunk);
        if (n > (size_t) (n_tokens_alloc - size())) {
            return false;
        }
        media.push_back(src);
        for (size_t i = 0; i < n; ++i) {
            tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, {}, output, true });
            tokens.back().i_embd = i;
            tokens.back().media = &media.back();
        }
        return true;
    }

    bool has_embd() const {
        return !embd.empty() || !media.empty();
    }

    void clear() {
        tokens.clear();
        embd.clear();
        view.clear();
        media.clear();
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= size());
        for (int32_t i = size() - 1; i >= n; --i) {
            if (tokens[i].media && tokens[i].i_embd == 0) {
                media.pop_back();
            } else if (!tokens[i].media && tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
            }
        }
        tokens.resize(n);
    }

    // remove the entries of a slot from index `from` on, only for slots that feed tokens, not embeddings
    void remove_slot(int32_t id_slot, int32_t from) {
        tokens.erase(std::remove_if(tokens.begin() + from, tokens.end(), [&](const auto & t) {
            GGML_ASSERT(t.id_slot != id_slot || t.i_embd < 0);
            return t.id_slot == id_slot;
        }), tokens.end());
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_span(int32_t idx, int32_t span, int32_t type) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].span      = span;
        tokens[idx].span_type = type;
    }

    void set_attn_scope(int32_t idx, int32_t scope) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].attn_scope = scope;
    }

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void render(int32_t off, int32_t n_tokens) {
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.media) {
                t.media->add(view, t.i_embd, n_embd, t.id_slot, t.output);
            } else if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), t.id_slot, t.output);
            } else {
                view.add(t.token, t.pos[0], t.id_slot, t.output);
            }
            view.tokens.back().span       = t.span;
            view.tokens.back().span_type  = t.span_type;
            view.tokens.back().attn_scope = t.attn_scope;
        }
    }
};

std::pair<std::string, std::string> common_spec_state_key(const common_params & params);   // common/common.cpp (no shared header)
void common_cards_check(double p_ms, int n_p, double g_ms, int n_g);   // common/common.cpp: the cache path's one card / split estimate against this request

// fork: the draft depth of a slot's next round: estimated from the rounds themselves (common/spec-depth-fork.h), not compared in trial blocks: a change
// of depth costs a graph rebuild of the target's verify call. --moe spec-depth=N pins the depth (0: never draft; dev, one depth for an A/B)
static int                                 g_spec_depth_start  = 1;   // where a process starts: the stored pick of an earlier run, or the size guess (n_start)
static int                                 g_spec_depth_stored = 1;
static std::pair<std::string, std::string> g_spec_depth_key;          // where the settled depth is stored (common_spec_state_key), read back at the next start

// dev (--moe spec-log=1): where the time of a draft round goes on the server's thread, a line every 64 rounds ("spec round time: .."). A mark ends a stage:
// the time since the mark before it is that stage's. Off: one branch a mark.
struct spec_round_time_fork {
    enum { DRAFT, BATCH, VERIFY, SYNC, YIELD, CATCHUP, SAMPLE, ACCEPT, EMIT, REST, N };   // VERIFY + SYNC + YIELD: the target's call, its sync, the queue worker's handback
    int64_t us[N] = {0}, t = 0;
    int     rounds = 0, tokens = 0;
    static bool on() { static const bool v = llama_moe_get_opt("spec-log") && atoi(llama_moe_get_opt("spec-log")) > 0; return v; }
    void mark(int k) {
        if (!on()) { return; }
        const int64_t now = ggml_time_us();
        if (t && now - t < 250000) { us[k] += now - t; }   // a prompt pass or the wait for a request is no stage of a round
        t = now;
    }
    void round(int n_tok) {
        if (!on()) { return; }
        tokens += n_tok;
        if (++rounds < 64) { return; }
        int64_t sum = 0;
        for (int64_t v : us) { sum += v; }
        const double r = 1e-3 / rounds;
        SRV_INF("spec round time: %.2f ms a round, %.2f tokens (%.1f t/s) = draft steps %.2f + batch %.2f + verify %.2f (call %.2f + sync %.2f + queue handback %.2f) + draft catch-up %.2f + sample %.2f + accept %.2f + emit %.2f + rest %.2f\n",
                sum * r, (double) tokens / rounds, tokens * 1e6 / (double) std::max<int64_t>(sum, 1), us[DRAFT] * r, us[BATCH] * r, (us[VERIFY] + us[SYNC] + us[YIELD]) * r,
                us[VERIFY] * r, us[SYNC] * r, us[YIELD] * r, us[CATCHUP] * r, us[SAMPLE] * r, us[ACCEPT] * r, us[EMIT] * r, us[REST] * r);
        for (int64_t & v : us) { v = 0; }
        rounds = tokens = 0;
    }
};
static spec_round_time_fork g_spec_rt;

// fork: every copy of the text is weighed by its match length, against the model draft where there is one (--moe spec-arbiter, set by common_spec_copies_fork)
static bool spec_arbiter_on() {
    static const bool on = [] { const char * o = llama_moe_get_opt("spec-arbiter"); return o && atoi(o) > 0; }();
    return on;
}

struct server_slot {
    int id;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    common_memory mem;

    // multimodal
    mtmd_context * mctx = nullptr;
    server_mbatch mbatch;

    struct tts_ctx {
        mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        llama_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = LLAMA_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;

    // speculative decoding
    common_speculative * spec;

    llama_tokens spec_draft;

    // draft candidates per token in spec_draft; only draft-simple and draft-mtp fill it
    std::vector<std::vector<llama_token_data>> spec_draft_q;
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;
    common_prompt_checkpoint spec_ckpt;
    bool spec_is_replay = false;
    std::mt19937 spec_synth_rng;
    mutable spec_depth_fork spec_tune;
    mutable spec_window_fork spec_win;       // fork: the verify window of a lookup draft, picked per round (common/spec-depth-fork.h)
    mutable spec_window_fork spec_win_mtp;   // fork: the same for a model draft (MTP head, draft model): its own round costs, each of its drafts is a step of its own
    mutable size_t spec_fence_pos = 0; mutable int spec_fence_n = 0;   // fork: "```" fences in the answer so far (scanned up to spec_fence_pos): odd = inside code
    // fork: rounds shared with other users take their own window tables: such a round's time says nothing of one user's round, nor whether the draft pays alone
    spec_window_fork spec_win_other[2];
    bool spec_win_shared = false, spec_win_split = false;
    const spec_window_fork & spec_win_alone() const { return spec_win_shared ? spec_win_other[1] : spec_win_mtp; }
    void spec_win_users(bool shared, double others) {
        if (shared != spec_win_shared) {
            if (!spec_win_split) { spec_win_split = true; spec_win_other[0] = spec_win; spec_win_other[1] = spec_win_mtp; }
            std::swap(spec_win, spec_win_other[0]); std::swap(spec_win_mtp, spec_win_other[1]);
            spec_win.begin(); spec_win_mtp.begin();
            spec_win_shared = shared;
        }
        spec_win.others = spec_win_mtp.others = shared ? others : 0.0;
    }
    bool spec_win_prior = false;             // fork: the stored window prior was read into spec_win / spec_win_mtp (the slot's first request)
    mutable int spec_arb[2] = {};            // fork: lookup proposals dropped for the model draft / kept, this request (--moe spec-arbiter=1)
    // fork: the lookup gate (common/spec-trigram-fork.h): lookup drafts run only while the trigram guesses of this request's generated tokens pay the
    // spec path's cost. shortcut: the cost is Inkling's measured 0.17 (12.3 vs 10.5 ms a 1-row round), not this model's; measure it per model when the
    // gate shows wrong picks
    mutable spec_trigram_fork spec_tri{0.17};
    mutable size_t spec_tri_fed = 0;
    mutable bool spec_tri_was = false;
    // fork: --moe spec-repeat=1: a model draft's length follows the repeated triplets of the text (spec_repeat_fork) instead of the measured window
    mutable spec_repeat_fork spec_rep;
    mutable size_t spec_rep_fed = 0;
    static bool spec_repeat_on() { static const bool v = llama_moe_get_opt("spec-repeat") && atoi(llama_moe_get_opt("spec-repeat")) > 0; return v; }
    // --moe spec-repeat-reps=N (repeats for one more draft), -decay=F, -window=N, -min=N (drafts on text without repeats)
    static spec_repeat_fork repeat_make(int d_max) {   // d_max: the longest draft this model offers; a higher level would only delay the fall
        auto num = [](const char * k, double d) { const char * o = llama_moe_get_opt(k); return o ? atof(o) : d; };
        return spec_repeat_fork((int) num("spec-repeat-window", 8192), num("spec-repeat-decay", 0.97), d_max, num("spec-repeat-reps", 8.0), (int) num("spec-repeat-min", 0));
    }
    // --moe spec-hitrate=1: the draft's own recent hit rate is the signal instead (spec_hitrate_fork; spec-hitrate-decay=F, -min=N)
    static bool spec_hitrate_on() { static const bool v = llama_moe_get_opt("spec-hitrate") && atoi(llama_moe_get_opt("spec-hitrate")) > 0; return v; }
    static spec_hitrate_fork hitrate_make(int d_max) {
        auto num = [](const char * k, double d) { const char * o = llama_moe_get_opt(k); return o ? atof(o) : d; };
        return spec_hitrate_fork(num("spec-hitrate-decay", 0.95), 0.2, d_max, (int) num("spec-hitrate-min", 0));
    }
    mutable spec_hitrate_fork spec_hit;
    mutable spec_trigram_fork spec_hit_tri{0.17, 1};   // window 1: did the triplet before the last token guess it?
    mutable int spec_offered = 0;                          // drafts verified in the round that just ended
    static bool spec_signal_on() { return spec_repeat_on() || spec_hitrate_on(); }
    int signal_depth() const {
        const size_t n = prompt.tokens.size(), was = std::min(spec_rep_fed, n);
        if (spec_hitrate_on() && was > 0 && n > was && spec_offered > 0) { spec_hit.round(spec_offered, std::min((int) (n - was) - 1, spec_offered)); }
        for (spec_rep_fed = was; spec_rep_fed < n; ++spec_rep_fed) {
            const llama_token t = prompt.tokens[spec_rep_fed];
            if (spec_repeat_on()) { spec_rep.push(t); continue; }
            if (was == 0) { spec_hit_tri.history(t); continue; }
            spec_hit_tri.gen(t);
            if (spec_offered == 0) { spec_hit.guess(spec_hit_tri.rate() > 0.5); }
        }
        if (spec_repeat_on()) { return spec_rep.depth(); }
        double ms[spec_window_fork::T_MAX + 1] = {};
        for (int k = 0; k < spec_window_fork::T_MAX; ++k) { ms[k] = std::max(0.0, spec_win_mtp.cost_est(k + 1)); }
        return spec_hit.depth(ms);
    }
    mutable spec_src_track spec_src;   // fork: the drafting source by generated token position (common/spec-auto-fork.h), logged at changes and at the end
    mutable spec_copy_rest_fork spec_rest;   // fork: copying pauses while the text repeats nothing (--moe spec-rest=0: never, 2: an answer starts at rest)
    bool copy_rests() const {
        static const bool on = [] { const char * o = llama_moe_get_opt("spec-rest"); return !o || atoi(o) != 0; }();
        if (!on) { return false; }
        const bool was = spec_rest.resting;
        lookup_live();
        if (spec_rest.resting != was) { SLT_INF(*this, "copying %s: %.0f%% of the last 100 tokens guessed right\n", spec_rest.resting ? "rests" : "wakes", 100.0 * spec_tri.rate()); }
        return spec_rest.resting;
    }
    // feeds the tokens added since the last call (generated ones are scored) and returns the gate; logs each change
    bool lookup_live() const {
        if (spec_tri_fed > prompt.tokens.size()) { spec_tri_fed = prompt.tokens.size(); }   // the text was cut (a context shift): score from its end
        for (; spec_tri_fed < prompt.tokens.size(); ++spec_tri_fed) { spec_tri.gen(prompt.tokens[spec_tri_fed]); spec_rest.token(spec_tri.last_hit(), spec_tri.rate()); }
        const bool on = spec_tri.on();
        if (on != spec_tri_was) {
            SLT_INF(*this, "lookup draft %s: the lookup would have guessed %.0f%% of the last 100 generated tokens (on from %.0f%%, off under %.0f%%)\n",
                    on ? "on" : "off", 100.0 * spec_tri.rate(), 300.0 * 0.17, 100.0 * 0.17);
            spec_tri_was = on;
        }
        return on;
    }
    bool spec_window_on() const {
        static const bool park = [] { const char * e = getenv("LLAMA_TGT_PARK"); const char * m = llama_moe_get_opt("tgt-park"); return !(e && atoi(e) == 0) && !(m && atoi(m) == 0); }();
        return park && spec;
    }

    // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx   = 0;  // context size per slot
    int32_t n_keep  = 0;
    int32_t i_batch = -1;

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;

    size_t last_nl_pos = 0;

    common_chat_input generated;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;

    // the slot waits for the task of another slot to process the start of the prompt, then copies it
    int     id_slot_donor  = -1;
    int     id_task_donor  = -1;
    int32_t n_tokens_donor = 0;

    // the batch of the prompt ends at this point: a waiting slot copies the state from here, -1 if none
    int32_t n_tokens_split = -1;

    // some cells of the sequence may belong to another slot too, they must not be shifted
    // set on both slots by copy_prefix_to(), stays until the sequence is removed
    bool shares_cells = false;
    // KV preemption: tokens to recompute, the state to go back to and the number of releases seen when it was paused
    // the checkpoints stay valid, the recompute makes the same tokens
    llama_tokens preempt_tokens;
    decltype(server_prompt::checkpoints) preempt_checkpoints;
    slot_state   preempt_state = SLOT_STATE_IDLE;
    uint64_t     preempt_epoch = 0;

    bool prompt_save(server_prompt_cache & prompt_cache) const {
        if (spec) { common_speculative_catch_up_fork(spec); }   // fork: what the resting draft has not read yet belongs to the text
        if (prompt.tokens.size() == 0) {
            return false;
        }

        bool saved = false;
        if (prompt_cache.save_parts(prompt, ctx_tgt, ctx_dft, id, dft_hole, saved)) {   // fork: in parts by position (server-parts-fork.h)
            return saved;
        }

        const int64_t t_start = ggml_time_us();

        const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        const size_t cur_size = cur_size_tgt + cur_size_dft;

        SRV_WRN(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

        auto * cur = prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft);
        if (cur == nullptr) {
            return false;
        }

        const size_t n_tgt = llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), cur_size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n_dft = ctx_dft ? llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), cur_size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        if (n_tgt != cur_size_tgt || n_dft != cur_size_dft) {
            SLT_ERR(*this, "%s", "failed to save complete prompt state\n");
            prompt_cache.states.pop_back();
            return false;
        }

        cur->dft_hole = dft_hole;

        SLT_TRC(*this, "prompt cache save took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);

        return true;
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens, const std::vector<common_adapter_lora_info> & lora_new) {
        bool res = prompt_cache.load(prompt, tokens, lora_new, ctx_tgt, ctx_dft, id, n_ctx, &dft_hole);
        // fork: a stored prompt that starts at a saved point: the draft's own state of that point
        if (const auto & c = prompt.checkpoints; res && spec && !c.empty() && c.back()->n_tokens == prompt.n_tokens() && !c.back()->data_spec.empty()) {
            common_speculative_set_state(spec, id, c.back()->data_spec);
        }
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }

        return res;
    }

    void prompt_clear() {
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        mem.seq_rm(id, -1, -1);

        prompt.clear();

        shares_cells = false;
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows
    std::deque<int64_t> audio_commit_rows; // end row of each non-final commit not yet completed

    // realtime conversation, see SERVER_TASK_TYPE_REALTIME
    std::unique_ptr<server_realtime_slot> rt;

    server_slot_stats stats;

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;
    draft_health_fork draft_health[2];   // fork: of the answer so far: the model draft, the copies
    int               draft_kind = 0;    // whose draft is being verified

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        spec_is_replay = false;
        spec_tune.begin();   // fork: what the rounds before showed is kept, the pause is no round
        spec_win_users(false, 0.0);
        spec_win.begin();
        spec_win_mtp.begin();
        spec_fence_pos = 0; spec_fence_n = 0;
        if (!spec_win_prior && !g_spec_depth_key.first.empty()) {   // fork: request 1 starts from the window an earlier run of this model and draft ended with
            spec_win_prior = true;
            for (auto * w : { &spec_win, &spec_win_mtp }) {
                char b[512];
                const std::string k = g_spec_depth_key.second + (w == &spec_win ? " window lookup" : " window model");
                if (llama_state_get(g_spec_depth_key.first.c_str(), k.c_str(), b, sizeof b) && w->load(b)) {
                    SLT_INF(*this, "spec window prior (%s): %s\n", w == &spec_win ? "lookup" : "model draft", b);
                }
            }
        }
        spec_arb[0] = spec_arb[1] = 0;
        spec_src = {};

        last_nl_pos    = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        id_slot_donor  = -1;
        id_task_donor  = -1;
        n_tokens_donor = 0;
        n_tokens_split = -1;

        if (can_speculate()) {
            spec_draft.clear();
            spec_i_batch.clear();
            spec_ckpt.clear();
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        json_schema = json();

        preempt_tokens.clear();
        preempt_checkpoints.clear();

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_accepted_per_pos.clear();
        for (auto & h : draft_health) { h = {}; }

        n_predict_max = -1;

        llama_set_sampler(ctx_tgt, id, nullptr);

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        mbatch = {};

        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        audio_commit_rows.clear();
        inp_embd.clear();
        rt.reset();
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd();
    }

    bool can_split() const {
        GGML_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!llama_get_memory(ctx_tgt)) {
            return false;
        }
        // the spans of a batch are lost when the next one is decoded
        if (!task->pool.span.empty()) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = llama_pooling_type(ctx_tgt);
        if (pooling == LLAMA_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    // set the span and attn scope of the last entry from prompt token i
    void set_batch_span(server_batch & batch, int32_t i) const {
        const auto & decision = task->decision;
        if (!decision.span.empty() && decision.span[i] != 0) {
            batch.set_span(batch.size() - 1, decision.span[i], decision.span_types[decision.span[i] - 1]);
        }
        if (!decision.attn_scope.empty()) {
            batch.set_attn_scope(batch.size() - 1, decision.attn_scope[i]);
        }
        if (!task->pool.span.empty() && task->pool.span[i] != 0) {
            batch.set_span(batch.size() - 1, task->pool.span[i], LLAMA_POOL_SPAN_TYPE_DEFAULT);
        }
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        // span ids are per batch, the spans of two tasks would mix
        if (!task->decision.span.empty() || !other_slot.task->decision.span.empty() ||
            !task->pool.span.empty()     || !other_slot.task->pool.span.empty()) {
            return false;
        }

        // lfm3 d1 has no memory, its prompt is read as one flat ubatch and the short convs would mix the sequences
        // TODO: batch them along the sequence dimension, this needs ubatches of sequences with unequal lengths
        if (task->decision.no_batching || other_slot.task->decision.no_batching) {
            return false;
        }

        return task->type == other_slot.task->type
            && inp_embd.size() == other_slot.inp_embd.size()
            && are_lora_equal(lora, other_slot.lora);
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool     draft_req = true;   // fork: this request drafts (decided at its start from the last 10 requests with and without the draft)
    uint32_t draft_req_in = 0, draft_req_out = 0;   // its prompt tokens and the answer length asked (the decision's bracket)
    mutable bool             pace_on = false;    // fork: the answer runs without the draft until the pace without it is known (spec_pace_sample)
    mutable spec_pace_sample pace;
    mutable int64_t          pace_t = 0;         // the last round's start, 0: before the first one
    // a round begins while the pace is measured; false: the sample is complete, this round drafts. The MTP layer inside the model's own graph is left out
    // meanwhile (--moe draft-req=0), else its time would count as the pace without it; a draft context goes on reading the tokens, it cannot skip any
    bool pace_round() const {
        const int64_t now = ggml_time_us();
        const bool fold = ctx_dft == nullptr;
        if (pace_t == 0) { if (fold) { llama_moe_set_opt("draft-req", "0"); } pace_t = now; return true; }
        const bool full = pace.add((now - pace_t) / 1e3);
        pace_t = now;
        if (!full) { return true; }
        pace_on = false;
        if (fold) { llama_moe_set_opt("draft-req", "1"); }
        void common_spec_req_done_fork(bool, uint32_t, uint32_t, uint32_t, double);
        common_spec_req_done_fork(false, draft_req_in, draft_req_out, (uint32_t) pace.ms.size(), pace.value());
        return false;
    }
    int32_t  dft_hole = -1;   // fork: the first cached token a request without the draft processed: no draft cells from there (no folded MTP layer, no draft context call)
    bool can_speculate() const {
        return !!spec;
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int spec_depth(int n_gen, int d_max) const {
        static const int pinned = llama_moe_get_opt("spec-depth") ? atoi(llama_moe_get_opt("spec-depth")) : -1;
        if (pinned >= 0 || d_max <= 0) {
            return std::max(0, std::min(pinned, d_max));
        }
        const int d = spec_tune.next(ggml_time_us(), n_gen, d_max, g_spec_depth_start);
        if (spec_tune.why[0]) {
            LOG_INF("%s\n", spec_tune.why);
            spec_tune.why[0] = 0;
        }
        if (spec_tune.settled() != g_spec_depth_stored && !g_spec_depth_key.first.empty()) {   // the next start begins where this run settled
            g_spec_depth_stored = spec_tune.settled();
            llama_state_set(g_spec_depth_key.first.c_str(), g_spec_depth_key.second.c_str(), std::to_string(g_spec_depth_stored).c_str());
        }
        return d;
    }

    int get_n_draft_max() const {
        GGML_ASSERT(task);

        if (!can_speculate() || !draft_req) {   // fork: this request runs without drafts (spec_req_decide: the last 10 with and without)
            return 0;
        }
        if (pace_on && pace_round()) { return 0; }
        // fork: only lookup drafters and their gate is closed: a plain decode round, the spec path's own cost is not paid
        { int common_speculative_lookup_kind_fork(const common_speculative * spec);
          if (common_speculative_lookup_kind_fork(spec) == 1) {
              if (!spec_arbiter_on() && !lookup_live()) { return 0; }
              if (spec_arbiter_on() && copy_rests()) { spec_win.begin(); return 0; } } }   // begin: the pause is no round's time

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;

        if (n_remaining() > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining() - 1);
        }

        if (spec && spec_window_on()) {   // the proposal's full length: the window is cut once it is known (spec_win.pick)
            const int64_t now = ggml_time_us();
            spec_win.scattered = true;
            const int64_t built = llama_graph_built_us_fork();
            spec_win.round(now, stats.n_gen, built);
            spec_win_mtp.round(now, stats.n_gen, built);
            {   // the text's class for the next round: inside a markdown code fence or not (spec_window_fork::cls); only the new text is scanned
                const std::string & t = generated.text;
                if (spec_fence_pos > t.size()) { spec_fence_pos = 0; spec_fence_n = 0; }
                size_t i = spec_fence_pos >= 2 ? spec_fence_pos - 2 : 0;   // a fence split over two scans
                for (; (i = t.find("```", i)) != std::string::npos; i += 3) { if (i + 3 > spec_fence_pos) { spec_fence_n++; } }
                spec_fence_pos = t.size();
                spec_win.cls = spec_win_mtp.cls = spec_fence_n % 2;
            }
            n_draft_max = std::min(n_draft_max, common_speculative_n_max(spec));
        } else if (spec) {
            n_draft_max = std::min(n_draft_max, spec_depth(stats.n_gen, common_speculative_n_max(spec)));
        }

        if (spec && ctx_dft && spec_signal_on()) {
            n_draft_max = std::min(n_draft_max, signal_depth());
            spec_offered = 0; spec_win_mtp.ran(0);   // until this round has verified drafts
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch) {
        bool add_ok = true;
        // the audio stream has no token before the first step, track the position with a dummy token
        const llama_token tok_track = sampled == LLAMA_TOKEN_NULL ? 0 : sampled;
        if (spec_draft.empty()) {
            // no speculative decoding
            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                GGML_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const llama_pos p = prompt.tokens.pos_next();
                    const llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, 0 };
                    add_ok &= batch.add_embd(id, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(id, sampled, prompt.tokens.pos_next(), true, false);
            }

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            add_ok &= batch.add(id, sampled, pos0++, true, false);
            for (auto token : spec_draft) {
                add_ok &= batch.add(this->id, token, pos0++, true, false);
            }
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        prompt.tokens.insert(spec_draft);
    }

    // fork: this slot's request timing (the fields print_timing reads) into the live numbers of GET /status
    void publish_live() const {
        auto & L = g_live_status;
        L.t_start_us       = stats.t_start;
        L.t_prompt_last_us = stats.t_prompt_last;
        L.t_gen_last_us    = stats.t_gen_last;
        L.n_prompt         = (int64_t) stats.n_prompt_processed;
        L.n_gen            = (int64_t) stats.n_gen;
        L.n_prompt_total   = task ? (int64_t) task->n_tokens() : 0;
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            publish_live();   // fork: the last token is counted after the loop's last publish, and reset() below clears the stats (/status read 31 of 32 tokens)

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used = ggml_time_us();

            state = SLOT_STATE_IDLE;

            if (spec) {   // fork: before the prompt is cleared below
                common_speculative_catch_up_fork(spec);
                void common_speculative_remember_fork(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & text);
                common_speculative_remember_fork(spec, id, prompt.tokens.get_text_tokens());
            }

            // do not keep context of the child slots - the parent's context is enough
            // nor of the stateless slots - no task ever reuses it
            if (task->is_child() || task->is_stateless() || audio_stream || task->type == SERVER_TASK_TYPE_REALTIME) {
                prompt_clear();
            }

            // mtmd_helper always re-eval the whole prompt
            if (task->type == SERVER_TASK_TYPE_TTS) {
                prompt_clear();
            }

            callback_on_reset(*this);

            reset();

            callback_on_release(id);
        }
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            if (word.empty()) {
                continue;
            }

            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double t_prompt_total = stats.t_prompt_ms();

        if (t_prompt_total < 3000.0) {
            return;
        }

        const double n_prompt_second = stats.n_prompt_tps();
        const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                (int) stats.n_prompt_processed, f_progress, t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        common_cards_check(stats.t_prompt_per_token_ms(), (int) stats.n_prompt_processed, stats.t_gen_per_token_ms(), (int) stats.n_gen);
        if (stats.n_gen >= 64) { void common_spec_auto_record_fork(double, bool); common_spec_auto_record_fork(stats.t_gen_per_token_ms(), can_speculate() && draft_req && !pace_on); }   // fork: the start's draft pick (common/common.cpp)
        if (can_speculate() && stats.n_gen >= 64) { void common_spec_req_done_fork(bool, uint32_t, uint32_t, uint32_t, double); common_spec_req_done_fork(draft_req && !pace_on, draft_req_in, draft_req_out, (uint32_t) stats.n_gen, stats.t_gen_per_token_ms()); }
        llama_moe_decision_fork("phase", string_format("decode -> idle: %d tokens %.1f s %.1f t/s %.1f ms per token", (int) stats.n_gen, stats.t_gen_ms() / 1e3, stats.n_gen_tps(), stats.t_gen_per_token_ms()).c_str(), "");
        // fork: the request's totals in the decisions, so stats.log (--moe stats) tells requests apart and a drop reads against the picks around it
        llama_moe_decision_fork("request", string_format("prompt %d tokens %.1f s %.1f t/s, decode %d tokens %.1f s %.1f t/s", (int) stats.n_prompt_processed, stats.t_prompt_ms() / 1e3, stats.n_prompt_tps(),
                (int) stats.n_gen, stats.t_gen_ms() / 1e3, stats.n_gen_tps()).c_str(), "the request's totals");
        {   // fork: the drafting source of every generated token, as runs of positions ("off" also when no draft is loaded or the request runs without it)
            std::string runs = spec_src.done((int) stats.n_gen - 1);
            if (runs.empty() && stats.n_gen > 0) { runs = string_format("off 0-%d", (int) stats.n_gen - 1); }
            if (!runs.empty()) { SLT_INF(*this, "draft sources by generated token: %s%s\n", runs.c_str(), can_speculate() ? "" : " (no draft loaded)"); }
        }
        const double t_prompt_total = stats.t_prompt_ms();
        const double t_gen_total    = stats.t_gen_ms();

        const double t_prompt        = stats.t_prompt_per_token_ms();
        const double n_prompt_second = stats.n_prompt_tps();

        const double t_gen        = stats.t_gen_per_token_ms();
        const double n_gen_second = stats.n_gen_tps();

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        {
            llama_tuning_info ti;
            llama_get_tuning_info(ctx_tgt, &ti);
            server_slot_stats st_now = stats;
            st_now.tuning_end(ti);
            const json & tj = st_now.tuning;
            if (!tj.is_null()) {
                const json & m = tj["moe_cache"];
                if (m.value("active", false)) {
                    const json & tu = m["tuned"];
                    SLT_INF(*this, "       moe cache = on, hit %.1f%% this request / %.1f%% overall, %d..%d slots/layer, margin %d gate %d wait %d big %d predict %d\n",
                            m.value("hit_rate_request", 0.0), m.value("hit_rate_total", 0.0), m.value("slots_min", 0), m.value("slots_max", 0),
                            tu.value("margin", -1), tu.value("gate", -1), tu.value("wait", -1), tu.value("big", -1), tu.value("predict", -1));
                    SLT_INF(*this, "       moe churn = %llu uploads, %llu evictions, %.1f MiB uploaded (this request)\n",
                            (unsigned long long) m.value("uploads_request", (uint64_t) 0), (unsigned long long) m.value("evictions_request", (uint64_t) 0),
                            m.value("upload_mib_request", 0.0));
                } else {
                    SLT_INF(*this, "       moe cache = %s\n", "off");
                }
                if (m.contains("kv_tail")) {
                    for (const auto & cd : m["kv_tail"]["cards"]) {
                        // what the KV takes now (cells, MiB, blocks under it), then its room: the tokens it could hold if every expert block of the card gave way
                        // (a capacity, nothing is allocated for it), the smallest of the cards, and the model's trained maximum
                        SLT_INF(*this, "       kv-tail %s = KV %llu tokens in %.1f MiB (%llu blocks); room for %llu tokens if all expert blocks gave way (all cards %llu, model max %llu); expert cache %.2f GiB (%llu of %llu blocks free, %llu lent)\n", cd.value("dev", "?").c_str(),
                                (unsigned long long) cd.value("kv_cells", (uint64_t) 0), cd.value("kv_mib", 0.0), (unsigned long long) cd.value("blocks_kv", (uint64_t) 0),
                                (unsigned long long) cd.value("cap_tokens", (uint64_t) 0), (unsigned long long) m["kv_tail"].value("capacity_tokens", (uint64_t) 0), (unsigned long long) m["kv_tail"].value("n_ctx_train", (uint64_t) 0),
                                cd.value("moe_gib", 0.0), (unsigned long long) cd.value("blocks_free", (uint64_t) 0), (unsigned long long) cd.value("blocks", (uint64_t) 0), (unsigned long long) cd.value("blocks_lent", (uint64_t) 0));
                    }
                }
                SLT_INF(*this, "         threads = %d decode / %d batch, batch %d, ubatch %d\n",
                        tj.value("n_threads", 0), tj.value("n_threads_batch", 0), tj.value("n_batch", 0), tj.value("n_ubatch", 0));
            }
        }

        SLT_INF(*this,
                "  graph reallocs = %10d    / %5d        (same size) / (changed size)\n",
                llama_perf_context(ctx_tgt).n_reallocs_same, llama_perf_context(ctx_tgt).n_reallocs_diff);

        const int32_t n_draft_total       = stats.n_draft_tokens;
        const int32_t n_draft_accepted    = stats.n_draft_accepted;
        const int32_t n_draft_verif_steps = stats.n_draft_verif_steps;

        if (n_draft_total > 0) {
            if (spec_round_time_fork::on()) {   // dev (--moe spec-log=1): the text's tokens beside the rounds' accepted counts, for a replay of draft length rules
                std::string ids;
                for (size_t i = 0; i < prompt.tokens.size(); ++i) {
                    ids += " " + std::to_string(prompt.tokens[i]);
                    if (i % 512 == 511 || i + 1 == prompt.tokens.size()) { SLT_INF(*this, "spec trace tokens:%s\n", ids.c_str()); ids.clear(); }
                }
            }
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            SLT_TRC(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
            if (ctx_dft) { SLT_WRN(*this, "draft health: the model draft: %s; copies: %s\n", draft_health[0].text().c_str(), draft_health[1].text().c_str()); }
            // fork: what the window policy measured, so a row's log shows why it drafted (or not): rounds and round time per window size
            for (const auto * w : { &spec_win, &spec_win_mtp }) {
                std::string t;
                for (int r = 1; r <= spec_window_fork::T_MAX; ++r) {
                    if (w->seen[r] > 0) { t += string_format(" %d rows: %d rounds, %.1f ms;", r, w->seen[r], w->measured(r) ? w->cost[r] / w->cw[r] / 1e3 : 0.0); }
                }
                if (!t.empty()) { SLT_WRN(*this, "spec window (%s):%s draft 1 holds %.2f\n", w == &spec_win ? "lookup" : "model draft", t.c_str(), w->q(1)); }
                if (!t.empty()) {   // the chance of each draft position by the text's class (prose / code fence): whether the classes differ
                    std::string c;
                    for (int k = 1; k < spec_window_fork::T_MAX; ++k) {
                        if (w->ctested[0][k] < 0.5 && w->ctested[1][k] < 0.5) { continue; }
                        c += string_format(" draft %d: prose %.2f (weight %.1f), code %.2f (weight %.1f);", k, (w->ctaken[0][k] + 1.0) / (w->ctested[0][k] + 2.0), w->ctested[0][k],
                                           (w->ctaken[1][k] + 1.0) / (w->ctested[1][k] + 2.0), w->ctested[1][k]);
                    }
                    if (!c.empty()) { SLT_WRN(*this, "spec window by class (%s):%s\n", w == &spec_win ? "lookup" : "model draft", c.c_str()); }
                    std::string pc;   // how often a draft of each confidence held (the calibration the window is weighed with)
                    static const char * const pl[spec_window_fork::NPB] = { "<0.3", "0.3-0.5", "0.5-0.7", "0.7-0.8", "0.8-0.9", "0.9-0.95", "0.95-0.98", ">=0.98" };
                    for (int b = 0; b < spec_window_fork::NPB; ++b) {
                        if (w->ptested[b] >= 0.5) { pc += string_format(" p %s: holds %.2f (weight %.1f);", pl[b], (w->ptaken[b] + 1.0) / (w->ptested[b] + 2.0), w->ptested[b]); }
                    }
                    if (!pc.empty()) { SLT_WRN(*this, "spec window by draft confidence (%s):%s\n", w == &spec_win ? "lookup" : "model draft", pc.c_str()); }
                }
                if (!t.empty() && !g_spec_depth_key.first.empty()) {   // fork: the next process starts from this (ratios and chances, spec_window_fork::save)
                    const std::string st = w->save();
                    if (!st.empty() && !spec_win_shared) { llama_state_set(g_spec_depth_key.first.c_str(), (g_spec_depth_key.second + (w == &spec_win ? " window lookup" : " window model")).c_str(), st.c_str()); }
                }
                std::string m;   // drafts by the proposal's match length, when its drafter says it
                static const char * const len[spec_window_fork::NB] = { "3", "4-7", "8-15", "16+" };
                for (int b = 0; b < spec_window_fork::NB; ++b) {
                    if (w->mtested[b] > 0.0) { m += string_format(" match %s: holds %.2f (weight %.1f);", len[b], (w->mtaken[b] + 1.0) / (w->mtested[b] + 2.0), w->mtested[b]); }
                }
                if (!m.empty()) { SLT_WRN(*this, "spec window by match length:%s\n", m.c_str()); }
            }
            if (spec_arb[0] + spec_arb[1] > 0) {
                SLT_WRN(*this, "spec arbiter: %d lookup proposals kept, %d dropped for the model draft\n", spec_arb[1], spec_arb[0]);
            }
        }

        common_speculative_print_stats(spec);
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };
        for (int i = 0; i < 2; ++i) {   // fork: live, of the answer being written
            const auto & h = draft_health[i];
            if (!h.drafted) { continue; }
            json at = json::array();
            for (int p = 0; p < draft_health_fork::N && h.asked_at[p]; ++p) { at.push_back(h.share_at(p)); }
            res["acceptance"][i ? "copies" : "draft"] = { {"drafted", h.drafted}, {"accepted", h.held}, {"share", h.share()}, {"share_per_position", at} };
        }

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            {   // last generated bytes (cut at a character start): a watcher polling /slots sees a run turn into '!!!!' without the prompt text
                const std::string & g = generated.text;
                size_t from = g.size() > 32 ? g.size() - 32 : 0;
                while (from < g.size() && ((unsigned char) g[from] & 0xC0) == 0x80) { from++; }
                res["generated_tail"] = g.substr(from);
            }

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const {
        if (spec) { common_speculative_catch_up_fork(spec); }   // fork: a resting draft reads what it kept first
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.prompt = prompt.clone();
    }

    // the other slot continues from the first n_tokens tokens, no data is copied: the cells are shared
    // only for a unified KV cache, see can_share_prompt
    void copy_prefix_to(server_slot & other, int32_t n_tokens, bool exact) {
        if (spec) { common_speculative_catch_up_fork(spec); }
        mem.seq_rm(other.id, -1, -1);

        other.prompt.tokens = prompt.tokens.clone();
        other.prompt.checkpoints = prompt.checkpoints;

        if (exact || n_tokens == prompt.n_tokens()) {
            // the receiving slot restores the checkpoint before trimming the KV
            mem.seq_cp(id, other.id, -1, -1);
        } else {
            other.prompt.tokens.keep_first(n_tokens);
            mem.seq_cp(id, other.id, 0, other.prompt.tokens.pos_next());
        }

        shares_cells       = true;
        other.shares_cells = true;
    }

    void copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        if (spec) { common_speculative_catch_up_fork(spec); }
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.i_batch = i_batch;

        other.stats = stats;

        other.prompt = prompt.clone();
        other.init_sampler();
    }
};

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// returns 0 on success
static int encode_mtmd_chunk(const server_slot & slot, server_mbatch & cache, size_t idx) {
    if (cache.contains(idx)) {
        return 0;
    }
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);

    mtmd::batch_ptr mbatch(mtmd_batch_init(mctx));
    int32_t res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
    GGML_ASSERT(res == 0); // we should never have an empty batch

    // try batching as much as possible
    int n_added = 1;
    size_t idx_cur = idx;
    while (res == 0) {
        auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
        if (next_chunk == nullptr) {
            break;
        }
        res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
        if (res == 0) {
            n_added++;
            idx_cur = next_idx;
        }
        SLT_DBG(slot, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
        // if res != 0, batch is full or chunk is not compatible -> this loop breaks
    }

    // TODO @ngxson : move this log line to debug when it become more stable
    SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

    cache = {};
    res = mtmd_batch_encode(mbatch.get());
    if (res != 0) {
        SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
        return -1;
    }

    cache = { std::move(mbatch), idx, idx_cur };
    return 0;
}

// returns 0 on success
// caller need to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int process_mtmd_chunk(const server_slot & slot, server_mbatch & mbatch, size_t idx, size_t & n_tokens_out) {
    GGML_ASSERT(slot.mctx);
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);
    if (encode_mtmd_chunk(slot, mbatch, idx) != 0) {
        return -1;
    }

    const llama_pos pos = slot.prompt.tokens.pos_next();
    struct cb_data_t {
        const server_slot & slot;
        server_media media;
    } data = { slot, { mbatch, chunk.get(), pos, mtmd_decode_use_mrope(mctx) } };

    static mtmd_helper_post_decode_range_callback cb = [](int32_t offset, int32_t n, void * user_data) {
        const auto & data = *static_cast<cb_data_t *>(user_data);
        common_batch batch(data.slot.ctx_tgt);
        const size_t width = llama_model_n_embd_inp(llama_get_model(data.slot.ctx_tgt));
        for (int32_t i = 0; i < n; ++i) {
            data.media.add(batch, offset + i, width, data.slot.id, false);
        }
        try {
            return common_speculative_process(data.slot.spec, batch) ? 0 : 1;
        } catch (const std::exception & e) {
            SLT_ERR(data.slot, "failed to process speculative batch: %s\n", e.what());
            return -1;
        }
    };

    llama_pos new_n_past;
    n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
    return mtmd_helper_decode_batch_chunk(mctx, slot.ctx_tgt, chunk.get(), mbatch.batch.get(), pos, slot.id,
            llama_n_batch(slot.ctx_tgt), &new_n_past, slot.spec ? cb : nullptr, &data);
}

//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    llama_context * moe_ctx() const { return ctx_tgt; }   // for GET /moe/stats: live values from the running context
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    mtmd_helper_cap mtmd_cap = {};
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    const llama_vocab * vocab = nullptr;

    // prompt of the "asr" chat template, for live ASR
    llama_tokens asr_prompt;

    // its cross attention state is not part of the cached prompt, and it is shared by the slots
    bool is_enc_dec = false;

    bool has_cap_tts() const {
        return mtmd_cap.audio_gen;
    }

    bool has_cap_chat() const {
        return mtmd_cap.chat;
    }

    server_decision_context decision;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    server_metrics get_metrics() const {
        return metrics;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    server_batch batch;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    // a new task can wait for a busy slot with the same prompt prefix and copy it, see find_donor()
    bool can_share_prompt = false;

    // the memory has no partial copy: the donor splits its prompt at the end of the shared tokens, see n_tokens_split
    bool share_prompt_exact = false;

    common_speculative_ptr spec;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // n_swa for server_prompt::get_reuse(): 0 with a recurrent state, which holds one position only
    int32_t n_swa_reuse;

    // slots / clients
    std::vector<server_slot> slots;

    int trace = 0;        // env: LLAMA_TRACE
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    int n_empty_consecutive = 0;

    // KV preemption: number of released slots, a paused request retries only after this changes
    uint64_t n_slot_release = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    server_metrics metrics;

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    json json_ui_settings = json::object();

    server_slot_sched slot_sched;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    int64_t t_last_load_progress_ms = 0;

    // keeps the prompts for the next start, the idle slots included
    void flush_prompt_cache() {
        if (!prompt_cache || !prompt_cache->disk) {
            return;
        }

        for (auto & slot : slots) {
            if (!slot.is_processing()) {
                slot.prompt_save(*prompt_cache);
            }
        }

        prompt_cache->flush_to_disk();
    }

    void destroy() {
        flush_prompt_cache();

        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            SRV_INF("%s", "server is entering sleeping state\n");
            if (prompt_cache) {
                prompt_cache->spare_drop();   // fork: a sleeping server keeps no spare buffer
            }
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        {
            std::lock_guard<std::mutex> lk(g_live_status.m);   // fork: GET /status shows the stage and its progress while loading
            g_live_status.stage = d->stage;
        }
        g_live_status.load_progress = progress;
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    // fork: members, not locals of load_model: the async load (LLAMA_ASYNC_LOAD) calls the progress callback from its read thread until the reads end,
    // which can be after load_model returned (no warmup decode waits for them)
    load_progress_data load_progress_text  {this, "text_model"};
    load_progress_data load_progress_mmproj{this, "mmproj_model"};
    load_progress_data load_progress_spec  {this, "spec_model"};

    bool load_model(common_params & params) {
        load_progress_text   = load_progress_data(this, "text_model");
        load_progress_mmproj = load_progress_data(this, "mmproj_model");
        load_progress_spec   = load_progress_data(this, "spec_model");

        const bool is_resume = sleeping;

        { void common_spec_auto_pick_fork(common_params &); if (!is_resume) { common_spec_auto_pick_fork(params); } }   // fork: drafts beside the model, measured pick
        common_spec_auto(params); // may skip drafting where it would be slower
        { void common_spec_copies_fork(common_params &); if (!is_resume) { common_spec_copies_fork(params); } }
        {   // the draft's own section for its hot map (src/llama-context.cpp draft_exps_split): its file, whatever model it drafts for
            const std::string & p = params.speculative.draft.mparams.path;
            llama_moe_set_opt("draft-file", p.substr(p.find_last_of("/\\") + 1).c_str());
        }   // fork: copies of the text in front of any drafter
        params_base = params;
        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool has_spec = has_draft || spec_mtp;
        // fork: the MTP draft runs folded into the target's calls unless --moe mtp-fold=0 (the two-card machine at the 8 GB laptop limits, Qwen4 14k + 1k, build mtp_steady_lmport:
        // 21.94 / 21.63 o/s folded against 20.94 / 20.82 with a draft context and 20.40 / 20.49 without draft). Only with draft-mtp: the fold adds the
        // MTP layer to every target call
        if (spec_mtp && llama_moe_get_opt("mtp-fold") == nullptr) {
            llama_moe_set_opt("mtp-fold", "1");
        }
        // fork: no draft model: only this model's attention runs, so CUDA's tail area of the expert pool holds the flash-attention instances of its
        // head sizes and KV types only, not all of the build's (1982 of 2068 MiB on a 3090: Qwen3.8 14k ran 5 passes where 2 fit)
        // A draft model's attention is counted beside it ("draft"), its KV types being f16 (each K/V type is a kernel of its own; another one keeps the room for all):
        // GLM 5.3 on 8 GB kept 794 MiB a card for every instance where its set takes 522, and the first prompt ran two passes where one fits
        const auto & sdft = params.speculative.draft;
        const bool draft_f16 = sdft.cache_type_k == GGML_TYPE_F16 && sdft.cache_type_v == GGML_TYPE_F16;
        // An mmproj names its own instances when it is measured, below and before the pool is made (llama_fa_media_fork)
        if ((!has_draft || draft_f16) && llama_moe_get_opt("fa-set") == nullptr) {
            llama_moe_set_opt("fa-set", has_draft ? "draft" : "model");
        }

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        const std::string media_marker = get_media_marker();
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.device           = params_base.mmproj_device;
            mparams.print_timings    = false;
            mparams.n_threads        = !params_base.cpuparams.auto_threads ? params_base.cpuparams.n_threads :   // the true cores, as an answer starts: the pool's limit counts every hardware thread
                                       common_thread_start_fork(common_cpu_physical_count_fork(), params_base.cpuparams.n_threads);
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = media_marker.c_str();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = ggml_time_us();
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            mmproj_usage_t_us = ggml_time_us() - t_start;
        }

        // optionally fit mmproj memory usage, also read by --moe-cache-fit as its margin
        // on resume params_base already holds the margin from the first load
        // fork: with an expert pool nothing is kept free for it: its graphs borrow from the pool while they run and its weights wait in RAM (llama_media_lend_fork)
        bool common_pool_expected_fork(const common_params & params);   // common/common.cpp (no header edit)
        const bool mmproj_in_pool = has_mmproj && common_pool_expected_fork(params_base);
        const char * mmproj_vram = llama_moe_get_opt("mmproj-vram");   // --moe mmproj-vram=1: only the weights' room is kept free beside the pool
        if (mmproj_in_pool && mmproj_vram && atoi(mmproj_vram) != 0 && !is_resume) {
            const size_t bytes = std::filesystem::file_size(mmproj_path);
            for (const auto & [dev, size] : mmproj_usage.backend_mem_usage) {
                for (size_t i = 0; i < ggml_backend_dev_count() && i < params_base.fit_params_target.size(); i++) {
                    if (ggml_backend_dev_get(i) == dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) { params_base.fit_params_target[i] += bytes; }
                }
            }
            SRV_WRN("mmproj-vram: %.0f MiB of weights stay on the card beside the pool\n", bytes / 1048576.0);
        }
        if (has_mmproj && !mmproj_in_pool && (params_base.fit_params || params_base.moe_cache_fit) && !is_resume) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model
        // it is created with the target context as its ctx_other below (common_speculative_init_from_params)
        params_base.speculative.draft.ctx_paired = true;

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        llama_init = common_init_from_params(params_base);
        g_spec_depth_start = g_spec_depth_stored = params_base.speculative.draft.n_start;
        g_spec_depth_key   = common_spec_state_key(params_base);

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = llama_model_get_vocab(model_tgt);

        is_enc_dec = llama_model_has_encoder(model_tgt) && llama_model_has_decoder(model_tgt);
        if (is_enc_dec && params_base.n_parallel != 1) {
            SRV_ERR("%s", "encoder-decoder models only support one slot (-np 1)\n");
            return false;
        }

        try {
            decision.init(model_tgt);
            decision.n_spans_max = llama_n_spans_max(ctx_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = llama_n_ctx(ctx_tgt);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        // fork: the target's start may drop the draft (common_spec_auto after the placement: no room for it beside the expert ring on a small card)
        // copies of the text need no draft context: with them alone the start tried the refused draft again, called it a failed load and stored that as the time of "none"
        const bool spec_kept = params_base.speculative.has_dft() ||
                               std::find(params_base.speculative.types.begin(), params_base.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        if (has_spec && !spec_kept) {
            load_progress_callback(1.0f, &load_progress_spec);   // the draft's stage is done: nothing to load
        }
        if (has_spec && spec_kept) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                bool common_spec_auto_failed_fork();   // common/common.cpp
                if (has_draft && model_dft == nullptr && common_spec_auto_failed_fork()) {
                    SRV_WRN("the draft found beside the model did not load, '%s': serving without it\n", params_dft.model.path.c_str());
                    auto & ts = params_base.speculative.types;
                    ts.erase(std::remove_if(ts.begin(), ts.end(), [](auto t) { return t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH; }), ts.end());
                    params_base.speculative.draft.mparams = {};
                } else if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    // fork: a model whose MTP block this build cannot run (Hy4 flash) serves without the draft, as a failed spec init does below
                    SRV_WRN("%s", "failed to create MTP context: serving without the MTP draft\n");
                    auto & ts = params_base.speculative.types;
                    ts.erase(std::remove(ts.begin(), ts.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP), ts.end());
                    if (ts.empty()) { ts = { COMMON_SPECULATIVE_TYPE_NONE }; }
                    spec_init.reset();
                    model_dft = nullptr;
                } else {
                    params_base.speculative.draft.ctx_tgt = ctx_tgt;
                    params_base.speculative.draft.ctx_dft = ctx_dft;
                }
            }

            load_progress_callback(1.0f, &load_progress_spec);
        }

        if (has_mmproj) {
            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = llama_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch();
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                }
            }

            // fork: a pool was expected and there is none (the card could not hold one): nothing was kept free, so a file that does not fit now runs on the CPU
            if (mmproj_in_pool) {
                LLAMA_API bool llama_media_pool_due_fork(ggml_backend_dev_t dev);   // src/llama-context.cpp (no header edit)
                for (const auto & [dev, size] : mmproj_usage.backend_mem_usage) {
                    if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU || llama_media_pool_due_fork(dev)) { continue; } // without a device: RAM
                    size_t free = 0, total = 0;
                    ggml_backend_dev_memory(dev, &free, &total);
                    if (free < size) {
                        SRV_ERR("CPU FALLBACK: no pool on %s and %.0f MiB free of the %.0f MiB the mmproj needs: slow\n", ggml_backend_dev_name(dev), free / 1048576.0, size / 1048576.0);
                        mparams.use_gpu = false;
                    }
                }
            }
            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        mtmd_cap = mtmd_helper_get_capabilities(model_tgt, mctx);
        // the helper only knows about the built-in video decoder
        mtmd_cap.video = mtmd_cap.video || (mtmd_cap.vision && init_opt.video_params.decoder != nullptr);

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // the min position of a hybrid memory is the position of its recurrent state, not the start of the SWA window
        n_swa_reuse = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) ? 0 : n_swa;

        // Necessary similarity of prompt for slot selection
        slot_sched.slot_prompt_similarity = params_base.slot_prompt_similarity;

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        {
            // note: the capping itself is done in n_ctx_slot(), here we only report it
            const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
                std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;

            // fork: several users in one store: its size is the sum of theirs, each slot is limited to the training context anyway
            const bool shared_store = params_base.kv_unified && params_base.n_parallel > 1 && params_base.kv_unified_per_slot <= 0;
            if (n_ctx_capped > n_ctx_train && !shared_store) {
                SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                        n_ctx_capped, n_ctx_train);
            }
        }

        slots.clear();

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }
        { void common_context_preheat_fork(llama_context *); common_context_preheat_fork(ctx_tgt); }   // fork: common.cpp, the shapes' kernels before request 1

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
                params_base.n_parallel, n_ctx_slot(), params_base.kv_unified ? "true" : "false");

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
                llama_moe_set_opt("spec-on", spec ? "1" : "0");
                // fork: lookup drafts with a model draft beside them: a lookup proposal goes on only while its slot's gate is open
                if (spec) {
                    void common_speculative_set_lookup_gate_fork(bool (*f)(void *, llama_seq_id), void * ud);
                    common_speculative_set_lookup_gate_fork([](void * ud, llama_seq_id seq) -> bool {
                        auto * self = (server_context_impl *) ud;
                        const bool arbiter = spec_arbiter_on();
                        // the arbiter weighs every proposal by its match: the gate over the last 100 tokens only opened late
                        return arbiter || seq < 0 || (size_t) seq >= self->slots.size() || self->slots[seq].lookup_live();
                    }, this);
                }   // fork: the target park runs only beside a speculative decoder (llama-park-fork.h, bug-log 24/32)
                // fork: --moe spec-arbiter=1: a lookup proposal is kept only when its window is expected to give at least the model draft's tokens per
                // time (spec_keep_lookup_fork); else the model drafts this round. Off: the first source with a proposal ends the round's drafting
                if (spec && spec_arbiter_on()) {
                    void common_speculative_set_keep_fork(bool (*f)(void *, llama_seq_id, int, int), void * ud);
                    common_speculative_set_keep_fork([](void * ud, llama_seq_id seq, int n_prop, int match) -> bool {
                        auto * self = (server_context_impl *) ud;
                        if (seq < 0 || (size_t) seq >= self->slots.size()) { return true; }
                        server_slot & slot = self->slots[seq];
                        if (!slot.spec_window_on() || self->joint_rests) { return true; }   // a resting draft is no other choice
                        const int n_max = common_speculative_get_draft_params(self->spec.get(), seq).n_max;
                        slot.spec_win.beside = &slot.spec_win_mtp;
                        slot.spec_win_mtp.n_conf = 0;   // the confidences of the last round's drafts say nothing about this one
                        const bool keep = spec_keep_lookup_fork(slot.spec_win.rate(n_prop, match), slot.spec_win_mtp.rate(n_max));
                        if (!keep) { slot.spec_win.dropped(); }
                        slot.spec_arb[keep ? 1 : 0]++;
                        return keep;
                    }, this);
                    SRV_INF("%s", "spec arbiter on: a lookup proposal is weighed against the model draft every round\n");
                }
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                if (params_base.speculative.has_synth()) {
                    return false;
                }
            }
        }

        if (ctx_dft && spec) {   // fork: a draft whose setup failed is dropped below; its probe decode threw and ended the server
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            const bool had_draft = ctx_dft != nullptr;
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
            if (had_draft) {   // fork: a draft refused at its setup leaves the target as spec_drop_fork does: its area of the pool and its rows go back
                void llama_draft_unload_fork(llama_context * ctx);   // src/llama-context.cpp
                llama_draft_unload_fork(ctx_tgt);
            }
        }

        if (!spec && params_base.speculative.has_synth()) {
            SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }

        // the copy shares the KV cells between 2 slots, and shifting a shared cell would move it for both
        {
            // a part of a sequence can be copied only if all of its cells are kept
            const auto is_exact = [](common_context_seq_rm_type type) {
                return type != COMMON_CONTEXT_SEQ_RM_TYPE_PART;
            };
            share_prompt_exact = is_exact(ctx_tgt_seq_rm_type) || (ctx_dft && is_exact(ctx_dft_seq_rm_type))
                || n_swa > 0;   // fork: a sliding window keeps only the cells before the donor's last token

            // fork: RS too (a recurrent model with its draft): seq_cp takes a pending rollback along
            const auto is_supported = [](common_context_seq_rm_type type) {
                return type == COMMON_CONTEXT_SEQ_RM_TYPE_PART || type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL || type == COMMON_CONTEXT_SEQ_RM_TYPE_RS;
            };

            const char * reason = nullptr;
            if (params_base.n_parallel < 2) {
                reason = "single slot";
            } else if (!params_base.kv_unified) {
                reason = "it needs --kv-unified";
            } else if (params_base.ctx_shift) {
                reason = "not compatible with --context-shift";
            } else if (params_base.n_cache_reuse > 0) {
                reason = "not compatible with --cache-reuse";
            } else if (!is_supported(ctx_tgt_seq_rm_type)) {
                reason = "not supported by the memory of this model";
            } else if (ctx_dft && !is_supported(ctx_dft_seq_rm_type)) {
                reason = "not supported by the memory of the draft model";
            } else if (!llama_uses_kv_rows(ctx_tgt)) {
                reason = "the model does not use KV rows";
            } else if (ctx_dft && !llama_uses_kv_rows(ctx_dft)) {
                reason = "the draft model does not use KV rows";
            }

            can_share_prompt = reason == nullptr;
            slot_sched.donor_exact = share_prompt_exact;

            if (can_share_prompt) {
                SRV_INF("prompt sharing between slots is enabled%s\n", share_prompt_exact ? " (copy at the end of the shared tokens only)" : "");
            } else {
                SRV_INF("prompt sharing between slots is disabled: %s\n", reason);
            }
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id      = i;
            slot.ctx_tgt = ctx_tgt;
            slot.ctx_dft = ctx_dft;
            slot.mem.init(ctx_tgt, ctx_dft);
            slot.spec    = spec.get();
            slot.n_ctx   = n_ctx_slot();

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            if (has_cap_tts()) {
                slot.tts.ctx.init(ctx_tgt, mctx);
                if (!slot.tts.is_supported()) {
                    SRV_ERR("%s", "the context cannot run the audio generation of this model\n");
                    return false;
                }
            }

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                n_slot_release++;
                state_mark_collect_fork(id_slot);   // before the next task may take the slot
                queue_tasks.pop_deferred_tasks(id_slot);
                // fork: the next save of this slot's state lands in a buffer touched now (server-spare-fork.h)
                const server_slot * s = get_slot_by_id(id_slot);
                if (prompt_cache && ctx_tgt && s && s->prompt.tokens.size() > 0 && !llama_state_seq_can_part_fork(ctx_tgt)) {   // a save in parts writes only what is new
                    prompt_cache->spare_prepare(s->prompt.tokens.size(), llama_state_seq_get_size_ext(ctx_tgt, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE));
                }
            };

            slot.callback_on_reset = [this](const server_slot & slot) {
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            slot.reset();
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel), n_embd);
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (decision.type != COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib    = 0;
            params_base.cache_idle_slots = false;
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);
            if (!params_base.cache_ram_explicit && params_base.cache_disk_path.empty()) { prompt_cache->auto_ram_on(); }   // fork: as much as no expert and no pass wants

            if (!params_base.cache_disk_path.empty()) {
                const size_t limit_size = 1024ull*1024ull*(params_base.cache_disk_max_size_mib < 0 ? 0 : params_base.cache_disk_max_size_mib);

                SRV_WRN("%s", "--cache-disk is experimental, its behavior and file format can change in the future\n");

                const auto id_tgt = llama_state_seq_compat_id(ctx_tgt);
                const auto id_dft = ctx_dft ? std::optional<uint64_t>(llama_state_seq_compat_id(ctx_dft)) : std::nullopt;
                prompt_cache->disk = std::make_unique<server_prompt_cache_disk>(
                        params_base.cache_disk_path, server_prompt_cache_disk_compat(params_base, id_tgt, id_dft), limit_size, mctx != nullptr);
                prompt_cache->disk->min_tokens = params_base.cache_disk_min_tokens;
                prompt_cache->disk->lora       = params_base.lora_adapters;
            }
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");

            if (!params_base.cache_disk_path.empty()) {
                SRV_WRN("%s", "--cache-disk needs the prompt cache, it is ignored\n");
            }
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        model_name = server_get_model_name(params_base);

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // propagate new defaults back to caller
        params = params_base;

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            return process_single_task(std::move(task), is_yielding);
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
            publish_status();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        if (params_base.cache_idle_slots) {
            if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);
                fork_marks_learn(chat_templates.get(), params_base.use_jinja);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            try {
                asr_prompt = server_chat_get_asr_prompt(model_tgt);
            } catch (const std::exception & e) {
                SRV_ERR("%s: \"asr\" chat template error: %s\n", __func__, e.what());
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mtmd_cap.vision,
                /* allow_audio           */ mtmd_cap.audio,
                /* allow_video           */ mtmd_cap.video,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* media_allow_private   */ params_base.media_allow_private_urls,
                /* force_pure_content    */ params_base.force_pure_content_parser,
                /* json_schema           */ params_base.sampling.json_schema,
                /* prompt_hints          */ params_base.prompt_hints,
            };

            {   // the shortest real prompt: one character of user text through this model's chat template (live parameter min_in_len)
                try {
                    common_chat_templates_inputs in;
                    in.use_jinja = chat_params.use_jinja;
                    in.add_generation_prompt = true;
                    common_chat_msg m; m.role = "user"; m.content = "x";
                    in.messages = { m };
                    const auto r = common_chat_templates_apply(chat_params.tmpls.get(), in);
                    const int n = (int) common_tokenize(llama_model_get_vocab(model_tgt), r.prompt.str(), true, true).size();
                    llama_moe_live_set("min_in_len", n);
                    SRV_INF("shortest prompt through the chat template: %d tokens (live parameter min_in_len)\n", n);
                } catch (const std::exception & e) {
                    SRV_WRN("could not measure the chat template minimum: %s\n", e.what());
                }
            }

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning").get<bool>();
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        return true;
    }

    server_slot * get_slot_by_id(int id_slot) {
        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    std::vector<server_slot_info> get_slot_infos() const {
        std::vector<server_slot_info> res;
        for (const server_slot & slot : slots) {
            server_slot_info info = { slot.id, slot.task.get(), slot.is_processing(), slot.t_last_used, &slot.prompt, slot.n_ctx };

            info.is_running = slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT || slot.state == SLOT_STATE_GENERATING;
            info.is_paused = slot.state == SLOT_STATE_PREEMPTED;
            info.is_alora = lora_all_alora(slot.lora);
            info.is_text_only = slot.prompt.tokens.n_media() == 0;
            info.audio_wait = slot.audio_wait;
            info.preempt_epoch = slot.preempt_epoch;
            info.n_preempt_tokens = (int32_t) slot.preempt_tokens.size();

            res.push_back(info);
        }
        return res;
    }

    // the tasks that can give or take the start of a prompt
    static bool can_share_task(const server_task & task) {
        return (task.type == SERVER_TASK_TYPE_COMPLETION || task.type == SERVER_TASK_TYPE_INFILL)
            && !task.is_parent()
            && !task.is_child()
            && !task.is_stateless()
            && task.params.cache_prompt
            && task.n_tokens_shared == 0;
    }

    // a busy slot that the task can copy the start of its prompt from, call after the prompt cache update
    server_slot_donor find_donor(const server_slot & slot, const server_task & task) {
        if (!can_share_prompt || !can_share_task(task)) {
            return {};
        }

        // the state is only valid for the same adapters, see launch_slot_with_task()
        const auto task_loras = get_task_lora(task);
        if (lora_all_alora(task_loras)) {
            return {};
        }

        auto infos = get_slot_infos();
        for (size_t i = 0; i < infos.size(); i++) {
            const server_slot & other = slots[i];
            infos[i].can_donate = other.is_processing()
                && other.task->type == task.type
                && can_share_task(*other.task)
                && are_lora_equal(other.lora, task_loras);

            const bool is_started = other.state != SLOT_STATE_IDLE && other.state != SLOT_STATE_WAIT_OTHER && other.state != SLOT_STATE_STARTED;
            infos[i].n_task_done = is_started ? other.prompt.n_tokens() : -1;
        }

        // the cached tokens are kept only if the adapters do not change
        const int32_t n_have = are_lora_equal(slot.lora, task_loras) ? slot.prompt.get_shareable_prefix(task.tokens, share_prompt_exact) : 0;

        return slot_sched.select_donor(infos, task, slot.id, n_have);
    }

    // start the slots that wait for a donor, with the start of the prompt copied from it if possible
    // call only when no token is pending in the batch: the copy takes the cells that exist now
    void start_waiting_slots() {
        for (auto & slot : slots) {
            slot.n_tokens_split = -1;
        }

        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_WAIT_OTHER || slot.id_slot_donor == -1) {
                continue;
            }

            server_slot & donor = *get_slot_by_id(slot.id_slot_donor);

            const bool same_task = donor.is_processing() && donor.task->id == slot.id_task_donor;
            const bool is_pending = same_task &&
                (donor.state == SLOT_STATE_WAIT_OTHER || donor.state == SLOT_STATE_STARTED || donor.state == SLOT_STATE_PROCESSING_PROMPT);

            const int32_t n_donor = same_task && are_lora_equal(donor.lora, slot.lora)
                ? donor.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact) : 0;

            const bool past_split = donor.state == SLOT_STATE_PROCESSING_PROMPT && donor.prompt.n_tokens() > slot.n_tokens_donor;
            if (is_pending && n_donor < slot.n_tokens_donor && !past_split) {
                // the nearest split first, the donor goes on to the next one after the copy
                if (share_prompt_exact && (donor.n_tokens_split == -1 || donor.n_tokens_split > slot.n_tokens_donor)) {
                    donor.n_tokens_split = slot.n_tokens_donor;
                }
                continue;
            }

            const int32_t n_have = slot.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact);

            if (n_donor > n_have) {
                SLT_INF(slot, "copying the first %d tokens of the prompt from slot %d (n_have = %d, n_wait = %d)\n", n_donor, donor.id, n_have, slot.n_tokens_donor);
                SLT_DBG(slot, "%s", "__TEST_TAG_SHARE_PROMPT__\n");

                donor.copy_prefix_to(slot, n_donor, share_prompt_exact);
            } else {
                SLT_WRN(slot, "nothing to copy from slot %d (n_donor = %d, n_have = %d, n_wait = %d)\n", donor.id, n_donor, n_have, slot.n_tokens_donor);
            }

            slot.id_slot_donor  = -1;
            slot.id_task_donor  = -1;
            slot.n_tokens_donor = 0;

            slot.state = SLOT_STATE_STARTED;
        }
    }

    // save idle slots (except id_slot_keep) to the prompt cache; with a unified KV cache, also clear them
    void cache_idle_slots(int32_t id_slot_keep = -1) {
        if (!params_base.cache_idle_slots) {
            return;
        }

        for (auto & slot : slots) {
            if (slot.id != id_slot_keep && !slot.is_processing()) {
                SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

                if (slot.prompt_save(*prompt_cache)) {
                    SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                    prompt_cache->update();
                }

                if (params_base.kv_unified) {
                    // [TAG_IDLE_SLOT_CLEAR]
                    slot.prompt_clear();
                }
            }
        }
    }

    // call only when the task is sure to launch on the slot
    // fork: a model without the expert pool starts with a small context; a longer request (prompt + answer) makes it grow, on the cards, else in RAM.
    // The text in the KV is kept. False: other slots are busy, try again when they are done. No growth possible: the prompt is cut as before.
    bool ctx_grow_for(const server_task & task) {
        const int64_t n_gen = task.params.n_predict > 0 ? task.params.n_predict : CTX_GROW_ANSWER_FORK;
        const int64_t n_min = task.params.n_predict > 0 ? n_gen : (int64_t) llama_moe_live_get("def_out_len");
        const auto steps = ctx_grow_steps((uint64_t) task.tokens.size() + n_gen + 1, (uint64_t) task.tokens.size() + n_min + 1);
        if (steps.empty()) { return true; }
        for (const auto & slot : slots) {
            if (slot.is_processing()) { return false; }
        }
        ctx_grow(steps, (uint64_t) task.tokens.size() + n_min + 1 > (uint64_t) n_ctx_slot());   // the wish for a longer answer alone never moves the KV to RAM
        ctx_grow_full = 0;   // a new request may find room again
        return true;
    }

    // fork: an answer that comes near the end of the context makes it grow between two rounds, instead of being cut
    int32_t ctx_grow_full = 0;   // the context size at which an answer found no room to grow (not tried again for every token)
    void ctx_grow_answer(const server_slot & slot) {
        const int32_t n = slot.prompt.n_tokens(), left = slot.n_remaining();
        if (n + CTX_GROW_NEAR_FORK < slot.n_ctx || ctx_grow_full == slot.n_ctx) { return; }
        const auto steps = ctx_grow_steps((uint64_t) n + (left >= 0 ? left : CTX_GROW_ANSWER_FORK) + 1, (uint64_t) n + 2 * CTX_GROW_NEAR_FORK);
        if (!steps.empty() && !ctx_grow(steps, true)) { ctx_grow_full = slot.n_ctx; }
    }

    // the sizes to try; empty: nothing to grow, or the context is not ours to grow
    std::vector<uint32_t> ctx_grow_steps(uint64_t n_need, uint64_t n_least) {
        static const bool on = !llama_moe_get_opt("ctx-grow") || atoi(llama_moe_get_opt("ctx-grow")) != 0;   // --moe ctx-grow=0: a fixed context
        if (!on || params_base.fork_off || params_base.ctx_old > 0 || params_base.kv_unified_per_slot > 0 || params_base.ctx_shift || !llama_get_memory(ctx_tgt)) { return {}; }
        uint32_t cap = llama_model_n_ctx_train(model_tgt);
        if (params_base.ctx_cap > 0) { cap = std::min(cap, params_base.ctx_cap); }
        auto steps = ctx_grow_steps_fork(n_ctx_slot(), n_need, cap, n_least);
        if (steps.empty()) { return steps; }
        llama_tuning_info ti;
        llama_get_tuning_info(ctx_tgt, &ti);
        if (ti.kvt_n > 0 || ti.moe_active) { steps.clear(); }   // the pool grows its KV by itself
        return steps;
    }

    // must: the KV may go to RAM when the cards have no room
    bool ctx_grow(const std::vector<uint32_t> & steps, bool must) {
        bool ok = false;
        for (const bool host : { false, true }) {
            if (host && !must) { break; }
            for (const uint32_t n : steps) {
                if (!ok) { ok = llama_kv_grow(ctx_tgt, n, host); }
            }
        }
        if (ctx_dft && ok && !llama_kv_grow(ctx_dft, llama_n_ctx_seq(ctx_tgt), false) && !llama_kv_grow(ctx_dft, llama_n_ctx_seq(ctx_tgt), true)) {
            SRV_WRN("the draft's context stays at %u tokens\n", llama_n_ctx_seq(ctx_dft));
        }
        n_ctx = llama_n_ctx(ctx_tgt);
        for (auto & slot : slots) { slot.n_ctx = n_ctx_slot(); }
        if (prompt_cache && !prompt_cache->auto_ram) { prompt_cache->limit_tokens = n_ctx; }
        return ok;
    }

    void update_prompt_cache(server_slot & slot, const server_task & task) {
        SRV_TRC("%s", "updating prompt cache\n");

        const int64_t t_start = ggml_time_us();

        slot.prompt_save(*prompt_cache);

        const int64_t t_saved = ggml_time_us();

        const auto lora = get_task_lora(task);

        if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
            slot.prompt_clear();

            // with a unified KV cache, the restore can fail because idle slots still hold the cells it needs
            // the cache entry is kept on failure, so free those slots and retry once
            if (params_base.kv_unified && params_base.cache_idle_slots) {
                cache_idle_slots(slot.id);

                SLT_INF(slot, "%s", "retrying prompt restore after clearing idle slots\n");

                if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
                    slot.prompt_clear();
                }
            }
        }

        const int64_t t_loaded = ggml_time_us();

        prompt_cache->update();

        // fork: the split at WARN (where a GLM switch's 280-350 ms goes); the engine's "state get" / "state set" lines split save and load further
        SRV_WRN("prompt cache update took %.2f ms: save %.2f ms, load %.2f ms (with the free of the loaded copy), update %.2f ms\n", (ggml_time_us() - t_start) / 1000.0,
                (t_saved - t_start) / 1000.0, (t_loaded - t_saved) / 1000.0, (ggml_time_us() - t_loaded) / 1000.0);
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    //       - move slot to level 2 cache instead of removing?
    //       - instead of purging, try to store and resume later?
    bool try_clear_idle_slots() {
        bool res = false;

        if (!params_base.kv_unified) {
            return res;
        }

        for (auto & slot : slots) {
            if (slot.is_processing()) {
                continue;
            }

            if (slot.prompt.n_tokens() > 0) {
                SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

                slot.prompt_clear();

                res = true;

                // clear slots one by one
                break;
            }
        }

        return res;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    // per-request lora if given, otherwise the global config
    std::vector<common_adapter_lora_info> get_task_lora(const server_task & task) const {
        return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        {   // fork: a request starts: the MoE cache takes the next decode call as its prompt's first, the key of its topic from the request's own text
            // (a chat request's user input), else from the whole prompt
            const bool         own = !task.params.fork_own_tokens.empty();
            const llama_tokens pt  = own ? task.params.fork_own_tokens : task.tokens.get_text_tokens();
            llama_moe_request_begin_fork(pt.data(), (int32_t) pt.size(), own);
        }

        bool common_reads_rows_fork(const llama_model * model);   // common.cpp
        if (task.type != SERVER_TASK_TYPE_TTS && common_reads_rows_fork(llama_get_model(ctx_tgt))) {
            send_error(task, "This model only speaks: use /v1/audio/speech", ERROR_TYPE_NOT_SUPPORTED);
            return false;
        }

        auto task_loras = get_task_lora(task);

        // the state can come from the prompt cache, so it is compared with its own lora config, not with the one of the last task
        if (!are_lora_equal(task_loras, slot.prompt.lora)) {
            // if lora has changed, check to see if the cache should be cleared
            if (lora_should_clear_cache(slot.prompt.lora, task_loras)) {
                SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.prompt.lora.size(), task_loras.size());
                slot.prompt.clear();
            } else {
                SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
            }
        }
        slot.lora = task_loras;

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        slot.prompt.lora = slot.lora;

        slot.prompt.n_system = -1;
        slot.prompt.last_user_pos = task.params.message_spans.last_user_message_pos();
        for (const auto & span : task.params.message_spans.spans) {
            if (span.role == COMMON_CHAT_ROLE_USER) {
                slot.prompt.n_system = (int32_t) span.pos;
                break;
            }
        }

        if (!task.tokens.validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        if (task.type == SERVER_TASK_TYPE_TTS) {
            GGML_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
            }
            // mtmd_helper always re-eval the whole prompt
            slot.prompt_clear();
            task.tts_inp.data.seq_id = slot.id;
            const int32_t ret = slot.tts.ctx.set_input(task.tts_inp.get());
            if (ret == 2) {
                send_error(task, "invalid TTS input: the model may not support \"speed\", \"loudness\", \"cfg_scale\", \"flow_steps\" or \"seconds\", see the server log", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            if (ret != 0) {
                send_error(task, "failed to process TTS prompt", ERROR_TYPE_SERVER);
                return false;
            }
        }

        // realtime transcription: the rows come from the audio stream, the helper may bias some tokens
        if (task.type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            auto sparams = mtmd_audio_stream_params_default();
            sparams.prompt   = asr_prompt.data();
            sparams.n_prompt = asr_prompt.size();
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, sparams));
            if (!slot.audio_stream) {
                send_error(task, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                return false;
            }
            if (!asr_prompt.empty()) {
                for (const auto & b : mtmd_helper::audio_stream_logit_bias(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
            }
        }

        // initialize samplers
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

            bool use_backend_sampling = task.params.sampling.backend_sampling;

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // TODO: check verify if this actually works with TTS
            use_backend_sampling &= task.type != SERVER_TASK_TYPE_TTS;

            // TODO: tmp until backend sampling is fully implemented
            if (use_backend_sampling) {
                llama_set_sampler(ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
            } else {
                llama_set_sampler(ctx_tgt, slot.id, nullptr);
            }

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }
        } else {
            slot.smpl.reset();
        }

        // the per-request limit takes priority over the global one
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

        slot.task = std::make_unique<const server_task>(std::move(task));

        if (slot.task->type == SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->is_child()
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
        }

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.prompt_clear();
            slot.init_sampler();
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // no prompt either, the session appends text and audio and asks for responses with its controls
        if (slot.task->type == SERVER_TASK_TYPE_REALTIME) {
            slot.rt = std::make_unique<server_realtime_slot>(ctx_tgt, mctx, slot.id, slot.n_ctx, slot.task->params.sampling,
                                                             queue_results, slot.task->id, slot.task->index);
            slot.prompt_clear();
            slot.stats.update_prompt_start();
            slot.state      = SLOT_STATE_GENERATING;
            slot.audio_wait = true;
            send_partial_response(slot, {}, false, true);
        }

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT_CONTEXT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT_TOKEN;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        const bool hit_token_or_context_limit = slot.stop == STOP_TYPE_LIMIT_TOKEN || slot.stop == STOP_TYPE_LIMIT_CONTEXT;

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        // Still trim the line if the token or context limit stopped generation.
                        if (!hit_token_or_context_limit) {
                            slot.stop = STOP_TYPE_LIMIT_INDENTATION;
                            SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                        }
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.stop == STOP_TYPE_NONE && slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT_TIME;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(ctx_tgt, idx, n_probs_request);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
            res->tokens.assign(1, tkn.tok);
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            { llama_tuning_info ti; llama_get_tuning_info(ctx_tgt, &ti); slot.stats.tuning_end(ti); }
            res->stats = slot.stats;
        }

        queue_results.send(std::move(res));
    }

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<server_task_result_tts>();

        res->id          = slot.task->id;
        res->index       = slot.task->index;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = {};
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = std::move(slot.generated_tokens);
        }
        { llama_tuning_info ti; llama_get_tuning_info(ctx_tgt, &ti); slot.stats.tuning_end(ti); }
        llama_moe_request_end_fork();   // fork: the request is over: per-request files of the MoE cache to disk
        res->stats           = slot.stats;
        res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        queue_results.send(std::move(res));
    }

    void send_embedding(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        const auto & pool = slot.task->pool;
        if (!pool.groups.empty()) {
            // join the spans of each group: mean weighted by n_tokens, or the first / last span for cls / last
            const auto pooling = llama_pooling_type(slot.ctx_tgt);
            std::vector<int32_t> n_span_tokens(LLAMA_MAX_POOL_SPANS + 1, 0);
            for (const int32_t id : pool.span) {
                n_span_tokens[id]++;
            }
            for (const auto & group : pool.groups) {
                std::vector<float> sum(n_embd_out, 0.0f);
                int32_t n_tokens = 0;
                for (size_t k = 0; k < group.size(); k++) {
                    const int32_t id = group[k];
                    const float * embd = llama_get_embeddings_pool_span(slot.ctx_tgt, id);
                    if (embd == nullptr) {
                        send_error(slot, "failed to get the embeddings of a pool group", ERROR_TYPE_SERVER);
                        return;
                    }
                    if (pooling == LLAMA_POOLING_TYPE_MEAN) {
                        for (int j = 0; j < n_embd_out; j++) {
                            sum[j] += embd[j] * n_span_tokens[id];
                        }
                        n_tokens += n_span_tokens[id];
                    } else if ((pooling == LLAMA_POOLING_TYPE_CLS && k == 0) || (pooling == LLAMA_POOLING_TYPE_LAST && k + 1 == group.size())) {
                        std::copy(embd, embd + n_embd_out, sum.begin());
                    }
                }
                if (pooling == LLAMA_POOLING_TYPE_MEAN) {
                    for (float & v : sum) {
                        v /= n_tokens;
                    }
                }
                common_embd_normalize(sum.data(), embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
            }
            queue_results.send(std::move(res));
            return;
        }

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.tokens[i].seq_id);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const server_slot & slot, const common_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<server_task_result_decision>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const auto & decision = slot.task->decision;

        if (decision.pooled) {
            const float * embd = llama_get_embeddings_seq(slot.ctx_tgt, slot.id);
            if (embd == nullptr) {
                send_error(slot, "failed to get the class scores", ERROR_TYPE_SERVER);
                return;
            }
            res->scores.assign(embd, embd + llama_model_n_embd_out(model_tgt));
        } else if (!decision.labels.empty()) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            const size_t  n_out   = decision.label_groups.empty() ? decision.labels.size() : decision.label_groups.size();
            GGML_ASSERT(decision.label_pos.empty() || decision.label_pos.size() == n_out);
            size_t i = 0;
            for (size_t o = 0; o < n_out; o++) {
                const int32_t i_out  = decision.label_pos.empty() ? i_batch : i_batch - (slot.task->n_tokens() - 1 - decision.label_pos[o]);
                const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_out);
                if (logits == nullptr) {
                    send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
                    return;
                }
                const size_t n = decision.label_groups.empty() ? 1 : decision.label_groups[o];
                GGML_ASSERT(n > 0 && i + n <= decision.labels.size());
                float score = -INFINITY;
                for (size_t j = i; j < i + n; j++) {
                    GGML_ASSERT(decision.labels[j] >= 0 && decision.labels[j] < n_vocab);
                    score = std::max(score, logits[decision.labels[j]]);
                }
                res->scores.push_back(score);
                i += n;
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.size(); ++i) {
                if (batch.tokens[i].output && batch.tokens[i].seq_id == slot.id) {
                    idx.push_back(i);
                }
            }
            const int32_t pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
            };

            // joint head (decision model): one score per option span
            for (size_t i = 0; i < decision.span_types.size(); i++) {
                if (decision.span_types[i] != LLAMA_POOL_SPAN_TYPE_DECISION_OPTION) {
                    continue;
                }
                const float * embd = llama_get_embeddings_pool_span(slot.ctx_tgt, i + 1);
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = llama_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
            GGML_ASSERT(decision.column >= 0 && decision.column < n_embd_out);

            for (const int32_t marker : decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", ERROR_TYPE_SERVER);
                    return;
                }
                if (decision.pointer < 0) {
                    res->scores.push_back(embd[decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        SLT_DBG(slot, "%s", "sending decision result\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.tokens[i].seq_id);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (int id : slot_sched.get_free_slots(get_slot_infos(), n_slots_needed, exclude_id_slot)) {
            free_slots.push_back(get_slot_by_id(id));
        }
        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            // keep the state that the child task is about to overwrite
            if (prompt_cache && slot->prompt_save(*prompt_cache)) {
                prompt_cache->update();
            }

            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    // fork: the state a prompt call saved on its way (llama_state_mark_fork) becomes the slot's checkpoint when its request has ended: nothing of it in the request's time
    int id_task_mark = -1;
    void state_mark_collect_fork(int id_slot) {
        LLAMA_API size_t llama_state_mark_take_fork(llama_context * ctx, llama_seq_id seq, uint8_t * dst, llama_pos * pos_min, llama_pos * pos_max);   // src/llama-context.cpp (no header edit)
        server_slot * slot = get_slot_by_id(id_slot);
        llama_pos p0 = -1, p1 = -1;
        const size_t size = slot && ctx_tgt ? llama_state_mark_take_fork(ctx_tgt, id_slot, nullptr, &p0, &p1) : 0;
        if (size == 0) { return; }
        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        ckpt->id_task = id_task_mark;
        ckpt->update_pos(p1 + 1, p0, p1);   // text prompts only: a position is a token's place
        const bool asked = ggml_backend_host_ask_fork(size);   // as common_prompt_checkpoint::update_tgt
        try { ckpt->data_tgt.resize(size); } catch (...) { if (asked) { ggml_pheap_lent_fork(false); } throw; }
        if (asked) { ggml_pheap_lent_fork(false); }
        (void) llama_state_mark_take_fork(ctx_tgt, id_slot, ckpt->data_tgt.data(), &p0, &p1);
        auto & list = slot->prompt.checkpoints;
        if (p1 + 1 > slot->prompt.n_tokens()) { return; }   // the slot's prompt was cleared or shortened since
        auto at = list.begin();
        while (at != list.end() && (*at)->n_tokens < ckpt->n_tokens) { ++at; }
        if (at != list.end() && (*at)->n_tokens == ckpt->n_tokens) { return; }
        list.insert(at, std::move(ckpt));
        while (list.size() > (size_t) params_base.n_ctx_checkpoints) { list.erase(list.begin()); }
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max) {
        const int id_task = slot.task->id;

        // the checkpoints of the current task, of the last min-step tokens and the oldest one are kept
        // before the last min-step tokens, only the newest checkpoint of every min-step span is kept
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;

            int64_t next = n_tokens_new;
            for (auto it = slot.prompt.checkpoints.end(); it != slot.prompt.checkpoints.begin(); ) {
                --it;
                const auto & cur = **it;

                const bool keep =
                    cur.id_task == id_task ||
                    it == slot.prompt.checkpoints.begin() ||
                    cur.n_tokens + params_base.checkpoint_min_step >= n_tokens_new ||
                    cur.n_tokens + params_base.checkpoint_min_step <= next;

                if (!keep) {
                    SLT_TRC(slot, "erasing context checkpoint too close to a later one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                            cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

                    it = slot.prompt.checkpoints.erase(it);
                    continue;
                }

                next = cur.n_tokens;
            }
        }

        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            // make room for the new checkpoint, if needed
            const auto & cur = *slot.prompt.checkpoints.front();

            SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

            slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
        }

        // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                if ((*it)->n_tokens == n_tokens_new) {
                    SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", (*it)->n_tokens);
                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        }

        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *ckpt;

        cur.id_task = id_task;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

        cur.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        cur.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        // stash the draft's speculative state with the checkpoint
        common_speculative_get_state(spec.get(), slot.id, cur.data_spec);

        slot.prompt.checkpoints.push_back(std::move(ckpt));

        SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
    }

    // checkpoints are appended to the slot save file, after the llama state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

    template <typename Buf>
    static bool ckpt_read_buf(std::ifstream & ifs, Buf & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // check the size against the bytes left in the file before allocating, the size field may be corrupted
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
    }

    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    template <typename Buf>
    static void ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // returns false if the appendix could not be written completely
    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        if (slot.prompt.checkpoints.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        const uint32_t count   = (uint32_t) slot.prompt.checkpoints.size();
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto & ckpt : slot.prompt.checkpoints) {
            const auto & cur = *ckpt;
            ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
            ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
            ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
            ckpt_write_buf(ofs, cur.data_tgt,  n_written);
            ckpt_write_buf(ofs, cur.data_dft,  n_written);
            ckpt_write_buf(ofs, cur.data_spec, n_written);
        }
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const {
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset; // bytes after the llama state payload
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        uint32_t count   = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
            return 0;
        }
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
            !ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
            SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::list<std::shared_ptr<common_prompt_checkpoint>> checkpoints;
        for (uint32_t i = 0; i < count; ++i) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            auto & cur = *ckpt;
            cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
            if (!ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
                !ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
                !ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
                !ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
                SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
            if (cur.data_tgt.empty()) {
                SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            checkpoints.push_back(std::move(ckpt));
            if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                checkpoints.pop_front();
            }
        }
        // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
        if (ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back()->data_dft.empty()) {
            const bool ok = checkpoints.back()->load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
            if (!ok) {
                SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
                for (auto & cur : checkpoints) {
                    cur->clear_dft();
                }
            }
        }
        slot.prompt.checkpoints.assign(checkpoints.begin(), checkpoints.end());
        SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
        return n_read;
    }

    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the llama state payload holds the target context only
    static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

    // returns false if the draft state could not be written completely
    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (ctx_dft != nullptr) {
            data_dft.resize(llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE));
            llama_state_seq_get_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }
        common_speculative_get_state(spec.get(), slot.id, data_spec);
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write_buf(ofs, data_dft,  n_written);
        ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const {
        if (ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
        }
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
            return 0;
        }
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
            !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        if (!data_dft.empty()) {
            if (ctx_dft == nullptr ||
                llama_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                if (ctx_dft != nullptr) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                }
                SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
                return n_read;
            }
        }
        if (!data_spec.empty()) {
            common_speculative_set_state(spec.get(), slot.id, data_spec);
        }
        SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
        return n_read;
    }

    // returns false to decline the task, it is offered again after the decode is done
    bool process_single_task(server_task && task, bool is_yielding) {
        // while yielding, an encode / decode is running and only reading the server state is safe
        if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET) {
            SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_REALTIME:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:
                {
                    if (task.need_sampling() && !decision.can_generate()) {
                        send_error(task, "This model is a decision model without text generation, use /v1/systemone", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    if (!ctx_grow_for(task)) {   // fork: the context must grow for this request, and other slots still use it
                        SRV_DBG("the context grows once the other slots are done, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const auto plan = slot_sched.select(get_slot_infos(), task, get_task_lora(task), prompt_cache.get());

                    server_slot * slot = plan.id_slot == -1 ? nullptr : get_slot_by_id(plan.id_slot);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    std::vector<server_slot *> child_slots;
                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                    }

                    // the task is not deferred past this point
                    if (plan.update_cache && prompt_cache) {
                        update_prompt_cache(*slot, task);
                    }

                    const auto donor = find_donor(*slot, task);

                    if (task.is_parent()) {
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    if (donor.id_slot != -1) {
                        const server_slot & slot_donor = *get_slot_by_id(donor.id_slot);

                        SLT_INF(*slot, "waiting for slot %d to process the first %d tokens of the prompt\n", donor.id_slot, donor.n_tokens);
                        SLT_DBG(*slot, "%s", "__TEST_TAG_WAIT_DONOR_SLOT__\n");

                        slot->id_slot_donor  = donor.id_slot;
                        slot->id_task_donor  = slot_donor.task->id;
                        slot->n_tokens_donor = donor.n_tokens;

                        slot->state = SLOT_STATE_WAIT_OTHER;
                    }

                    cache_idle_slots();
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else if (slot->rt) {
                        // a cancel acts now, everything else runs after what is already queued
                        if (task.params.control_action == SERVER_CONTROL_ACTION_RESPONSE_CANCEL) {
                            slot->rt->cancel();
                        } else {
                            slot->rt->push({
                                task.params.control_action,
                                std::move(task.params.control_text),
                                std::move(task.params.control_audio),
                                task.params.control_response,
                            });
                        }
                        slot->audio_wait = false;
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                const int32_t ret = mtmd_audio_stream_flush(stream, task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END);
                                // a non-final commit completes its item once the rows of its audio are decoded
                                if (ret == 0 && task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT) {
                                    slot->audio_commit_rows.push_back(mtmd_audio_stream_get_n_rows_flushed(stream));
                                }
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->metrics             = metrics;

                    if (prompt_cache && prompt_cache->disk) {
                        res->cache_disk = prompt_cache->disk->get_stats();
                    }

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();

                    int n_idle_slots = 0;

                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot.to_json(slots_debug == 0));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    std::vector<char> packed;
                    try {
                        packed = slot->prompt.tokens.serialize();
                    } catch (const std::exception & err) {
                        send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);
                    const size_t nwrite = llama_state_seq_save_file(
                        ctx_tgt, filepath.c_str(), slot->id,
                        reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
                    if (nwrite == 0) {
                        send_error(task, "Unable to save slot", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_ckpt = 0;
                    if (!save_slot_checkpoints(filepath, *slot, nwrite_ckpt)) {
                        send_error(task, "Unable to save slot: incomplete context checkpoints", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_dft = 0;
                    if (!save_slot_draft(filepath, *slot, nwrite_dft)) {
                        send_error(task, "Unable to save slot: incomplete draft state", ERROR_TYPE_SERVER);
                        break;
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nwrite + nwrite_ckpt + nwrite_dft;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    size_t nread = 0;
                    try {
                        size_t n_packed = 0;
                        llama_tokens packed;
                        nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, nullptr, 0, &n_packed);
                        if (nread != 0) {
                            packed.resize(std::max<size_t>(1, n_packed));
                            nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, packed.data(), packed.size(), &n_packed);
                        }
                        if (nread == 0) {
                            throw std::runtime_error("No available space in KV cache or invalid slot save file");
                        }
                        packed.resize(n_packed);

                        server_tokens restored = server_tokens::deserialize(packed, mctx != nullptr);

                        if (restored.size() > (size_t) slot->n_ctx) {
                            throw std::runtime_error("Restored prompt does not fit in the slot context");
                        }

                        if (!restored.validate(ctx_tgt)) {
                            throw std::runtime_error("Invalid tokens in slot save file");
                        }

                        slot->prompt.clear();
                        slot->prompt.tokens = std::move(restored);
                    } catch (const std::exception & err) {
                        slot->prompt_clear();
                        send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    // nread is the end offset of the llama state payload within the file
                    const size_t nread_ckpt = load_slot_checkpoints(filepath, nread, *slot);
                    const size_t nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, *slot);

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nread + nread_ckpt + nread_dft;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    slot->prompt_clear();

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
        }

        return true;
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (int pass = 0; pass < 2; ++pass) {
            for (auto & slot : slots) {
                const bool is_child = slot.is_processing() && slot.task->is_child();
                if (is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot);
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot->release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();

                // the failed batch may not have reached the memory, so the cached prompt cannot be trusted
                slot.prompt_clear();
            }
        }
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    server_pause_fork pause_fork;   // fork: --moe answer-pause: the rounds that held an answer and a piece of a prompt
    int64_t t_round_fork  = 0;      // when the last such round started, 0: the last round was another kind
    int32_t n_round_fork  = 0;      // its prompt tokens
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);

        // complete the commits whose rows have their text sampled, before the new rows: their text goes to the next item
        const int64_t n_rows = mtmd_audio_stream_get_n_rows(slot.audio_stream.get());
        while (!slot.audio_commit_rows.empty() && slot.audio_commit_rows.front() <= n_rows) {
            slot.audio_commit_rows.pop_front();
            auto res = std::make_unique<server_task_result_cmpl_partial>();
            res->id                   = slot.task->id;
            res->index                = slot.task->index;
            res->n_decoded            = slot.stats.n_gen;
            res->n_prompt_tokens      = slot.task->n_tokens();
            res->res_type             = slot.task->params.res_type;
            res->oaicompat_model      = slot.task->params.oaicompat_model;
            res->oaicompat_cmpl_id    = slot.task->params.oaicompat_cmpl_id;
            res->audio_commit_drained = true;
            queue_results.send(std::move(res));
        }

        if (n > 0) {
            // new sequence (e.g. live ASR restart): drop the old one, the text goes on in a new line
            if (mtmd_audio_stream_is_seq_start(slot.audio_stream.get())) {
                slot.prompt_clear();
                if (slot.n_sent_text > 0) {
                    completion_token_output sep;
                    sep.tok          = LLAMA_TOKEN_NULL;
                    sep.text_to_send = "\n";
                    slot.generated.append(common_chat_input(sep.text_to_send));
                    slot.n_sent_text += sep.text_to_send.size();
                    send_partial_response(slot, sep, false);
                }
            }
            const float * rows = mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        // end of stream
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.release();
        return false;
    }

    // fork: a model draft is on or off: it starts on, the rounds of the answers measure it against rounds without drafts (spec_window_fork::pays),
    // and when it does not pay it is unloaded once, between two requests: context, weights and its part of the pool, which the experts take. It never comes back
    // in this process; the next start picks from the stored paces (common_spec_auto). --moe draft-unload=0 keeps it
    bool spec_unload_can_fork() const {
        static const bool on = [] { const char * o = llama_moe_get_opt("draft-unload"); return !o || atoi(o) != 0; }();
        // not the folded MTP layer (part of the target's graph) and not with a disk prompt cache (its files are keyed by the draft)
        return on && spec && ctx_dft && !params_base.speculative.has_synth() && !llama_mtp_fold_on_fork(model_tgt) && !(prompt_cache && prompt_cache->disk);
    }
    // With other requests running the draft cannot go at once: new requests wait
    // in SLOT_STATE_STARTED, the running ones end, the draft goes at the top of update_slots, the waiting ones start
    // several users answer with a model draft loaded: is it worth its time this round (common/spec-joint-fork.h)? true: it rests
    spec_joint_fork joint;
    int64_t joint_t = 0, joint_built = 0;
    double  joint_tok = 0.0;
    size_t  joint_who = 0;
    bool    joint_busy = false, joint_rests = false;
    bool spec_joint_round_fork() {
        if (!ctx_dft || ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL || ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) { return false; }
        int users = 0; double tok = 0.0; size_t who = 0; bool busy = false;
        for (const auto & s : slots) {
            if (s.state == SLOT_STATE_IDLE) { continue; }
            if (s.state != SLOT_STATE_GENERATING || !s.can_speculate() || !s.draft_req || !s.spec_window_on() || s.task->type == SERVER_TASK_TYPE_TTS || s.task->type == SERVER_TASK_TYPE_REALTIME) { busy = true; continue; }
            users++; tok += s.stats.n_gen; who = who * 1000003 + (size_t) s.task->id + 1;
        }
        const int64_t now = ggml_time_us(), built = llama_graph_built_us_fork();
        if (joint_t > 0) { joint.round(users, (double) (now - joint_t), tok - joint_tok, busy || joint_busy || who != joint_who, (double) (built - joint_built)); }
        joint_t = now; joint_built = built; joint_tok = tok; joint_who = who; joint_busy = busy;
        if (joint.why[0]) { SRV_WRN("DECISION joint_draft: %s\n", joint.why); joint.why[0] = 0; }
        for (auto & s : slots) { if (s.state == SLOT_STATE_GENERATING) { s.spec_win_users(users > 1, joint.waits(users)); } }
        const bool rests = users > 1 && !joint.on(users);
        common_speculative_rest_fork(spec.get(), rests, !busy);
        return rests;
    }
    double pad_pass_us = 0.0, pad_row_us = 0.0;   // a pass and each of its rows, measured at the start (0: not known, no draft is filled up)
    long   pad_rounds  = 0;
    // joint draft rounds of users with drafts of different lengths (common/spec-pad-fork.h): called when every draft of the round is made
    void spec_pad_round_fork(std::vector<server_slot *> & gen) {
        if (!spec || gen.size() < 2 || pad_pass_us <= 0.0 || (params_base.kv_unified && !llama_model_is_recurrent(model_tgt) && !llama_model_is_hybrid(model_tgt)) ||
            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL || ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO || ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) { return; }
        int most = params_base.n_batch / (int) gen.size() - 1;   // a rejected row is taken back: within what the recurrent states keep
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) { most = std::min(most, (int) llama_n_rs_seq(ctx_tgt)); }
        if (ctx_dft && ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) { most = std::min(most, (int) llama_n_rs_seq(ctx_dft)); }
        std::vector<int> len, cap;
        for (const server_slot * s : gen) {
            const int  l    = 1 + (int) s->spec_draft.size();
            const bool can  = s->can_speculate() && s->inp_embd.empty() && !s->spec_is_replay && s->sampled != LLAMA_TOKEN_NULL;
            int        room = std::min(most, s->n_ctx - s->prompt.n_tokens() - 2);
            if (s->n_remaining() > 0) { room = std::min(room, s->n_remaining() - 1); }
            len.push_back(l);
            cap.push_back(can ? std::max(l, 1 + room) : l);
        }
        const std::vector<int> to = spec_pad_fork(len, cap, pad_pass_us, pad_row_us);
        if (to == len) { return; }
        for (size_t i = 0; i < gen.size(); ++i) {
            server_slot & s = *gen[i];
            if (s.spec_draft.empty() && to[i] > 1) { common_speculative_filled_fork(spec.get(), s.id); }
            const bool q = !s.spec_draft_q.empty();   // drafts taken by chance: a row filled in was "drawn" for certain
            while ((int) s.spec_draft.size() + 1 < to[i]) {
                s.spec_draft.push_back(s.sampled);
                if (q) { s.spec_draft_q.push_back({ { s.sampled, 0.0f, 1.0f } }); }
            }
        }
        if (pad_rounds++ == 0) { SRV_WRN("joint draft rounds: a shorter draft is filled up to its neighbour's length (a pass costs %.1f ms, a row %.2f ms)\n", pad_pass_us / 1e3, pad_row_us / 1e3); }
    }
    bool draft_drain      = false;
    bool draft_drain_room = false;   // a request needs the draft's room: it goes whatever it measures then
    static bool slot_runs_fork(const server_slot & s) {
        return s.state != SLOT_STATE_IDLE && s.state != SLOT_STATE_WAIT_OTHER && s.state != SLOT_STATE_STARTED;
    }
    bool slots_run_fork(const server_slot * but = nullptr) const {
        return std::any_of(slots.begin(), slots.end(), [&](const server_slot & s) { return &s != but && slot_runs_fork(s); });
    }
    // an audio stream has no end to wait for
    bool slots_stream_fork() const {
        return std::any_of(slots.begin(), slots.end(), [](const server_slot & s) { return s.is_processing() && s.task && s.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT; });
    }
    void draft_drain_fork() {
        if (!draft_drain || slots_run_fork()) { return; }
        const bool room = draft_drain_room;
        draft_drain = draft_drain_room = false;
        if (!room) { spec_unload_fork(); }
        else if (spec_unload_can_fork()) { spec_drop_fork(); }
    }
    void spec_unload_fork() {
        if (!spec_unload_can_fork() || slots_stream_fork()) { return; }
        bool busy = false;
        double llama_draft_price_ms_fork(size_t * bytes);   // src/llama-context.cpp
        size_t bytes = 0;
        const double price = llama_draft_price_ms_fork(&bytes);   // ms a round the experts would save in the draft's VRAM
        int64_t common_speculative_prompt_us_fork();   // common/speculative.cpp
        double prompt_us = (double) common_speculative_prompt_us_fork();
        const double draft_us = prompt_us, prompts_us = (double) metrics.prompt.time;
        kvx_prefer pref;   // --prefer input | output
        { const char * e = llama_moe_get_opt("prefer"); if (e) { kvx_prefer_parse(e, pref); } }
        const bool slow_prompts = spec_prefer_drops_fork(pref.in, pref.out, prompt_us, prompts_us);
        const server_slot * lost = nullptr;
        // a draft the pool has no room for would run on the CPU, its graphs beside the pool: GLM 5.3 on 8 GB made 8.1 o/s with it, 8.7 without, and the next prompt
        // found no VRAM for its graph. It goes before it runs, if every slot is idle
        bool llama_draft_no_room_fork();   // src/llama-context.cpp
        const bool no_room = llama_draft_no_room_fork();
        for (const auto & slot : slots) {
            if (slot_runs_fork(slot)) { busy = true; continue; }
            if (no_room || slow_prompts) { lost = &slot; continue; }
            const auto & sw = slot.spec_win_alone();
            // measured times only: the price of the experts its VRAM keeps off the cards is a forecast (GLM 5.3 on 8 GB: 92.7 ms a token promised without
            // the draft, 94.9 with it, so it went; the next answer took 110). It is said below, it does not decide
            const int p = sw.pays(0.0, prompt_us);
            static double said = -1.0;   // the idle loop asks again and again: said once per state of the measurement
            if (sw.cw[1] > 1e-9 && sw.cost[1] + sw.cost[2] != said) {
                said = sw.cost[1] + sw.cost[2];
                SRV_WRN("draft check: a round without drafts %.1f ms, %.1f ms of it the draft's own call, %.1f ms for the experts its %.2f GiB keep off the cards: %.1f ms once it is gone; with it %.1f ms a token over %d rounds, and %.0f ms of the prompts over %.0f tokens: the draft %s\n",
                        sw.cost[1] / sw.cw[1] / 1e3, sw.own_us() / 1e3, price, bytes / 1073741824.0, sw.base_us(price * 1e3) / 1e3, sw.on_us / std::max(1.0, sw.on_tok) / 1e3, sw.on_n, prompt_us / 1e3, sw.all_tok, p > 0 ? "pays" : p < 0 ? "does not pay" : "is not judged yet");
            }
            if (p > 0) { return; }
            if (p < 0) { lost = &slot; }
        }
        if (!lost) { return; }
        if (busy) {
            draft_drain = true;
            SRV_WRN("%s", "the draft does not pay: new requests wait until the running ones end and it is unloaded\n");
            return;
        }
        const auto & w = lost->spec_win_alone();
        if (no_room) { SRV_WRN("%s", "DECISION draft_unload: the pool has no room for the draft's weights: unloaded, the answers run without it\n"); }
        else if (slow_prompts) {
            SRV_WRN("DECISION draft_unload: --prefer input: the draft took %.0f ms of the prompts' %.0f ms: unloaded, the answers go on with copies only (--prefer output keeps it)\n", draft_us / 1e3, prompts_us / 1e3);
        }
        else SRV_WRN("DECISION draft_unload: the draft does not pay: a round without drafts %.1f ms (%.1f ms less with the experts back), with one %.1f ms, draft 1 accepted %.0f%%: unloaded, its VRAM goes to the experts (--moe draft-unload=0 keeps it)\n",
                w.cost[1] / w.cw[1] / 1e3, price, w.cost[2] / w.cw[2] / 1e3, 100.0 * w.n_acc[1] / w.n_off[1]);
        spec_drop_fork();
    }
    // The model draft against no draft, once at every start (so no request pays for the choice; not stored, the
    // hardware changes). A fixed text of prose and code is fed, so the experts change as in an answer: rounds of 2..4 rows with the draft's own calls, then
    // single tokens with its weights out of the pool, where they stay until an answer starts. The text's own tokens are the "accepted" ones, the share accepted is counted beside it (spec_start_accept_fork). The check on real
    // answers (spec_unload_fork) stays. --moe draft-start-check=0: off, 2 (debug): dropped in any case, 3 (debug): kept in any case
    void spec_start_check_fork() {
        const char * o = llama_moe_get_opt("draft-start-check");
        bool llama_draft_no_room_fork();   // src/llama-context.cpp
        if ((o && atoi(o) == 0) || !spec_unload_can_fork() || slots.empty() || llama_draft_no_room_fork() ||
            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO || ctx_dft_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART) { return; }
        static const char * prose =
            "The harbour was quiet when the last ferry came in. Two men carried a wooden crate up the steps, and nobody asked them what was inside. "
            "Later that week the newspaper wrote about a storm which had never reached the coast, and the old captain laughed at every line of it.\n\n";
        static const char * code =
            "```python\ndef merge_ranges(ranges):\n    result = []\n    for start, end in sorted(ranges):\n        if result and start <= result[-1][1]:\n"
            "            result[-1][1] = max(result[-1][1], end)\n        else:\n            result.append([start, end])\n    return result\n```\n";
        std::string err;
        const std::string ask = spec_start_prompt_fork(chat_params.tmpls.get(), chat_params.use_jinja, prose, err);
        if (!err.empty()) { SRV_WRN("draft start check: the chat template failed (%s): plain text\n", err.c_str()); }
        llama_tokens toks;
        if (!ask.empty()) { toks = common_tokenize(ctx_tgt, ask, true, true); }
        const int  n_one  = 24;
        const int  n_text = 16;   // the single tokens' own opening
        const int  n_head = toks.empty() ? n_text : (int) toks.size() + 1;   // the first round starts after the answer's first token
        {
            const llama_tokens t = common_tokenize(ctx_tgt, std::string(prose) + code, toks.empty(), false);
            toks.insert(toks.end(), t.begin(), t.end());
        }
        if ((int) toks.size() < n_head + n_one + n_text + 45 || n_head > (int) llama_n_batch(ctx_tgt) || n_ctx_slot() < (int) toks.size() + 8) { return; }
        const int64_t t_all = ggml_time_us();
        auto clear = [&]() {
            llama_synchronize(ctx_tgt); llama_synchronize(ctx_dft);
            llama_memory_clear(llama_get_memory(ctx_tgt), true);
            llama_memory_clear(llama_get_memory(ctx_dft), true);
        };
        common_batch b(ctx_tgt);
        int pos = 0;
        auto feed = [&](int n, bool draft, bool round = true) {   // the text's next n tokens; the opening asks for its last output only, like a prompt: the context has room for one draft round's
            b.clear();
            for (int i = 0; i < n; ++i, ++pos) { b.add(toks[pos], pos, 0, round || i == n - 1); }
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) { return false; }
            llama_synchronize(ctx_tgt);
            return !draft || common_speculative_process(spec.get(), b);
        };
        auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[(v.size() - 1) / 2]; };   // of two the faster
        double t[3] = { 0, 0, 0 };
        const int n_sizes = std::min(3, (int) params_base.speculative.draft.n_max);
        const int reps    = 5;   // of a size, its first round (a new graph) left out; 3 on a slow machine
        int n_first = 0, n_held = 0;   // first drafts the model itself would have written
        draft_health_fork seen;        // the later words too, each as long as the ones before it were kept and the text goes the same way
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
        llama_tokens before(toks.begin(), toks.begin() + n_head), got;
        common_speculative_begin(spec.get(), 0, before);
        auto pick = [&](int i) {   // the model's own next token after output row i of the last call
            const float * lg = llama_get_logits_ith(ctx_tgt, i);
            return lg ? (llama_token) (std::max_element(lg, lg + n_vocab) - lg) : LLAMA_TOKEN_NULL;
        };
        bool ok = feed(n_head, true, false);
        // the opening pushed experts out: timed while they came back, GLM 5.3 Flash's rounds of 2 rows took 318 ms beside 101 for 3 rows, and its draft was dropped
        void llama_experts_back_fork(llama_context * tgt);   // src/llama-context.cpp
        llama_synchronize(ctx_dft);
        llama_experts_back_fork(ctx_tgt);
        // every size once a sweep: size by size, the first one alone paid for the experts still coming back (GLM 5.3 Flash 361 ms for 2 rows beside 101 for 3, Ergo 934 beside 343)
        std::vector<double> r[3];
        for (int i = 0; ok && i < (median(r[0]) > 150.0 ? 3 : reps); ++i) {
            for (int k = 1; ok && k <= n_sizes && pos + k + 1 < (int) toks.size(); ++k) {
                // in an answer the last token is always the model's own pick, here it is the text's: a draft after a word the model would not have written says little about it
                const bool own = pick(-1) == toks[pos];
                const int64_t t0 = ggml_time_us();
                got.clear();
                before.assign(toks.begin(), toks.begin() + pos);
                auto & dp = common_speculative_get_draft_params(spec.get(), 0);
                dp = {};
                dp.drafting = true; dp.n_max = k; dp.n_max_model = k; dp.pos0 = pos; dp.id_last = toks[pos]; dp.prompt = &before; dp.result = &got;
                common_speculative_draft(spec.get());
                dp.drafting = false;
                llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, pos, -1);
                ok = feed(k + 1, true);
                if (ok && !got.empty()) { common_speculative_accept(spec.get(), 0, (uint16_t) std::min(k, (int) got.size())); }
                if (i > 0) { r[k - 1].push_back((ggml_time_us() - t0) / 1e3); }
                if (ok && own && !got.empty()) {
                    n_first++; n_held += pick(0) == got[0];
                    const int from = pos - k - 1;   // the round's first row
                    int asked = 0, held = 0;
                    while (asked < std::min(k, (int) got.size())) {
                        const bool same = pick(asked) == got[asked];
                        asked++; held += same;
                        if (!same || toks[from + asked] != got[asked - 1]) { break; }   // the text goes another way: the next row says nothing
                    }
                    seen.round(asked, held);
                }
            }
        }
        for (int k = 0; k < n_sizes; ++k) { t[k] = median(r[k]); }
        // one more round, untimed, with the numbers of the draft's attention read
        draft_att_max_fork llama_draft_att_max_fork(llama_context * ctx, bool on);   // src/llama-context.cpp
        draft_att_max_fork att;
        if (ok && pos + 2 < (int) toks.size() - n_one - n_text) {
            llama_draft_att_max_fork(ctx_dft, true);
            got.clear();
            before.assign(toks.begin(), toks.begin() + pos);
            auto & dp = common_speculative_get_draft_params(spec.get(), 0);
            dp = {};
            dp.drafting = true; dp.n_max = n_sizes; dp.n_max_model = n_sizes; dp.pos0 = pos; dp.id_last = toks[pos]; dp.prompt = &before; dp.result = &got;
            common_speculative_draft(spec.get());
            dp.drafting = false;
            llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, pos, -1);
            ok = feed(1, true);
            llama_synchronize(ctx_dft);
            att = llama_draft_att_max_fork(ctx_dft, false);
            SRV_WRN("draft health at start: %s (each place: when the words before it were kept); largest numbers in its attention: queries %.4g, keys %.4g, values %.4g, scores at most %.4g, read from the model %.4g (16 bits hold 65504), %llu not finite, %llu tensors read%s\n",
                    seen.text().c_str(), att.q, att.k, att.v, att.q_row * att.k_row, att.in, (unsigned long long) att.bad, (unsigned long long) att.n,
                    att.overflow() ? ": TOO LARGE FOR 16 BITS, the draft is broken" : att.n ? "" : ": this draft's numbers could not be read");
        }
        // then without it: its weights leave the pool, the experts still missing take their place, and the first request finds the pool as if no draft had been here.
        // The single tokens read on where the rounds stopped: the same words again found their experts on the card already (MiMo V2.6 Flash + MTP:
        // 25.5 ms a 2-row round here, 33.8 in the answer)
        got.clear();
        common_speculative_get_draft_params(spec.get(), 0) = {};
        clear();
        toks.erase(toks.begin(), toks.begin() + pos);
        pos = 0;
        bool llama_draft_out_fork(llama_context * tgt);   // src/llama-context.cpp
        const bool out = llama_draft_out_fork(ctx_tgt);
        std::vector<double> one;
        ok = ok && feed(n_text, false, false);
        for (int i = 0; ok && i < n_one; ++i) {   // the first 4 meet the freed room empty
            const int64_t t0 = ggml_time_us();
            ok = feed(1, false);
            if (i >= 4) { one.push_back((ggml_time_us() - t0) / 1e3); }
            if (one.size() >= 6 && ggml_time_us() - t_all > 2500000) { break; }
        }
        const double base = median(one);
        clear();
        llama_perf_context_reset(ctx_tgt);
        llama_perf_context_reset(ctx_dft);
        if (!ok || base <= 0.0 || t[0] <= 0.0) { SRV_WRN("%s", "draft start check: a call failed, the answers decide\n"); return; }
        for (auto & slot : slots) { slot.spec_win_mtp.start1_us = base * 1e3; }   // the answers' check weighs the draft against it too
        if (pad_pass_us <= 0.0 && t[2] > 0.0) { pad_row_us = std::max(0.0, t[2] - t[0]) / 2 * 1e3; pad_pass_us = std::max(0.0, base * 1e3 - pad_row_us); }   // the draft's own steps are in it: fills less, never too much
        const double q = spec_start_accept_fork(n_held, n_first);
        const bool replay = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                           (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_sizes > (int) llama_n_rs_seq(ctx_tgt));   // as in the verify step
        const bool drop = o && atoi(o) == 2;   // debug: measured and dropped whatever it says; the server must then run as one that never had a draft
        const bool pays = (o && atoi(o) == 3) || (!drop && spec_start_pays_fork(base, t, n_sizes, q, replay));
        SRV_WRN("DECISION draft_start: a token without the draft %.1f ms%s; rounds of 2, 3, 4 rows with it %.1f, %.1f, %.1f ms%s; %d of %d first drafts right after a word of its own: at %.0f%% accepted the draft %s (%.1f s)\n",
                base, out ? "" : " (its weights still on the card)", t[0], t[1], t[2], replay ? ", twice after a rejected draft" : "", n_held, n_first, 100.0 * q, pays ? "pays, kept" : "does not pay, unloaded before the first request", (ggml_time_us() - t_all) / 1e6);
        if (!pays) { spec_drop_fork(); }
    }
    // Copying alone: every size its steps come in is decoded a few times before the first request. Each size keeps a plan of its own (llama-park-fork.h), and making
    // the seven of them took 283 to 297 ms of request 1, half to all of what copying cost there (Qwen4, Qwen3.6). The times go to the slots' windows,
    // so an answer does not try sizes to time them. --moe spec-warm=0: off
    void spec_copy_warm_fork() {
        const char * o = llama_moe_get_opt("spec-warm");
        int common_speculative_lookup_kind_fork(const common_speculative * spec);
        bool common_reads_rows_fork(const llama_model * model);   // common.cpp
        if ((o && atoi(o) == 0) || slots.empty() || common_reads_rows_fork(llama_get_model(ctx_tgt)) || !spec_arbiter_on() || common_speculative_lookup_kind_fork(spec.get()) != 1 || !slots[0].spec_window_on() ||
            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO || ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) { return; }
        const llama_tokens toks = common_tokenize(ctx_tgt, "The harbour was quiet when the last ferry came in. Two men carried a wooden crate up the steps, and nobody asked "
            "them what was inside. Later that week the newspaper wrote about a storm which had never reached the coast, and the old captain laughed at every line of it.", true, false);
        const int n_head = 16, n_max = common_speculative_n_max(spec.get());
        if ((int) toks.size() < n_head + 8 || n_ctx_slot() < 256) { return; }
        auto * mem = llama_get_memory(ctx_tgt);
        llama_memory_clear(mem, true);
        common_batch b(ctx_tgt);
        int pos = 0;
        auto call = [&](int rows, bool all) {
            b.clear();
            for (int i = 0; i < rows; ++i) { b.add(toks[(pos + i) % toks.size()], pos + i, 0, all || i == rows - 1); }
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) { return false; }
            llama_synchronize(ctx_tgt);
            return true;
        };
        const int64_t t0 = ggml_time_us();
        double us[spec_window_fork::T_MAX + 1] = {};
        bool ok = call(n_head, false);
        pos = n_head;
        int n_sizes = 0;
        // the smallest size first: its verify call starts the kept plans. A single token behind each size: with and without a taken back step before it
        for (int rows : { 2, 3, 5, 9, 17, 1 }) {
            if (!ok || rows - 1 > n_max || (rows > 2 && ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && rows - 1 > (int) llama_n_rs_seq(ctx_tgt))) { continue; }
            if (ggml_time_us() - t0 > 2000000 && rows > 1) { continue; }   // slow drives: two seconds at most, the single tokens always
            for (int i = 0; ok && i < 4; ++i) {
                const int64_t t1 = ggml_time_us();
                ok = call(rows, true);
                const double t = (double) (ggml_time_us() - t1);
                if (i > 1) { us[rows] = us[rows] > 0.0 ? std::min(us[rows], t) : t; }   // the first builds the plan, the second records it
                pos += 1;
                if (ok && rows > 1) { ok = llama_memory_seq_rm(mem, 0, pos, -1); }
            }
            n_sizes += ok;
        }
        llama_memory_clear(mem, true);
        llama_synchronize(ctx_tgt);
        llama_perf_context_reset(ctx_tgt);
        if (!ok) { SRV_WRN("%s", "copying: a warm-up call failed, the answers time the sizes themselves\n"); return; }
        for (auto & slot : slots) { slot.spec_win.warmed(us); }
        for (int r : { 17, 9, 5, 3 }) { if (us[r] > 0.0 && us[1] > 0.0) { pad_row_us = std::max(0.0, us[r] - us[1]) / (r - 1); pad_pass_us = std::max(0.0, us[1] - pad_row_us); break; } }
        SRV_WRN("copying: plans of %d step sizes made before the first request in %.2f s: 1, 2, 3, 5, 9, 17 rows %.1f, %.1f, %.1f, %.1f, %.1f, %.1f ms\n",
                n_sizes, (ggml_time_us() - t0) / 1e6, us[1] / 1e3, us[2] / 1e3, us[3] / 1e3, us[5] / 1e3, us[9] / 1e3, us[17] / 1e3);
    }
    void spec_drop_fork() {
        const int64_t t0 = ggml_time_us();
        llama_synchronize(ctx_tgt);
        llama_synchronize(ctx_dft);
        spec.reset();        // before its contexts: its destructor takes its samplers and rows off them
        spec_init.reset();   // the draft's context, then its model
        ctx_dft   = nullptr;
        model_dft = nullptr;
        ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
        void llama_draft_unload_fork(llama_context * ctx);   // src/llama-context.cpp
        llama_draft_unload_fork(ctx_tgt);
        // lookup drafts beside the model draft go on alone
        auto & sp = params_base.speculative;
        sp.draft.ctx_dft = nullptr;
        sp.types.erase(std::remove_if(sp.types.begin(), sp.types.end(), [](common_speculative_type t) {
            return !(t == COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE || t == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K || t == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V ||
                     t == COMMON_SPECULATIVE_TYPE_NGRAM_MOD || t == COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);
        }), sp.types.end());
        if (sp.types.empty()) {
            sp.types = { COMMON_SPECULATIVE_TYPE_NONE };
        } else {
            try { spec.reset(common_speculative_init(sp, params_base.n_parallel)); }
            catch (const std::exception & e) { SRV_ERR("lookup drafts without the model draft failed: %s: serving without drafts\n", e.what()); }
        }
        llama_moe_set_opt("spec-on", spec ? "1" : "0");
        for (auto & slot : slots) {
            slot.ctx_dft = nullptr;
            slot.mem.init(ctx_tgt, nullptr);
            slot.spec     = spec.get();
            slot.dft_hole = -1;
            slot.spec_draft.clear();
            slot.spec_i_batch.clear();
            slot.spec_ckpt = {};
        }
        SRV_WRN("draft unloaded in %.0f ms\n", (ggml_time_us() - t0) / 1e3);
    }

    // fork: the live state behind GET /status, after every step of the loop and before each decode: the busy slot's phase and counters
    // (a slot in its prompt first); with no busy slot the phase is idle and the last request's counters stay readable
    void publish_status() {
        const server_slot * s = nullptr;
        for (const auto & sl : slots) {
            if (sl.state == SLOT_STATE_IDLE) { continue; }
            if (!s || (s->state == SLOT_STATE_GENERATING && sl.state != SLOT_STATE_GENERATING)) { s = &sl; }
        }
        auto & L = g_live_status;
        if (!s) {
            if (L.phase == server_live_status::PREFILL || L.phase == server_live_status::GEN) { L.n_requests++; }
            L.phase = server_live_status::IDLE;
            return;
        }
        s->publish_live();
        L.phase = s->state == SLOT_STATE_GENERATING ? server_live_status::GEN : server_live_status::PREFILL;
    }

    // fork: the token debugger's token pass (POST /moe/debug "tokenpass"; src/llama-moestate-fork.cpp): the given tokens run through all layers at the place the
    // slot stands, `repeat` times, and leave the context again after each run: every run has the same input, so only the options changed between two token passes
    // differ. Returns the runs done; lost: the cells of a run stayed in the context (the caller must start the prompt again). A recurrent state and a window
    // layer's cells cannot take a token back: they are saved before the first run and put back after each one, as a chat's checkpoint is
    bool tokdbg_keeps_state() const { return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) || n_swa > 0; }
    std::map<llama_pos, common_prompt_checkpoint> tokdbg_states;   // of the prompt in hand (tokdbg_task), by position: what a rewind goes back to
    int tokdbg_task = -1;
    void tokdbg_state_keep(server_slot & slot, llama_pos pos) {
        if (tokdbg_task != slot.task->id) { tokdbg_states.clear(); tokdbg_task = slot.task->id; }
        if (pos <= 0 || !tokdbg_keeps_state() || tokdbg_states.count(pos)) { return; }
        tokdbg_states[pos].update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    }
    // the slot's context as it was at pos: false: it is not (no state of that position)
    bool tokdbg_state_back(server_slot & slot, llama_pos pos) {
        llama_memory_t mem = llama_get_memory(ctx_tgt);
        if (pos <= 0) { return llama_memory_seq_rm(mem, slot.id, -1, -1); }
        if (tokdbg_keeps_state()) {
            const auto it = tokdbg_states.find(pos);
            if (it == tokdbg_states.end() || !it->second.load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) { return false; }
        }
        return llama_memory_seq_rm(mem, slot.id, pos, -1);
    }
    int tokdbg_tokenpass(server_slot & slot, const std::vector<llama_token> & tk, bool logits, int32_t repeat, int64_t * t0_us, double * ms, char * err, size_t err_n, bool & lost) {
        lost = false;
        if (tk.empty() || tk[0] == LLAMA_TOKEN_NULL) { snprintf(err, err_n, "no text token to run at this stop"); return 0; }
        const llama_pos p0 = slot.prompt.tokens.pos_next();
        tokdbg_state_keep(slot, p0);
        common_batch b(ctx_tgt);
        for (size_t i = 0; i < tk.size(); ++i) { b.add(tk[i], p0 + (llama_pos) i, (llama_seq_id) slot.id, logits && i + 1 == tk.size()); }
        int done = 0;
        while (done < repeat && !lost) {
            t0_us[done] = ggml_time_us();
            const int rc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, b.get());
            llama_synchronize(ctx_tgt);
            ms[done] = (double) (ggml_time_us() - t0_us[done]) / 1e3;
            lost = !tokdbg_state_back(slot, p0);
            if (rc != 0) { snprintf(err, err_n, "run %d: the decode call failed (%d)", done + 1, rc); break; }
            done++;
            if (lost) { snprintf(err, err_n, "run %d: its cells did not leave the context: the prompt starts again", done); }
        }
        return done;
    }

    void update_slots() {
        GGML_EV_SCOPE(GGML_EV_SERVER, "update_slots");   // dev
#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        draft_drain_fork();

        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing() && !slot.audio_wait) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");

                spec_unload_fork();
                // a model that saves its state before a prompt's end runs that prompt on whole layers, always: they go back now, not inside the next prompt's time.
                // shortcut: a model without such saves may answer a short next turn where the parts lie, so its weights stay; price it once the planner knows the turn
                if (ctx_tgt && params_base.n_ctx_checkpoints > 0 && (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL || ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS || n_swa > 0)) {
                    LLAMA_API void llama_split_home_fork(llama_context * ctx);   // src/llama-context.cpp (no header edit)
                    llama_split_home_fork(ctx_tgt);
                }
                if (ctx_dft) {
                    void llama_draft_idle_fork(llama_context * tgt);   // src/llama-context.cpp
                    llama_draft_idle_fork(ctx_tgt);
                }

                metrics_flush_idle();

                return; // skip further processing

            } else {
                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return;
        }
        publish_status();   // the phase this batch is in, before its decode (a long prompt pass shows as prefill while it runs)

        // note: TTS slots bypass the shared batch entirely
        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
        }

        // so do the realtime conversations
        try {
            process_realtime_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_realtime_slots() failed: %s\n", e.what());
            abort_all_slots("process_realtime_slots() failed: " + std::string(e.what()));
        }

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
        }

        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens = params_base.fork_off ? std::min(n_batch, batch.size() - off) : server_call_len_fork(batch.tokens, off, n_batch, llama_prompts_share_call_fork(ctx_tgt));   // fork: a long prompt runs alone
            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                batch.render(off, n_tokens);
                bool ok = decode(n_batch, off);
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif

                if (ok) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = llama_n_batch(ctx_tgt);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots("decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                post_decode(n_tokens, off);
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }
        }
    }

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || !slot.rt) {
                return;
            }
            if (!slot.rt->update()) {
                send_error(slot, slot.rt->error, slot.rt->error_type);
                slot.release();
                return;
            }
            slot.audio_wait = slot.rt->is_idle();
        });
    }

    // a backbone that gives states alone has nothing to sample from
    void sample_tts(server_slot & slot) {
        if (mtmd_gen_audio_get_info(mctx).states_only) {
            slot.tts.sampled = LLAMA_TOKEN_NULL;
            return;
        }
        slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
        common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
    }

    void process_tts_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != SERVER_TASK_TYPE_TTS) {
                return;
            }

            llama_set_embeddings(ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(llama_n_batch(ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    sample_tts(slot);
                    const float * h_embd = llama_get_embeddings_ith(ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + llama_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.tts.ctx.max_frames(slot.n_predict_max);
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                sample_tts(slot);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    void pre_decode() {
        start_waiting_slots();
        // the recomputed tokens of a paused request are decoded by now, it goes on where it was
        iterate(slots, [&](server_slot & slot) {
            if (slot.state == SLOT_STATE_PREEMPTED && slot.prompt.n_tokens() == (int32_t) slot.preempt_tokens.size()) {
                SLT_INF(slot, "recomputed %d tokens, resuming the request\n", slot.prompt.n_tokens());
                slot.state = slot.preempt_state;
                slot.preempt_tokens.clear();
                slot.prompt.checkpoints = std::move(slot.preempt_checkpoints);

                if (slot.state == SLOT_STATE_GENERATING && slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }

                // to prevent starvation, requests that waited while a request was paused can start again
                queue_tasks.pop_deferred_tasks(slot.id);
            }
        });

        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.task && (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME)) {
                // TTS and realtime conversation slots drive their own decode loop, never enter the shared batch
                return;
            }
            if (slot.state == SLOT_STATE_GENERATING) { ctx_grow_answer(slot); }
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                if (spec) { common_speculative_catch_up_fork(spec.get()); }
                slot.mem.seq_rm (slot.id, n_keep            , n_keep + n_discard);
                slot.mem.seq_add(slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                slot.truncated = true;
            }
        });

        // start populating the batch for this iteration
        batch.clear();

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;

        const bool spec_rests = joint_rests = spec && spec_joint_round_fork();

        // determine which slots are generating and drafting
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                return;
            }

            if (slot.audio_stream && !slot_audio_step(slot)) {
                return; // waiting for audio, or the stream ended
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            {   // fork: the token debugger (POST /moe/debug): an answer waits here on a breakpoint, before its next token's call is put together
                LLAMA_API int64_t llama_tokdbg_stop_fork(int64_t pos, int64_t left, int (*tokenpass)(void *, int32_t *, int32_t, int64_t *, double *, char *, size_t), void * ud);   // src/llama-moestate-fork.cpp (no header edit)
                // an answer cannot go back (its sampler has moved on): a rewind is not taken here. A token pass runs the answer's next token (POST "tokenpass")
                struct tp_ud { server_context_impl * self; server_slot * slot; } ud = { this, &slot };
                llama_tokdbg_stop_fork((int64_t) slot.prompt.tokens.pos_next(), 0, [](void * u, int32_t * tokens, int32_t repeat, int64_t * t0_us, double * ms, char * err, size_t err_n) {
                    const tp_ud & d = *(const tp_ud *) u;
                    bool lost = false;
                    *tokens = 1;
                    return d.self->tokdbg_tokenpass(*d.slot, { d.slot->sampled }, true, repeat, t0_us, ms, err, err_n, lost);
                }, &ud);
            }
            generating.push_back(&slot);

            if (spec) {
                common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                const int n_draft_max = slot.get_n_draft_max();

                if (n_draft_max > 0) {
                    GGML_ASSERT(slot.can_speculate());

                    // stale candidates: a replay never reads them, a new draft refills them
                    slot.spec_draft_q.clear();

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        GGML_ASSERT(slot.spec_i_batch.empty());

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));

                        if (use_ckpt_dft) {
                            slot.spec_ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        }

                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();

                        const bool spec_reject = slot.use_spec_rejection();

                        const int n_max_model = !spec_rests && slot.spec_window_on() && slot.ctx_dft && !slot.spec_signal_on() ? slot.spec_win_mtp.best(n_draft_max) : -1;
                        if (slot.spec_win_mtp.why[0]) { SLT_INF(slot, "%s (model draft, before drafting)\n", slot.spec_win_mtp.why); slot.spec_win_mtp.why[0] = 0; }
                        common_speculative_get_draft_params(spec.get(), slot.id) = {
                            /* .drafting = */ true,
                            /* .n_max    = */ n_draft_max,
                            /* .pos0     = */ slot.prompt.tokens.pos_next(),
                            /* .id_last  = */ slot.sampled,
                            /* .prompt   = */ &slot.spec_prompt,
                            /* .result   = */ &slot.spec_draft,
                            /* .result_q = */ spec_reject ? &slot.spec_draft_q : nullptr,
                            /* .temp     = */ slot.task->params.sampling.temp,
                            /* .seed     = */ slot.task->params.sampling.seed,
                            /* .n_max_model = */ n_max_model,
                            /* .drafted_by  = */ -1,
                        };

                        drafting.push_back(&slot);
                    }
                }
            }
        });

        // generate the actual drafts (if any)
        if (!drafting.empty()) {
            g_spec_rt.mark(spec_round_time_fork::REST);
            queue_tasks.yield_to_queue([&]() {
                GGML_EV_SCOPE(GGML_EV_SERVER, "spec draft");   // dev
                const int64_t t0 = ggml_time_us();
                common_speculative_draft(spec.get());
                for (auto * slot : drafting) { slot->spec_win_mtp.own += (double) (ggml_time_us() - t0); }   // the first guess is made in a round without drafts too
            });
            g_spec_rt.mark(spec_round_time_fork::DRAFT);
        }

        // make checkpoints if needed
        iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            if (slot.spec_window_on()) {   // fork: the drafts worth verifying of this proposal, by measured acceptance and round time per window size
                const int by = common_speculative_get_draft_params(spec.get(), slot.id).drafted_by;
                const bool lookup = by < 0 || by == COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE || by == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K ||
                                    by == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V || by == COMMON_SPECULATIVE_TYPE_NGRAM_MOD || by == COMMON_SPECULATIVE_TYPE_NGRAM_CACHE;
                // nobody drafted: a 1-row round for the model draft's window too. best() holds that draft back until such a round is timed, and the time went to the lookup's
                // window only: the draft stayed off for the rest of the answer (GLM 5.3: from token 12 of 1024 on)
                if (by < 0 && slot.ctx_dft) { slot.spec_win_mtp.ran(0); }
                auto & win = lookup ? slot.spec_win : slot.spec_win_mtp;
                slot.spec_win.beside = spec_arbiter_on() ? &slot.spec_win_mtp : nullptr;   // without a model draft that window stays unmeasured: the copy's own times count
                int common_speculative_last_match_fork(llama_seq_id seq_id);
                const int match = by == COMMON_SPECULATIVE_TYPE_NGRAM_MOD ? common_speculative_last_match_fork(slot.id) : 0;   // 0: the drafter does not say
                if (!lookup) {   // fork: the model draft's own confidence of each drafted token: the window is weighed with this round's drafts (spec_window_fork::conf)
                    const std::vector<float> & common_speculative_last_conf_fork(llama_seq_id s);
                    const auto & cf = common_speculative_last_conf_fork(slot.id);
                    win.set_conf(cf.data(), (int) std::min(cf.size(), draft.size()));
                }
                const bool signal = !lookup && slot.spec_signal_on();
                const size_t j = signal ? draft.size() : (size_t) win.pick((int) draft.size(), match);
                if (signal) { win.ran((int) j); slot.spec_offered = (int) j; }
                if (win.why[0]) { SLT_INF(slot, "%s (%s)\n", win.why, lookup ? "lookup" : "model draft"); win.why[0] = 0; }
                if (draft.size() > j) { draft.resize(j); }
                if (slot.spec_draft_q.size() > j) { slot.spec_draft_q.resize(j); }
                if (lookup && !draft.empty()) { joint_busy = true; }   // a round with a copy says nothing about the model draft
            }

            slot.stats.n_draft_tokens += draft.size();
            slot.draft_kind = common_speculative_is_lookup_fork((common_speculative_type) common_speculative_get_draft_params(spec.get(), slot.id).drafted_by) ? 1 : 0;

            {   // fork: which source drafted this round, from which generated token on (logged once per change)
                const int by = common_speculative_get_draft_params(spec.get(), slot.id).drafted_by;
                const std::string src = draft.empty() || by < 0 ? "off" : common_speculative_type_to_str((common_speculative_type) by);
                if (slot.spec_src.step(src, (int) slot.stats.n_gen)) {
                    SLT_INF(slot, "draft source from generated token %d: %s\n", (int) slot.stats.n_gen, src.c_str());
                }
            }

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, ckpt.pos_max + 1, -1)) {
                    GGML_ABORT("failed to remove sequence %d\n", slot.id);
                }
            }

            if (!draft.empty()) {
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_tgt));

                const bool use_ckpt_dft =
                   (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft));

                if (use_ckpt_tgt) {
                    //const int64_t t_start = ggml_time_us();

                    ckpt.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                    //const int64_t t_total = ggml_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }
        });

        spec_pad_round_fork(generating);

        // update the batch with the sampled/drafted tokens
        iterate(generating, [&](server_slot & slot) {
            slot.handle_last_sampled_token(batch);
        });

        // process in chunks of params.n_batch
        int32_t n_batch  = llama_n_batch(ctx_tgt);
        int32_t n_ubatch = llama_n_ubatch(ctx_tgt);

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // fork: --moe answer-pause=MS: a prompt is read in pieces while other users' answers run (server-pause-fork.h); 0: whole
        static const double pause_ms = [] { const char * e = llama_moe_get_opt("answer-pause"); return e ? atof(e) : 0.0; }();
        const int32_t n_answers = batch.size();
        size_t round_cap = n_batch;
        if (pause_ms > 0.0) {
            const int64_t now = ggml_time_us();
            if (t_round_fork != 0) { pause_fork.add(n_round_fork, (now - t_round_fork) / 1e3); }
            t_round_fork = 0;
            int32_t left = 0;
            for (const auto & slot : slots) {
                if (n_answers > 0 && slot.task && (slot.state == SLOT_STATE_STARTED || slot.state == SLOT_STATE_PROCESSING_PROMPT)) { left += std::max(0, slot.task->n_tokens() - slot.prompt.n_tokens()); }
            }
            if (left > 0) { round_cap = std::min<size_t>(n_batch, n_answers + pause_fork.piece(pause_ms, left)); t_round_fork = now; }
        }

        // next, batch any pending prompts without exceeding n_batch
        if (params_base.cont_batching || batch.size() == 0) {
            bool add_ok = true; // false means the batch is full, skip remaining slots

            iterate(slots, [&](server_slot & slot) {
                if (!add_ok || batch.size() >= (int32_t) round_cap) {
                    return; // batch is full, skip remaining slots
                }

                if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot, or a slot that waits for a donor
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    if (slot.id_slot_donor == -1) {
                        SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                        SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                    }
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // paused because the KV cache was full: recompute the tokens it had, then go on where it was
                if (slot.state == SLOT_STATE_PREEMPTED) {
                    if (!slot_sched.can_resume(get_slot_infos(), slot.id, n_slot_release, (int32_t) llama_n_ctx(ctx_tgt))) {
                        return;
                    }

                    // the recomputed tokens are not counted as prompt tokens again, they must not change the prompt timings and metrics
                    while (slot.prompt.n_tokens() < (int32_t) slot.preempt_tokens.size() && batch.size() < n_batch) {
                        const llama_token cur_tok = slot.preempt_tokens[slot.prompt.n_tokens()];
                        add_ok &= batch.add(slot.id, cur_tok, slot.prompt.tokens.pos_next(), slot.need_embd(), /* is_prompt = */ false);
                        slot.prompt.tokens.push_back(cur_tok);
                    }

                    if (!slot_batched) {
                        slot_batched = &slot;
                    }
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // TODO: maybe move branch to outside of this loop in the future
                    if (slot.state == SLOT_STATE_STARTED) {
                        if (slots.size() > 1 && !draft_drain) { spec_unload_fork(); }   // under load the slots are never all idle
                        if (draft_drain) { return; }
                        { LLAMA_API void llama_tokdbg_request_fork(void); llama_tokdbg_request_fork(); }   // fork: the token debugger: a breakpoint asked for the next request is set now (src/llama-moestate-fork.cpp, no header edit)
                        slot.stats.update_prompt_start();
                        { llama_tuning_info ti; llama_get_tuning_info(ctx_tgt, &ti); slot.stats.tuning_begin(ti); }

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            return;
                        }

                        // TODO: support memory-less logits computation
                        // a decision reads its logits from the one batch of its prompt
                        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt) && slot.task->type != SERVER_TASK_TYPE_DECISION) {
                            send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        bool kv_tier_fit_ok = false;
                        {   // qkv-ram-fallback (fork/docs/qkv-ram-fallback.md): the KV tier this request needs (f16, q8_0/q8_0, q4_0/q4_0 in the pool); a change converts the
                            // cells the cache holds in place (nothing is lost). A KV that fills up later moves up a tier inside llama_decode (same batch again).
                            char note[512] = { 0 };
                            const int n_out = slot.task->params.n_predict > 0 ? slot.task->params.n_predict : (int) llama_moe_live_get("def_out_len");
                            if (slot.can_speculate()) {   // fork: drafting per request, from the last 10 requests with and without (common/spec-auto-fork.h)
                                bool common_spec_req_start_fork(uint32_t, uint32_t, bool *);
                                slot.pace_on = false; slot.pace = {}; slot.pace_t = 0;
                                slot.draft_req_in  = (uint32_t) input_tokens.size();
                                slot.draft_req_out = (uint32_t) std::max(1, n_out);
                                // a model draft that can be unloaded drafts every request while it is loaded: on, then off for good, never in turns
                                slot.draft_req     = spec_unload_can_fork() || common_spec_req_start_fork(slot.draft_req_in, slot.draft_req_out, &slot.pace_on);
                            }
                            llama_kv_fit_out_fork((uint32_t) std::max(0, n_out));   // fork: kv-keep-experts prices the prompt and the answer apart
                            int32_t r = llama_kv_fit_select(ctx_tgt, (uint32_t) (input_tokens.size() + n_out), 0, note, sizeof(note));
                            size_t dft_bytes = 0;
                            if (r == -1 && spec_unload_can_fork() && !slots_stream_fork()) {
                                double llama_draft_price_ms_fork(size_t * bytes);   // src/llama-context.cpp
                                llama_draft_price_ms_fork(&dft_bytes);
                            }
                            if (r == -1 && spec_unload_can_fork() && !slots_stream_fork() &&
                                spec_auto_room_after(spec_auto_cap_parse(llama_moe_get_opt("kv-caps")), dft_bytes, input_tokens.size() + n_out, llama_model_n_ctx_train(model_tgt))) {
                                if (slots_run_fork(&slot)) {
                                    SRV_WRN("a request of %d tokens does not fit beside the draft: it and new requests wait until the running ones end and the draft is unloaded\n", (int) input_tokens.size() + n_out);
                                    draft_drain = draft_drain_room = true;
                                    slot.state = SLOT_STATE_STARTED;
                                    return;
                                }
                                SRV_WRN("DECISION draft_unload: a request of %d tokens does not fit beside the draft: unloaded, asked again\n", (int) input_tokens.size() + n_out);
                                spec_drop_fork();
                                note[0] = 0;
                                r = llama_kv_fit_select(ctx_tgt, (uint32_t) (input_tokens.size() + n_out), 0, note, sizeof(note));
                            }
                            kv_tier_fit_ok = r >= 0;   // a tier holds this request: the capacity check below (current tier only) must not refuse what the ladder accepted
                            if (note[0]) { SLT_WRN(slot, "%s\n", note); }
                            if (r == -1) {
                                send_error(slot, note, ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                llama_tuning_info kti;   // kv-tail: say what the machine can hold (KV capacity, the model's cap), not only the context of this server
                                llama_get_tuning_info(ctx_tgt, &kti);
                                if (kti.kvt_n > 0) {
                                    send_error(slot,
                                               string_format("request needs %d tokens (prompt) but this machine can hold %llu (context %d, KV capacity %llu tokens, model cap %llu)",
                                                             (int) slot.task->n_tokens(), (unsigned long long) std::min<uint64_t>(kti.kvt_cap_min, kti.kvt_ctx_train), slot.n_ctx,
                                                             (unsigned long long) kti.kvt_cap_min, (unsigned long long) kti.kvt_ctx_train),
                                               ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                    slot.release();
                                    return;
                                }
                                // fork: a prompt longer than the slot's context is cut to fit and run instead of failing (--moe prompt-overflow=error keeps the error).
                                // The middle goes: the first half of the room keeps the start (instruction, system part, the top of a file), the second half the end (the
                                // question). Room = context minus the tokens to generate (n_predict, 1024 when unlimited, never more than half the context). Text prompts only.
                                // live parameters (POST /moe/params): prompt_overflow 1/0, def_out_len, cut_head_frac
                                const bool   can_cut = llama_moe_live_get("prompt_overflow") > 0.5 && slot.task->tokens.find_next_media_chunk(0).first == nullptr;
                                if (can_cut) {
                                    const int n_gen  = slot.task->params.n_predict > 0 ? slot.task->params.n_predict : (int) llama_moe_live_get("def_out_len");
                                    const int room   = slot.n_ctx - std::min(n_gen, slot.n_ctx / 2) - 1;
                                    const llama_tokens full = slot.task->tokens.get_text_tokens();
                                    if (room > 16 && (int) full.size() > room) {
                                        const int head = (int) (room * llama_moe_live_get("cut_head_frac")), tail = room - head;
                                        llama_tokens cut(full.begin(), full.begin() + head);
                                        cut.insert(cut.end(), full.end() - tail, full.end());
                                        SLT_WRN(slot, "prompt of %d tokens does not fit the context (%d, %d kept for the answer): cut to %d, first %d and last %d tokens kept, "
                                                      "the %d in between dropped (prompt_overflow = 0 refuses instead)\n",
                                                (int) full.size(), slot.n_ctx, n_gen, room, head, tail, (int) full.size() - room);
                                        // the task is owned by the slot and not shared: its prompt may change before it is processed
                                        const_cast<server_task &>(*slot.task).tokens = server_tokens(cut, false);
                                    }
                                }
                            }
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                // fork: say which limit binds. -c cannot lift the model's training context (OLMoE-1B-7B: 4096), and a longer prompt there is
                                // outside what the model learned (positions beyond it need rope scaling and cost quality)
                                const bool train_bound = slot.n_ctx >= llama_model_n_ctx_train(model_tgt) && llama_n_ctx_seq(ctx_tgt) > slot.n_ctx;
                                send_error(slot,
                                           string_format(train_bound ? "request (%d tokens) exceeds the context this model was trained for (%d tokens); "
                                                                       "-c does not lift it, use a model with a longer training context or rope scaling"
                                                                     : "request (%d tokens) exceeds the available context size (%d tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            {   // --moe kv-tail: the length of a request is its prompt plus its answer. Only -c: the answer is what -c leaves after the prompt; only -n: the context of
                                // this request is prompt + n (nothing was reserved); both: -n bounds the answer. What the card can hold is checked now, with the numbers.
                                llama_tuning_info ti;
                                llama_get_tuning_info(ctx_tgt, &ti);
                                if (ti.kvt_n > 0) {
                                    const int32_t  n_in = (int32_t) slot.task->n_tokens();
                                    const char *   cg   = llama_moe_get_opt("kv-ctx-given");
                                    if (slot.n_predict_max < 0 && cg && atoi(cg) != 0) { slot.n_predict_max = std::max(0, slot.n_ctx - n_in); }
                                    const uint64_t max_ctx = std::min<uint64_t>(ti.kvt_cap_min, ti.kvt_ctx_train);
                                    const uint64_t need    = (uint64_t) n_in + (slot.n_predict_max >= 0 ? (uint64_t) slot.n_predict_max : 0);
                                    if (max_ctx > 0 && need > max_ctx && !kv_tier_fit_ok) {   // (the ladder said a tier holds it: if the cells really run out the decode climbs a tier or fails with its own message)
                                        send_error(slot,
                                                   string_format("request needs %llu tokens (prompt %d + answer %d) but this machine can hold %llu (KV capacity %llu tokens, model cap %llu)",
                                                                 (unsigned long long) need, n_in, (int) std::max(0, slot.n_predict_max), (unsigned long long) max_ctx,
                                                                 (unsigned long long) ti.kvt_cap_min, (unsigned long long) ti.kvt_ctx_train),
                                                   ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                        slot.release();
                                        return;
                                    }
                                }
                            }

                            // the outputs of a decision are read from one batch
                            const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
                            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch) {
                                send_error(slot,
                                           string_format("the question and its options (%d tokens) are too large to process. "
                                                         "increase the batch size (current batch size: %d)",
                                                         slot.task->n_tokens() - n_decision_first, n_batch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            // an encoder-decoder model processes the prompt again, so its media chunks go to the encoder again
                            if (slot.task->params.cache_prompt && !slot.task->is_stateless() && !is_enc_dec) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // the children start from the shared prefix, do not go past it
                                if (slot.task->n_tokens_shared > 0) {
                                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                                }

                                // the outputs of a decision are read from the batch, so its first position must be evaluated
                                if (n_decision_first >= 0) {
                                    n_past = std::min(n_past, n_decision_first);
                                }

                                // fork: a drafting request reads the draft's cells (the folded MTP layer's or the draft context's); a request without the draft
                                // left none from dft_hole on, so the prompt is evaluated again from there (the target's hidden rows those cells come from are not kept)
                                if (slot.draft_req && slot.dft_hole >= 0 && n_past > slot.dft_hole) {
                                    SLT_WRN(slot, "the draft has no cells from token %d (a request without the draft): the prompt is evaluated from there, not from %d\n", slot.dft_hole, n_past);
                                    n_past = slot.dft_hole;
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                // a shared cell cannot be shifted, it would move for the other slot too
                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd &&
                                    !slot.shares_cells;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported%s - ignoring n_cache_reuse = %d\n",
                                            slot.shares_cells ? " for a prompt shared with another slot" : "", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            slot.mem.seq_rm (slot.id, head_p, head_c);
                                            slot.mem.seq_add(slot.id, head_c, head_c + n_match, kv_shift);

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // number of cached tokens shared with the new prompt, before any checkpoint is restored
                            const int n_prefix = n_past;

                            // ref: https://github.com/ggml-org/llama.cpp/pull/24110
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                                if (pos_min == -1) {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                    const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                auto reuse = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);

                                if (reuse.ckpt) {
                                    const auto & cur = *reuse.ckpt;

                                    // restore the context checkpoint
                                    if (!cur.load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
                                        !cur.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                                        if (cur.id_task != -1) {
                                            GGML_ABORT("failed to restore context checkpoint\n");
                                        }
                                        // restored from a slot file, not guaranteed to load - fall back to full prompt re-processing
                                        SLT_WRN(slot, "%s", "failed to load context checkpoint restored from a slot file\n");
                                        reuse = {};
                                    } else {
                                        // restore the draft's speculative state
                                        common_speculative_set_state(spec.get(), slot.id, cur.data_spec);

                                        SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, reuse.n_past, (float) cur.size() / 1024 / 1024);
                                    }
                                }

                                if (reuse.n_past == 0 && !reuse.ckpt) {
                                    SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                            "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                }

                                pos_next = reuse.pos_next;
                                n_past   = reuse.n_past;
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next, or that cover tokens not shared with the new prompt
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = **it;
                                    if (cur.pos_max > pos_next || cur.n_tokens > n_prefix) {
                                        SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        slot.stats.n_prompt_cached    = n_past;
                        llama_dsplit_request_cells_fork(slot.task->n_tokens());   // fork: the split planner's horizon
                        slot.stats.n_prompt_processed = 0;

                        metrics.add_prompt_cached(n_past);

                        slot.prompt.tokens.keep_first(n_past);

                        if (slot.can_speculate() && (slot.ctx_dft != nullptr || llama_mtp_fold_on_fork(model_tgt))) {   // fork: where the draft's cells end (dft_hole)
                            if (!slot.draft_req) {
                                slot.dft_hole = slot.dft_hole >= 0 ? std::min(slot.dft_hole, n_past) : n_past;
                            } else if (slot.dft_hole >= n_past) {
                                // this request evaluates from n_past with the draft on: the cells come back. The draft context drops what it holds from
                                // there (a recurrent draft that cannot cut keeps nothing: it starts again from the next batch)
                                if (slot.ctx_dft != nullptr) {
                                    const llama_pos p0 = slot.prompt.tokens.pos_next(n_past);
                                    if (!llama_memory_seq_rm(llama_get_memory(slot.ctx_dft), slot.id, p0, -1)) {
                                        llama_memory_seq_rm(llama_get_memory(slot.ctx_dft), slot.id, -1, -1);
                                    }
                                }
                                slot.dft_hole = -1;
                            }
                        }

                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream) {
                            if (slot.task->params.return_progress) {
                                // send initial 0% progress update if needed
                                send_partial_response(slot, {}, true);
                            } else {
                                // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                    } // end of SLOT_STATE_STARTED

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        // with non-causal attention the whole batch must fit in one ubatch, see llama_decode
                        const int32_t n_batch_max = llama_get_causal_attn(ctx_tgt) ? n_batch : std::min(n_batch, n_ubatch);
                        if (batch.size() + slot.task->n_tokens() > n_batch_max) {
                            return;
                        }
                    }

                    // note: the prompt timing is advanced in post_decode(), so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    // truncate any tokens that are beyond n_past for this slot
                    const llama_pos p0 = slot.prompt.tokens.pos_next();

                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    slot.mem.seq_rm(slot.id, p0, -1);

                    if (p0 == 0) {
                        slot.shares_cells = false;
                    }

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (auto & other : slots) {
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0);

                    // TODO: do the same for all models, then remove process_mtmd_chunk()
                    if (use_mixed_batch() && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!add_prompt_mixed(slot)) {
                            return;
                        }
                    }

                    bool has_mtmd = false;

                    // check if we should process the mtmd chunk
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL || // encountered a text token
                            cur_token_idx == slot.n_tokens_split
                        ) {
                            break;
                        }

                        // process the mtmd chunk
                        // note: it submits its own decode, potentially be async
                        //       so the timing is queued and flushed on the next sync
                        metrics_pre_decode();

                        // encode on the worker thread, so we can still handle metrics tasks
                        size_t n_tokens_out = 0;
                        int32_t res = 0;
                        queue_tasks.yield_to_queue([&]() {
                            res = process_mtmd_chunk(slot, slot.mbatch, cur_token_idx, n_tokens_out);
                        });

                        if (res != 0) {
                            SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return; // the slot is done, skip it entirely
                        }

                        metrics_queue_prompt(n_tokens_out);
                        slot.stats.n_prompt_processed += n_tokens_out;
                        slot.stats.update_prompt_last();

                        // add the mtmd chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            // the chunk is already in the KV cache at this point, so we don't need to keep its data around
                            slot.prompt.tokens.push_back_placeholder(chunk.get());
                        }

                        has_mtmd = true;
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();

                    const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;


                    // fork: equal calls. A prompt longer than n_batch is cut into ceil(R / n_batch) calls of equal size, not n_batch plus a tail: every call
                    // pays the whole expert upload whatever its token count (GLM 3.5 12434 tokens, rampool13: 10496 + 1938, the 1938-token tail took 12.2 s,
                    // the same as the 10496 pass, 160 tokens/s). The checkpoint's 4-token tail stays its own call.
                    // --moe equal-calls=0 switches the cut off (Qwen3.6 72k: the answer degenerated with calls of 24161 tokens and passes of 2014, fine
                    // with 32768 and 2048 on the same engine; the cause is traced with the switch)
                    static const bool equal_calls = [] { const char * e = llama_moe_get_opt("equal-calls"); return !e || atoi(e) != 0; }();
                    size_t batch_cap = n_batch;
                    if (equal_calls) {
                        const int64_t R = (int64_t) slot.task->n_tokens() - slot.prompt.n_tokens() - (do_checkpoint ? 4 : 0);
                        if (R > (int64_t) n_batch) {
                            const int64_t calls = (R + n_batch - 1) / n_batch;
                            // the call ends on a multiple of 256 cells: the KV and its mask are laid out in 256-cell pads (GGML_PAD(kv_end, 256), llama_context::decode);
                            // Qwen3.6 72k: calls of 24161 tokens (boundary 97 past a pad) degenerated the answer with passes of 2014 and of exactly 2048 alike,
                            // calls of 32768 were fine on the same engine
                            const int64_t size = std::min<int64_t>(n_batch, ((R + calls - 1) / calls + 255) / 256 * 256);
                            batch_cap = std::min<size_t>(n_batch, batch.size() + (size_t) size);
                        }
                    }
                    batch_cap = std::min(batch_cap, round_cap);
                    {   // fork: the token debugger (POST /moe/debug): a prompt waits here on a breakpoint, before its next call is put together; that call then ends
                        // on the next breakpoint (set during the wait), so the call after it starts there. Without the cut a prompt call of thousands of tokens
                        // would run through the breakpoint
                        LLAMA_API int64_t llama_tokdbg_stop_fork(int64_t pos, int64_t left, int (*tokenpass)(void *, int32_t *, int32_t, int64_t *, double *, char *, size_t), void * ud);   // src/llama-moestate-fork.cpp (no header edit)
                        LLAMA_API int64_t llama_tokdbg_cap_fork(int64_t pos);
                        // POST "tokenpass": the prompt's next tokens run through all layers and leave the context again (text tokens only, at most one batch)
                        struct tp_ud { server_context_impl * self; server_slot * slot; } ud = { this, &slot };
                        const auto tokenpass = [](void * u, int32_t * tokens, int32_t repeat, int64_t * t0_us, double * ms, char * err, size_t err_n) {
                            const tp_ud & d = *(const tp_ud *) u;
                            server_slot & sl = *d.slot;
                            std::vector<llama_token> tk;
                            for (int i = sl.prompt.n_tokens(); i < sl.task->n_tokens() && (int32_t) tk.size() < std::min<int32_t>(*tokens, llama_n_batch(d.self->ctx_tgt)); ++i) {
                                const llama_token t = sl.task->tokens[i];
                                if (t == LLAMA_TOKEN_NULL) { break; }
                                tk.push_back(t);
                            }
                            bool lost = false;
                            *tokens = (int32_t) tk.size();
                            const int done = d.self->tokdbg_tokenpass(sl, tk, false, repeat, t0_us, ms, err, err_n, lost);
                            if (lost) {   // its cells did not leave: the prompt starts again, as after a rewind to 0
                                llama_memory_seq_rm(llama_get_memory(d.self->ctx_tgt), sl.id, -1, -1);
                                sl.prompt.tokens.keep_first(0);
                            }
                            return done;
                        };
                        // POST "rewind": the prompt goes back to an earlier position and its tokens run again (other options, other call lengths: a sweep at one
                        // position with the same context before it). The cells from there leave the KV; a recurrent state and a window's cells come back as
                        // they were at an earlier stop, a position without a stop starts again at 0. shortcut: text prompts only (a position is a token index), the request's times count every run
                        LLAMA_API bool llama_tokdbg_stops_fork(int64_t pos);
                        if (llama_tokdbg_stops_fork((int64_t) slot.prompt.tokens.pos_next())) { tokdbg_state_keep(slot, slot.prompt.tokens.pos_next()); }
                        for (int64_t rw; (rw = llama_tokdbg_stop_fork((int64_t) slot.prompt.tokens.pos_next(), (int64_t) slot.task->n_tokens() - slot.prompt.n_tokens(), tokenpass, &ud)) >= 0; ) {
                            if (rw == 0 || !tokdbg_state_back(slot, (llama_pos) rw)) {
                                llama_memory_seq_rm(llama_get_memory(ctx_tgt), slot.id, -1, -1);
                                rw = 0;
                            }
                            slot.prompt.tokens.keep_first((size_t) rw);
                            SLT_WRN(slot, "TOKDBG rewind: the prompt runs again from position %lld\n", (long long) rw);
                        }
                        const int64_t dbg_cap = llama_tokdbg_cap_fork((int64_t) slot.prompt.tokens.pos_next());
                        if (dbg_cap > 0) { batch_cap = std::min<size_t>(batch_cap, batch.size() + (size_t) dbg_cap); }
                    }
                    // fork: the checkpoint's cut lies one planned pass before the tail. The passes of what the request still has to process are equal and sized
                    // under the pools' cap at the request's LAST cells (llama_moe_request_pass_fork). Upstream's offset is the context's micro-batch, the cap
                    // at an empty KV: the call it cut off no longer fit one pass once the KV had grown and ran as two (Qwen3.8 --moe staging=0, 13.7k tokens:
                    // calls of 8312 + 5408 ran as 5408 + 2904 + 2720 + 2688 tokens, four passes where three fit; every pass uploads all experts again).
                    // Planned once per call from the tokens left, so a cap that moved after the first call's graphs still gives equal passes. 0: no plan.
                    if (spec) {   // the draft's weights leave the pool for a prompt that needs more than one pass beside them: before the passes are planned
                        void llama_draft_lend_fork(llama_context * tgt, int32_t n_left, int32_t n_total, int32_t n_ubatch);   // src/llama-context.cpp
                        const int n_total = slot.task->n_tokens();
                        llama_draft_lend_fork(ctx_tgt, n_total - slot.prompt.n_tokens() - (do_checkpoint ? 4 : 0), n_total, n_ubatch);
                        n_ubatch = llama_n_ubatch(ctx_tgt);   // more while the draft's weights are out
                    }
                    int n_pass_plan = 0;
                    // the call that reaches the prompt's end saves the state on its way: no cut one pass before the end, only the 4 tokens stay a call of their own.
                    // shortcut: text prompts without a draft (its own state would have to be taken at the same border), one prompt a call
                    bool save_in_call = false;
                    if (const int n_end = slot.task->n_tokens() - 4, n_now = n_end - slot.prompt.n_tokens(); do_checkpoint && !spec && !ctx_dft && !input_tokens.has_mtmd && batch.size() == 0 &&
                            n_now > 0 && (size_t) n_now <= batch_cap && slot.prompt.n_tokens() == slot.prompt.tokens.pos_next()) {
                        LLAMA_API bool llama_state_mark_fork(llama_context * ctx, llama_seq_id seq, uint32_t n, uint32_t end, llama_state_seq_flags flags);   // src/llama-context.cpp (no header edit)
                        save_in_call = llama_state_mark_fork(ctx_tgt, slot.id, (uint32_t) n_now, (uint32_t) n_end, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        if (save_in_call) { id_task_mark = slot.task->id; }
                    }
                    if (do_checkpoint && !save_in_call) {
                        const int n_total = slot.task->n_tokens(), n_left = n_total - slot.prompt.n_tokens() - 4;
                        // the cut on a multiple of 256 cells (the KV and its mask are laid out in 256-cell pads, see above), the last pass never longer than the
                        // equal ones where the passes before it can take the pad (ppx_cut_last); the first call of a request picks its plan, later ones keep it
                        auto passes = [&](uint32_t m) -> uint32_t {
                            const int32_t p = llama_moe_request_pass_fork((int32_t) m, n_total, n_ubatch);
                            return p > 0 ? (m + (uint32_t) p - 1) / (uint32_t) p : 0;
                        };
                        n_pass_plan = n_left > 0 ? (int) ppx_cut_last((uint32_t) n_left, (uint32_t) (n_total - 4), 256, passes) : 0;
                        if (n_pass_plan > 0 && n_pass_plan < n_left) {   // a dense model's pipeline: the end is one of its calculated passes, not the largest that fits
                            LLAMA_API uint32_t llama_pipe_last_call_fork(const llama_context * ctx, uint32_t n, uint32_t end);   // src/llama-context.cpp
                            // planned from all tokens of the request, so every call finds the same cut: planned from the tokens left, the end was cut again at each call
                            // (Qwen3.8 27B, 13746 tokens: 13056 + 256 + 256 + 174, each a checkpoint and both cards standing still)
                            const int n_req = n_total - slot.stats.n_prompt_cached - 4;
                            if (const uint32_t q = llama_pipe_last_call_fork(ctx_tgt, (uint32_t) std::max(n_left, n_req), (uint32_t) (n_total - 4))) { n_pass_plan = std::min((int) q, n_left); }
                        }
                    }
                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < batch_cap) {
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // a waiting slot copies the state from here in the next iteration
                        if (slot.prompt.n_tokens() == slot.n_tokens_split) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        add_ok &= batch.add(slot.id,
                            cur_tok,
                            /* pos       = */ slot.prompt.tokens.pos_next(),
                            /* output    = */ slot.need_embd(),
                            /* is_prompt = */ true);
                        slot.set_batch_span(batch, slot.prompt.n_tokens());
                        slot.prompt.tokens.push_back(cur_tok);

                        // break at the last user message, or at user messages at least min step past the last checkpoint
                        if (do_checkpoint && spans.is_user_start(slot.prompt.n_tokens())) {
                            const auto pos = slot.prompt.n_tokens();
                            const auto & checkpoints = slot.prompt.checkpoints;

                            // fork: not for a prefix this short: reading it again costs less than the extra pass the cut costs now (DeepSeek: a 27-token call of 4.8 s, every
                            // expert the pass needs is uploaded whatever the token count; 6% of a 17.5k prompt)
                            const bool worth_a_pass = pos >= 256;
                            if (worth_a_pass && (pos == last_user_pos || checkpoints.empty() || pos > checkpoints.back()->n_tokens + params_base.checkpoint_min_step)) {
                                break;
                            }
                        }

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 4 + n_ubatch
                        //  - 4
                        // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                        if (do_checkpoint) {
                            // the upstream offsets (4 + n_ubatch, 4). The fork cut the last slice one planned pass before the end (so a 12471-token prompt would not become
                            // 83 + 12384 + 4 tokens), but the plan moves between the batches of one prompt (the KV grows, the pool cap shrinks): on a small card the cut
                            // gave 10284 + 1472 + 1984 + 4 (5 passes, 3780 prompt t/s) where the upstream cut gives 7660 + 6080 + 4 (4 equal passes, 4020) (Qwen3.6-35B,
                            // 3 GiB free per card). The calls are planned into equal passes each (llama_moe_cache_prefill_ubatch_fork).
                            // A prompt of two passes is cut in two equal halves: a pass costs at least its expert uploads whatever its tokens (GLM 3.0 12.4k: 2268 + 10144 tokens, the 2268-token pass 4.0-4.9 s of 14-15 s)
                            const int n_todo = slot.task->n_tokens() - slot.stats.n_prompt_cached;
                            // fork (--moe layer-major): every call streams each layer's experts once, so the checkpoint one pass before the tail would cost a whole
                            // stream more (Qwen3.8 15.5k: calls of 12544 + 2999 + 4); only the 4-token tail's checkpoint stays
                            // unset: the context's default (layer by layer for qwen4exp and mimo2 when the drives hold experts, common.cpp sizes n_batch the same way)
                            // read per call: a kept server takes the mode at run time (/moe-opts); the arch list is llama-arch.cpp's, as common.cpp
                            static const bool lm_arch = [&] {
                                char a[64] = {};
                                return llama_model_meta_val_str(llama_get_model(ctx_tgt), "general.architecture", a, sizeof(a)) > 0 && llama_arch_layer_major_fork(a);
                            }();
                            const bool lm_on = [&] {
                                const char * e = llama_moe_get_opt("layer-major");
                                return e ? strcmp(e, "0") != 0 : lm_arch;
                            }();
                            const int pass_off = 4 + (n_pass_plan > 0 ? n_pass_plan : n_todo > 4 + n_ubatch && n_todo <= 4 + 2 * n_ubatch ? (n_todo - 4) / 2 : n_ubatch);
                            const int checkpoint_offsets[] = {lm_on || save_in_call ? 4 : pass_off, 4};

                            bool should_break = false;
                            for (int offset : checkpoint_offsets) {
                                const int n_last = std::min(n_batch, offset);
                                if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                                    should_break = true;
                                    break;
                                }
                            }
                            if (should_break) {
                                break;
                            }
                        }
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;

                    // fork: this call is followed only by the checkpoint's tail (the 4 tokens cut off above): the MoE cache may refill what this call borrows before it
                    if (const int32_t rest = slot.task->n_tokens() - slot.prompt.n_tokens(); do_checkpoint && rest > 0 && rest <= 4 && n_tokens_cur > 32) {
                        llama_moe_prompt_tail_fork(rest);
                    }

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    const bool near_prompt_end = slot.task->n_tokens() < slot.prompt.n_tokens() + n_ubatch;

                    const bool is_user_start = spans.is_user_start(n_tokens_start);
                    const bool is_last_user_message = n_tokens_start == last_user_pos;

                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        // and at the answer of each packed question
                        for (const int32_t pos : slot.task->decision.label_pos) {
                            batch.set_output(batch.size() - slot.task->n_tokens() + pos, true);
                        }

                        slot.stats.n_gen = 0;
                        slot.i_batch     = batch.size() - 1;

                        slot.init_sampler();
                    } else {
                        // skip ordinary mid-prompt checkpoints, unless the batch starts a user
                        // message or we are near the end of the prompt
                        if (!is_user_start && !near_prompt_end) {
                            do_checkpoint = false;
                        }
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

                    // nothing to checkpoint yet
                    // TODO: is this check needed?
                    if (do_checkpoint && pos_min < 0) {
                        do_checkpoint = false;
                    }

                    // do not checkpoint after mtmd chunks
                    do_checkpoint = do_checkpoint && !has_mtmd;

                    // no need to create checkpoints that are too close together, unless it's the last user message
                    do_checkpoint = do_checkpoint && (
                            slot.prompt.checkpoints.empty() ||
                            is_last_user_message || near_prompt_end ||
                            n_tokens_start > slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_min_step);
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            });
            n_round_fork = batch.size() - n_answers;   // fork: --moe answer-pause
        }
    }

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    bool use_mixed_batch() const {
        return !llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt);
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const llama_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != LLAMA_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.id,
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.pos_next(),
                    /* output    = */ slot.need_embd(),
                    /* is_prompt = */ true);
                GGML_ASSERT(add_ok);
                slot.set_batch_span(batch, cur_token_idx);
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.find_chunk(cur_token_idx);

            int32_t res = 0;
            if (!slot.mbatch.contains(cur_token_idx)) {
                // encode on the worker thread, so we can still handle metrics tasks
                queue_tasks.yield_to_queue([&]() {
                    res = encode_mtmd_chunk(slot, slot.mbatch, cur_token_idx);
                });
            }

            const int32_t n_batch_before = batch.size();
            if (res != 0 || !batch.add_media(slot.id, { slot.mbatch, chunk.get(), slot.prompt.tokens.pos_next(), mtmd_decode_use_mrope(slot.mctx) }, slot.need_embd())) {
                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }
            // lfm3-d1: a spoken question is in the attention scope of its question
            if (!slot.task->decision.attn_scope.empty()) {
                for (int32_t i = n_batch_before; i < batch.size(); i++) {
                    batch.set_attn_scope(i, slot.task->decision.attn_scope[cur_token_idx + i - n_batch_before]);
                }
            }

            slot.prompt.tokens.push_back_placeholder(chunk.get());
        }

        return true;
    }

    // the KV cache is full: pause the request that the scheduler picks so that the others can go on
    // the batch entries from `off` on are not decoded yet, the ones of the paused request are dropped
    // returns false when no request can be paused to make room
    bool preempt_slot(int32_t off) {
        GGML_ASSERT(off >= 0 && off < batch.size());

        // tokens of each slot in the batch that are not decoded yet
        std::vector<int32_t> n_undecoded;
        for (const auto & slot : slots) {
            n_undecoded.push_back((int32_t) std::count_if(batch.tokens.begin() + off, batch.tokens.end(), [&](const auto & t) { return t.id_slot == slot.id; }));
        }

        const int id_victim = slot_sched.select_preempt_victim(get_slot_infos(), batch.tokens[off].id_slot, n_undecoded);
        if (id_victim < 0) {
            return false;
        }

        server_slot * victim = get_slot_by_id(id_victim);

        // the entries of the victim that are not decoded yet and sit before batch index i
        const auto n_removed_before = [&](int32_t i) {
            return (int32_t) std::count_if(batch.tokens.begin() + off, batch.tokens.begin() + std::max(i, off),
                    [&](const auto & t) { return t.id_slot == victim->id; });
        };

        // fix the batch index of the other slots, then drop the entries of the victim
        victim->i_batch = -1;

        for (auto & slot : slots) {
            if (slot.i_batch >= 0) {
                slot.i_batch -= n_removed_before(slot.i_batch);
            }
            for (auto & i : slot.spec_i_batch) {
                i -= n_removed_before(i);
            }
        }

        const int32_t n_removed = n_removed_before(batch.size());
        batch.remove_slot(victim->id, off);

        victim->prompt.tokens.keep_first(victim->prompt.n_tokens() - n_removed);

        // the drafts were in the entries removed above, they are made again after resuming
        if (victim->can_speculate()) {
            victim->spec_draft.clear();
            victim->spec_draft_q.clear();
            victim->spec_i_batch.clear();
            victim->spec_ckpt.clear();
            victim->spec_is_replay = false;
        }

        if (victim->state != SLOT_STATE_PREEMPTED) {
            victim->preempt_tokens = victim->prompt.tokens.get_text_tokens();
            victim->preempt_checkpoints = std::move(victim->prompt.checkpoints);
            victim->preempt_state  = victim->state == SLOT_STATE_GENERATING ? SLOT_STATE_GENERATING : SLOT_STATE_PROCESSING_PROMPT;
        }

        metrics.n_kv_preempted++;
        metrics.n_kv_preempted_tokens += victim->prompt.n_tokens();

        // cells shared with another slot (see copy_prefix_to) stay with it, only the cells of this request are freed
        // prompt_clear() ends the sharing, the recompute fills cells of its own
        victim->prompt_clear();
        victim->state         = SLOT_STATE_PREEMPTED;
        victim->preempt_epoch = n_slot_release;

        return true;
    }

    // returns true = success ; false = retry with smaller batch size
    // throw std::runtime_error on fatal error
    bool decode(int32_t & n_batch, int32_t off) {
        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        metrics_pre_decode();

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        // TODO @ngxson : dft model may have different n_embd than the tgt model, so we check & reject if that's the case
        // this case is not currently used by any models, but may need to be supported in the future
        if (spec && batch.has_embd()) {
            if (llama_model_n_embd_inp(model_dft) != llama_model_n_embd_inp(model_tgt)) {
                SRV_ERR("%s", "unsupported batch.has_embd + spec case\n");
                throw std::runtime_error("unsupported batch.has_embd + spec case");
            }
        }

        bool has_output = false;
        for (int i = off; i < off + batch.view.size(); ++i) {
            has_output |= batch.tokens[i].output;
        }

        // yield to the queue, so we can still handle metrics tasks while decoding
        // note: the sync is done here too, so that the wait is also covered by the yield
        int ret = 0;
        g_spec_rt.mark(spec_round_time_fork::BATCH);
        queue_tasks.yield_to_queue([&]() {
            common_speculative_overlap_start_fork(spec.get());   // fork, --moe draft-overlap: the draft's side work runs beside this decode
            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
            g_spec_rt.mark(spec_round_time_fork::VERIFY);
            if (ret == 0 && has_output) {
                llama_synchronize(ctx_tgt);
            }
            common_speculative_overlap_join_fork(spec.get());
            g_spec_rt.mark(spec_round_time_fork::SYNC);
        });
        g_spec_rt.mark(spec_round_time_fork::YIELD);

        if (ret != 0) {
            // a failing batch is retried in halves, so with a single token the one at `off` is the one that cannot
            // get a cell and no smaller batch can fit: make room by pausing a request.
            // A smaller batch splits the drafts of a slot, which is not supported, so with speculative decoding
            // a request is paused at the first failure
            // TODO: should a request be paused before n_batch is halved down to 1?
            if (ret == 1 && params_base.kv_unified_preempt && params_base.kv_unified && (n_batch == 1 || spec)) {
                // idle slots keep their cells until the next task, free them before pausing a running request
                if (try_clear_idle_slots() || preempt_slot(off)) {
                    return false; // retry, cells were freed
                }
            }

            {
                std::string err;

                if (n_batch == 1 && ret == 1) {
                    // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                    //       need to remove the tokens from the current batch too
                    err = "Context size has been exceeded.";
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                    err = "Compute error.";
                }

                if (ret == 2) {
                    // fork: --moe cut stopped the prompt call (llama_cut_fork): the request ends with this error, the server stays up for the next one
                    err = "Prompt cut (--moe cut).";
                }

                if (!err.empty()) {
                    SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    for (auto & slot : slots) {
                        if (slot.is_processing()) {
                            send_error(slot, err);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // retry with half the batch size to try to find a free slot in the KV cache
            if (!try_clear_idle_slots()) {
                n_batch /= 2;
            }

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return false; // retry with the updated n_batch
        } else {
            // success, apply batch metrics
            GGML_EV_SCOPE(GGML_EV_SERVER, "metrics_post_decode");   // dev
            metrics_post_decode(off, batch.view.size(), has_output);
        }

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        // fork: a request without the draft (--moe draft-req=0, set at its start) runs no draft context call; its tokens become the slot's dft_hole, which a
        // later drafting request evaluates again. shortcut: one flag for all slots (common_spec_req_start_fork), per slot when -np > 1 drafts per request
        if (spec && [] { const char * o = llama_moe_get_opt("draft-req"); return !o || atoi(o) > 0; }()) {
            bool ok = true;
            queue_tasks.yield_to_queue([&]() {
                GGML_EV_SCOPE(GGML_EV_SERVER, "spec process");   // dev
                const int64_t t0 = ggml_time_us();
                ok = common_speculative_process(spec.get(), batch.view);
                for (auto & slot : slots) { slot.spec_win_mtp.own += (double) (ggml_time_us() - t0); }
            });
            g_spec_rt.mark(spec_round_time_fork::CATCHUP);

            if (!ok) {
                SRV_ERR("%s", "failed to process speculative batch\n");

                // TODO: handle error
                throw std::runtime_error("failed to process speculative batch");
            }
        }

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    GGML_ASSERT(slot.task->n_tokens_shared == 0);

                    slot.copy_state_to(*child);
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        return true;
    }

    void post_decode(int32_t n_batch_tokens, int32_t off) {
        // for checking if a given batch index is inside the current sub-batch
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
        // so for now we will throw an error in this case: https://github.com/ggml-org/llama.cpp/issues/24840
        iterate(slots, [&](server_slot & slot) {
            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        iterate(slots, [&](server_slot & slot) {
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                    send_decision(slot, batch.view, slot.i_batch - off);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;

                if (slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                    // fork: the lookup gate starts closed; the prompt is its history, the reply's tokens are scored
                    slot.spec_tri = spec_trigram_fork(0.17);
                    for (size_t i = 0; i < slot.prompt.tokens.size(); ++i) { slot.spec_tri.history(slot.prompt.tokens[i]); }
                    slot.spec_tri_fed = slot.prompt.tokens.size();
                    slot.spec_tri_was = false;
                    { const char * o = llama_moe_get_opt("spec-rest"); slot.spec_rest = spec_copy_rest_fork(o && atoi(o) == 2); }
                    slot.spec_rep = server_slot::repeat_make(common_speculative_n_max(spec.get()));   // the prompt's tokens are fed at the first round
                    slot.spec_hit     = server_slot::hitrate_make(common_speculative_n_max(spec.get()));
                    slot.spec_hit_tri = spec_trigram_fork(0.17, 1);
                    slot.spec_rep_fed = 0;
                    slot.spec_offered = 0;
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            // fork: NaN logits sample token 0 for ever: a '!!!!' answer at a fine speed, and nobody is told. At every token (a scan of the
            // vocabulary, far under 1% of a token) they fail the request with the reason instead.
            if (true) {   // every token (bug-log 29b: name the first bad token; a scan of the vocabulary is about 30 us against a token of tens of ms)
                // a row the backend sampler wrote holds only its candidates (llama_get_sampled_logits_count_ith); the rest of the row is memory nobody
                // wrote, and reading it as logits failed sound answers (Inkling 2 Mini + DSpark: "NaN at generated token 0", no NaN in any graph node
                // under GGML_SCHED_NAN_CHECK=1, and only as the reused memory happened to hold one)
                const float * sl = llama_get_sampled_logits_ith(slot.ctx_tgt, tok_idx);
                const float * lg = sl ? sl : llama_get_logits_ith(slot.ctx_tgt, tok_idx);
                const int     nv = sl ? (int) llama_get_sampled_logits_count_ith(slot.ctx_tgt, tok_idx)
                                      : llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(slot.ctx_tgt)));
                int n_nan = 0, i_nan = -1;
                for (int i = 0; lg && i < nv; ++i) { if (std::isnan(lg[i])) { if (i_nan < 0) { i_nan = i; } ++n_nan; } }
                const bool bad = n_nan > 0;
                if (bad) {
                    SLT_ERR(slot, "NaN logits at generated token %d: the engine computed garbage, the request fails (a debug run: --moe verify=1, GGML_SCHED_NAN_CHECK=1)\n", (int) slot.stats.n_gen);
                    SLT_ERR(slot, "NaN logits: %d of %d values, first at %d, in the %s row (output index %d, i_batch %d, off %d)\n", n_nan, nv, i_nan,
                            sl ? "backend-sampled" : "raw", tok_idx, slot.i_batch, off);
                    send_error(slot, "the model produced NaN logits: an engine bug, see the server log", ERROR_TYPE_SERVER);
                    slot.i_batch = -1;
                    slot.release();
                    return;
                }
            }

            llama_token id;
            {
                scoped_timer timer(t_sampl, n_sampl);
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }

            slot.i_batch = -1;

            common_sampler_accept(slot.smpl.get(), id, true);

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = ggml_time_us();

            slot.stats.n_gen += 1;

            if (slot.stats.n_gen == 1) {
                slot.stats.update_prompt_last();
                llama_moe_decision_fork("phase", string_format("prefill -> decode: %d tokens %.1f s %.1f t/s %.2f ms per token", (int) slot.stats.n_prompt_processed, slot.stats.t_prompt_ms() / 1e3, slot.stats.n_prompt_tps(), slot.stats.t_prompt_per_token_ms()).c_str(), "");
                slot.t_print_last = t_now;
                slot.n_gen_last = 0;
            }

            slot.stats.update_gen_last();

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            if (!process_token(result, slot)) {
                // release slot because of stop condition
                slot.print_timings();
                send_final_response(slot);
                slot.release();

                return;
            }

            slot.print_timings_tg();
        });

        // speculative decoding - main model sample and accept
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_draft.empty() || slot.spec_i_batch.empty()) {
                return;
            }

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            GGML_ASSERT(n_draft > 0);

            // batch indices of the draft tokens, used to get the token probabilities below
            auto spec_i_batch = std::move(slot.spec_i_batch);

            // verify and try to accept the draft
            {
                g_spec_rt.mark(spec_round_time_fork::REST);
                // the recurrent snapshots are only guaranteed for batches of up to n_rs_seq + 1 tokens, so a longer draft uses its checkpoint
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));

                // fork: the saved sampler is read only where a rejected draft restores the checkpoint. The clone copies the sampler's candidate array, one entry
                // per token of the vocabulary: 3 MB a round on Qwen3.8 Flash Next (248320 tokens), 0.37 ms of a 36 ms round (micro-benchmark)
                common_sampler_ptr smpl_save(use_ckpt_tgt ? common_sampler_clone(slot.smpl.get()) : nullptr);

                GGML_ASSERT(spec_i_batch.size() == n_draft + 1);
                GGML_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
                const auto & synth_probs = common_speculative_get_synth_probs(spec.get());

                // drafters that fill no distribution fall back here
                const bool use_rejection = slot.use_spec_rejection() && !slot.spec_draft_q.empty();

                std::vector<llama_token> accepted;
                if (!synth_probs.empty()) {
                    // synthetic acceptance replaces verification entirely, so it comes first
                    accepted = server_sample_and_accept_synth(
                            slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                            synth_probs, slot.spec_synth_rng, slot.spec_is_replay);
                } else if (slot.spec_is_replay) {
                    accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                } else if (use_rejection) {
                    accepted = common_sampler_sample_and_accept_n_rejection(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_draft_q);
                } else {
                    GGML_EV_SCOPE(GGML_EV_SERVER, "sample accept");   // dev
                    accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                }

                GGML_ASSERT(accepted.size() >= 1);
                g_spec_rt.mark(spec_round_time_fork::SAMPLE);

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();

                // check for partial draft acceptance
                if (n_rollback > 0) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.draft_health[slot.draft_kind].round((int) n_draft, (int) accepted.size() - 1);   // the replay decodes the kept words only
                        slot.spec_is_replay = true;
                        slot.spec_draft = std::move(accepted);

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        GGML_ASSERT(ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                        if (slot.ctx_dft) {
                            GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        }

                        common_speculative_catch_up_fork(spec.get());   // the refused rows too are in the draft now, and go with the target's
                        slot.mem.seq_rm(slot.id, ckpt.pos_max + 1, -1);

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        common_sampler_copy(smpl_save.get(), slot.smpl.get());

                        return;
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                { GGML_EV_SCOPE(GGML_EV_SERVER, "spec accept"); common_speculative_accept(spec.get(), slot.id, accepted.size() - 1); }   // dev

                slot.spec_draft = std::move(accepted);
            }

            const auto ids = std::move(slot.spec_draft);

            size_t n_accepted = ids.size() - 1;
            if (!slot.spec_is_replay) { slot.draft_health[slot.draft_kind].round((int) n_draft, (int) n_accepted); }
            if (slot.spec_is_replay && n_accepted > 0) {
                n_accepted--;
            }
            slot.spec_is_replay = false;

            slot.stats.update_gen_last();

            // update how many tokens out of those tested were accepted
            slot.stats.n_draft_accepted += n_accepted;
            slot.spec_rest.held((int) n_accepted);
            slot.stats.n_draft_verif_steps += 1;

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                n_accepted_per_pos.resize(common_speculative_n_max(spec.get()), 0);
            }
            for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                n_accepted_per_pos[i]++;
            }

            // add accepted tokens to the prompt
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);
            g_spec_rt.mark(spec_round_time_fork::ACCEPT);

            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // set later

                // post_sampling_probs is not supported with speculative decoding
                if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                    populate_token_probs(slot, result, false, params_base.special, spec_i_batch[i]);
                }

                slot.stats.n_gen += 1;

                if (!process_token(result, slot)) {
                    slot.print_timings();
                    send_final_response(slot);
                    slot.release();

                    return;
                }
            }

            slot.print_timings_tg();
            g_spec_rt.mark(spec_round_time_fork::EMIT);
            g_spec_rt.round((int) ids.size());

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
        });
    }

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model
    int n_ctx_slot() const {
        int res = llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        return std::min(res, llama_model_n_ctx_train(model_tgt));
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // has_output is computed by the caller, which also already synchronized the context if it is set
    void metrics_post_decode(int32_t off, int32_t n_tokens, bool has_output) {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            auto & slot = slots[t.id_slot];
            if (slot.stats.is_set()) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        if (has_output) {
            // the context is already synchronized, so the timings are correct
            metrics_flush_prompt();
        }

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = slots[t.id_slot];
            if (t.is_prompt && slot.stats.is_set()) {
                slot.stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        llama_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        for (int i = 0; i < 2; ++i) { metrics.draft_health[i].add(slot.draft_health[i]); }

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
}

void server_context::spec_start_check_fork() { impl->spec_start_check_fork(); impl->spec_copy_warm_fork(); }

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    std::vector<std::string> tts_voices;
    if (impl->mctx) {
        for (int32_t i = 0; i < mtmd_gen_audio_get_info(impl->mctx).n_voices; i++) {
            tts_voices.push_back(mtmd_gen_audio_voice_name(impl->mctx, i));
        }
    }

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* model_output_modalities */ server_model_output_modalities(impl->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->mctx != nullptr,
        /* has_inp_image           */ impl->chat_params.allow_image,
        /* has_inp_audio           */ impl->chat_params.allow_audio,
        /* has_inp_video           */ impl->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->mtmd_cap.audio_stream,
        /* tts_voices              */ std::move(tts_voices),
        /* json_ui_settings        */ impl->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* n_ubatch                */ (int) llama_n_ubatch(impl->ctx_tgt),
        /* pooling_type            */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token           */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token           */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token           */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token           */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token           */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params          */ llama_model_n_params(impl->model_tgt),
        /* model_size              */ llama_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_queue * queue_awake = nullptr; // set while this response keeps the server awake
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
            queue_awake = &queue_tasks;
        }
    }
    ~server_res_generator() {
        if (queue_awake) {
            queue_awake->release_inflight();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

void server_context::set_video_decoder(const mtmd_helper_video_decoder * decoder) {
    impl->init_opt.video_params.decoder = decoder;
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_chat()) {
        res->error(format_error_response("this server does not support chat/completions", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        if (chat_session.has_template()) {
            // OAI compatible chat path, the session holds the rendered prompt split into template and user input parts
            inputs.push_back(tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, chat_session, files, params.chat_input_special, ctx_server.init_opt));
        } else if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // OAI compatible path with MTMD and a raw prompt string. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        for (size_t i = 0; i < inputs.size(); i++) {
            // the cross attention reads the output of one encode, a long audio gives one media chunk per segment
            // TODO: one task per media chunk, then join the transcripts
            if (ctx_server.is_enc_dec && inputs[i].n_media() > 1) {
                throw std::invalid_argument("this encoder-decoder model takes a single media chunk, the audio may be too long");
            }

            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            task.apply_chat_session(chat_session);

            {   // fork: the request's own text for the topic key of --moe dynhot: the user-input parts of the rendered chat template, not the template around
                // them; the key pools tokens without their positions, so the parts are tokenized apart
                std::string own;
                for (const auto & part : chat_session.prompt().parts) {
                    if (part.is_input()) { own += part.text; own += '\n'; }
                }
                if (own.empty() && prompt.is_string()) { own = fork_own_text(prompt.get<std::string>()); }   // /completion: a client's own template
                if (!own.empty()) { task.params.fork_own_tokens = common_tokenize(ctx_server.vocab, own, false, false); }
            }

            task.id_slot = json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = json_value(data, "model_shown", meta->model_name); // fork: post_chat_fork

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks), chat_session);
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & usage   = arr[0]["usage"];
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }

                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;

                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // simply send HTTP headers and status code
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
    });
}

static json get_res_model_info(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
}

static json get_res_models(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return json{
        {"models", json::array({
            {
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", json::array({""})},
                {"capabilities", meta.has_mtmd ? json::array({"completion","multimodal"}) : json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", "gguf"},
                    {"family", ""},
                    {"families", json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta),
        })}
    };
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
    };

    if (!params.server_connect_code.empty()) {
        props["connect_code"] = params.server_connect_code;
    }
    if (!meta.tts_voices.empty()) {
        props["voices"] = meta.tts_voices;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta);
}

// body of /tts and /v1/audio/speech; multipart form fields arrive as strings, the numeric and boolean params get their types back
static json parse_tts_body(const server_http_req & req) {
    json body = json::parse(req.body);
    for (const char * k : { "top_k", "n_predict", "max_tokens", "seed", "flow_steps", "seconds" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stoll(body[k].get<std::string>());
        }
    }
    for (const char * k : { "top_p", "temperature", "repeat_penalty", "repetition_penalty", "speed", "loudness", "cfg_scale" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stof(body[k].get<std::string>());
        }
    }
    if (body.contains("stream") && body["stream"].is_string()) {
        body["stream"] = body["stream"] == "true";
    }
    return body;
}

LLAMA_API double llama_moe_ram_read_gbs_fork(void);
LLAMA_API double llama_moe_link_gbs_fork(ggml_backend_dev_t d);
double llama_moe_ssd_max_get_fork();

size_t common_ram_used_fork(); // common.cpp
json server_moe_stats_fork() {
    // the length first, with slack, and again when the answer filled the buffer: the decisions list changes between the two calls (the thread search
    // rewrites its entry every few tokens), and a cut-off JSON would fail to parse and blank the status line during decode
    std::vector<char> buf;
    for (int tries = 0; tries < 4; ++tries) {
        buf.assign(llama_moe_stats_json_fork(nullptr, 0) + 2048 * (tries + 1), 0);
        if (llama_moe_stats_json_fork(buf.data(), (int) buf.size()) < (int) buf.size() - 1) { break; }
    }
    json res = json::parse(buf.data());
#ifdef _WIN32
    res["pid"] = _getpid();
#else
    res["pid"] = getpid(); // the driver tells the memory of each process
#endif
    res["ram_used"] = common_ram_used_fork();
    if (const double ram = llama_moe_ram_read_gbs_fork(); ram > 0) { // measured at this start: the rates of the computer
        json links = json::array();
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) { if (const auto d = ggml_backend_dev_get(i); ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) { links.push_back(llama_moe_link_gbs_fork(d)); } }
        res["machine"] = { {"ram_gbs", ram}, {"ssd_gbs", llama_moe_ssd_max_get_fork()}, {"links_gbs", links} };
    }
    return res;
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_evlog = [](const server_http_req & req) {
        // the dev event log's ring, read in place (nothing is taken from the file): records from ?since=N on; the response header X-Evlog-Next is the N for the next call
        auto res = std::make_unique<server_http_res>();
        uint64_t next = 0;
        char * t = ggml_evlog_snapshot(std::strtoull(req.get_param("since", "0").c_str(), nullptr, 10), &next);
        if (!t) { res->status = 404; res->content_type = "text/plain"; res->data = "event log off (start the server with GGML_EVLOG=all)\n"; return res; }
        res->content_type = "text/tab-separated-values";
        res->data = t;
        ggml_evlog_free(t);
        res->headers["X-Evlog-Next"] = std::to_string(next);
        return res;
    };
    // fork: the token debugger (--moe token-debug=N; src/llama-moestate-fork.cpp). A decode call of the main context waits at a breakpoint (a token position)
    // while this thread answers: GET shows where it stands and what the calls since the last stop took (?calls=N: the last N calls of that segment, each
    // with its times); POST sets options ("set"), the next breakpoint ("break_at": a position, below 0 none; or "break_in": positions from where it stands; "break_request": N:
    // the next request stops at its first call at or after position N; "rewind": N: the waiting prompt goes back to position N and runs from there again),
    // lets the waiting call go on ("continue": true) and sets how long a call waits at most ("wait_s"). Both answer the state. /moe/stats and /evlog answer
    // while a call waits, so a client reads the cards' waits, the hit rates and the drive's rate of the segment there.
    this->get_moe_debug = [](const server_http_req & req) {
        LLAMA_API char * llama_tokdbg_state_fork(int n_calls);   // src/llama-moestate-fork.cpp (no header edit)
        auto res = std::make_unique<server_http_res>();
        if (const std::string name = req.get_param("get", ""); !name.empty()) {   // one variable by its name as text, "*": all (llama-var-fork.h)
            char * off = llama_tokdbg_state_fork(0);
            const char * v = off ? llama_var_get(name.c_str()) : nullptr;
            free(off);
            res->status = v ? 200 : 404; res->content_type = "text/plain"; res->data = v ? std::string(v) + "\n" : "no value: " + name + "\n";
            return res;
        }
        char * t = llama_tokdbg_state_fork(std::atoi(req.get_param("calls", "64").c_str()));
        if (!t) { res->status = 404; res->content_type = "text/plain"; res->data = "the token debugger is off (start the server with --moe token-debug=N)\n"; return res; }
        res->content_type = "application/json";
        res->data = t;
        free(t);
        return res;
    };
    this->post_moe_debug = [](const server_http_req & req) {
        LLAMA_API char * llama_tokdbg_state_fork(int n_calls);   // src/llama-moestate-fork.cpp (no header edit)
        LLAMA_API bool   llama_tokdbg_ctl_fork(const char * set, int64_t at, int64_t in, bool go, int64_t wait_s);
        auto res = std::make_unique<server_http_res>();
        const json body = json::parse(req.body);
        std::string set = json_value(body, "set", std::string());
        if (body.contains("break_request")) { LLAMA_API void llama_tokdbg_break_request_fork(int64_t at); llama_tokdbg_break_request_fork(body.at("break_request").get<int64_t>()); }
        if (body.contains("rewind")) { LLAMA_API void llama_tokdbg_rewind_fork(int64_t pos); llama_tokdbg_rewind_fork(body.at("rewind").get<int64_t>()); }
        if (body.contains("tokenpass")) {   // {"tokens": N, "repeat": R}: answers when the waiting thread has run it
            LLAMA_API bool llama_tokdbg_tokenpass_fork(const char * set, int32_t tokens, int32_t repeat, int64_t wait_s);
            const json & tp = body.at("tokenpass");
            const std::string first = std::exchange(set, std::string());   // set before the token pass, not again behind it
            if (!llama_tokdbg_tokenpass_fork(first.c_str(), json_value(tp, "tokens", 1), json_value(tp, "repeat", 1), json_value(body, "wait_s", (int64_t) 0))) {
                res->status = 409; res->content_type = "text/plain"; res->data = "no token pass: the server does not wait at a stop, or the token pass did not end in time\n"; return res;
            }
        }
        if (!llama_tokdbg_ctl_fork(set.c_str(), body.contains("break_at") ? body.at("break_at").get<int64_t>() : INT64_MIN, json_value(body, "break_in", (int64_t) 0),
                                   json_value(body, "continue", false), json_value(body, "wait_s", (int64_t) 0))) {
            res->status = 404; res->content_type = "text/plain"; res->data = "the token debugger is off (start the server with --moe token-debug=N)\n"; return res;
        }
        char * t = llama_tokdbg_state_fork(0);
        res->content_type = "application/json";
        res->data = t ? t : "{}";
        free(t);
        return res;
    };
    this->get_status = [this](const server_http_req &) {
        // reads only g_live_status (no task queue, no server context): it answers during the load and in the middle of a long prompt pass
        auto res = create_response(true);
        auto & L = g_live_status;
        static const char * names[] = { "loading", "idle", "prefill", "gen" };
        const int ph = L.phase;
        const int64_t now = ggml_time_us(), t0 = L.t_start_us, tp = L.t_prompt_last_us, tg = L.t_gen_last_us, np = L.n_prompt, ng = L.n_gen;
        json j = { {"phase", names[ph]}, {"requests_done", (int64_t) L.n_requests} };
        if (ph == server_live_status::LOADING) {
            std::lock_guard<std::mutex> lk(L.m);
            j["load"] = { {"stage", L.stage}, {"progress", L.load_progress.load()} };
        } else {
            // the prompt counts finished batches; while it runs the time runs to now, so a long pass shows as falling t/s until it lands
            const double p_ms = t0 > 0 ? ((ph == server_live_status::PREFILL ? now : tp) - t0) / 1e3 : 0.0;
            j["prompt"] = { {"n", np}, {"total", (int64_t) L.n_prompt_total}, {"ms", p_ms}, {"per_second", p_ms > 0 ? np * 1e3 / p_ms : 0.0}, {"ms_per_token", np > 0 ? p_ms / np : 0.0} };
            // the first token comes with the prompt's last batch, so the rate counts n-1 steps from the end of the prompt to the last token (as the request's timings)
            const int64_t steps = ng > 0 ? ng - 1 : 0;
            const double g_ms = tp > 0 && tg > tp ? (tg - tp) / 1e3 : 0.0;
            j["gen"] = { {"n", ng}, {"ms", g_ms}, {"per_second", g_ms > 0 ? steps * 1e3 / g_ms : 0.0}, {"ms_per_token", steps > 0 ? g_ms / steps : 0.0},
                         {"since_last_token_ms", ph == server_live_status::GEN && tg > 0 ? (now - tg) / 1e3 : 0.0} };
        }
        res->ok(j);
        return res;
    };

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping();
            });
            if (!result) {
                if (!req.should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics();
        }

        return res;
    };

    // fork: POST /moe-opts {"set": "layer-major=1,lm-split=auto"}: the --moe keys for the next requests (one load for n modes, each cut at 30 s,
    // to tune the planner on many models). Only on a test server (--moe cut or pass-bias given): a served model takes no settings from its clients
    this->post_moe_opts = [this](const server_http_req & req) {
        auto res = create_response();
        if (!llama_moe_get_opt("cut") && !llama_moe_get_opt("pass-bias")) {
            res->error(format_error_response("/moe-opts needs a test server (--moe cut=S or pass-bias=N)", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        const json body = json::parse(req.body);
        const std::string set = json_value(body, "set", std::string());
        std::string done;
        size_t i = 0;
        while (i < set.size()) {
            const size_t j = std::min(set.find(',', i), set.size());
            const std::string kv = set.substr(i, j - i);
            const size_t eq = kv.find('=');
            if (eq != std::string::npos && eq > 0) {
                llama_moe_set_opt(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str());
                done += (done.empty() ? "" : ",") + kv;
            }
            i = j + 1;
        }
        SRV_WRN("moe-opts: %s\n", done.c_str());
        res->ok({{"set", done}});
        return res;
    };
    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->to_json());
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
            res->ok(get_res_props(*meta, params, false));
        }
        return res;
    };

    // fork: live parameters (src/llama-moestate-fork.cpp): value, default, range and help of each; POST {"name": value} changes them while the server runs
    this->get_live_params = [this](const server_http_req &) {
        auto res = create_response(true);
        std::vector<char> buf(8192);
        llama_moe_live_json(buf.data(), (int) buf.size());
        res->ok(json::parse(buf.data()));
        return res;
    };

    this->get_moe_stats = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!req.get_param("standing", "").empty()) { LLAMA_API void llama_moe_cache_standing_fork(void); llama_moe_cache_standing_fork(); }   // fork: where a pass that does not end stands, into the log
        json j = server_moe_stats_fork();
        // what the server runs with (settings chosen at start, auto or given): the status line of run.py shows them next to the engine's numbers
        llama_context * lc = ctx_server.moe_ctx();   // every value is read from the running context (the tuners change them), the start settings only before it exists; a router has neither
        j["server"] = { {"n_ctx_slot", lc ? (int) llama_n_ctx_seq(lc) : meta ? meta->slot_n_ctx : 0}, {"threads", lc ? llama_n_threads(lc) : params.cpuparams.n_threads}, {"threads_batch", lc ? llama_n_threads_batch(lc) : params.cpuparams_batch.n_threads},
                        {"n_batch", lc ? (int) llama_n_batch(lc) : params.n_batch}, {"n_ubatch", lc ? (int) llama_n_ubatch(lc) : params.n_ubatch}, {"n_parallel", params.n_parallel} };
        if (lc) { j["server"]["n_layer"] = llama_model_n_layer(llama_get_model(lc)); j["server"]["weights"] = llama_model_size(llama_get_model(lc)); }
        res->ok(j);
        return res;
    };

    this->post_live_params = [this](const server_http_req & req) {
        auto res = create_response();
        json body = json::parse(req.body);
        json changed = json::object();
        for (auto it = body.begin(); it != body.end(); ++it) {
            if (!it.value().is_number() || !llama_moe_live_set(it.key().c_str(), it.value().get<double>())) {
                res->error(format_error_response("unknown parameter or not a number: " + it.key(), ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            changed[it.key()] = llama_moe_live_get(it.key().c_str());
        }
        res->ok(changed);
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = SERVER_CONTROL_ACTION_REASONING_END;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP,
            session);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files,
            meta->chat_params.force_pure_content);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session,
            /* allow_media_marker_parts */ true);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const server_http_req & req, server_http_context::ws_conn & conn) {
        // make sure sleep state is handled by create_response()
        auto res = create_response();

        auto send_event = [&conn](json ev) {
            ev["event_id"] = "event_" + random_string();
            conn.send(safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        // models that answer after the audio hold a conversation, see server-realtime.h
        // live transcription: Voxtral Realtime (no chat), or an "asr" model in a session opened with ?intent=transcription
        const bool live_asr = !ctx_server.asr_prompt.empty() && req.get_param("intent") == "transcription";
        if (ctx_server.mtmd_cap.audio_duplex || (ctx_server.mtmd_cap.audio_stream && ctx_server.mtmd_cap.chat && !live_asr)) {
            server_realtime_conversation({queue_tasks, queue_results, *meta, params, ctx_server.mctx, ctx_server.mtmd_cap, ctx_server.vocab}, conn);
            return;
        }

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + random_string();
        const int model_rate = mtmd_get_audio_sample_rate(ctx_server.mctx);
        json session_config = json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", model_rate}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](server_control_action action, std::vector<float> && audio) {
            server_response_reader ctl(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.post_task(std::move(task));
            auto result = ctl.next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            int                        input_rate = model_rate;
            mtmd_helper::resampler_ptr resampler; // input_rate -> model_rate
            std::string msg;
            while (conn.read(msg) != 0) {
                json ev;
                try {
                    ev = json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    const json session = json_value(ev, "session", json::object());
                    const json audio   = session.is_object() ? session.value("audio", json::object()) : json::object();
                    const json in      = audio.is_object() ? audio.value("input", json::object()) : json::object();
                    if (in.is_object() && in.contains("format") && in["format"].is_object()) {
                        const int rate = json_value(in["format"], "rate", input_rate);
                        if (rate < 8000 || rate > 192000) {
                            send_error_event("session.update: the input audio rate must be between 8000 and 192000 Hz", "invalid_request_error");
                            continue;
                        }
                        if (rate != input_rate) {
                            input_rate = rate;
                            resampler.reset();
                            session_config["audio"]["input"]["format"]["rate"] = rate;
                        }
                    }
                    send_event(json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!resampler) {
                        resampler.reset(mtmd_helper_resampler_init(input_rate, model_rate));
                        if (!resampler) {
                            send_error_event("failed to initialize the audio resampler", "server_error");
                            break;
                        }
                    }
                    const float * out = nullptr;
                    const int64_t n   = mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
                    if (n < 0) {
                        send_error_event("failed to resample the audio", "server_error");
                        break;
                    }
                    if (n == 0) {
                        continue;
                    }
                    if (out != samples.data()) {
                        samples.assign(out, out + n);
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // completed is sent once the rows of the committed audio are decoded (audio_commit_drained below)
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? json(nullptr) : json(item_prev)},
                        {"item_id",          item_id},
                    });
                } else if (type == "input_audio_buffer.clear") {
                    send_event(json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->is_error()) {
                send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
                if (partial->audio_commit_drained) {
                    // complete the committed item and open the next one
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + random_string();
                } else if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC,
            session);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        common_chat_session session;   // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta));
        }
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        return handle_rerank_impl(req);
    };

    this->post_tts = [this](const server_http_req & req) {
        return handle_tts_impl(req, parse_tts_body(req));
    };

    this->post_speech_oai = [this](const server_http_req & req) {
        json body = convert_speech_to_tts(parse_tts_body(req));
        SRV_DBG("%s\n", "Request converted: OpenAI Speech -> TTS");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        return handle_tts_impl(req, std::move(body));
    };

    this->post_systemone = [this](const server_http_req & req) {
        auto res = create_response();
        const auto & decision = ctx_server.decision;
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res->error(format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);
        const auto questions = decision.parse_questions(body, meta->has_inp_audio);
        const auto dparams = decision.parse_params(body);
        auto set_ends = decision.split_sets(questions, dparams);

        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        if (!files.empty() && (!decision.can_use_images() || !meta->has_inp_image)) {
            res->error(format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions, or per packed set
        const bool is_packed = decision.is_joint() || !set_ends.empty();
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            if (decision.is_joint()) {
                server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                task.id = rd.get_new_id();
                decision.fill_task_joint(state, questions, files, ctx_server.mctx, ctx_server.init_opt, task);
                tasks.push_back(std::move(task));
            } else if (!set_ends.empty()) {
                auto fill_sets = [&]() {
                    tasks.clear();
                    for (size_t i = 0; i < set_ends.size(); i++) {
                        const std::vector<server_decision_question> set(questions.begin() + (i == 0 ? 0 : set_ends[i - 1]), questions.begin() + set_ends[i]);
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task_set(state, set, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                };
                fill_sets();
                // the sizes are only known once tokenized, use smaller sets if one does not fit in a ubatch
                const auto set_ends_fit = decision.split_sets(questions, dparams, server_decision_set_tokens(tasks), meta->n_ubatch);
                if (set_ends_fit != set_ends) {
                    set_ends = set_ends_fit;
                    fill_sets();
                }
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task(state, questions, question, variant, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (decision.can_share_prompt()) {
                tasks = server_decision_group_tasks(std::move(tasks), params.n_parallel);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.should_stop);

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (is_packed) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result].get());
                const size_t n_scores = decision.n_outputs(question);
                GGML_ASSERT(result != nullptr && i_score + n_scores <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + n_scores);
                if (i_score == 0) {
                    n_tokens += result->n_tokens;
                }
                i_score += n_scores;
                if (i_score == result->scores.size()) {
                    i_result++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty(), dparams);
        }

        res->ok(json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // RANK pooling yields n_cls_out scores per sequence, not an n_embd_out embedding
    if (meta->pooling_type == LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("Pooling type 'rank' does not produce embeddings. Please use the /rerank endpoint instead", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const json & p) {
        if (p.is_object() && p.contains("content")) {
            return tokenize_oai_content_array(ctx_server.vocab, ctx_server.mctx, meta->chat_params, p.at("content"), true, true, ctx_server.init_opt);
        }
        return tokenize_input_subprompt(ctx_server.vocab, ctx_server.mctx, p, true, true, ctx_server.init_opt);
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<server_tokens> tokenized_prompts;
    if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(format_error_response("\"input\" must not be empty", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // one output per group of token ranges, pooled with the pooling type of the server
    std::vector<int32_t> pool_span;
    std::vector<std::vector<int32_t>> pool_groups;
    if (body.contains("pool_groups")) {
        if (res_type != TASK_RESPONSE_TYPE_NONE) {
            res->error(format_error_response("\"pool_groups\" is only supported by the /embedding endpoint", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (meta->pooling_type != LLAMA_POOLING_TYPE_MEAN && meta->pooling_type != LLAMA_POOLING_TYPE_CLS && meta->pooling_type != LLAMA_POOLING_TYPE_LAST) {
            res->error(format_error_response("\"pool_groups\" needs the server to be started with --pooling mean, cls or last", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (tokenized_prompts.size() != 1 || tokenized_prompts[0].has_mtmd) {
            res->error(format_error_response("\"pool_groups\" needs exactly one text input", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        const std::string unit = json_value(body, "pool_unit", std::string("token"));
        if (unit != "token" && unit != "byte") {
            res->error(format_error_response("\"pool_unit\" must be \"token\" or \"byte\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (unit == "byte" && !prompt.is_string()) {
            res->error(format_error_response("\"pool_unit\": \"byte\" needs the input to be a string", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        try {
            const llama_tokens tokens = tokenized_prompts[0].get_text_tokens();
            std::vector<size_t> byte_offsets;
            if (unit == "byte") {
                byte_offsets = tokens_byte_offsets(ctx_server.vocab, tokens, prompt.get<std::string>());
            }
            parse_pool_groups(body.at("pool_groups"), tokens.size(), unit == "byte" ? &byte_offsets : nullptr, LLAMA_MAX_POOL_SPANS, pool_span, pool_groups);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;
            task.pool.span   = pool_span;
            task.pool.groups = pool_groups;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_rerank_impl(const server_http_req & req) {
    auto res = create_response();
    if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const json body = json::parse(req.body);

    // if true, use TEI API format, otherwise use Jina API format
    // Jina: https://jina.ai/reranker/
    // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
    bool is_tei_format = body.contains("texts");

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const json & item, std::string & out_text, std::vector<raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        json text = item.value("text", json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        json image = item.value("image", json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                handle_media(out_files, url, params.media_path, params.media_allow_private_urls);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    json documents_json = json_value(body, "documents",
        json_value(body, "texts", json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(format_error_response("\"documents\" must be a non-empty array of strings or objects", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(format_error_response("\"top_n\" must be >= 0", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query_str, documents[i], query_files, document_files[i], ctx_server.init_opt);
            server_task task = server_task(SERVER_TASK_TYPE_RERANK);
            task.id     = rd.get_new_id();
            task.tokens = std::move(tmp);
            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = format_response_rerank(
        body,
        meta->model_name,
        responses,
        is_tei_format,
        documents,
        top_n);

    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_tts_impl(const server_http_req & req, json body) {
    auto res = create_response();
    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_tts()) {
        res->error(format_error_response("this server does not support audio generation", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const auto info = mtmd_gen_audio_get_info(ctx_server.mctx);

    std::string prompt = json_value(body, "input", json_value(body, "prompt", std::string()));
    if (prompt.empty()) {
        res->error(format_error_response("\"input\" must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    if (info.type == MTMD_GEN_AUDIO_TYPE_YUE2 || info.type == MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3) {
        prompt = music_song_of(prompt);
    }

    const std::string response_format = json_value(body, "response_format", std::string("wav"));
    const bool pcm16 = response_format == "pcm16";

    server_task task(SERVER_TASK_TYPE_TTS);
    server_schema::eval_tts_schema(params, task, body);
    const bool stream = task.params.stream;
    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    const std::string lang       = json_value(body, "lang", params.tts_lang);
    // speaker_ref in the request overrides the default voice
    const bool has_speaker_ref   = req.files.count("speaker_ref") > 0 || !json_value(body, "speaker_ref_b64", std::string()).empty();
    const std::string voice      = json_value(body, "voice", has_speaker_ref ? std::string() : params.tts_voice);
    // raw_prompt: the input goes to the model as is (e.g. phonemes), the "tts" chat template is skipped
    const bool raw_prompt        = json_value(body, "raw_prompt", false);
    const auto g2p = [this](const std::string & word) {
        char buf[512];
        return mtmd_gen_audio_g2p(ctx_server.mctx, word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
    };
    const std::string tts_prompt = raw_prompt ? std::string() : common_chat_get_tts_prompt(meta->chat_params.tmpls.get(), prompt, lang, voice, g2p);
    // a model with predefined voices only speaks with one of them
    mtmd::bitmap_ptr voice_ref;
    if (!voice.empty() && info.n_voices > 0) {
        voice_ref.reset(mtmd_gen_audio_get_voice(ctx_server.mctx, voice.c_str()));
        if (!voice_ref) {
            res->error(format_error_response("unknown voice \"" + voice + "\", see \"voices\" in GET /props", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.tts_inp.set_prompt(tts_prompt.empty() ? prompt : tts_prompt);
    task.tts_inp.set_lang(lang);
    task.tts_inp.set_speaker_ref_text(json_value(body, "speaker_ref_text", std::string()));
    task.tts_inp.data.stream    = stream;
    task.tts_inp.data.out_type  = response_format == "pcm" || pcm16
        ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    // note: -1 is clamped to 0 by the sampler, it will disable the penalty
    task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
    task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
    if (task.tts_inp.data.top_k > 0) {
        task.params.sampling.top_k = task.tts_inp.data.top_k;
    }
    if (task.tts_inp.data.top_p > 0) {
        task.params.sampling.top_p = task.tts_inp.data.top_p;
    }
    if (task.tts_inp.data.temp >= 0) {
        task.params.sampling.temp = task.tts_inp.data.temp;
    }

    // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
    const unsigned char * speaker_ref_data = nullptr;
    size_t speaker_ref_len  = 0;
    std::string speaker_ref_b64_decoded;

    auto speaker_ref_file = req.files.find("speaker_ref");
    if (speaker_ref_file != req.files.end()) {
        speaker_ref_data = speaker_ref_file->second.data.data();
        speaker_ref_len  = speaker_ref_file->second.data.size();
    } else {
        std::string speaker_ref_b64 = json_value(body, "speaker_ref_b64", std::string());
        if (!speaker_ref_b64.empty()) {
            try {
                speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
            } catch (const std::exception &) {
                res->error(format_error_response("\"speaker_ref_b64\" is not valid base64", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
            speaker_ref_len  = speaker_ref_b64_decoded.size();
        }
    }

    if (speaker_ref_len > 0) {
        if (voice_ref) {
            res->error(format_error_response("\"voice\" and \"speaker_ref\" cannot be used together", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!mtmd_support_audio(ctx_server.mctx)) {
            res->error(format_error_response("this model has no voice encoder, \"speaker_ref\" cannot be used", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_buf(ctx_server.mctx, speaker_ref_data, speaker_ref_len, false, ctx_server.init_opt);
        if (!wrapper.bitmap) {
            res->error(format_error_response("failed to decode \"speaker_ref\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(wrapper.bitmap));
    } else if (voice_ref) {
        task.tts_inp.set_speaker_ref(std::move(voice_ref));
    } else if (info.n_voices > 0) {
        // without a voice prompt the model produces near silence: the first voice is the default
        const char * first = mtmd_gen_audio_voice_name(ctx_server.mctx, 0);
        SRV_WRN("no voice given, speaking with \"%s\"\n", first);
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(mtmd_gen_audio_get_voice(ctx_server.mctx, first)));
    } else {
        SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
    }

    auto & rd = res->rd;
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));

    // raw LE samples, channels interleaved; audio/L16 would imply 16-bit big-endian (RFC 2586)
    const std::string pcm_type = "audio/pcm;rate=" + std::to_string(info.sample_rate) +
        (info.n_channels > 1 ? ";channels=" + std::to_string(info.n_channels) : "");
    const std::string content_type = pcm16 ? pcm_type + ";encoding=signed-int;bits=16"
        : response_format == "pcm" ? pcm_type + ";encoding=float;bits=32"
        : "audio/wav";

    // the pipeline outputs float32 samples
    auto take_audio = [pcm16](server_task_result_tts * tts_res) {
        const std::string & audio = tts_res->audio;
        return pcm16 ? pcm_f32_to_s16((const float *) audio.data(), audio.size() / sizeof(float)) : std::move(tts_res->audio);
    };

    if (!stream) {
        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
        GGML_ASSERT(tts_res != nullptr);
        res->status       = 200;
        res->content_type = content_type;
        res->data         = take_audio(tts_res);
        return res;
    } else {
        auto first_result = rd.next(req.should_stop);
        if (!first_result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        auto * first_tts_res = dynamic_cast<server_task_result_tts *>(first_result.get());
        GGML_ASSERT(first_tts_res != nullptr);

        res->status       = 200;
        res->content_type = content_type;
        res->data          = take_audio(first_tts_res);
        bool is_done       = first_tts_res->final;

        res->set_next([res_this = res.get(), is_done, take_audio](std::string & output) mutable -> bool {
            // flush buffered audio before is_done - the first result can already be final
            if (!res_this->data.empty()) {
                output = std::move(res_this->data);
                res_this->data.clear();
                return true;
            }
            if (is_done) {
                return false;
            }
            if (res_this->should_stop()) {
                return false;
            }

            server_response_reader & rd = res_this->rd;
            if (!rd.has_next()) {
                return false;
            }
            auto result = rd.next([&res_this]() { return res_this->should_stop(); });
            if (!result || result->is_error()) {
                return false;
            }
            auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
            GGML_ASSERT(tts_res != nullptr);
            output  = take_audio(tts_res);
            is_done = tts_res->final;
            return true;
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    common_chat_session session;
    oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);

    size_t n_tokens = tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, session, files, params.chat_input_special, ctx_server.init_opt, /* is_placeholder */ true).size();

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        cached_models  = get_res_models(*meta);
        cached_props   = get_res_props(*meta, params, true);
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
