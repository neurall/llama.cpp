#include "llama-liveopt-fork.h"
#include "llama-atthook-fork.h"
#include "ggml-fork-api.h"   // fork: GGML_FORK_API
#include "../ggml/src/ggml-sim-fork.h"
#include "llama-poolalloc-fork.h"
#include "llama-fork.h"   // fork API
#include "ggml-backend-fork.h"   // fork API
#include "ggml-fork.h"   // fork API
#include "../ggml/src/ggml-evlog-fork.h"
#include "llama-context.h"
#include "llama-park-fork.h"
#include "llama-schedreuse-fork.h"
#include "llama-jointreuse-fork.h"
#include "llama-matrix-split-fork.h"
#include "llama-layermajor-fork.h"
#include "llama-lmdense-fork.h"
#include "llama-model.h"

void llama_lm_window_set_fork(int lo, int hi);            // fork: layer-major (llama-graph.cpp)
bool llama_moe_cache_lm_in_fork(uint32_t n, uint32_t cells_end, uint32_t ub, uint32_t n_layer, double state_b, lm_in & in);   // fork: layer-major planner inputs (llama-moecache-fork.cpp)
bool llama_moe_cache_file_weight_fork(const ggml_tensor * t);   // fork: the weight's bytes come from its file (llama-moecache-fork.cpp)
// fork: the layer-major inputs with each layer's spilled dense (non-expert weights in host memory, D) and the part its file serves (Df): every graph of the
// layer uploads D, a pass reads Df from the drives (Ergo 8g: 19.5 GiB of dense spilled, 32% pinned; the estimate without it took the walk at 26 ms a token
// that measured 133)
static bool lm_in_dense(const llama_model & model, uint32_t n, uint32_t cells_end, uint32_t ub, uint32_t n_layer, double state_b, lm_in & in) {
    if (!llama_moe_cache_lm_in_fork(n, cells_end, ub, n_layer, state_b, in)) { return false; }
    for (const auto & nt : model.tensors_by_name) {
        const ggml_tensor * t = nt.second;
        int il = -1;
        if (!t || !t->buffer || sscanf(nt.first.c_str(), "blk.%d.", &il) != 1 || il < 0 || (size_t) il >= in.layers.size()) { continue; }
        if (nt.first.find("_exps") != std::string::npos || nt.first.find("ffn_gate_inp") != std::string::npos || nt.first.find("exp_probs_b") != std::string::npos) { continue; }
        if (!ggml_backend_buffer_is_host(t->buffer)) { continue; }
        const double b = (double) ggml_nbytes(t);
        in.layers[(size_t) il].D += b;
        if (llama_moe_cache_file_weight_fork(t)) { in.layers[(size_t) il].Df += b; }
    }
    // both tables are by physical layer (blk.N); the planner's groups are visits (a looped model visits its core layers several times): visit v costs its layer's bytes
    bool ident = true;
    for (uint32_t v = 0; v < n_layer && ident; ++v) { ident = model.lm_visit_phys_fork((int) v) == (int) v; }
    if (!ident && in.layers.size() == n_layer) {
        const auto phys = in.layers;
        for (uint32_t v = 0; v < n_layer; ++v) {
            const int p = model.lm_visit_phys_fork((int) v);
            if (p >= 0 && (size_t) p < phys.size()) { in.layers[v] = phys[(size_t) p]; }
        }
    }
    return true;
}
void llama_moe_cache_lm_group_fork(int il_lo, int il_hi);  // fork: layer-major (llama-moecache-fork.cpp)
void llama_moe_cache_lm_chunk_fork(bool last);             // fork: layer-major: a chunk of the call's tokens starts, last: none after it uploads the layer's experts again
#include "llama-oomretry-fork.h"
#include "llama-nextnrows-fork.h"
#include "llama-fork-hooks.h"   // fork: llama_set_embeddings_nextn_tail_fork (C linkage, exported)
#include "llama-backend-fork.h"
#include "llama-kvtier-fork.h"
#include "llama-opoffload-fork.h"
#include "llama-hostroom-fork.h"
void llama_moe_set_opt(const char * key, const char * value);
#include <functional>
#include <climits>
#include <fstream>
#include <filesystem>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>

#include "llama-moecache-fork.h"
#include "llama-draftw-fork.h"
#include "llama-hcq8-fork.h"   // llama_dense_threads_fork: the threads of a load-time conversion
#include "llama-draftexp-fork.h"
#include "llama-dsplit-fork.h"
bool llm_arch_ranges_replay_fork(llm_arch arch);   // llama-arch.cpp: its token ranges run in the replay layout of a rollback for a draft
#include "llama-var-fork.h"
#include "llama-pipe-fork.h"
#include "llama-touch-fork.h"
#include "llama-estimate-fork.h"   // thread_search: the decode thread search's rule
#include "llama-threadstart-fork.h"   // thread_ladder: the thread search before the first request
#include "llama-kvpad-fork.h"      // the pad of a decode pass from what a rebuild costs
#include "../ggml/src/ggml-bell-fork.h"   // GGML_BELL_WIDE_TOK, the longest round of one user's draft
#include "llama-passplan-fork.h"   // ppx_equal_pass: equal prompt passes
#include "llama-passbalance-fork.h"   // plx_schedule: the shared pass planner
#include "llama-io-queued-fork.h"   // a state copied in the cards' queues, between two passes of a prompt
#include "../ggml/src/ggml-jointtimes-fork.h"   // joint_alone_us: the parts' feedback
// fork: the attention kinds of the pass pick (ppx_pass_pick, llama_moe_cache_dense_pass_pick_fork), filled for this model: each layer at the load probe's cost of one
// cell (llama_dsplit_att_layer_us_fork), the layers that read the same cells together. A layer that sees the whole context reads all cells, with a sparse selection the
// cells up to its gate; a window layer its window and its block of queries; a recurrent layer none. The window layers of DeepSeek V4's graph beside compressed rows
// attend in blocks too (ratio 128, --moe window-blocks), those with a top-k selection (ratio 4) read up to the gate, and without blocks a token reads its whole pass.
// From how many queries on a pass reads only about half of its own cells is the backend's to say, per layer's card (llama_dsplit_att_skip_fork).
// No probe: no kinds, no pick
static ggml_type g_target_type_k = GGML_TYPE_F16;   // the target's KV type as pass_att_set saw it last (it runs at every change)
static void pass_att_set(const llama_model & model, ggml_type type_k) {
    g_target_type_k = type_k;
    double  llama_dsplit_att_layer_us_fork(const llama_model & model, int il, bool q8);   // llama-dsplit-fork.cpp (no header edit)
    int     llama_dsplit_att_skip_fork(const llama_model & model, int il);
    bool    llama_dsplit_att_curve_fork(const llama_model & model, int il, bool q8, ppx_att_kind & a);
    int64_t llama_dsplit_att_block_layer_fork(const llama_model & model, int il);
    bool    llama_window_blocks_fork();
    int32_t llama_dsplit_sparse_min_fork();
    void    llama_moe_cache_pass_att_fork(const ppx_att_kind * a, int n);   // llama-moecache-fork.cpp
    const auto & hp = model.hparams;
    const bool   rows = model.arch == LLM_ARCH_DEEPSEEK4 || model.arch == LLM_ARCH_ERNIE5_5, sparse = hp.indexer_top_k > 0;
    const double gate = sparse ? (double) llama_dsplit_sparse_min_fork() : 0.0;
    void    llama_planmod_att_fork(const ppx_att_kind * a, int n);   // llama-moestate-fork.cpp
    std::vector<ppx_att_kind> k, kl;   // kl: the same kinds weighed by their layers, for the planner module's attention type (a probe's times differ by machine, the layers do not)
    bool probed = true;
    for (uint32_t i = 0; i < hp.n_layer(); ++i) {
        if (hp.is_recr(i)) { continue; }
        ppx_att_kind a;
        a.until = gate;
        if (hp.is_swa(i) && !(rows && hp.dsv4_compress_ratios[i] == 4)) {
            a.until = (double) hp.n_swa;
            const double blk = (double) llama_dsplit_att_block_layer_fork(model, (int) i);
            a.block = blk > 0.0 && (rows ? llama_window_blocks_fork() : !sparse) ? blk : 1e18;
        }
        const auto same_l = std::find_if(kl.begin(), kl.end(), [&](const ppx_att_kind & b) { return b.until == a.until && b.block == a.block; });
        if (same_l == kl.end()) { kl.push_back(a); kl.back().us_cell = 1.0; } else { same_l->us_cell += 1.0; }
        if (!probed) { continue; }
        a.us_cell = llama_dsplit_att_layer_us_fork(model, (int) i, type_k == GGML_TYPE_Q8_0);
        if (a.us_cell < 0.0) { k.clear(); probed = false; continue; }
        a.skip = (double) llama_dsplit_att_skip_fork(model, (int) i);
        llama_dsplit_att_curve_fork(model, (int) i, type_k == GGML_TYPE_Q8_0, a);
        const auto same = std::find_if(k.begin(), k.end(), [&](const ppx_att_kind & b) { return b.until == a.until && b.block == a.block && b.skip == a.skip && b.np == a.np && b.nc == a.nc && std::equal(a.C, a.C + 8, b.C); });
        if (same == k.end()) { k.push_back(a); } else {
            same->us_cell += a.us_cell;
            for (int x = 0; x < a.np; ++x) { for (int y = 0; y < a.nc; ++y) { same->us[x][y] += a.us[x][y]; } }
        }
    }
    {   // the types this model is made of, their borders and curves: once, and again when they change
        std::string t = format("%u layers, %d recurrent", hp.n_layer(), (int) hp.n_layer() - (int) std::accumulate(kl.begin(), kl.end(), 0.0, [](double s, const ppx_att_kind & x) { return s + x.us_cell; }));
        for (const auto & x : kl) { t += format(" | %d %s", (int) x.us_cell, x.until <= 0.0 ? "full" : format("%s, flat from %d cells", x.block > 0.0 ? "window" : "sparse", (int) x.until).c_str()); }
        for (const auto & x : k) {
            if (x.np <= 0) { t += " | no curve"; continue; }
            t += " | ns a token and cell";
            for (int i = 0; i < x.np; ++i) { for (int j = 0; j < x.nc; ++j) { t += format("%s%.0f x %.0f: %.1f", i + j ? ", " : " ", x.P[i], x.C[j], 1e3 * x.us[i][j] / x.P[i] / x.C[j]); } }
        }
        static std::string said;
        if (t != said) { said = t; LLAMA_LOG_WARN("attention types: %s\n", t.c_str()); }
    }
    llama_moe_cache_pass_att_fork(k.data(), (int) k.size());
    llama_planmod_att_fork(kl.data(), (int) kl.size());
}
// The attention types of the target's prompt graph as built (llama-atthook-fork.h), said once and again when they change. Window: the layers' own caches say it
static std::vector<att_seen> g_att_seen;
static void att_graph_note(const llama_model & model, ggml_cgraph * g, int64_t n_tokens, int64_t context) {
    static const char * const name[] = { "full", "window", "selection", "with another visit's cache", "scoring" };
    const auto & hp = model.hparams;
    g_att_seen = att_read_graph(g, n_tokens, context, [&](int il) { return il >= 0 && il < (int) hp.n_layer_all && hp.is_swa(il); });
    std::string t;
    for (const auto & a : g_att_seen) {
        t += format("%s%d %s", t.empty() ? "" : " | ", a.node.n, name[a.node.type]);
        if (a.node.type == ATT_SELECT && a.node.other > 0.0) { t += " over two caches"; }
        if (a.node.type == ATT_WINDOW) { t += a.node.block < n_tokens ? std::string(", in blocks") : std::string(", whole passes"); }
    }
    int64_t llama_dsplit_att_block_layer_fork(const llama_model & model, int il);   // llama-dsplit-fork.cpp (no header edit)
    int64_t block = 0;
    for (int il = 0; il < (int) hp.n_layer() && block == 0; ++il) { if (hp.is_swa(il)) { block = llama_dsplit_att_block_layer_fork(model, il); } }
    static std::string warned;   // the last deviation said: the same types again only when they differ
    std::string dev;
    for (const auto & a : g_att_seen) {
        const std::string d = att_deviation(att_card(), a, context - n_tokens, n_tokens, hp.n_swa, block);
        if (!d.empty()) { dev += format("%s%s", dev.empty() ? "" : ",", name[a.node.type]); if (warned.find(name[a.node.type]) == std::string::npos) {
            LLAMA_LOG_WARN("attention differs from the calculation: %d %s calls, tokens [%lld, %lld): %s\n", a.node.n, name[a.node.type], (long long) (context - n_tokens), (long long) context, d.c_str()); } }
    }
    if (!dev.empty()) { warned = dev; }
    static std::string said;
    if (t != said) { said = t; LLAMA_LOG_WARN("attention calls of a prompt pass, from the graph: %s\n", t.empty() ? "none" : t.c_str()); }
}
extern "C" {   // the joint device (ggml-backend-meta.cpp, no header edit)
    bool           ggml_backend_is_meta(ggml_backend_t backend);
    size_t         ggml_backend_meta_n_backends(ggml_backend_t meta_backend);
    ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index);
    void           ggml_backend_meta_stamp_next_fork(void);
    int            ggml_backend_meta_card_times_fork(double * compute_us, double * wait_us, double * merge_us, int cap, int * n_step);
}
void llama_moe_prompt_pass_note_fork(const char * note);   // llama-moestate-fork.cpp
// fork: what a prompt pass's attention read, for its line in the log (the run view colours a pass by its kind): the K and V elements a token reads in the layers
// that see the whole context (cells: all up to the pass's end), in the sliding-window layers (their window and the reserved pass: the ring holds both) and the
// layers that read none (recurrent). kind: the larger of the two, "recurrent" when no layer reads cells
struct pass_att_elems { double whole = 0.0, win = 0.0; int n_whole = 0, n_win = 0, n_recr = 0; };   // what a token computes against one cell, each kind's layers together:
// every query head reads the cell's key and mixes its value (the KV heads say what the cell stores, not what reading it costs: Gemma 4 31B measured about 7 ns a token
// and cell in its 10 whole-context layers of 4 KV heads, far above a tenth of its 50 window layers of 16)
static pass_att_elems pass_att_elems_of(const llama_model & model) {
    const auto & hp = model.hparams;
    pass_att_elems e;
    for (uint32_t i = 0; i < hp.n_layer(); ++i) {
        if (hp.is_recr(i)) { e.n_recr++; continue; }
        const double row = (double) std::max<uint32_t>(1, hp.n_head(i)) * (hp.n_embd_head_k(i) + hp.n_embd_head_v(i));
        if (hp.is_swa(i)) { e.n_win++; e.win += row; } else { e.n_whole++; e.whole += row; }
    }
    return e;
}
static std::string pass_att_note(const llama_model & model, uint64_t cells_end, uint32_t reserve) {
    const pass_att_elems e = pass_att_elems_of(model);
    const uint64_t rows_w = std::min<uint64_t>(cells_end, (uint64_t) model.hparams.n_swa + reserve);
    const double full = e.whole * (double) cells_end, win = e.win * (double) rows_w, sum = full + win;
    if (!(sum > 0.0)) { return format("attention kind recurrent: %d recurrent layers, no layer reads cells", e.n_recr); }
    return format("attention kind %s: whole context %.0f%% (%d layers x %llu cells), window %.0f%% (%d layers x %llu cells), recurrent %d layers", full >= win ? "whole" : "window",
            100.0 * full / sum, e.n_whole, (unsigned long long) cells_end, 100.0 * win / sum, e.n_win, (unsigned long long) rows_w, e.n_recr);
}
// fork: the pass planner's knowledge of a context on the joint device (ppx_cut_model): the passes that ran, the host's part of a pass (its time less the cards'),
// the time of a one-token pass (the period of an answer's tokens). Asked at every prompt call; the decode thread of the context only
struct joint_plan_state {
    std::vector<ppx_cut_pass> ran;        // the last 64 passes of 256 tokens or more
    double  host_us = 0.0, one_us = 0.0;  // running means
    int64_t t_one = 0;                    // the last one-token call came in
    double  est_us = 0.0;                 // the planner's estimate of the pass that runs
    std::vector<double> alone;            // the last stamped pass: what each card would take alone (joint_alone_us)
};
static std::mutex g_joint_plan_mu;
static std::map<const llama_context *, joint_plan_state> g_joint_plan;
// fork: each card's times of the pass the joint device just ran (stamped, synchronized): compute, wait for another card's piece, merges. Empty: not stamped
static std::string joint_cards_note(ggml_backend_sched_t sched, std::vector<double> * compute_us = nullptr, double * card_us = nullptr) {
    ggml_backend_t meta = nullptr;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched) && !meta; ++i) { if (ggml_backend_is_meta(ggml_backend_sched_get_backend(sched, i))) { meta = ggml_backend_sched_get_backend(sched, i); } }
    double c[16], w[16], m[16];
    int n_step = 0;
    const int n = meta ? ggml_backend_meta_card_times_fork(c, w, m, 16, &n_step) : 0;
    if (n <= 0 || (size_t) n != ggml_backend_meta_n_backends(meta)) { return ""; }
    if (compute_us) { compute_us->assign(c, c + n); }
    if (card_us) { *card_us = c[0] + w[0] + m[0]; }   // a card's compute, wait and merge add up to the run
    std::string s = "cards:";
    for (int j = 0; j < n; ++j) {
        s += format("%s %s compute %.3f wait %.3f merge %.3f s", j ? " |" : "", ggml_backend_dev_name(ggml_backend_get_device(ggml_backend_meta_simple_backend(meta, (size_t) j))), c[j] / 1e6, w[j] / 1e6, m[j] / 1e6);
    }
    return s + format("; %d merges", std::max(0, n_step - 1));
}
#include "llama-kv-cache.h"
#include <typeinfo>
#include "llama-moestate-fork.h"

#include "ggml.h"
#include "../ggml/src/ggml-rampool-fork.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-dsa.h"
#include "llama-memory-idx-iswa.h"
#include "llama-memory.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-lmcarry-fork.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama-graphcheck-fork.h"
#include "llama-drafthealth-fork.h"
#include "llama-layerinp-fork.h"
#include "llama-splitplan-fork.h"
#include "llama-kvzone-fork.h"   // KVZ_LEAST_PASS: the least pass when the pool caps fit none
#include "llama.h"

bool llama_split_ctl_poll_fork(int64_t n_expert, int64_t n_embd);   // fork: llama-graph.cpp, the share controller of the expert split

// fork: defined in ggml-backend.cpp, declared here (a line in a shared ggml header rebuilds every CUDA object): zeros in the row padding behind the last
// expert of a copied expert tensor
extern "C" {
    GGML_API void ggml_backend_tensor_zero_tail_fork(ggml_backend_t backend, struct ggml_tensor * tensor);
}

#include <algorithm>
#include <deque>
#include <atomic>
#include <cinttypes>
#include <unordered_set>
#include <cmath>
#include <cstring>
#include <ctime>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static double g_lm_fix_lm = 1.0, g_lm_fix_pass = 1.0;   // fork: measured over estimated call time of each mode (default rule), this process only (no stored state):
// the estimators miss by mode-specific factors (Qwen4 128k 50% SSD 12-05: layer-major 2.1x, passes 3.7x slower than estimated), so the raw pick inverted
static double g_lm_churn = 1.0;   // fork: the passes' later-pass drive bytes, measured over modelled (lm_churn_feed), on passes calls of this process
static int      g_decode_depth = 0;   // decode calls in progress on this thread: 2 = a draft's call inside the target's (the per-pass features hook); a nested call
                                      // leaves the call globals below and the prompt reports to the outer call
static const llama_context * g_decode_ctx[8] = {};   // the context of each decode call in progress, by depth
static bool decode_in_progress_fork(const llama_context * ctx) {
    for (int d = 0; d < std::min(g_decode_depth, 8); ++d) { if (g_decode_ctx[d] == ctx) { return true; } }
    return false;
}
static uint32_t g_decode_n_tokens = 0;   // tokens of the decode call in progress, for the stats of llama_process
static bool     g_decode_pass = false;   // that call runs prompt passes (call_is_pass, src/llama-estimate-fork.h); false: a token, or a decode call of a few tokens
static constexpr uint32_t k_pass_granule = 32;    // prompt passes are sized in steps of this many tokens: the smallest pass, the one that cannot shrink any more
static_assert(k_pass_granule == k_kv_decode_call_max, "a call up to the smallest prompt pass reads the decode pad (llama-kvpad-fork.h)");
// fork: --moe cut=S: a cut run's server ends itself S seconds into a prompt, after one log line with the
// token time seen by then (a cut that only disconnects left the call running on for a minute and the next request queued behind it). The clock starts at the
// request's start (the server's slot launch; a request's prompt can be several calls); the token time is the last mark's (a ubatch, or a layer-major layer)
const char * llama_moe_get_opt(const char * key);
static double g_cut_s_v = -1.0;   // read at the first prompt (the --moe options are parsed after the library loads)
static double g_cut_get() { if (g_cut_s_v < 0.0) { const char * x = llama_moe_get_opt("cut"); g_cut_s_v = x ? atof(x) : 0.0; } return g_cut_s_v; }
static std::atomic<int64_t> g_cut_t0{0}, g_cut_tm{0}, g_cut_nm{0};
static std::atomic<double>  g_cut_ms{0.0};
// the request's tokens done over all its calls (a finished call counts whole, the running one by its marks): the row's speed is these over the time since the
// request began, not the last mark's rate (that one is a single micro-batch or layer: Qwen4 128k passes showed 1058 i/s at the cut with 9152 tokens done in 30 s)
static std::atomic<int64_t> g_cut_base{0}, g_cut_call_all{0}, g_cut_total{0};
static std::atomic<bool>    g_cut_abort{false};
static std::atomic<uint32_t> g_req_seq_fork{0};   // the requests begun so far (llama_cut_request_fork): the decode pad's sampler drops the time across a request's start
static std::atomic<bool>    g_req_new_fork{false};   // a request began (llama_cut_request_fork, every request): its first prompt call repays an open RAM pool loan   // set at the cut: the call stops at its next micro-batch end or layer boundary, the server stays up (one load, n modes)   // the last mark's token time (a micro-batch or a layer-major layer); the timer's cut line reports it   // the timer thread reads them
// the cut at exactly S s: a timer thread, because one micro-batch can outlast S (K3.1 in stock placement, 512 tokens in 191 s: a check between micro-batches cut
// at 191 s); with no token time by then the line gives a bound: slower than S over the tokens done
static void llama_cut_timer_fork() {
    static std::once_flag once;
    std::call_once(once, [] {
        std::thread([] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                const int64_t t0 = g_cut_t0;
                if (t0 == 0) { continue; }
                const double el = (ggml_time_us() - t0) / 1e6;
                if (el < g_cut_get()) { continue; }
                const int64_t n = g_cut_total;
                // no mark yet: wait for the first one (the mark cuts with a real token time), up to 10 x S. Ergo 8g p1k: passes of 500-1300 tokens take
                // over 30 s, every cell of a wave cut with "0 tokens done" and the wave measured nothing
                if (n == 0 && el < 10.0 * g_cut_get()) { continue; }
                if (n > 0) {   // the request's tokens done at its last mark over the time to that mark: over the cut time instead, a pass that had not
                    // ended counted 0, so rows were steps of one pass (Qwen4 128k: 1526.7 = 45824 / 30.0 in rows of every mode and build)
                    const int64_t tm = g_cut_tm;
                    const double el_m = tm > t0 ? (tm - t0) / 1e6 : el;
                    LLAMA_LOG_WARN("llama_cut_fork: prompt cut at %.1f s (--moe cut=%g): %lld tokens done, %.3f ms a token, %.1f i/s (the request's, from its start to its last mark at %.1f s; the last mark %.3f ms); the call stops, the server stays up\n",
                            el, g_cut_get(), (long long) n, el_m * 1e3 / (double) n, (double) n / el_m, el_m, g_cut_ms.load());
                } else {
                    LLAMA_LOG_WARN("llama_cut_fork: prompt cut at %.1f s (--moe cut=%g): %lld tokens done, %.3f ms a token (a bound: no token time yet, slower than this); the call stops, the server stays up\n",
                            el, g_cut_get(), (long long) n, n > 0 ? el * 1e3 / (double) n : el * 1e3);
                }
                g_cut_t0 = 0;
                g_cut_abort = true;
                // guard: a micro-batch longer than a minute past the cut (K3.1 in stock placement: 191 s) never reaches a boundary; the server ends then
                const int64_t tc = ggml_time_us();
                while (g_cut_abort.load() && ggml_time_us() - tc < 60000000) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); }
                const bool cut_exit = llama_live_opt([]() -> bool { const char * x = llama_moe_get_opt("cut-exit"); return !x || atoi(x) != 0; });   // --moe cut-exit=0: wait for the boundary instead
                if (g_cut_abort.load() && cut_exit) {
                    LLAMA_LOG_WARN("llama_cut_fork: the call reached no boundary 60 s after the cut: the server ends itself (--moe cut-exit=0 waits)\n");
                    fflush(stdout); fflush(stderr);
                    std::_Exit(0);
                }
            }
        }).detach();
    });
}
void llama_cut_request_fork() { g_req_new_fork = true; g_req_seq_fork++; if (g_cut_get() > 0.0) { g_cut_abort = false; g_cut_ms = 0.0; g_cut_base = 0; g_cut_call_all = 0; g_cut_total = 0; g_cut_nm = 0; g_cut_t0 = ggml_time_us(); llama_cut_timer_fork(); } }   // a request starts: the cut's clock (llama_moe_request_begin_fork)
static void llama_cut_mark_fork(int64_t n_done, int64_t n_all, double ms_tok) {
    if (g_cut_get() <= 0.0 || g_cut_t0 == 0) { return; }
    const int64_t now = ggml_time_us();
    g_cut_call_all = n_all;   // the call's size (its start adds the call before to the base)
    if (ms_tok <= 0.0 && n_done > g_cut_nm) { ms_tok = (now - g_cut_tm) / 1e3 / (double) (n_done - g_cut_nm); }
    g_cut_tm = now; g_cut_nm = n_done; g_cut_total = g_cut_base + n_done;
    if (ms_tok > 0.0) { g_cut_ms = ms_tok; }
    const double el = (now - g_cut_t0) / 1e6;
    if (el < g_cut_get() || ms_tok <= 0.0) { return; }
    {
        const int64_t tot = g_cut_total;
        LLAMA_LOG_WARN("llama_cut_fork: prompt cut at %.1f s (--moe cut=%g): %lld tokens done, %.3f ms a token, %.1f i/s (the request's, from its start; the last mark %.3f ms); the call stops, the server stays up\n",
                el, g_cut_get(), (long long) tot, el * 1e3 / (double) std::max<int64_t>(1, tot), (double) tot / el, ms_tok);
    }
    g_cut_t0 = 0;
    g_cut_abort = true;
}
// a mark per layer inside a prompt pass (cs_layer calls it): a pass of an SSD-bound model takes minutes, so a 30 s cut had no mark and reported only a bound
// (Ergo 8g p1k/p1l: 500-1300-token passes, 6 cells on one drive). Tokens done = the passes before + this pass's share of the layers done.
static std::atomic<bool> g_pass_on{false};
static std::atomic<int64_t> g_pass_prev{0}, g_pass_n{0}, g_pass_all{0}, g_pass_L{0};
void llama_cut_layer_fork(int il) {
    if (!g_pass_on || g_pass_L <= 0 || il < 0) { return; }
    llama_cut_mark_fork(g_pass_prev + g_pass_n * (int64_t) (il + 1) / g_pass_L, g_pass_all, 0.0);
}
// fork: where the decode token of the pass that just ran sits (the main context's one-token passes): the token after it gets its lazy-table rows read
// ahead when its candidates arrive (llama_context::synchronize)
static bool         g_row_cand_ok  = false;
static llama_pos    g_row_cand_pos = 0;
static llama_seq_id g_row_cand_seq = 0;
void llama_moe_token_time_fork(double ms);   // src/llama-moestate-fork.cpp
void llama_moe_prompt_done_fork(uint32_t n_tokens, double ms);
void llama_moe_prompt_begin_fork(uint32_t n_tokens, uint32_t ubatch);
void llama_moe_cache_call_lend_fork(ggml_backend_sched_t sched, uint32_t n_call, uint32_t n_pass);   // llama-moecache-fork.cpp: the kept lend down to this call's pass (ppx_call_lend_keep)
void llama_moe_cache_prompt_call_fork(bool on);   // llama-moecache-fork.cpp
void     llama_dsplit_note_limit_fork(uint32_t cap);   // src/llama-dsplit-fork.cpp: the one-card pass limit of this call
void     llama_dsplit_note_card_max_fork(uint32_t cap);   // src/llama-dsplit-fork.cpp: the context's card limit (what %limit is of)
size_t   llama_moe_cache_alias_room_fork(ggml_backend_dev_t dev, uint32_t n_tokens);   // src/llama-moecache-fork.cpp: what a card's pool lends a prompt graph of n tokens
size_t   llama_moe_cache_alias_short_fork(ggml_backend_dev_t dev);   // src/llama-moecache-fork.cpp: bytes the last worst-case reserve ran over what a card's pool lends
LLAMA_API size_t llama_moe_cache_vram_margin_fork(ggml_backend_dev_t dev);
void     llama_moe_cache_kv_arena_shape_fork(ggml_backend_dev_t dev, size_t * margin, size_t * fixed, size_t * row);   // src/llama-moecache-fork.cpp: the KV arena beside the first graph
void     llama_moe_cache_alias_refused_fork(uint32_t n_tokens);                        // src/llama-moecache-fork.cpp: a graph that did not fit the lent blocks counts as a refusal                     // src/llama-moecache-fork.cpp: the VRAM margin a card keeps (the first micro-batch cap below)
bool     llama_moe_cache_pp_short_fork();
void     llama_moe_cache_pp_freeze_fork();
void     llama_rowread_ahead_ubatch_fork(int arch, const llama_model & model, llama_memory_context_i * mctx, const llama_ubatch & ubatch);   // llama-rowread-fork.cpp
bool     llama_rowread_call_has_fork(int arch);                                      // llama-rowread-fork.cpp: the arch names the rows of a whole prompt call
void     llama_rowread_call_tokens_fork(int arch, const llama_model & model, llama_memory_i * mem, const llama_ubatch & call);
void     llama_rowread_next_fork(int arch, const llama_model & model, llama_memory_i * mem, const llama_ubatch & nxt);   // llama-rowread-fork.cpp: rows of tokens not decoded yet
void     llama_moe_cache_verify_fork(ggml_backend_sched_t sched, int32_t n_tokens);
void     llama_moe_cache_pp_decide_fork(uint32_t n_tokens, uint32_t ub_max);
bool     llama_moe_cache_pp_check_pass_fork(uint32_t n_ub);   // --moe pp-check: this pass's path, the pick or another in turn (true: build the graph again)
void     llama_moe_cache_pp_repass_fork(uint32_t n_tokens, uint32_t ub);   // the pass size decided after the path: the path's features follow it
void     llama_moe_cache_note_graph_fork(ggml_backend_dev_t dev, uint32_t n_tokens, size_t graph_bytes);   // src/llama-moecache-fork.cpp: a load-time measure-only reserve is a measured graph size for the pass planner
void     llama_moe_cache_measure_stream_fork(bool on);   // src/llama-moecache-fork.cpp: --moe staging=0, the measure-only reserves of fit_ub build the stream into the cache's blocks
void     llama_moe_cache_drop_estimates_fork();   // src/llama-moecache-fork.cpp: the retry without the pipeline forgets the pipeline layout's start-up graph sizes
size_t   llama_moe_cache_graph_scratch_fork(ggml_backend_sched_t sched, ggml_backend_dev_t dev);   // src/llama-moecache-fork.cpp: the computed CUDA scratch of the graph the scheduler split last, on dev's pool
uint32_t llama_dsplit_pass_size_fork(uint32_t cap);   // the full pass of the split: the fastest card takes the limit
uint32_t llama_moe_cache_pass_fit_fork(uint32_t cells, uint32_t ub);
void     llama_dsplit_bench_fork(const llama_model & model);   // llama-dsplit-fork.cpp: matmul + attention latency per GPU, before this context takes VRAM
extern "C" { GGML_API void ggml_backend_sched_card_stats_all(bool on); GGML_API void ggml_backend_sched_send_early_fork(bool on); GGML_API void ggml_backend_sched_inputs_direct_fork(bool on); }   // ggml-backend.cpp (no header edit)
void     llama_dsplit_note_pass_fork(int64_t pos0);   // llama-dsplit-fork.cpp (dsf): every prompt pass is timed for the split factors
bool     llama_dsplit_pass_open_fork();
void     llama_dsplit_pass_compute_fork();   // the pass's host work is done: its clock starts
void     llama_dsplit_pass_end_fork();
void     llama_dsplit_pass_abandon_fork();   // a pass that ran out of CUDA memory: no sample
void     llama_dsplit_resident_fork(const llama_model & model, bool on);   // llama-dsplit-fork.cpp: no dense split while the micro-batch pipeline runs the layer split
void     llama_dsplit_note_fill_fork(double ms, double pin_ms);   // the fill's whole wall and its staging pins (the planner takes each apart)
uint32_t llama_dsplit_max_pass_fork(const llama_model * model, uint32_t n_ubatch);   // llama-dsplit-fork.cpp: the largest dense-split pass (sliding-window cells)        // src/llama-moecache-fork.cpp: the largest pass every pool can lend for
bool     llama_moe_cache_refusal_fork(size_t * need, size_t * room);        // the last refused lend: need and room (bytes)
uint32_t llama_moe_cache_pp_refused_fork(uint32_t n_tokens, uint64_t cells, double share, uint32_t smaller, uint64_t * tc_all);
int  llama_moe_cache_counters_fork(int64_t * v, int cap);   // src/llama-moecache-fork.cpp: cpu, upload, stream bytes, then every link's bytes
bool llama_moe_cache_refilling_fork();
std::string llama_moe_cache_refill_stats_fork();   // dev: the refill's upload counters   // src/llama-moecache-fork.cpp: the refill a prompt left behind is still uploading
bool llama_moe_cache_rp_owed_fork();                                     // a prompt pass's RAM pool loan waits for decode (rp_give)
void llama_moe_cache_rp_repay_fork(size_t released, size_t dec_buf);   // the loan back at decode start
bool llama_moe_cache_rp_on_fork();                                       // the RAM pool runs with eviction (it can lend and take room)
void llama_moe_cache_rp_take_room_fork(size_t released, size_t dec_buf); // a prompt-sized host buffer released at decode start without a loan: its room to the pool
bool llama_moe_cache_tuning_fork();      // a self-tune cycle is open (the decode tuners take turns: src/llama-estimate-fork.h)
void llama_moe_cache_threads_searching_fork(bool on);
void llama_moe_cache_decode_team_fork(int n_threads);   // src/llama-moecache-fork.cpp: a decode team that spins beside the bell pool (src/llama-bellsize-fork.h)
int  llama_cpu_allowed_count_fork();                          // src/llama-moecache-fork.cpp: the CPUs this process may run on
static int64_t g_thr_cpu_bytes = -1, g_thr_up_bytes = -1;   // the decode thread search's byte baseline; a prompt call resets it (thread_tune_feed_batch)
bool llama_kernel_ab_feed_fork(int64_t dt_us, double x_mib = 0.0, double u_mib = 0.0);        // a decode token's time: the lookup tables' A/B against the dots (llama-moecache-fork.cpp); -1 voids its samples, -2: a prompt call passed
void llama_moe_cache_split_feed_fork(int64_t dt_us);   // a decode token's time: the CPU/GPU split's A/B (llama-moecache-fork.cpp); < 0 voids its samples   // a refused pass: its path's ceiling, the retry size
extern "C" void ggml_backend_sched_upload_add_fork(ggml_backend_dev_t dev, uint64_t n);   // ggml-backend.cpp: bytes a card received from host memory (pass statistics)
extern "C" void ggml_backend_sched_upload_weight_fork(ggml_backend_sched_t sched, ggml_backend_t backend, const struct ggml_tensor * input, struct ggml_tensor * input_cpy,
                                                      size_t off, size_t n);   // ggml-backend.cpp: a host expert weight to its card from the RAM pool, else O_DIRECT; the mapping only if a read fails
extern "C" void ggml_backend_sched_upload_runs_fork(ggml_backend_sched_t sched, ggml_backend_t backend, const struct ggml_tensor * input, struct ggml_tensor * input_cpy,
                                                    int n, const size_t * offs, const size_t * lens);   // ggml-backend.cpp: --moe batch-reads, all runs of a weight in one call
extern "C" bool ggml_backend_sched_batch_reads_fork(void);   // ggml-backend.cpp: --moe batch-reads is on (SSD streaming only)
extern "C" int ggml_backend_sched_state_ran_fork(void);  // ggml-backend.cpp: splits before the first GPU split that wrote a cache or a state
extern "C" int ggml_backend_sched_gpu_ran_fork(void);    // ggml-backend.cpp: the non-CPU splits of the running compute that were issued (a failed call before any: never run)
extern "C" void llama_moe_fallback_decode_cpu_fork(const char * node);
GGML_FORK_API void ggml_backend_sched_splits_desc_fork(ggml_backend_sched_t sched, char * out, size_t cap);   // ggml-backend.cpp
extern "C" void ggml_backend_sched_link_add_fork(ggml_backend_dev_t dst, ggml_backend_dev_t src, uint64_t n);   // the same for any input: src NULL = host memory
bool     llama_kv_parts_on_fork();   // llama-kv-cache.cpp: the attention runs on several cards now (--moe attn-split)
bool     llama_moe_cache_kv_parts_fork(ggml_backend_sched_t sched, bool on, char * note, size_t note_size);   // llama-moecache-fork.cpp: the KV rows move
size_t   llama_dsplit_attn_split_cells_fork(const llama_model & model);   // llama-dsplit-fork.cpp: from how many cells the split pays
static uint32_t g_request_out_fork = 0;      // the answer's tokens of the request kv_fit_select is asked for next (server), 0: unknown (all prompt)
LLAMA_API void llama_kv_fit_out_fork(uint32_t n_out) { g_request_out_fork = n_out; }   // fork: no header edit; the server declares it
static uint32_t g_request_tokens_fork = 0;   // the cells the current request ends at (server), 0: unknown
static thread_local uint32_t g_pass_cap_fork = 0;       // decode() runs the rest of a call after the pool refused one of its passes: its passes take at most this many tokens
void llama_memory_recurrent_no_compute_fork(bool on);    // llama-memory-recurrent.cpp: the next seq_rm takes back a pass whose graph never ran
// layer-major's graph_us: a prompt graph's host cost (build, placement, inputs, up to its compute) measured in process_ubatch, a running mean of the last ~8
static std::atomic<double> g_lm_graph_us{0.0};
double llama_lm_graph_us_fork() { return g_lm_graph_us.load(std::memory_order_relaxed); }   // llama-moecache-fork.cpp: the decode chain's fixed part before it is learned
static void lm_graph_us_add(double us) { const double o = g_lm_graph_us.load(std::memory_order_relaxed); g_lm_graph_us.store(o > 0.0 ? o + (us - o) / 8.0 : us, std::memory_order_relaxed); }
static thread_local uint32_t g_plan_len = 0;            // decode() runs one stretch of the pass planner's plan: its pass length, 0 otherwise
static thread_local bool g_split_sub = false;          // decode() runs one pass of a call sized pass by pass (--moe split-pass=1)
bool llama_dsplit_in_pass_loop_fork() { return g_split_sub; }   // llama-graph.cpp ds_plan: the pass was sized for all cards by the loop below (graph built on this thread)
void llama_moe_prompt_progress_fork(uint32_t done);
void llama_moe_last_pass_fork(bool last);   // llama-moecache-fork.cpp: the ubatch about to run is its call's last
uint32_t llama_moe_ubadapt_cache_fork(uint32_t n_tokens, uint32_t planned, uint32_t ceil);
uint32_t llama_moe_ubadapt_next_fork(uint32_t n_tokens, uint32_t ceil, int stages);   // stages: the cards the micro-batch pipeline spans (1: none)
void llama_moe_decision_fork(const char * name, const char * value, const char * why);
// What is kept by a context's address: a new context starts without what an earlier one (freed, or failed in its constructor) left at that address (ctx_forget_fork)
static std::mutex g_ctx_rec_mtx;   // contexts may be made on several threads; a found record stays where it is
template <class M> static typename M::mapped_type & ctx_rec_fork(M & m, const llama_context * ctx) { std::lock_guard<std::mutex> lk(g_ctx_rec_mtx); return m[ctx]; }
static uint32_t ctx_rec_get_fork(const std::map<const void *, uint32_t> & m, const llama_context * ctx, uint32_t none) { std::lock_guard<std::mutex> lk(g_ctx_rec_mtx); const auto it = m.find(ctx); return it == m.end() ? none : it->second; }
static void ctx_forget_fork(const llama_context * ctx);
static std::map<const void *, uint32_t> g_pipe_cells;   // fork: per context, the most cells a call may end at and run its passes overlapped (the room check below the reserve)
static bool g_pipe_sync_call = false;                  // fork: this call ends past them: each pass synchronizes as without the pipeline
static int  g_pipe_mark = -1;                          // fork: the call's passes overlap and are stamped on every card (llama_pipe_passes_look_fork): 1 the next is its first, 0 a later one, -1 none is
void llama_pipe_passes_look_fork(bool idle);           // llama-dsplit-fork.cpp
extern "C" { GGML_API void ggml_backend_sched_pipe_mark_fork(int64_t n_tokens, int64_t cells, int first); }   // ggml-backend.cpp
static std::map<const void *, uint32_t> g_pipe_pass_cap;   // fork: per context, the largest prompt pass the pools lend beside the experts and the whole context's KV while its micro-batch pipeline runs (absent: none set; a destroyed context's entry stays, 4 bytes)
static std::set<const void *> g_pipe_wait_ctx;   // fork: contexts on the expert cache path whose micro-batch pipeline is decided at the cache's start (llama-pipe-fork.h)
void llama_moe_cache_pipe_inputs_fork(uint32_t n_ctx, uint32_t n_pass, int64_t * experts, int64_t * at_home, int * cards_short, std::string * why, uint32_t * max_pass = nullptr);   // llama-moecache-fork.cpp
void llama_moe_cache_pipe_set_fork(bool on);   // llama-moecache-fork.cpp: the pipeline runs (no per-pass samples of the prompt paths)
static std::vector<ggml_backend_dev_t> layer_cards_fork(const llama_model & model) {   // the distinct cards of the layers: the stages of the micro-batch pipeline
    std::vector<ggml_backend_dev_t> devs;
    for (int il = 0; il < (int) model.hparams.n_layer_all; ++il) { if (std::find(devs.begin(), devs.end(), model.dev_layer(il)) == devs.end()) { devs.push_back(model.dev_layer(il)); } }
    return devs;
}
// a prompt's state saved inside its call: llama_state_mark_fork, below
struct state_mark_fork {
    llama_seq_id seq = -1;
    llama_state_seq_flags flags = 0;
    bool armed = false;
    size_t size = 0;                   // 0: nothing saved
    llama_pos pos_min = -1, pos_max = -1;
    ggml_backend_buffer_ptr buf;       // pinned RAM, kept for the next prompt
};
static std::map<const llama_context *, state_mark_fork> g_state_mark;   // the decode thread's
static std::vector<int>    g_pipe_toks;   // fork: us of one layer of the dense model at these pass lengths on its slowest card (llama_pipe_best_pass)
static std::vector<double> g_pipe_us;
static void pipe_matrices_measure_fork(const llama_model & model, uint32_t n_ubatch);
static std::vector<int>    g_mats_toks;   // fork: the model's own matrices in one card's pass at every multiple of 128 tokens, on the card where they take longest
static std::vector<double> g_mats_us;     // (llama_pipe_curve_by_matrices); empty: not measured. --moe pipe-matrices=0: off, the curve is the line between the measured passes
static bool                g_pipe_whole = false;   // they are whole passes of the real graph (llama_pipe_probe_end_fork), not one probe layer
static uint32_t            g_pipe_step = 128;   // fork: pass lengths are multiples of it (ppx_step_pass); a dense pipeline measures its own (llama_pipe_step); --moe pipe-step=1: any length
LLAMA_VAR(g_mats_toks);
LLAMA_VAR(g_mats_us);
LLAMA_VAR(g_pipe_toks);
LLAMA_VAR(g_pipe_us);
LLAMA_VAR(g_pipe_whole);
LLAMA_VAR(g_pipe_step);
uint32_t llama_pass_step_fork() { static const char * e = llama_moe_get_opt("pipe-step"); return e ? (uint32_t) std::max(1, atoi(e)) : g_pipe_step; }
// the multiple a planned prompt pass ends on (plx_schedule): the same step. --moe pass-step=N: another one, 1 any length, as earlier
uint32_t llama_pass_border_step_fork() { const char * e = llama_moe_get_opt("pass-step"); return e ? (uint32_t) std::max(1, atoi(e)) : llama_pass_step_fork(); }
// the step of a card's share of a pass in token ranges: the pass length's own step. The matrix kernel's time climbs in steps of 128 tokens, so a card pays for the whole step it starts
// (Qwen3.8 27B, 4096 tokens: 2048:2048 1409 ms, 2050:2046 1489; 13696 tokens 5177-5217 ms exact, 5141-5184 in steps; Flash-Next the same either way). --moe split-step=1: the exact cut
int64_t llama_split_step_fork() { const char * e = llama_moe_get_opt("split-step"); return e ? std::max(1, atoi(e)) : (int64_t) llama_pass_step_fork(); }
static int pipe_stock_opt_fork() { const char * e = llama_moe_get_opt("pipe-stock"); return e ? (atoi(e) != 0 ? 1 : 0) : -1; }   // --moe pipe-stock: -1 unset (the rule), 0, 1
void llama_moe_cache_vram_watch_fork(bool prompt);   // src/llama-moecache-fork.cpp: the lowest free VRAM per pool card
void llama_moe_cache_context_live_fork(const void * ctx, const llama_model * model, bool live);   // src/llama-moecache-fork.cpp: the live contexts' models
// fork: the live contexts, so a target finds its draft (the context whose ctx_other it is) when it sizes the pool
static std::mutex g_live_ctx_mtx;
static std::set<llama_context *> g_live_ctx;

static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (moe_cache != nullptr) {
            for (const ggml_tensor * cached : moe_cache->get_experts_all(w)) {
                forward.emplace(cached, t);
            }
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

// fork: nsys range hooks for the scheduler (GGML_NVTX=1), defined in ggml-backend.cpp
#include "llama-sched-fork.h"

void llama_kv_reserve_override_fork(uint32_t n);   // llama-kv-cache.cpp
void llama_moe_cache_note_graph_cells_fork(ggml_backend_dev_t dev, uint32_t n_tokens, size_t bytes_step, size_t bytes_end, size_t cells_end);   // llama-moecache-fork.cpp
// host buffer of a pass: H(u, k) = u * (a * k + b) + c for u pass tokens and k cells, fitted from three small reserves at startup (host_calibrate), file level: one context per process
static double g_host_a = 0.0, g_host_b = 0.0, g_host_c = 0.0, g_host_d = 0.0;
void llama_moe_cache_pp_cells_fork(uint64_t cells_end);
void llama_moe_cache_out_row_fork(double row_b);   // llama-moecache-fork.cpp: bytes a graph holds per output token (the logits)
void llama_moe_cache_call_outputs_fork(uint32_t n_out);   // the outputs of the call being planned
void llama_moe_cache_pass_outputs_fork(uint32_t n_out);   // the outputs of the pass whose graph is lent
void llama_moe_cache_mask_bpc_fork(double bytes_per_token_cell);   // llama-moecache-fork.cpp: the graph lend's growth with the cells (the cards' copies of the masks)   // llama-moecache-fork.cpp: the cells the next planned call ends at (its compute grows with them); declared here, no header edit
static bool   g_host_cal = false, g_host_ok = false;
static uint64_t g_host_held = 0;   // the pinned host buffer the scheduler holds (decode keeps it current)
static uint32_t g_host_ub   = 0;   // the micro-batch ceiling a pass can reach
// 4 GiB (later the same day: 8 GiB cut DeepSeek-V4.1 passes to ~4.2k tokens beside 101 GiB pinned). Earlier that day 4 GiB froze the box
// at 164k cells with 3.2 GiB left (MiMo 200k, 108 GiB pinned): pin less (-nm) for such prompts, or raise it with ram-margin-mb
// --moe ram-margin-mb=N overrides (e.g. 12288 for a 12 GiB margin)
// fork: RAM a pin or a pass buffer can still take. Linux: MemAvailable less CmaFree (CmaFree is in MemAvailable but no pinned page can use it). Windows: free RAM,
// the commit left and the job room (host_room_fork). Earlier only /proc/meminfo was read: on Windows that is 0, so every prompt pass was cut to the
// floor (the 8 GB laptop 4060 8 GB, Qwen3.8 14k: passes of 1440 tokens instead of 5824, each pass re-streamed the 57.7 GB of experts from the SSD, 12.6 i/s).
static uint64_t host_avail_fork() {
#if defined(_WIN32)
    return (uint64_t) host_room_fork();
#else
    uint64_t avail = 0, cma_b = 0;
    if (FILE * f = fopen("/proc/meminfo", "r")) {
        char line[256];
        while (fgets(line, sizeof line, f)) { unsigned long long kb = 0; if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) { avail = kb << 10; } else if (sscanf(line, "CmaFree: %llu kB", &kb) == 1) { cma_b = kb << 10; } }
        fclose(f);
    }
    return avail - std::min<uint64_t>(avail, cma_b);
#endif
}

static uint64_t ram_margin_bytes();
// fork: the RAM the server's stored prompts may take, below 0: what they must give back. They are the lowest claim on RAM, no expert and no pass's buffer goes for
// them. With a RAM pool: what is free above its floor (a pass's buffer asks them first, host_ask and the pass cut). Without: what is free above
// the margin beside a full pass at n_cells cells
extern "C" size_t ggml_backend_host_over_floor_fork(void);          // ggml-backend.cpp, SIZE_MAX: no RAM pool
extern "C" size_t ggml_backend_host_prompts_ask_fork(size_t bytes); // ggml-backend.cpp: stored prompts give RAM, the bytes freed
LLAMA_API int64_t llama_ram_spare_fork(uint64_t n_cells) {
    if (const size_t over = ggml_backend_host_over_floor_fork(); over != SIZE_MAX) { return (int64_t) over; }
    uint64_t avail = host_avail_fork();
    { const char * h = llama_moe_get_opt("sim-ram-held"); avail -= ggml_sim_ram_sub_fork((size_t) avail, h ? (size_t) strtoull(h, nullptr, 10) : 0); }
    const double pass = g_host_ok ? (double) g_host_ub * std::max(1.0, g_host_a * (double) n_cells + g_host_b) + g_host_d * (double) n_cells + g_host_c - (double) g_host_held : 0.0;
    return (int64_t) avail - (int64_t) ram_margin_bytes() - (int64_t) std::max(0.0, pass);
}
// fork: can one user's state be stored in parts by position (llama_state_seq_part_fork)? 0: no, whole states only; 1: yes, the memory keeps every position;
// 2: its plain part, a saved point (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) must go with it
LLAMA_API int llama_state_seq_can_part_fork(const llama_context * ctx) {
    const llama_memory_t mem = llama_get_memory(ctx);
    if (mem == nullptr) { return 0; }
    const auto & t = typeid(*mem);
    if (t == typeid(llama_kv_cache)) { return static_cast<const llama_kv_cache *>(mem)->swa_fork() ? 0 : 1; }
    if (t == typeid(llama_kv_cache_iswa)) { return 2; }
    if (t == typeid(llama_memory_hybrid) || t == typeid(llama_memory_hybrid_idx)) { return static_cast<const llama_memory_hybrid *>(mem)->get_mem_attn()->swa_fork() ? 0 : 2; }
    return t == typeid(llama_memory_hybrid_iswa) ? 2 : 0;
}

static uint64_t ram_margin_bytes() {
    const char * rm = llama_moe_get_opt("ram-margin-mb");
    return rm ? (uint64_t) atoll(rm) << 20 : (uint64_t) 4 << 30;
}

// fork: what the server's prompt cache may keep beside a prompt pass. Its saved states (8 GiB by default) sit in RAM next to weights pinned nearly to the limit, and each request
// took the room a pass needs: after a few long prompts GLM and MiMo ran out of RAM beside the margin (the sweep's collapses). True when `bytes` more would leave a full
// pass at `n_cells` cells (the startup fit) less than the same margin the pass cut keeps. False where the numbers do not exist: no fit, or the free RAM cannot be read here.
LLAMA_API bool llama_moe_ram_short_fork(uint64_t n_cells, uint64_t bytes) {
    if (!g_host_ok) {
        return false;
    }
    uint64_t avail = 0, pool_free = 0, cma_b = 0;
    if (FILE * f = fopen("/sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages", "r")) { unsigned long long v = 0; if (fscanf(f, "%llu", &v) == 1) { pool_free = v; } fclose(f); }
    (void) cma_b;
    avail = host_avail_fork();
    if (avail == 0) {
        return false;
    }
    { const char * h = llama_moe_get_opt("sim-ram-held"); avail -= ggml_sim_ram_sub_fork((size_t) avail, h ? (size_t) strtoull(h, nullptr, 10) : 0); }   // --moe sim-ram: the simulated machine's RAM
    const double per_tok = std::max(1.0, g_host_a * (double) n_cells + g_host_b);
    const double need    = (double) g_host_ub * per_tok + g_host_d * (double) n_cells + g_host_c;
#if defined(_WIN32)
    if (!getenv("GGML_SIM_RAM_MB")) {   // the same rule as the pass budget: the margin off the free RAM only (host_budget_calc)
        return (double) host_budget_fork((size_t) ram_margin_bytes()) + (double) g_host_held < need + (double) bytes;
    }
#endif
    return (double) avail + (double) (pool_free << 30) + (double) g_host_held < need + (double) ram_margin_bytes() + (double) bytes;
}
static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

void llama_moe_uniq_start(const llama_model & model);   // llama-moecache-fork.cpp
void llama_moe_uniq_step(int n_tokens);

// fork: sched_reserve's once-per-context micro-batch guards, keyed by address. A context whose reserve failed is freed and the next one is often built at the
// same address: the constructor clears them, else the free-VRAM cut is skipped for it (Kimi K3.1: from the 4th try on every size reserved at full
// size and failed, the step-down ran out, the context came up without op offload and the prompt ran 7x slower through the mapping)
static const llama_context * ub_asked_ctx = nullptr;   // the size the first micro-batch cut came from: fit_ub goes back up to it once the pools exist
static uint32_t              ub_asked     = 0;
static const llama_context * ub_capped    = nullptr;   // the free-VRAM cut ran
static const llama_context * ub_fitted    = nullptr;   // the pools' fit ran
// the pools' fit of the expert cache's context: the size asked, the size found and what it takes on each card. With a draft it is found beside the draft's weights;
// a prompt that lends them out, or an answer after the draft is unloaded, has their room too (ub_without_draft_fork)
struct ub_fit_found { const llama_context * ctx = nullptr; uint32_t asked = 0, u = 0; std::vector<std::pair<ggml_backend_dev_t, size_t>> need; };
static ub_fit_found g_ub_found;
static uint32_t     g_ub_beside = 0;   // the micro-batch to go back to when the draft's weights return, 0: they are not out
static const llama_context * ub_gap_ctx   = nullptr;   // ub_gap belongs to this context
static std::vector<size_t>   ub_gap;                   // per backend: what the pools' fit adds to its probes after a real reserve refused a size (ub_fit_gap_fork)

static const llm_fused_op_probe llm_fused_op_conv_2d_dw_probe = {
    /*.op               =*/ LLM_FUSED_OP_CONV_2D_DW,
    /*.name             =*/ "direct depthwise conv",
    /*.n_tokens_per_seq =*/ 1,
};

// a draft without embeddings or output layer of its own reads its target's
static void draft_borrow_fork(llama_model & draft, const llama_model * tgt) {
    if (draft.tok_embd && draft.output && (draft.output_norm || !tgt || !tgt->output_norm)) { return; }   // nothing to read: the file has all three, or only the norm is absent and the target has none
    if (!tgt || !tgt->tok_embd || !tgt->output) { throw std::runtime_error("the MTP file has no embeddings or output layer: load it with -md beside its target"); }
    if (tgt->hparams.n_embd != draft.hparams.n_embd) { throw std::runtime_error("the MTP file and its target disagree on the embedding size"); }
    // a Hadamard-folded table or output layer (Bonsai) comes with its rotation: without it the draft would read rotated rows
    const auto rot = [](const llama_hadamard_rotations & from, llama_hadamard_rotations & to, const ggml_tensor * t) {
        if (const auto it = from.find(t); it != from.end()) { to.insert(*it); }
    };
    if (!draft.tok_embd) { draft.tok_embd = tgt->tok_embd; rot(tgt->hdmd.inv, draft.hdmd.inv, draft.tok_embd); }
    if (!draft.output)   { draft.output   = tgt->output;   rot(tgt->hdmd.rot, draft.hdmd.rot, draft.output); }
    // the norm before the output layer (MiMo V2.6 Flash's head file has only blk.48-50): a head graph without a norm of its own reads the target's, scale and bias
    if (!draft.output_norm) { draft.output_norm = tgt->output_norm; draft.output_norm_b = tgt->output_norm_b; }
}

// fork: --moe split-by-pass=1 (common's planner sets it): a prompt goes through whole layers, the answer runs on every matrix's parts (llama-matrix-split-fork.h).
// Read at every use: the start's dry runs make contexts before the planner has picked
static bool split_by_pass_on() { const char * e = llama_moe_get_opt("split-by-pass"); return e && atoi(e) != 0; }
// fork: the backend a result of the last graph is read with. A pass on the matrices' parts leaves its results in host memory (llama-matrix-split-fork.h)
static ggml_backend_t result_backend_fork(const void * ctx, ggml_backend_sched_t sched, ggml_backend_t cpu, ggml_tensor * t) {
    return matrix_split_on_fork(ctx) ? cpu : ggml_backend_sched_get_tensor_backend(sched, t);
}
// what a context lends for a change of mode: its private members, so it is written where they are visible
#define MATRIX_SPLIT_CTX(name) matrix_split_ctx name = { this, model, memory.get(), backend_ptrs, backend_buft, sched, gf_res_prev.data(), gf_res_prev_active, sched_params_cur.max_nodes, sched_params_cur.op_offload }

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);
    ctx_forget_fork(this);
    for (const llama_context ** g : { &ub_asked_ctx, &ub_capped, &ub_fitted }) { if (*g == this) { *g = nullptr; } }   // left by a dead context at this address
    if (g_ub_found.ctx == this) { g_ub_found = {}; g_ub_beside = 0; }
    if (!model.no_alloc()) { llama_dsplit_bench_fork(model); }   // fork: once per process, while the VRAM is still free (the KV cache and the expert pool come below); started under the weight reads (llama-model.cpp), a no_alloc probe context needs none of it

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    // fork: Qwen3-Next replays too, but not with -sm tensor: its key heads are split in another pattern (llama-model.cpp, pattern_r_cache)
    const bool rs_tensor = model.arch == LLM_ARCH_QWEN3NEXT && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn || rs_tensor)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // TODO: consider a dedicated llm_arch_supports_rs_replay helper for the delta-net architecture list
    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    cparams.rs_replay = cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP || model.arch == LLM_ARCH_QWEN3NEXT ||
            model.arch == LLM_ARCH_CLOVER_MOE || model.arch == LLM_ARCH_NEMOCHONK ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_input_dev    = false;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev  = false;
    cparams.embeddings_layer_inp_attn = false;
    cparams.embeddings_nextn_dev      = false;
    cparams.ctx_state_src             = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    extern bool llama_moe_cache_kv_tail_any_fork();
    extern thread_local bool g_kv_plain_fork;   // llama-kv-cache.cpp
    const bool kv_plain = kvz_beside(llama_moe_cache_kv_tail_any_fork(), params.n_moe_cache_slots != 0, params.ctx_other != nullptr, params.n_ctx);
    struct plain_scope { plain_scope(bool on) { g_kv_plain_fork = on; } ~plain_scope() { g_kv_plain_fork = false; } } kv_plain_scope(kv_plain);   // to the end of this constructor
    // the load-time fit measures a context with no_alloc: it must see the small context common handed over, not the tail's per-request size (it counted the KV of 82k tokens and moved experts to the CPU)
    if (const char * kt = llama_moe_get_opt("kv-tail"); kt && atoi(kt) != 0 && !model.no_alloc() && !kv_plain) {   // the context of a request is calculated from the request, -c is not used (fork/docs/kv-tail.md)
        const char * ac = llama_moe_get_opt("kv-auto-ctx");   // --moe kv-auto-ctx=0: -c is accepted again (the cap of the virtual record)
        const bool tail_possible = kvz_grows(params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED, params.n_seq_max, params.kv_unified, params.type_k == params.type_v, !model.devices.empty() && params.offload_kqv);
        const char * given = llama_moe_get_opt("kv-ctx-given");   // set by the common code: 1 when the user passed -c
        if ((!ac || atoi(ac) != 0) && tail_possible) {
            {   // what the cache goes back to when it cannot use the tail layout (llama_kv_cache): the user's -c, else the calculated context of the normal layout (as in the branch below).
                // Not cparams.n_ctx: without -c that is the model's trained maximum, "going back" to it kept a static KV of a million cells (the structures that scale with it
                // filled the host) whenever the cache declined the tail after this check (shared layers, transposed V, no offload)
                uint32_t user = cparams.n_ctx;
                if (params.n_ctx == 0 && !(given && atoi(given) != 0)) {
                    const char * bc = llama_moe_get_opt("kv-budget-ctx");
                    user = std::min<uint32_t>(hparams.n_ctx_train, bc && atoi(bc) > 0 ? (uint32_t) atoi(bc) : 17408);
                }
                llama_moe_set_opt("kv-user-ctx", std::to_string(user).c_str());
            }
            if (!(given && atoi(given) != 0)) {   // no -c: the smaller of the model's maximum and what the machine can hold (a 1M-token model must not get a 1M-token context: the structures that scale with it, the masks, fill the host)
                const bool recr_rows = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("recurrent-kv-rows"); return e && atoi(e) != 0; });   // --moe recurrent-kv-rows=1: recurrent layers counted as growing rows in both sums below, as earlier
                uint64_t row = 0, fixed_b = 0, free_b = 0;   // KV bytes per context token (the layers whose cache grows), the bytes of the sliding-window layers (a ring of the window plus a batch: they do not grow with the context), free VRAM over all GPUs
                for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
                    if (!hparams.has_kv(il) || (hparams.is_recr(il) && !recr_rows)) { continue; }   // a recurrent layer's state has a fixed size (kv_layer_grows_in_ram): Qwen3.8 27B, 48 of 64 layers, counted per token made the bytes a token 4 times too large
                    const uint64_t r = ggml_row_size(params.type_k, hparams.n_embd_k_gqa(il)) + ggml_row_size(params.type_v, hparams.n_embd_v_gqa(il));
                    if (hparams.is_swa(il)) { fixed_b += r * ((uint64_t) hparams.n_swa + llama_dsplit_max_pass_fork(&model, params.n_ubatch)); }   // MiMo: 39 of 48 layers are sliding-window; counting them per token made the cap 10x too low (196k instead of 1M)
                    else                    { row += r; }
                }
                for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                    ggml_backend_dev_t d = ggml_backend_dev_get(i);
                    if (ggml_backend_dev_is_gpu(d)) { size_t f = 0, t = 0; ggml_backend_dev_memory(d, &f, &t); free_b += f; }
                }
                uint64_t fit = row > 0 && free_b > fixed_b ? (free_b - fixed_b) / row : (uint64_t) hparams.n_ctx_train;
                fit = std::max<uint64_t>(4096, fit / 256 * 256);
                // No up-front cap: the pool claims KV cells per request, and running out of pool space is what refuses a request (and later what
                // moves it to quantised KV, then RAM KV). A declared context computed here from guessed terms was wrong for sliding-window models (10x too low on MiMo) and
                // is not needed: the reserve graph uses min(size, step) cells, so the model's own maximum costs nothing until a request needs it. `fit` is only logged.
                cparams.n_ctx = kvz_store_cells(hparams.n_ctx_train, params.n_seq_max, fit);
                {   // layers in RAM: their KV is no growing record, it is there for the whole context from the start
                    size_t llama_moe_mem_available_fork();
                    uint64_t row_ram = 0;
                    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
                        if (!kv_layer_grows_in_ram(hparams.has_kv(il), hparams.is_swa(il), hparams.is_recr(il) && !recr_rows, ggml_backend_dev_is_gpu(model.dev_layer(il)))) { continue; }
                        row_ram += ggml_row_size(params.type_k, hparams.n_embd_k_gqa(il)) + ggml_row_size(params.type_v, hparams.n_embd_v_gqa(il));
                    }
                    cparams.n_ctx = kv_ram_ctx_cap(cparams.n_ctx, row_ram, llama_moe_mem_available_fork(), ram_margin_bytes());
                }
                if (const char * fb0 = llama_moe_get_opt("kv-fallback")) { LLAMA_LOG_INFO("%s: --moe kv-fallback=%s (the KV tiers after f16 that may be used)\n", __func__, fb0); }
                // --moe kv-fallback=none: no tier past f16 in the pool, so the context is what VRAM holds (llama_kv_fit_select refuses the rest)
                if (const char * fb = llama_moe_get_opt("kv-fallback"); fb && strcmp(fb, "none") == 0) { cparams.n_ctx = (uint32_t) std::min<uint64_t>(cparams.n_ctx, fit); }
                LLAMA_LOG_WARN("%s: kv-tail: no -c: context %u tokens (the model maximum%s; the pool refuses a request it cannot hold; free VRAM %.1f GiB would hold %llu tokens of KV beside nothing else)\n", __func__, cparams.n_ctx,
                        params.n_seq_max > 1 ? " for each user as far as that VRAM reaches" : "", free_b / 1073741824.0, (unsigned long long) (row ? free_b / row : 0));
            }
        } else if (!tail_possible) {
            // the common code leaves n_ctx at 0 in tail mode (the tail needs no default), and 0 means the model's trained maximum: a static KV (and context-scaled graph
            // buffers: 73 GB at 1M cells on the GLM stand-in) of a million cells. Without -c the normal layout gets the calculated context (common_auto_ctx) instead.
            if (params.n_ctx == 0 && !(given && atoi(given) != 0)) {
                const char * bc = llama_moe_get_opt("kv-budget-ctx");   // common_auto_ctx: the largest context that leaves the expert cache most of its VRAM
                const uint32_t fit_ctx = bc ? (uint32_t) atoi(bc) : 0;
                cparams.n_ctx = std::min<uint32_t>(hparams.n_ctx_train, fit_ctx ? fit_ctx : 17408);
            }
            LLAMA_LOG_WARN("%s: kv-tail is not possible here (needs flash attention, one KV store for all users (--kv-unified), equal K and V types, no sparse-attention indexer, a GPU): the normal KV cache with n_ctx = %u\n", __func__, cparams.n_ctx);
        }
    }
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // kept for every architecture, cparams.ctx_other only for the ones that read the parent's state
    ctx_parent = params.ctx_other;

    // TODO: more generic
    if (model.arch == LLM_ARCH_HY_V4_NEXT_DFLY) {
        dfly_init(params.ctx_other);
        cparams.ctx_other = params.ctx_other;
        cparams.dfly = dfly_inputs.get();
    }

    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH || model.arch == LLM_ARCH_QWEN4EXP || model.arch == LLM_ARCH_GLM5_NEXT) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }

        // draft reads the concatenated target layer features
        // fork: only a draft that reads target layers (target_layer_ids); a model's own MTP context (Qwen4 --spec-type draft-mtp) reads none,
        // and the check failed it with "encoder width mismatch: draft 2048 != target 0" (upstream 59 merge, CP3)
        if (params.ctx_other && !model.target_layer_ids.empty()) {
            const auto & hparams_tgt = llama_get_model(params.ctx_other)->hparams;

            for (const auto id : model.target_layer_ids) {
                if (id < 0 || (uint32_t) id > hparams_tgt.n_layer()) {
                    throw std::runtime_error(format("%s target layer id %d is out of range [0, %u]",
                                                    model.arch_name().c_str(), id, hparams_tgt.n_layer()));
                }
            }

            const uint64_t n_embd_inp_enc = (uint64_t) model.target_layer_ids.size() * hparams_tgt.n_embd;
            if (n_embd_inp_enc != hparams.n_embd_inp_enc()) {
                throw std::runtime_error(model.arch_name() + " encoder width mismatch: draft " +
                                         std::to_string(hparams.n_embd_inp_enc()) + " != target " + std::to_string(n_embd_inp_enc));
            }
        }
    }

    // older DFlash GGUFs for M-RoPE targets have no rope sections
    // NeoX rope == degenerate M-RoPE [n_rot/2, 0, 0, 0], so switch the draft to M-RoPE to follow the target positions
    if (model.arch == LLM_ARCH_DFLASH && params.ctx_other != nullptr &&
            params.ctx_other->get_model().hparams.n_pos_per_embd() > 1 &&
            hparams.rope_type == LLAMA_ROPE_TYPE_NEOX && model.layers[0].rope_freqs == nullptr) {
        LLAMA_LOG_WARN("%s: DFlash draft has no rope sections but the target uses M-RoPE, using [%u, 0, 0, 0]\n", __func__, hparams.n_rot_full / 2);
        auto & hparams_mut = const_cast<llama_model &>(model).hparams;
        hparams_mut.rope_sections = { (int) hparams.n_rot_full / 2, 0, 0, 0 };
        hparams_mut.rope_type     = llama_model_rope_type(&model);
        GGML_ASSERT(hparams.rope_type == LLAMA_ROPE_TYPE_MROPE);
        balloc = std::make_unique<llama_batch_allocr>(hparams.n_pos_per_embd(), llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT);
    }

    // fork: an MTP draft on the target's own model (Qwen4 own head: it has token_embd and output) kept no link to its target, so nothing took it for a
    // draft: its graphs never went into its area of the pool and its first reserve took 4295 MiB of VRAM outside it (the 8 GB laptop 8 GB: illegal memory access
    // mid-answer; the two-card machine at the 8 GB laptop's free memory: the KV no longer fit, HTTP 500)
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && params.ctx_other != nullptr) {
        cparams.ctx_other = params.ctx_other;
    }
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && (model.tok_embd == nullptr || model.output == nullptr || model.output_norm == nullptr)) {   // fork: a head file without them (llama_model_base::create_tensor)
        draft_borrow_fork(const_cast<llama_model &>(model), params.ctx_other ? &params.ctx_other->get_model() : nullptr);
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    cparams.yarn_attn_factor = model.get_yarn_attn_factor(cparams);
    if (cparams.yarn_ext_factor != 0) {
        const float factor = 1.0f / cparams.rope_freq_scale;
        // ggml re-applies mscale * (1 + 0.1f * logf(1.0f / freq_scale)) when ext_factor != 0, so cancel it here
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }
    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // only the PLE conv uses it, skip the probe for the other models
    cparams.fused_conv_2d_dw = true;
    cparams.auto_fcdw        = hparams.ple_conv_kernel > 0;

    // with causal attention, the batch size is limited by the context size
    // fork: a context that starts at the expected request and grows before a longer one (the server's ctx_grow_for; common sets --moe ctx-grow-batch for the
    // joint device) takes a call of the size asked, as the pool's contexts do: the pass planner cuts it, not the context the start happened to have
    const bool batch_over_ctx = (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || split_by_pass_on()) && llama_moe_get_opt("ctx-grow-batch") && atoi(llama_moe_get_opt("ctx-grow-batch")) != 0;
    cparams.n_batch = cparams.causal_attn && !batch_over_ctx ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload = params.op_offload;
    cparams.prefetch_experts_slots = params.prefetch_experts_slots;
    cparams.moe_cache = params.n_moe_cache_slots != 0;
    if (const char * dg = llama_moe_get_opt("dense-gpu")) { ggml_backend_sched_dense_gpu_fork(atoi(dg)); }   // --moe dense-gpu=0: pinned dense on the CPU (A/B)
    {   // GGML_NVTX=1: the CUDA backend's nsys range functions for the scheduler (declared here, see ggml_backend_nvtx_set_fork in ggml-backend.cpp)
        const char * nv = getenv("GGML_NVTX");
        if (nv && atoi(nv) >= 1) {
            ggml_backend_nvtx_set_fork((void (*)(const char *)) llama_fork_proc("ggml_backend_fork_nvtx_push_fork"),
                                       (void (*)(void)) llama_fork_proc("ggml_backend_fork_nvtx_pop_fork"));
        }
    }
    cparams.kv_unified = params.kv_unified;
    cparams.kv_quantized = ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v);

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    cparams.moe_cache_size      = params.moe_cache_size;   // upstream's expert cache (inert here, the fork's own cache is --moe)
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    if (params.kv_offload_dir != nullptr && params.kv_offload_dir[0] != '\0') {
#if !defined(__linux__) && !defined(__APPLE__)
        throw std::runtime_error("kv_offload_dir is only supported on Linux and macOS");
#endif
        // the memory of the model decides which layers go to the file, see the check after create_memory
        cparams.kv_offload_dir = params.kv_offload_dir;
    }

    // resolved after flash attention, see resolve_fused_ops()
    // fork: on with several users in one store, off with one (--moe kv-rows=0|1). kv_rows (upstream #29510) attends each sequence of a unified cache to its
    // own cells only, and the server computes the shared start of several prompts once through them. Its gather takes cell c as row c of one K/V tensor, which the reversed record (kv-token-major=2) and the
    // attention parts over cards (attn-split) do not keep (both assert); one user keeps the dense mask path (mask tail k0)
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        const char * kv_rows_opt = llama_moe_get_opt("kv-rows");
        const char * reversed = llama_moe_get_opt("kv-token-major"), * parts = llama_moe_get_opt("attn-split");
        const bool rows_auto = cparams.n_seq_max > 1 && !(reversed && atoi(reversed) == 2) && !(parts && atoi(parts) != 0);
        if (!LLAMA_KV_ROWS_DISABLE && (kv_rows_opt ? atoi(kv_rows_opt) != 0 : rows_auto)) {
            // a unified cache attends to the cells of each sequence only
            // the k-pool (QSA) selection attends through row lists whenever the cache has a single stream
            cparams.auto_fkvr = (cparams.kv_unified && model.arch != LLM_ARCH_NEMOCHONK) ||
                                (hparams.indexer_kpool > 0 && cparams.n_seq_max == 1);
        } else {
            if (LLAMA_KV_ROWS_DISABLE) {
                LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            }
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train && !(cparams.kv_unified && cparams.n_seq_max > 1)) {   // fork: one store for several users holds the sum of their contexts
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(max_nodes);
        }
    }

    if (!hparams.vocab_only) {
        // GPU backends; the offload GPU goes first: the scheduler offloads big-batch
        // ops on host weights to the first backend that accepts them
        std::vector<llama_device> devs = model.devices;
        if (model.dev_offload < devs.size()) {
            std::rotate(devs.begin(), devs.begin() + model.dev_offload, devs.begin() + model.dev_offload + 1);
        }
        for (const auto & dev : devs) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }
        // a context that runs on tensors of another model (a draft's token embeddings or lm head, shared through ctx_other) needs a backend on every card that
        // holds them: a DSpark draft given -devd CUDA1 aborted on the target's output.weight in CUDA0 ("pre-allocated tensor (output.weight) in a buffer (CUDA0)
        // that cannot run the operation"). The extra backend only runs the ops on those tensors; the draft's own layers stay on the cards -devd names.
        if (cparams.ctx_other) {
            for (const auto & od : llama_get_model(cparams.ctx_other)->devices) {
                if (od.is_meta || std::any_of(devs.begin(), devs.end(), [&](const llama_device & d) { return d.dev == od.dev; })) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(od.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(od.dev)));
                }
                LLAMA_LOG_INFO("%s: %s added for the tensors this context shares with its target\n", __func__, ggml_backend_dev_name(od.dev));
                backends.emplace_back(backend);
            }
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
                // fork: a backend that prepares itself while the model loads (Vulkan compiles every shader) is done here, before the KV and the pool read
                // the free VRAM and before any request
                if (auto ready = (void (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fork_ready_fork")) {
                    ready(dev);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    kv_type_k = kv_type_k0 = params.type_k; kv_type_v = kv_type_v0 = params.type_v; kv_swa_full = params.swa_full;
    if (cparams.moe_cache && cparams.ctx_other == nullptr) { pass_att_set(model, kv_type_k); }   // fork: the pass pick's kinds before the server's first question (the load probe ran above)
    // before the memory module: its get_size_reserve reads it. A draft of a target with the pool keeps its KV records in the pool's zone too: its reserves
    // see the zone's cells, not its whole context (Qwen4 own-head MTP draft at 1M cells: 662 MiB a decode call, 4295 MiB a catch-up pass)
    llama_moe_cache_kv_pool_expected_fork(cparams.moe_cache || (cparams.ctx_other && cparams.ctx_other->get_cparams().moe_cache));
    // init the memory module
    if (!hparams.vocab_only) {
        params_mem = {
            /*.type_k    =*/ kv_type_k,
            /*.type_v    =*/ kv_type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
        };

        memory.reset(model.create_memory(params_mem, cparams));

        // a model whose memory keeps no layer in the file does not support it (the draft heads may have none)
        if (!cparams.kv_offload_dir.empty() && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && params.ctx_other == nullptr &&
                (!memory || memory->n_layers_in_file() == 0)) {
            throw std::runtime_error(std::string("kv_offload_dir is not supported for ") + llm_arch_name(model.arch));
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the offload device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[model.dev_offload < model.devices.size() ? model.dev_offload : 0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        // cards that hold a layer or the output: -ts 1,0 leaves the second card listed but empty, and the pipeline's
        // extra input copies (4 per split input) would then only cost VRAM on the one card that computes
        const bool layers_on_several_cards = [&] {
            ggml_backend_dev_t first = model.dev_output();
            for (int il = 0; il < (int) model.hparams.n_layer_all; ++il) { if (model.dev_layer(il) != first) { return true; } }
            return false;
        }();
        // the stock conditions (the tensor overrides apart: the expert cache path has them and decides at its start, llama-pipe-fork.h)
        bool pipe_stock_ok =
            model.n_devices() > 1 && layers_on_several_cards &&
            model.n_gpu_layers() > llama_model_n_layer_offload(&model) &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            cparams.moe_cache_size == 0 && // not supported by the upstream MoE cache
            // --moe pipeline=0: no micro-batch pipeline (research A/B against the dense split)
            [] { const char * e = llama_moe_get_opt("pipeline"); return !(e && atoi(e) == 0); }();
        // --moe pipe-stock=1 (research): the stock micro-batch pipeline across the cards although the experts are host-resident (tensor overrides). A prompt of several
        // micro-batches (-b > -ub) then has card 1 work on micro-batch k+1 while card 2 works on k: the overlap the single-pass traces lack.
        bool pipeline_parallel = pipe_stock_ok && (!model.has_tensor_overrides() || pipe_stock_opt_fork() == 1);
        const bool draft_ctx = cparams.ctx_other != nullptr && !cparams.moe_cache;   // a draft: no pipeline (llama_pipe_ctx_on)
        pipeline_parallel = llama_pipe_ctx_on(pipeline_parallel, draft_ctx, [] { const char * e = llama_moe_get_opt("draft-pipe"); return e ? atoi(e) : -1; }());

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipe_stock_ok) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    pipe_stock_ok = false;
                    break;
                }
            }
        }

        // why the micro-batch pipeline is on or off: the conditions above, one line (a layer layout of the fork may not meet the stock ones)
        LLAMA_LOG_WARN("%s: pipeline parallelism %s (devices %d, gpu layers %d of %d, split mode %d, offload_kqv %d, tensor overrides %d, pipe-stock %d, moe cache slots %d, draft %d)\n", __func__,
                pipeline_parallel ? "on" : "off", (int) model.n_devices(), (int) model.n_gpu_layers(), (int) model.hparams.n_layer_all, (int) model.split_mode(),
                (int) cparams.offload_kqv, (int) model.has_tensor_overrides(), llama_moe_get_opt("pipe-stock") ? atoi(llama_moe_get_opt("pipe-stock")) : 0, (int) cparams.moe_cache_size, (int) draft_ctx);
        // fork: on the expert cache path the pipeline is decided at the cache's start (llama-pipe-fork.h: every expert on its layer's card, room for the whole
        // context), and only then turned on. Until then the graph reads the host expert weights, and the pipeline's input copies made them four copies: Qwen3.6
        // two cards asked for 45505 MiB on CUDA0, the reserve failed and the context ran without the pipeline (q5h/relfix_hy4_place-q36r-12k-cache-split-pipe
        // .server.log). The cache's own reserve reads the pool's blocks (moe_cache_start).
        if (pipe_stock_ok && cparams.moe_cache && model.has_tensor_overrides() && !model.no_alloc() && pipe_stock_opt_fork() != 0) {
            { std::lock_guard<std::mutex> lk(g_ctx_rec_mtx); g_pipe_wait_ctx.insert(this); }
            pipeline_parallel = false;
            LLAMA_LOG_WARN("%s: pipeline parallelism is decided at the expert cache's start (before it the graph reads the host expert weights)\n", __func__);
        }
        if (pipeline_parallel && cparams.moe_cache && model.hparams.n_expert == 0) {   // a dense model in the pool: the pipeline or the split by tokens, not both
            pipeline_parallel = llama_pipe_dense(pipeline_parallel, true, llama_moe_get_opt("dense-split"));
            llama_dsplit_resident_fork(model, pipeline_parallel);   // before the pool starts: no room is kept for the split's copies
            if (pipeline_parallel && !model.no_alloc() && !draft_ctx) {   // one layer timed on each card: the pass lengths (llama_pipe_best_pass); before the pool takes the card
                std::map<ggml_type, size_t> by_type;
                size_t all = 0;
                for (const auto & kv : model.tensors_by_name) { by_type[kv.second->type] += ggml_nbytes(kv.second); all += ggml_nbytes(kv.second); }
                const auto main_type = std::max_element(by_type.begin(), by_type.end(), [](const auto & x, const auto & y) { return x.second < y.second; });
                bool llama_gpu_layer_curve_fork(const std::vector<ggml_backend_dev_t> & devs, ggml_type type, int64_t n_embd, double layer_bytes, std::vector<int> & toks, std::vector<double> & us);
                if (main_type != by_type.end() && !llama_gpu_layer_curve_fork(layer_cards_fork(model), main_type->first, model.hparams.n_embd, (double) all / std::max(1, (int) model.hparams.n_layer_all),
                                                                             g_pipe_toks, g_pipe_us)) {
                    LLAMA_LOG_WARN("%s: pipeline: a card could not run the probe layer: passes of 512 tokens\n", __func__);
                }
                uint32_t llama_gpu_layer_step_fork(const std::vector<ggml_backend_dev_t> & devs, ggml_type type, int64_t n_embd, double layer_bytes);   // llama-gpu-probe-fork.cpp
                const char * e_step = llama_moe_get_opt("pipe-step");
                if (e_step) { g_pipe_step = (uint32_t) std::max(1, atoi(e_step)); }
                else if (main_type != by_type.end()) { g_pipe_step = llama_gpu_layer_step_fork(layer_cards_fork(model), main_type->first, model.hparams.n_embd, (double) all / std::max(1, (int) model.hparams.n_layer_all)); }
                pipe_matrices_measure_fork(model, cparams.n_ubatch);
            }
        }
        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache) {
            // multi-GPU prefill split: decided (and reserved) before the first compute-buffer reserve
            std::vector<ggml_backend_dev_t> gpus;
            for (auto & backend : backends) {
                ggml_backend_dev_t d = ggml_backend_get_device(backend.get());
                if (ggml_backend_dev_is_gpu(d)) { gpus.push_back(d); }
            }
            llama_moe_cache_prefill_decide_fork(gpus);
        }

        // fork: upstream's cache never serves the graph here (build_moe_cache_slots gives no slots), so only the fork's own expert cache (--moe) can read
        // experts outside host memory; without it the scheduler aborted on them (test-llama-archs "MoE cache, non-host")
        if (!cparams.moe_cache && llama_moe_cache::required(model)) {
            throw std::runtime_error("the experts that are not in host memory need the expert cache (--moe); upstream's MoE cache is off in this fork");
        }
        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);
        }

        { void llama_mem_ledger_fork(const char *); llama_mem_ledger_fork("before the context's first reserve"); }
        sched_reserve();
        { void llama_mem_ledger_fork(const char *); llama_mem_ledger_fork("after the context's first reserve"); }

        // the expert cache starts on the first non-warmup decode (moe_cache_start), so auto
        // sizing (-1) sees the free VRAM left after every model and context is loaded,
        // e.g. a speculative draft model the server loads after this context
        cparams.moe_cache_slots   = params.n_moe_cache_slots;
        cparams.moe_cache_inserts = params.n_moe_cache_inserts;
        cparams.moe_cache_window  = params.n_moe_cache_window > 0 ? params.n_moe_cache_window : 64;
        cparams.moe_predict       = std::max(0, params.n_moe_predict);
        cparams.moe_predict_train = std::max(0, params.n_moe_predict_train);

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }

    // registered last, so that a constructor that throws leaves no dangling child in the parent
    if (sched_child) {
        ctx_parent->ctx_children.push_back(this);
    }
    // the target exports the KV cells that its sparse layers select for as long as a draft is attached
    if (dfly_inputs && ctx_parent->n_dfly++ == 0) {
        ctx_parent->cparams.dfly_layers = model.target_layer_ids;
        ctx_parent->sched_need_reserve = true;
    }
}


// research (--moe log=l, log=l64): every generated token (l) or every 64th (l64), per layer the layer's output embedding (1 byte per float, hex) and the expert ids its router selected,
// appended to layertrace.csv in the log directory: model,pos,layer,embhex,xhex,ids. Unsampled tokens answer "do not observe", so the graph runs as without it
namespace {
struct layer_trace_state {
    llama_context * ctx = nullptr;
    ggml_backend_sched_eval_callback user_cb = nullptr;
    void * user_data = nullptr;
    int every = 0;
    bool ids_only = false;   // log=x: the selected expert ids only, no embeddings
    std::string model;
    std::string file;   // the model file name without .gguf and split suffix plus the start time, for <file>.<time>.routing
    size_t nl_first = 0, k_first = 0, ne_first = 0;   // log=x: layers and experts per layer of the first complete sample; others are skipped
    int last_pos = -1, seq = 0;   // log=x: a position that goes down is a new prompt: its own file (<file>-<seq>.routing)
    std::map<int, std::string> hex, xhex, ids;
    std::map<int, std::vector<int32_t>> idv;
    std::map<int, std::vector<uint16_t>> prv;   // log=x: per layer the router probabilities of all experts (fp16): the relevance of every expert to this token   // log=x: per layer the selected experts of the sampled token   // per layer: output embedding, router input, selected experts
};
layer_trace_state g_lt;

bool layer_trace_cb(struct ggml_tensor * t, bool ask, void * ud) {
    const bool is_out  = strncmp(t->name, "l_out-", 6) == 0;
    const bool is_topk = strncmp(t->name, "ffn_moe_topk-", 13) == 0;
    const bool is_probs = g_lt.ids_only && strncmp(t->name, "ffn_moe_probs-", 14) == 0;   // after the gating function, before the selection bias
    const bool is_x    = strncmp(t->name, "ffn_norm-", 9) == 0;   // the router's (and the experts') input: the normalised residual
    bool mine = (g_lt.ids_only ? (is_topk || is_probs) : (is_out || is_topk || is_x)) && t->ne[1] == 1 && g_lt.ctx->trace_n_eval() > 0 && g_lt.ctx->trace_n_eval() % g_lt.every == 0;
    if (ask) {
        const bool theirs = g_lt.user_cb ? g_lt.user_cb(t, true, g_lt.user_data) : false;
        return mine || theirs;
    }
    if (mine) {
        const int il = atoi(strchr(t->name, '-') + 1);
        if (is_probs) {
            if (t->type == GGML_TYPE_F32) {
                std::vector<float> f(t->ne[0]);
                ggml_backend_tensor_get(t, f.data(), 0, f.size()*sizeof(float));
                std::vector<uint16_t> h(f.size());
                ggml_fp32_to_fp16_row(f.data(), (ggml_fp16_t *) h.data(), (int64_t) f.size());
                g_lt.prv[il] = std::move(h);
            }
        } else if (is_topk && t->type == GGML_TYPE_I32 && t->ne[0] == (int64_t) g_lt.ctx->get_model().hparams.n_expert_used(il)) {   // one token's experts (a warm-up graph can pass n_tokens x k as one row)
            std::vector<int32_t> v(t->ne[0]);
            ggml_backend_tensor_get(t, v.data(), 0, v.size()*sizeof(int32_t));
            if (g_lt.ids_only) {
                g_lt.idv[il] = v;
                if (il == (int) g_lt.ctx->get_model().hparams.n_layer() - 1) {   // the last layer closes the sample
                    if (g_lt.nl_first == 0) { g_lt.nl_first = g_lt.idv.size(); g_lt.k_first = v.size(); g_lt.ne_first = g_lt.prv.size() == g_lt.idv.size() ? g_lt.prv.begin()->second.size() : 0; }
                    if (g_lt.idv.size() != g_lt.nl_first || v.size() != g_lt.k_first || (g_lt.ne_first && (g_lt.prv.size() != g_lt.idv.size() || g_lt.prv.begin()->second.size() != g_lt.ne_first))) { g_lt.idv.clear(); g_lt.prv.clear(); return g_lt.user_cb ? g_lt.user_cb(t, false, g_lt.user_data) : true; }   // incomplete sample
                    // version 2 (this): header "MOER", u16 2, u16 layers, u16 k, u16 n_expert (0: no probabilities), u16 layer numbers; per token i32 pos, layers x k u16 ids, then
                    // layers x n_expert fp16 router probabilities (the relevance of every expert to the token, from the router the model computes anyway)
                    // <model file>[.<tag>].<YYYYmmdd-HHMMSS>.routing (tag = --moe tag=NAME, run.py sets test-prompt; one file per prompt: a position that goes down starts <file>-<n>.routing), little endian: once "MOER", u16 version 1, u16 layers, u16 k, u16 layer numbers;
                    // then per sampled token i32 pos and layers x k u16 expert ids (layer order as in the header). A run starts where pos goes down.
                    { const int cur = g_lt.ctx->trace_n_p_eval() + g_lt.ctx->trace_n_eval(); if (cur < g_lt.last_pos) { g_lt.seq++; } g_lt.last_pos = cur; }
                    const std::filesystem::path path = moe_log_file(("routing/" + g_lt.file + (g_lt.seq ? "-" + std::to_string(g_lt.seq) : std::string()) + ".routing").c_str());
                    std::error_code ec;
                    std::filesystem::create_directories(path.parent_path(), ec);   // <logdir>/routing/
                    const bool fresh = !std::filesystem::exists(path, ec) || std::filesystem::file_size(path, ec) == 0;
                    const uint16_t k = (uint16_t) v.size();
                    std::string out;
                    auto put = [&](const void * p, size_t n) { out.append((const char *) p, n); };
                    if (fresh) {
                        const uint16_t ver = 2, nl = (uint16_t) g_lt.idv.size(), ne = (uint16_t) g_lt.ne_first;
                        put("MOER", 4); put(&ver, 2); put(&nl, 2); put(&k, 2); put(&ne, 2);
                        for (const auto & e : g_lt.idv) { const uint16_t l = (uint16_t) e.first; put(&l, 2); }
                    }
                    const int32_t pos = g_lt.ctx->trace_n_p_eval() + g_lt.ctx->trace_n_eval();
                    put(&pos, 4);
                    for (const auto & e : g_lt.idv) {
                        for (uint16_t i = 0; i < k; ++i) { const uint16_t id = i < e.second.size() ? (uint16_t) e.second[i] : 0xffff; put(&id, 2); }
                    }
                    if (g_lt.ne_first) {
                        for (const auto & e : g_lt.prv) { put(e.second.data(), e.second.size()*2); }
                    }
                    std::ofstream f(path, std::ios::app | std::ios::binary);
                    f.write(out.data(), (std::streamsize) out.size());
                    g_lt.idv.clear(); g_lt.prv.clear();
                }
            } else {
                std::string o;
                for (size_t i = 0; i < v.size(); ++i) { o += (i ? " " : "") + std::to_string(v[i]); }
                g_lt.ids[il] = o;
            }
        } else if (is_x && t->type == GGML_TYPE_F32) {
            // fixed scale, clipped at +-16 (int8, 2 hex characters per dim): unlike the per-token absmax scale of the output embedding, the outlier dims do not hide the rest
            std::vector<float> v(t->ne[0]);
            ggml_backend_tensor_get(t, v.data(), 0, v.size()*sizeof(float));
            std::string h;
            h.reserve(v.size()*2);
            char b[4];
            for (float x : v) { snprintf(b, sizeof b, "%02x", (unsigned) (uint8_t) (int8_t) std::lround(std::max(-16.0f, std::min(16.0f, x))*(127.0f/16.0f))); h += b; }
            g_lt.xhex[il] = h;
        } else if (is_out && t->type == GGML_TYPE_F32) {
            std::vector<float> v(t->ne[0]);
            ggml_backend_tensor_get(t, v.data(), 0, v.size()*sizeof(float));
            float mx = 1e-20f;
            for (float x : v) { mx = std::max(mx, std::fabs(x)); }
            std::string h;
            h.reserve(v.size()*2);
            char b[4];
            for (float x : v) { snprintf(b, sizeof b, "%02x", (unsigned) (uint8_t) (int8_t) std::lround(x/mx*127.0f)); h += b; }
            g_lt.hex[il] = h;
            if (il == (int) g_lt.ctx->get_model().hparams.n_layer() - 1) {   // the last layer closes the sample
                const std::filesystem::path path = moe_log_file("layertrace.csv");
                std::error_code ec;
                const bool fresh = !std::filesystem::exists(path, ec) || std::filesystem::file_size(path, ec) == 0;
                std::string out = fresh ? "model,pos,layer,embhex,xhex,ids\n" : "";
                const int pos = g_lt.ctx->trace_n_p_eval() + g_lt.ctx->trace_n_eval();
                for (const auto & e : g_lt.hex) { out += g_lt.model + "," + std::to_string(pos) + "," + std::to_string(e.first) + "," + e.second + "," + (g_lt.xhex.count(e.first) ? g_lt.xhex[e.first] : "") + "," + (g_lt.ids.count(e.first) ? g_lt.ids[e.first] : "") + "\n"; }
                std::ofstream o(path, std::ios::app | std::ios::binary);
                o.write(out.data(), (std::streamsize) out.size());
                g_lt.hex.clear(); g_lt.xhex.clear(); g_lt.ids.clear();
            }
        }
    }
    return g_lt.user_cb ? g_lt.user_cb(t, false, g_lt.user_data) : true;
}
}  // namespace

// research (--moe log=t): per-layer timing of every prompt batch (more than one token). The scheduler is asked for the output of each layer;
// it computes up to such a node, synchronises the card that ran it and calls back, so the time between two callbacks is that layer on that card including the upload
// waits and the hand-off copy from the previous card. Appended to prefill-timing.csv in the log directory: file,pass,n_tokens,layer,backend,dt_us,cum_us. The
// synchronisation at every layer breaks the overlap of uploads across layers a little, so the totals are somewhat above an undisturbed pass; the point is the
// shares: how long a layer takes on each card, and what a card boundary costs.
namespace {
struct prefill_trace_state {
    llama_context * ctx = nullptr;
    ggml_backend_sched_eval_callback user_cb = nullptr;
    void * user_data = nullptr;
    int64_t t0 = 0, t_prev = 0;   // start of the pass (its first layer's output) and the previous callback
    int pass = 0, last_il = -1;
    std::string file;
    std::string rows;
};
prefill_trace_state g_pt;

bool prefill_trace_cb(struct ggml_tensor * t, bool ask, void * ud) {
    const bool mine = strncmp(t->name, "l_out-", 6) == 0 && t->ne[1] > 1;   // (inp_embd is an input leaf, the scheduler never calls back for it)
    if (ask) {
        const bool theirs = g_pt.user_cb ? g_pt.user_cb(t, true, g_pt.user_data) : false;
        return mine || theirs;
    }
    if (mine) {
        const int64_t now = ggml_time_us();
        const int il = atoi(strchr(t->name, '-') + 1);
        if (g_pt.t0 == 0 || il <= g_pt.last_il) {   // the layer number went down (or this is the first callback): a new pass starts, its first layer has no start time and gets dt 0
            g_pt.t0 = g_pt.t_prev = now;
            g_pt.pass++;
            g_pt.rows.clear();
        }
        g_pt.last_il = il;
        g_pt.rows += g_pt.file + "," + std::to_string(g_pt.pass) + "," + std::to_string(t->ne[1]) + "," + std::to_string(il) + "," + g_pt.ctx->trace_backend_name(t) + "," +
                     std::to_string(now - g_pt.t_prev) + "," + std::to_string(now - g_pt.t0) + "\n";
        g_pt.t_prev = now;
        if (il == (int) g_pt.ctx->get_model().hparams.n_layer() - 1) {   // the last layer closes the pass
            const std::filesystem::path path = moe_log_file("prefill-timing.csv");
            std::error_code ec;
            std::filesystem::create_directories(path.parent_path(), ec);
            const bool fresh = !std::filesystem::exists(path, ec) || std::filesystem::file_size(path, ec) == 0;
            std::ofstream o(path, std::ios::app | std::ios::binary);
            if (fresh) { o << "file,pass,n_tokens,layer,backend,dt_us,cum_us\n"; }
            o.write(g_pt.rows.data(), (std::streamsize) g_pt.rows.size());
            g_pt.rows.clear();
            g_pt.t0 = 0;
            g_pt.last_il = -1;
        }
    }
    return g_pt.user_cb ? g_pt.user_cb(t, false, g_pt.user_data) : true;
}
}  // namespace

const char * llama_context::trace_backend_name(const ggml_tensor * t) const {
    ggml_backend_t b = sched ? ggml_backend_sched_get_tensor_backend(sched.get(), const_cast<ggml_tensor *>(t)) : nullptr;
    return b ? ggml_backend_name(b) : "?";
}

// fork: --moe node-sums=N: the first N graphs of a draft context after its warm-up, sum and first values of every tensor all cards hold the same or cut by an axis (one
// that waits for a merge is left out: a graph that ends there leaves it unmerged). The same start on whole layers and on the cards' parts, the logs side by side:
// the first line that differs names the tensor (a draft that guessed 0 of 15 words under matrix split and 15 of 15 on whole layers)
namespace {
struct node_sums_state { int graph = 0; int left = [] { const char * o = llama_moe_get_opt("node-sums"); return o ? atoi(o) : 0; }(); };
node_sums_state & g_node_sums() { static node_sums_state s; return s; }
bool node_sums_cb(struct ggml_tensor * t, bool ask, void * ud) {
    GGML_UNUSED(ud);
    const auto has = [&](const char * p) { return strstr(t->name, p) != nullptr; };
    // LLAMA_NODE_SUMS_ONLY=a,b: only the tensors whose names hold one of these words (the run is cut and waited for behind each of them: which cut makes a wrong
    // graph right); LLAMA_NODE_SUMS_QUIET=1: the cuts and the waits, nothing read
    static const std::vector<std::string> only = [] {
        std::vector<std::string> w;
        const char * e = getenv("LLAMA_NODE_SUMS_ONLY");
        const std::string s = e ? e : "";
        for (size_t a = 0; a < s.size(); ) {
            size_t b = s.find(',', a);
            if (b == std::string::npos) { b = s.size(); }
            if (b > a) { w.push_back(s.substr(a, b - a)); }
            a = b + 1;
        }
        return w; }();
    static const bool quiet = getenv("LLAMA_NODE_SUMS_QUIET") != nullptr;
    bool named = has("norm") || has("Qcur") || has("attn_out") || has("scaled") || has("proj") || has("inp") || has("result") || has("nextn") || has("cache_");
    if (!only.empty()) { named = false; for (const std::string & w : only) { named = named || has(w.c_str()); } }
    const bool mine = (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) && ggml_is_contiguous(t) && !has("node_") && named;
    if (ask) { return mine; }
    if (mine && !quiet) {
        const size_t n = (size_t) ggml_nelements(t);
        std::vector<float> v(n);
        if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> h(n);
            ggml_backend_tensor_get(t, h.data(), 0, n * sizeof(ggml_fp16_t));
            ggml_fp16_to_fp32_row(h.data(), v.data(), (int64_t) n);
        } else {
            ggml_backend_tensor_get(t, v.data(), 0, n * sizeof(float));
        }
        double sum = 0, mag = 0;
        for (float x : v) { sum += x; mag += std::fabs(x); }
        LLAMA_LOG_WARN("node sums: graph %d %s %s [%lld %lld %lld %lld] sum %.5g size %.5g first %.4g %.4g %.4g last %.4g\n", g_node_sums().graph, t->name, ggml_op_desc(t),
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], sum, mag, v[0], n > 1 ? v[1] : 0.0f, n > 2 ? v[2] : 0.0f, v[n - 1]);
    }
    return true;
}
}  // namespace

// fork: the server's draft check reads the largest attention numbers of a draft's calls (llama-drafthealth-fork.h)
namespace {
struct { const llama_context * ctx = nullptr; draft_att_max_fork m; } g_draft_att;
bool draft_att_cb(struct ggml_tensor * t, bool ask, void * ud) {
    GGML_UNUSED(ud);
    const auto is = [&](const char * p) { return strncmp(t->name, p, strlen(p)) == 0; };
    const bool q = is("Qcur"), k = is("Kcur"), v = is("Vcur"), in = is("inp_target_features");
    const bool mine = (q || k || v || in) && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) && ggml_is_contiguous(t);
    if (ask || !mine) { return ask ? mine : true; }
    std::vector<float> x(ggml_nelements(t));
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h(x.size());
        ggml_backend_tensor_get(t, h.data(), 0, h.size() * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(h.data(), x.data(), (int64_t) h.size());
    } else {
        ggml_backend_tensor_get(t, x.data(), 0, x.size() * sizeof(float));
    }
    auto & m = g_draft_att.m;
    double & top = q ? m.q : k ? m.k : v ? m.v : m.in;
    double row = 0, len = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        if (!std::isfinite(x[i])) { m.bad++; continue; }
        top = std::max(top, (double) std::fabs(x[i]));
        row += (double) x[i] * x[i];
        if ((i + 1) % t->ne[0] == 0) { len = std::max(len, row); row = 0; }
    }
    if (q) { m.q_row = std::max(m.q_row, std::sqrt(len)); }
    if (k) { m.k_row = std::max(m.k_row, std::sqrt(len)); }
    m.n++;
    return true;
}
}  // namespace
void llama_context::set_eval_cb() {
    if (g_draft_att.ctx == this) {
        ggml_backend_sched_set_eval_callback(sched.get(), draft_att_cb, nullptr);
        return;
    }
    if (cparams.ctx_other && g_node_sums().left > 0) {
        g_node_sums().left--; g_node_sums().graph++;
        ggml_backend_sched_set_eval_callback(sched.get(), node_sums_cb, nullptr);
        return;
    }
    if ((moe_log_has("l") || moe_log_has("x")) && moe_state_enabled() && (g_lt.ctx == nullptr || g_lt.ctx == this)) {   // the first context only: a draft context has its own layers and would interleave
        g_lt.ids_only = !moe_log_has("l");
        g_lt.ctx = this; g_lt.user_cb = cparams.cb_eval; g_lt.user_data = cparams.cb_eval_user_data;
        g_lt.every = std::max(1, moe_log_num(g_lt.ids_only ? 'x' : 'l', 1));   // log=l: every token, log=l64: every 64th; log=x: ids only, same sampling
        if (g_lt.file.empty()) {   // once per process: the file name (model, tag, start time)
            g_lt.model = moe_state_section(model);
            for (char & c : g_lt.model) { if (c == ',' || c == '\n') { c = '_'; } }
            g_lt.file = moe_run_stem(g_lt.model);   // the same stem for every research file of the run (routing, cache pressure)
        }
        ggml_backend_sched_set_eval_callback(sched.get(), layer_trace_cb, nullptr);
    } else if (moe_log_has("t") && (g_pt.ctx == nullptr || g_pt.ctx == this)) {   // the first context only
        g_pt.ctx = this; g_pt.user_cb = cparams.cb_eval; g_pt.user_data = cparams.cb_eval_user_data;
        if (g_pt.file.empty()) {
            g_pt.file = moe_state_section(model);
            for (char & c : g_pt.file) { if (c == ',' || c == '\n') { c = '_'; } }
            g_pt.file = moe_run_stem(g_pt.file);
        }
        ggml_backend_sched_set_eval_callback(sched.get(), prefill_trace_cb, nullptr);
    } else {
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);
    }
}

void llama_tokheat_dump_fork(void);

// fork: a draft context (MTP, no expert cache of its own) alternates call shapes: the catch-up after a verify (its accepted rows, no outputs) and the draft
// steps (one row, an output). One scheduler holds one graph's allocation, so every call built and placed its graph again (Qwen3.8 MTP d1: 512 builds in 512
// calls, ~0.33 ms a call). Each small shape keeps its own scheduler and graph here (both in the draft's area, the calls run one after the other) and is reused
// when it comes back. Bigger calls (a prompt's catch-up) share one slot. LLAMA_DRAFT_PARK=0 turns it off (A/B only).
struct draft_park_slot {
    llm_graph_result_ptr res;              // while the slot is the current one: a spare, the context's gf_res_prev holds its graph
    ggml_backend_sched_ptr sched;
    bool active = false;                   // its graph is allocated in its scheduler and may be reused
    std::vector<std::tuple<ggml_backend_buffer_t, size_t, size_t>> place;   // the draft area it was placed in, per backend (buffer, start, size)
};
struct draft_park { int cur = -1, cur_o = 0; std::map<int, draft_park_slot> slots; };
static std::map<const void *, draft_park> g_draft_park;   // per context; the draft's calls come from one thread
void llama_moe_cache_graph_forget_fork(const void * ctx);
static bool draft_park_on() { static const bool on = [] { const char * e = getenv("LLAMA_DRAFT_PARK"); return !e || atoi(e) != 0; }(); return on; }
// reads the largest attention numbers of this draft context's calls until it is called with on = false, which returns them. The callback is hung on the schedulers
// here and taken off again, the parked ones too: the answers' calls have no check for it
LLAMA_API draft_att_max_fork llama_draft_att_max_fork(llama_context * ctx, bool on) {
    const draft_att_max_fork seen = g_draft_att.m;
    g_draft_att.ctx = on ? ctx : nullptr;
    g_draft_att.m   = {};
    ctx->synchronize();
    if (ctx->get_sched()) { ctx->set_eval_cb(); }
    if (const auto it = g_draft_park.find(ctx); it != g_draft_park.end()) {
        const auto & cp = ctx->get_cparams();
        for (auto & [k, s] : it->second.slots) {
            if (s.sched) { ggml_backend_sched_set_eval_callback(s.sched.get(), on ? draft_att_cb : cp.cb_eval, on ? nullptr : cp.cb_eval_user_data); }
        }
    }
    return seen;
}
// every graph and scheduler parked beside the current one is dropped (a reset scheduler, a new one, a memory change: what they hold is no longer valid)
static void draft_park_drop(const void * ctx, bool all) {
    auto it = g_draft_park.find(ctx);
    if (it == g_draft_park.end()) { return; }
    for (auto & [k, s] : it->second.slots) { llama_moe_cache_graph_forget_fork(&s); }
    if (all) { g_draft_park.erase(it); return; }
    for (auto & [k, s] : it->second.slots) { if (k != it->second.cur) { s.active = false; s.sched.reset(); } }
}

// fork: target park. The target's decode calls change size with speculation: a verify call is 1 + the drafts rows, and a lookup draft's length changes
// almost every round. One scheduler holds one graph, so every change built the graph, placed it, ran it node by node and captured it again: ~19 ms on the 8 GB laptop
// (event log, Qwen4 IQ4_XS: build 1.5, place 4.9, capture 4.7, a node-by-node run 7.5 ms), and the policy could not pick a window by its real cost. Each
// decode size (up to the bell's token limit) keeps its scheduler and graph here, in the same lent region of the pool (calls run one after the other), and
// the expert cache's state of that graph (its bells' host chains, the epochs it was built at) goes with it (llama_moe_cache_tgt_state_swap_fork). Larger
// calls (a prompt's passes) share one slot. LLAMA_TGT_PARK=0 / --moe tgt-park=0: off.
void * llama_moe_cache_tgt_state_new_fork();
void   llama_moe_cache_tgt_state_swap_fork(void * st);
void   llama_moe_cache_tgt_state_free_fork(void * st);
bool   llama_moe_cache_tgt_park_fork();
void   llama_moe_cache_park_count_fork(int key, int64_t us);
int32_t llama_bell_max_tok_fork(const struct llama_context * ctx);
int32_t llama_bell_run_tok_fork(const struct llama_context * ctx);
// a recurrent model's step that neither replays nor keeps undo rows (get_rs_plain): another graph than the step of the same size that does
static bool rs_plain_step_fork(const llama_memory_context_i * mctx) {
    const llama_memory_recurrent_context * r = dynamic_cast<const llama_memory_recurrent_context *>(mctx);
    if (const auto * h = dynamic_cast<const llama_memory_hybrid_context *>(mctx))      { r = h->get_recr(); }
    if (const auto * h = dynamic_cast<const llama_memory_hybrid_iswa_context *>(mctx)) { r = h->get_recr(); }
    return r && r->get_rs_plain();
}
struct tgt_park_slot {
    llm_graph_result_ptr res;              // while the slot is the current one: a spare, the context's gf_res_prev holds its graph
    ggml_backend_sched_ptr sched;
    bool active = false;                   // its graph is allocated in its scheduler and may be reused
    void * st = nullptr;                   // the expert cache's state of its graph while parked (empty while current: the globals hold it)
    bool stale = false;                    // kept over a soft drop: reset and placed again when it comes back (process_ubatch)
};
struct tgt_park { int cur = -1, cur_o = 0; std::map<int, tgt_park_slot> slots; };
static std::map<const void *, tgt_park> g_tgt_park;   // per context; a context's calls come from one thread
// every parked graph and scheduler goes (the current one's scheduler is the context's own; a change of it, a buffer placement or a memory change makes the
// others stale). all: the context goes too.
// soft (a memory update, a moved offset, a reset of the context's scheduler: once or more a request): the parked schedulers stay, as the context's own does
// through the same events; each is reset and placed again when its size comes back. Built anew they cost a draft request 5-8 schedulers, 219-353 ms, most of it
// the prompt pass's (Qwen4 16k with the MTP draft: 303-374 ms before the pass against 13-29 without a draft).
static void tgt_park_drop(const void * ctx, bool all, bool soft = false) {
    auto it = g_tgt_park.find(ctx);
    if (it == g_tgt_park.end()) { return; }
    for (auto & [k, s] : it->second.slots) {
        llama_moe_cache_graph_forget_fork(&s);
        if (k == it->second.cur && !all) { continue; }
        s.active = false;
        if (soft && !all) { s.stale = s.sched != nullptr; } else { s.sched.reset(); s.stale = false; }
        llama_moe_cache_tgt_state_free_fork(s.st); s.st = nullptr;
    }
    if (all) { g_tgt_park.erase(it); }
}

// layer-major: each context's pinned state rows (decode), freed with the context
static std::mutex lm_buf_mtx;
static std::unordered_map<const llama_context *, ggml_backend_buffer_ptr> lm_bufs;

static void lm_carry_unpin_fork(const llama_context * ctx);   // below: the carried rows' pinned blocks of the context that set them (--moe lm-carry-pin)

static void draft_exps_save(const llama_model & draft);
llama_context::~llama_context() {
    layer_inp_slots_empty();   // no copy may still run into the pinned slots
    { std::lock_guard<std::mutex> lk(lm_buf_mtx); lm_bufs.erase(this); }
    { std::lock_guard<std::mutex> lk(g_joint_plan_mu); g_joint_plan.erase(this); }   // another context at this address starts without these passes
    lm_carry_unpin_fork(this);
    llama_tokheat_dump_fork();   // --moe tokheat=DIR: whatever the last request left
    if (g_lt.ctx == this) { g_lt.ctx = nullptr; }   // research trace (log=l, log=x): the callback state must not point at a freed context
    if (moe_embsnap_enabled()) {   // research (--moe log=e): at exit only, the last layer embedding of the last token of the last graph; nothing is read while running
        synchronize();
        llm_graph_result * r = gf_res_prev_active ? gf_res_prev_active : gf_res_prev[0].get();
        ggml_tensor * te = r ? r->get_embd() : nullptr;
        if (te && te->buffer && te->ne[1] > 0) {
            std::vector<float> row(te->ne[0]);
            ggml_backend_tensor_get(te, row.data(), (size_t) (te->ne[1] - 1)*te->nb[1], row.size()*sizeof(float));
            moe_embsnap_set(row.data(), (int) row.size());
        }
    }
    if (cparams.moe_cache) {
        llama_moe_cache_free_fork();
    } else if (moe_observe_started) {
        llama_moe_observe_save();
    }
    if (cparams.ctx_other) { draft_exps_save(model); }   // the last request's counts
    if (cparams.ctx_other) { matrix_split_draft_reads_fork(cparams.ctx_other, -1); }
    if (moe_decoded) { moe_snap_save(moe_state_section(model)); }   // research (--moe log=s): the model's state section after the run's last write
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();
    g_state_mark.erase(this);
    draft_park_drop(this, true); tgt_park_drop(this, true);   // the schedulers parked for the draft's call shapes go before the backends
    if (split_by_pass_on()) { MATRIX_SPLIT_CTX(ms); matrix_split_free_fork(ms); }   // the model's tensors back on their whole places, the parts go

    // the MoE cache reads its counters from the devices
    moe_cache.reset();

    // the children allocate their graphs in the compute buffers of this context, they must be freed first
    GGML_ASSERT(ctx_children.empty());

    if (dfly_inputs && --ctx_parent->n_dfly == 0) {
        ctx_parent->synchronize();
        ctx_parent->dfly_outputs.clear();
        ctx_parent->cparams.dfly_layers.clear();
        ctx_parent->sched_need_reserve = true;
    }

    if (sched_child) {
        auto & children = ctx_parent->ctx_children;
        children.erase(std::remove(children.begin(), children.end(), this), children.end());
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx && sched) { // none: its reserve was refused
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else if ((sched_child || !ctx_children.empty()) && size_act > size_exp) {
                // shared compute buffers also fit the graphs of the parent or child contexts
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, shared with the parent or child contexts, expectation %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

bool llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            // fork: the layer's device runs the op, the scheduler put it elsewhere by placement (dense spill: a spilled layer's attention runs on the CPU
            // by design). Not missing support: K3.1 8g spilled layers 12-92, layer 15's FA landed on the CPU, FA went off for every layer and the dense
            // KQ of 96 heads made a 2.5 GiB graph at 512 tokens the 8 GB card could not hold (p1d-w8-k31-12k)
            if (device_fused != device_layer && device_fused && device_layer && ggml_backend_dev_supports_op(device_layer, node.tensor)) {
                LLAMA_LOG_WARN("%s: layer %d: %s placed on %s, its layer's device %s runs it too: kept on\n", func, node.il, probe.name,
                        ggml_backend_dev_name(device_fused), ggml_backend_dev_name(device_layer));
                continue;
            }
            // ACCEL devices run ops of the CPU layers
            const bool is_cpu_accel = device_fused && device_layer &&
                ggml_backend_dev_type(device_fused) == GGML_BACKEND_DEVICE_TYPE_ACCEL &&
                ggml_backend_dev_type(device_layer) == GGML_BACKEND_DEVICE_TYPE_CPU;

            if (device_fused != device_layer && !is_cpu_accel) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    bool fa_auto_disabled = false;
    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
        fa_auto_disabled = !cparams.flash_attn;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        if (cparams.fused_kv_rows && cparams.kv_unified) {
            for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
                if (node.op == LLM_FUSED_OP_FLASH_ATTN) {
                    kv_rows_active = false;
                    break;
                }
                if (node.op == LLM_FUSED_OP_FLASH_ATTN_KV_ROWS) {
                    kv_rows_active = true;
                }
            }
        }
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }

    if (cparams.auto_fcdw) {
        resolve(llm_fused_op_conv_2d_dw_probe, cparams.fused_conv_2d_dw);
        cparams.auto_fcdw = false;
    }

    return fa_auto_disabled;
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

// fork: layers a and b trade GPUs without allocating anything. Every pair of their tensors (weights in VRAM, memory tensors: KV, indexer caches,
// recurrent states) must match in type and shape. Each pair is copied crosswise through host memory, then the two tensors trade storage
// (data, buffer, extra), so layer a's tensors point at the memory on b's GPU that now holds a's data. The expert caches trade cards too
// (llama_moe_cache_swap_layers_fork). Then the layer -> device map changes and the scheduler plans the graph again. Call between batches.
bool llama_context::swap_layers_fork(int a, int b) {
    if (a == b || a < 0 || b < 0 || a >= (int) model.hparams.n_layer_all || b >= (int) model.hparams.n_layer_all || model.dev_layer(a) == model.dev_layer(b)) {
        LLAMA_LOG_WARN("%s: layers %d and %d: not two layers on different devices\n", __func__, a, b);
        return false;
    }
    synchronize();
    const int64_t t0 = ggml_time_us();
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> pairs;
    auto pair_up = [&](const std::map<std::string, ggml_tensor *> & by_name, const std::string & pa, const std::string & pb, bool suffix) -> bool {
        for (const auto & [name, ta] : by_name) {
            const bool mine = suffix ? (name.size() > pa.size() && name.compare(name.size() - pa.size(), pa.size(), pa) == 0)
                                     : name.compare(0, pa.size(), pa) == 0;
            if (!mine) {
                continue;
            }
            const std::string nb = suffix ? name.substr(0, name.size() - pa.size()) + pb : pb + name.substr(pa.size());
            auto it = by_name.find(nb);
            if (it == by_name.end()) {
                LLAMA_LOG_WARN("%s: %s has no counterpart %s\n", __func__, name.c_str(), nb.c_str());
                return false;
            }
            ggml_tensor * tb = it->second;
            if (!ta->buffer || !tb->buffer) {
                continue;
            }
            const bool ha = ggml_backend_buffer_is_host(ta->buffer), hb = ggml_backend_buffer_is_host(tb->buffer);
            if (ha && hb) {
                continue;   // both in RAM (experts with --cpu-moe): nothing moves
            }
            if (ha != hb || ta->type != tb->type || !ggml_are_same_shape(ta, tb) || ggml_nbytes(ta) != ggml_nbytes(tb) || ta->view_src || tb->view_src) {
                LLAMA_LOG_WARN("%s: %s and %s differ in type, shape or residence\n", __func__, name.c_str(), nb.c_str());
                return false;
            }
            pairs.push_back({ ta, tb });
        }
        return true;
    };
    std::map<std::string, ggml_tensor *> weights;
    for (const auto & [name, t] : model.tensors_by_name) { weights[name] = t; }
    std::map<std::string, ggml_tensor *> mem;
    if (memory && !memory->visit_tensors_fork([&](ggml_tensor * t) { mem[ggml_get_name(t)] = t; })) {
        LLAMA_LOG_WARN("%s: this memory type cannot move layers yet\n", __func__);
        return false;
    }
    if (!pair_up(weights, "blk." + std::to_string(a) + ".", "blk." + std::to_string(b) + ".", false) ||
        !pair_up(mem, "_l" + std::to_string(a), "_l" + std::to_string(b), true)) {
        return false;
    }
    if (!llama_moe_cache_swap_layers_fork(a, b)) {
        return false;
    }
    size_t bytes = 0;
    std::vector<uint8_t> da, db;
    for (auto & [ta, tb] : pairs) {
        const size_t n = ggml_nbytes(ta);
        da.resize(n); db.resize(n);
        ggml_backend_tensor_get(ta, da.data(), 0, n);
        ggml_backend_tensor_get(tb, db.data(), 0, n);
        ggml_backend_tensor_set(tb, da.data(), 0, n);
        ggml_backend_tensor_set(ta, db.data(), 0, n);
        std::swap(ta->data, tb->data);
        std::swap(ta->buffer, tb->buffer);
        std::swap(ta->extra, tb->extra);
        bytes += 2*n;
    }
    const_cast<llama_model &>(model).swap_layer_dev_fork(a, b);   // the context holds the model const; the placement is the one thing a swap changes
    draft_park_drop(this, false); tgt_park_drop(this, false);
    for (auto & res : gf_res_prev) {
        if (res) {
            res->reset();
        }
    }
    gf_res_prev_active = nullptr;
    sched_need_reserve = true;
    sched_reserve();
    LLAMA_LOG_WARN("%s: layers %d and %d traded GPUs: %zu tensors, %.1f MiB copied, %.0f ms\n", __func__, a, b, pairs.size(), bytes / 1048576.0, (ggml_time_us() - t0) / 1000.0);
    return true;
}

// fork: --moe max-batch=auto: how long a 16- and a 64-token batch take on the cache path, and a streamed pass of two larger sizes (second run of each: graphs built, uploads settled),
// on varied tokens so the routing is not one fixed expert set. The context is cleared after each run.
void llama_context::moe_probe_costs_fork() {
    const int64_t t_start = ggml_time_us();
    const llama_token n_vocab = (llama_token) model.vocab.n_tokens();
    llama_moe_cache_probe_begin_fork();
    auto run = [&](int n) -> double {
        llama_batch_ext batch(this);
        for (int i = 0; i < n; ++i) {
            const int32_t idx = batch.add_token(0);
            llama_pos pos[GGML_MROPE_SECTIONS] = { i, i, i, 0 };
            if (idx < 0 || !batch.set_token_id(idx, (llama_token) ((1000 + (int64_t) i * 7919) % std::max<llama_token>(n_vocab, 2))) ||
                !batch.set_token_pos(idx, pos) || !batch.set_output(idx, i == n - 1)) {
                return -1.0;
            }
        }
        synchronize();
        const int64_t t0 = ggml_time_us();
        const int ret = decode(batch);
        synchronize();
        const double dt = (double) (ggml_time_us() - t0);
        memory->clear(true);
        return ret == 0 ? dt : -1.0;
    };
    const int cap = (int) llama_moe_cache_max_batch_cap_fork();
    const double cn[3] = { 16, 64, (double) cap };
    double cus[3] = { -1, -1, -1 };
    if (run(4) > 0) {
        for (int i = 0; i < 3; ++i) {
            run((int) cn[i]);
            cus[i] = run((int) cn[i]);
        }
    }
    // streamed passes (above 0 tokens forced onto the streaming path), sizes up to the micro-batch
    double sn[4], sus[4];
    int ns = 0;
    if (cus[2] > 0) {
        llama_moe_cache_probe_stream_fork(true);
        for (int n : { 64, 128, 256, 512 }) {
            if (n > (int) cparams.n_ubatch) { break; }
            run(n);
            sn[ns] = n; sus[ns] = run(n); ++ns;
        }
        llama_moe_cache_probe_stream_fork(false);
    }
    llama_moe_cache_probe_end_fork(cn, cus, 3, sn, sus, ns);
    LLAMA_LOG_WARN("%s: cache-path probe took %.1f s\n", __func__, (ggml_time_us() - t_start) / 1e6);
}

// fork: the compute alias lends the pool's first blocks to the worst-case graph, its CUDA scratch and the prefetch staging slots. When they do not fit
// the micro-batch gets smaller (scaled by lent / needed bytes, down to 512) and the scheduler is reserved again; at 512 the staging slots are skipped for graphs that cannot
// lend them (prefetch off, no allocation), and if even the graph does not fit the alias is dropped and the scheduler keeps its own buffers.
// Returns true when sched_reserve() must run again.
static bool draft_weights_leave(const void * owner);
static bool draft_weights_out_fork(llama_context * tgt);
bool llama_context::moe_alias_shrink_fork(bool graph_fits, bool stage_fits, size_t need, size_t cap) {
    if (graph_fits && stage_fits) {
        return false;
    }
    // The staging slots alone never cut the micro-batch (--moe stage-shrink=1: the old rule). Every pass streams every expert the cards do not hold, so
    // a pass more costs a whole upload, while the slots only hide uploads under compute: MiMo-V2.6-Flash 3-bit, 4k prompt, one x16 card, prompt tokens/s:
    // 6 slots 127 (cut to 512-token passes, 8 passes), 3 slots 128 (same), 2 slots 471 (2208, 2 passes), no slots 544 (5504, one pass). A graph gets as
    // many slots as the pool still lends next to it (llama_moe_cache_alias_fork, at least 3), and the prompt's passes are sized by the pass planner
    // (llama_moe_cache_prefill_ubatch_fork), which knows that a big pass may run without slots.
    const bool stage_shrink = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("stage-shrink"); return e && atoi(e) != 0; });
    if (graph_fits && !stage_shrink) {
        static bool said = false;
        if (!said) {
            said = true;
            LLAMA_LOG_WARN("%s: the pool lends %.0f MiB, graph + scratch + all staging slots need %.0f MiB at micro-batch %u: big passes get fewer or no slots, the micro-batch stays\n",
                    __func__, cap / 1048576.0, need / 1048576.0, cparams.n_ubatch);
        }
        return false;
    }
    // a graph that does not fit is sized in sched_reserve (fit_ub: measured graphs against each pool's room, no guessed cut); here only what is left: the alias
    // off when not even 512 tokens fit, or the staging slots with stage-shrink=1 (the old rule), which steps down by one 32-token granule
    if (graph_fits && cparams.n_ubatch > 512) {
        const uint32_t nu = cparams.n_ubatch - 32;
        LLAMA_LOG_WARN("%s: the pool lends %.0f MiB, graph + scratch + prefetch staging need %.0f MiB at micro-batch %u: micro-batch %u (stage-shrink=1)\n", __func__,
                cap / 1048576.0, need / 1048576.0, cparams.n_ubatch, nu);
        cparams.n_ubatch = nu;
        sched_need_reserve = true;
        return true;
    }
    if (!graph_fits) {
        if (draft_weights_out_fork(this) || draft_weights_leave(this)) {   // here, for both callers: a graph refused by the reserve, and one that fitted until its next measurement
            synchronize();
            apply_moe_alias();
            ub_fitted = nullptr;   // measured again in the draft's room
            // and up again to the size asked at the start: the refused sizes were refused beside the draft (MiniMax-M3.1 on 8 GB: 672-token passes with 600 MiB
            // unused after the draft had left, prompt 65 i/s against 91)
            if (g_ub_found.ctx == this && g_ub_found.asked > cparams.n_ubatch) { ub_asked_ctx = this; ub_asked = g_ub_found.asked; }
            sched_need_reserve = true;
            return true;
        }
        LLAMA_LOG_WARN("%s: the pool cannot lend the graph even at micro-batch 512: compute buffers stay separate (--moe alias=0)\n", __func__);
        llama_moe_cache_alias_drop_fork();
        moe_alias_bufs.clear();
        sched_need_reserve = true;
        return true;
    }
    LLAMA_LOG_WARN("%s: no room for the prefetch staging slots at micro-batch 512: prefetch is skipped for graphs that cannot lend them\n", __func__);
    return false;
}

// fork: --moe alias=1: the GPUs' compute graphs go into the expert pool buffers (llama_moe_cache_alias_fork lends the blocks they reach)
static std::mutex g_draft_need_mtx;
static std::map<const void *, std::map<ggml_backend_dev_t, size_t>> g_draft_decode_need;   // draft context -> card -> bytes of its graphs the area keeps
// fork: bytes at the start of each card's pool in front of the draft's graphs: the target's h_nextn rows for its MTP draft (h_nextn_front_fork)
static std::map<ggml_backend_dev_t, size_t> g_pool_front;   // guarded by g_draft_need_mtx
static std::map<ggml_backend_dev_t, size_t> g_pool_weights; // of it, the draft model's weights at the very start (draft_weights_place)
static std::vector<llama_draftw_image_fork> g_draft_w_ref;   // --moe draft-check: the bytes each card's weight area must hold (draft_weights_check)
// the draft's weights on each card, behind the target's rows (h_nextn_front_fork) and in front of the draft's graphs. While a prompt needs the room they are
// out (llama_draft_lend_fork): `img`, pinned host memory with the same bytes, brings them back before the draft's next call (draft_restore_fork)
struct draft_w_place {
    ggml_backend_buffer_t buf = nullptr;                    // the pool
    std::vector<std::pair<ggml_tensor *, size_t>> t;        // the tensors and their offsets from `at`
    size_t W = 0, at = 0, area = 0;                         // bytes, their start in the pool, the draft's whole area when they were lent
    ggml_backend_buffer_ptr img;
    bool   out = false;
};
static std::map<ggml_backend_dev_t, draft_w_place> g_draft_w;
void llama_moe_cache_refill_fork(const std::map<ggml_backend_dev_t, size_t> & freed, bool wait);   // src/llama-moecache-fork.cpp
static const void * g_pool_front_owner = nullptr;            // the target whose rows they are: cleared when it is freed (its pool goes with it)
static std::atomic<bool> g_draft_no_room{false};             // the pool held no place for a draft's weights, or none for its target beside them: they sit in host memory
static std::vector<ggml_backend_buffer_ptr> g_draft_w_host;  // that memory, for weights that left the pool (draft_weights_leave), until the draft is unloaded
// The target's smallest pass does not fit beside the draft's weights: they leave the pool for good, and the server unloads the draft before it runs
// (llama_draft_no_room_fork). MiniMax-M3.1 with its 2 GB Q8 DSpark draft on two 8 GB cards: 1363 MiB of graph at 512 tokens, 762 left beside the
// draft: the alias was dropped, the graphs went beside a pool that owns the card, and the server did not start. false: no draft's weights in the pool
size_t llama_moe_cache_draft_area_set_fork(ggml_backend_dev_t dev, size_t need, ggml_backend_buffer_t * buf);   // src/llama-moecache-fork.cpp
void llama_moe_cache_draft_fixed_fork(ggml_backend_dev_t dev, size_t bytes);
static bool draft_weights_leave(const void * owner) {
    if (g_pool_front_owner != owner) { return false; }
    bool left = false;
    for (auto & [dev, dw] : g_draft_w) {
        if (dw.W == 0) { continue; }
        if (!dw.img) {   // no copy for a prompt's lend: read back
            ggml_backend_buffer_type_t hb = ggml_backend_dev_host_buffer_type(dev);
            dw.img.reset(ggml_backend_buft_alloc_buffer(hb ? hb : ggml_backend_cpu_buffer_type(), dw.W));
            GGML_ASSERT(dw.img && "no host memory for the draft's weights");
            for (const auto & [t, off] : dw.t) { ggml_backend_tensor_get(t, (char *) ggml_backend_buffer_get_base(dw.img.get()) + off, 0, ggml_nbytes(t)); }
        }
        ggml_backend_buffer_set_usage(dw.img.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (const auto & [t, off] : dw.t) {
            t->buffer = nullptr;
            t->data   = nullptr;
            const ggml_status st = ggml_backend_tensor_alloc(dw.img.get(), t, (char *) ggml_backend_buffer_get_base(dw.img.get()) + off);
            GGML_ASSERT(st == GGML_STATUS_SUCCESS);
        }
        LLAMA_LOG_WARN("%s: the target's smallest pass does not fit beside the draft: its weights (%.1f MiB) left the pool on %s\n", __func__, dw.W / 1048576.0, ggml_backend_dev_name(dev));
        if (!dw.out) { llama_moe_cache_draft_area_set_fork(dev, dw.at, nullptr); }   // out already (draft_weights_out_fork): its part is free
        llama_moe_cache_draft_fixed_fork(dev, 0);
        { std::lock_guard<std::mutex> lk(g_draft_need_mtx); g_pool_front[dev] = dw.at; g_pool_weights.erase(dev); }
        g_draft_w_host.push_back(std::move(dw.img));
        left = true;
    }
    if (left) { g_draft_w.clear(); g_draft_w_ref.clear(); g_draft_no_room = true; }
    return left;
}
static int  g_draft_out_n   = 0;                             // the target's smallest pass did not fit beside the draft this many times (draft_weights_out_fork)
static bool g_draft_lend_ok = false;                         // a prompt pass runs no draft (common/speculative.cpp, the kept rows)
static size_t pool_front_locked(ggml_backend_dev_t dev) { auto it = g_pool_front.find(dev); return it == g_pool_front.end() ? 0 : it->second; }
static size_t pool_front_fork(ggml_backend_dev_t dev) { std::lock_guard<std::mutex> lk(g_draft_need_mtx); return pool_front_locked(dev); }

// fork: the target park places a scheduler (a new one, or one kept over a soft drop) at the offset in force, not at the worst case of a pass that splits.
// The worst case moved the pool's graph start, moe_mirror_offsets moved it back before the graph was placed: the lend epoch went up behind the build
// record and every other parked scheduler was marked stale, so each change of call size built its graph twice and captured it once (Qwen4 16k two cards
// + MTP: the 2-row rounds behind a change 20, 19, 16-27 ms against 10.3 steady; the window policy measured 26.6 ms and stopped drafting)
static bool g_alias_keep_off = false;
extern "C" GGML_API void ggml_backend_sched_set_dense_pf_fork(ggml_backend_sched_t sched, bool on);   // ggml-backend.cpp, no header edit
extern "C" GGML_API void ggml_backend_sched_land_ahead_fork(ggml_backend_sched_t sched, bool on);     // ggml-backend.cpp, no header edit
// --moe land-ahead=1: what a card reads from another one lands beside its kernels, not at the reader between them. Off: the copies slowed the experts' kernels and uploads more than
// the cards had waited (MiMo V2.6, 12450 tokens: 2505 to 2080 i/s)
static ggml_backend_sched_t sched_land_fork(ggml_backend_sched_t sched) {
    const char * e = llama_moe_get_opt("land-ahead");
    ggml_backend_sched_land_ahead_fork(sched, e && atoi(e) != 0);
    return sched;
}
// the staging ring of a scheduler: n places for expert tensors, and for the dense weights that wait in RAM at least what they need (--moe dense-prefetch, default on, 0: off)
static void sched_ring_on_fork(ggml_backend_sched_t sched, int n, bool dense) {
    const char * dp = llama_moe_get_opt("dense-prefetch");
    dense = dense && (!dp || atoi(dp) != 0);
    ggml_backend_sched_set_dense_pf_fork(sched, dense);
    ggml_backend_sched_set_prefetch_experts_slots(sched, ppx_ring_slots(n, dense));
}
// --moe dense-stream (an expert model): the dense weights that wait in RAM go to their card for an answer too, each ahead of its product
bool llama_dense_stream_fork();
bool llama_dense_stream_fork() { static const bool on = [] { const char * e = llama_moe_get_opt("dense-stream"); return e && strcmp(e, "0") != 0; }(); return on; }
// the same for the graphs of tools/mtmd (pictures, video, sound), which hold no experts
LLAMA_API void llama_media_ring_fork(ggml_backend_sched_t sched) { sched_ring_on_fork(sched, 0, true); }   // declared where it is called, no header edit
void llama_context::apply_moe_alias() {
    // prefetch overlap: --prefetch-experts-slots / --moe pf-slots; unset (-1) = the expert tensors of one layer (up, gate and down; 2 when gate and up are
    // one tensor): the next layer's uploads run while this one computes. They are only filled when expert weights are host-resident and a prompt batch computes
    // them on a GPU, so there is nothing to allocate otherwise; how many a graph gets is what its pool holds behind it (ppx_stage_slots). 0 = off
    {
        int n = cparams.prefetch_experts_slots;
        if (n < 0) {
            n = 0;
            for (const auto & l : model.layers) {
                n = std::max(n, (l.ffn_up_exps != nullptr) + (l.ffn_gate_exps != nullptr) + (l.ffn_down_exps != nullptr) + (l.ffn_gate_up_exps != nullptr));
            }
        }
        sched_ring_on_fork(sched.get(), n, model.hparams.n_expert == 0);
    }
    // a new scheduler reserves its worst case: a pass that splits (behind the dense split's copies, --moe mirror-pool) when the split may be used
    const bool keep_off = g_alias_keep_off && moe_alias_off.size() == moe_alias_bufs.size();
    if (!keep_off) { moe_alias_off.assign(moe_alias_bufs.size(), 0); }
    for (size_t i = 0; i < moe_alias_bufs.size(); ++i) {
        const auto & ab = moe_alias_bufs[i];
        const size_t off = keep_off ? moe_alias_off[i]
                                    : std::min(ab.capacity, llama_moe_cache_draft_area_fork(ab.dev, 0, nullptr) + llama_dsplit_mirror_offset_fork(model, ab.dev, true));
        moe_alias_off[i] = off;
        if (!keep_off) { llama_moe_cache_alias_offset_fork(ab.dev, off); }
        for (auto & be : backends) {
            if (ggml_backend_get_device(be.get()) == ab.dev) {
                ggml_backend_sched_set_external_buffer(sched.get(), be.get(), ab.buf, off, ab.capacity - off);
            }
        }
    }
    // a draft (no expert cache of its own, the target's pool on its cards): a new scheduler places its graphs in the area it has (draft_area_fork sizes it)
    if (cparams.ctx_other && !cparams.moe_cache) {
        for (auto & be : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(be.get());
            ggml_backend_buffer_t buf = nullptr;
            const size_t c = ggml_backend_dev_is_gpu(dev) ? llama_moe_cache_draft_area_fork(dev, 0, &buf) : 0;
            const size_t f = pool_front_fork(dev);   // the target's h_nextn rows hold the area's start
            if (c > f && buf) { ggml_backend_sched_set_external_buffer(sched.get(), be.get(), buf, f, c - f); }
        }
    }
}

// fork: the largest call a draft makes while answering, registered by the speculative layer before the draft's context is made (common/speculative.cpp):
// MTP the catch-up after a verify (n_max + 1 rows, a draft step is 1 row), a block draft its block, the DSV4 prompt ring its window and a block
static std::mutex g_draft_shape_mtx;
static std::map<const llama_model *, std::pair<uint32_t, uint32_t>> g_draft_shape;   // model -> (tokens, outputs)
void llama_draft_shape_forget_fork(const llama_model * model);   // a freed model (llama-model.cpp)
void llama_draft_shape_forget_fork(const llama_model * model) { std::lock_guard<std::mutex> lk(g_draft_shape_mtx); g_draft_shape.erase(model); }
// fork: the outputs a sequence may ask of one call of this context (a draft's verify call of depth + 1 tokens has to stay within, common/speculative.cpp)
LLAMA_API uint32_t llama_n_outputs_max_per_seq_fork(const llama_context * ctx) {
    return ctx ? ctx->get_cparams().n_outputs_max_per_seq : 0;
}

LLAMA_API void llama_draft_decode_shape_fork(const llama_model * model, uint32_t n_tok, uint32_t n_out) {
    std::lock_guard<std::mutex> lk(g_draft_shape_mtx);
    g_draft_shape[model] = { n_tok, n_out };
}
size_t llama_moe_cache_draft_area_set_fork(ggml_backend_dev_t dev, size_t need, ggml_backend_buffer_t * buf);   // src/llama-moecache-fork.cpp (no header edit)
void llama_moe_cache_draft_fixed_fork(ggml_backend_dev_t dev, size_t bytes);   // src/llama-moecache-fork.cpp (no header edit)

// fork: a draft's graphs get an area at the start of the target's pool on each card (llama_moe_cache_draft_area_fork), a static range taken from the
// left of the pool (the same memory that worked outside the pool, through the pool's allocator so it can be reclaimed). Only its decode
// calls are set aside here (a few MiB: "unless its small enough to not bother"); a bigger graph (the prompt catch-up of a long batch) grows the area when it
// runs (process_ubatch) and the area shrinks back to the decode calls when the answer starts (llama_draft_area_shrink_fork). Sized at its prompt micro-batch
// it took 349 MiB on CUDA0 (one card) and 1265 MiB on CUDA1 (two cards) for Qwen3.8's MTP draft. Returns n_tokens (the micro-batch is not cut).
uint32_t llama_context::draft_area_fork(uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx) {
    uint32_t dt = n_seqs, dout = n_seqs;
    {
        std::lock_guard<std::mutex> lk(g_draft_shape_mtx);
        if (auto it = g_draft_shape.find(&model); it != g_draft_shape.end()) { dt = it->second.first; dout = it->second.second; }
    }
    dt   = std::max(n_seqs, std::min(dt, n_tokens));
    dout = std::max<uint32_t>(1, std::min({ dout, dt, n_outputs }));
    std::vector<size_t> tg(backend_ptrs.size(), 0);
    const auto measure = [&](uint32_t n_tok, uint32_t n_out, std::vector<size_t> & need) {   // the graph and its CUDA scratch (the reserve's splits are still in the scheduler)
        std::vector<size_t> g(backend_ptrs.size(), 0);
        graph_reserve(n_tok, n_seqs, n_out, mctx, true, g.data());
        for (size_t bi = 0; bi < backend_ptrs.size(); ++bi) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[bi]);
            if (ggml_backend_dev_is_gpu(dev)) { need[bi] = poolx_draft_need(need[bi], g[bi], llama_moe_cache_graph_scratch_fork(sched.get(), dev)); }
        }
    };
    for (uint32_t t = n_seqs; t <= dt; t += n_seqs) { measure(t, std::min(dout, t), tg); }   // the decode calls of every size: what the area holds from the start
    // --moe draft-area=P: the area holds P% of the draft's largest graph from the start, a prompt catch-up pass of a full micro-batch
    // (one output). 0 (default): its decode calls only, grown while a bigger graph runs and shrunk back when the answer starts; 100: it never grows or shrinks
    // (the first version). Held for the answer it kept 1.06 GiB (NemoChonk Nano) and 1.6 GiB (Flash, one card) from the experts for decode calls of 5 MiB
    const uint32_t pct = llama_live_opt([]() -> uint32_t { const char * o = llama_moe_get_opt("draft-area"); return o ? (uint32_t) std::min(100, std::max(0, atoi(o))) : 0u; });
    std::vector<size_t> tm(backend_ptrs.size(), 0);
    if (pct > 0 && n_tokens > dt) { measure(n_tokens, 1, tm); }
    cparams.ctx_other->synchronize();   // the area's blocks are taken from the target's pool: its graphs are done with them
    std::lock_guard<std::mutex> lk(g_draft_need_mtx);
    auto & need = g_draft_decode_need[this];
    for (size_t bi = 0; bi < backend_ptrs.size(); ++bi) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[bi]);
        if (!ggml_backend_dev_is_gpu(dev)) { continue; }
        need[dev] = std::max(tg[bi], tm[bi] / 100 * pct);
        const size_t f = pool_front_locked(dev);   // the target's h_nextn rows hold the area's start
        ggml_backend_buffer_t buf = nullptr;
        size_t c = llama_moe_cache_draft_area_fork(dev, f + need[dev], &buf);
        if (c <= f && need[dev] > tg[bi]) {
            // the catch-up pass held from the start does not fit (Qwen4 own-head MTP at the 8 GB laptop's 6.9 GiB: 2827 MiB of a 4592 MiB lend): the decode calls only,
            // the area grows while a bigger graph runs (draft_area_grow_fork). Refused outright, the draft's 2.9 MiB decode graph found a 0.5 MiB area and the load aborted
            need[dev] = tg[bi];
            buf = nullptr;
            c = llama_moe_cache_draft_area_fork(dev, f + need[dev], &buf);
        }
        if (c > f && buf) { ggml_backend_sched_set_external_buffer(sched.get(), backend_ptrs[bi], buf, f, c - f); }
        LLAMA_LOG_WARN("%s: draft area on %s: %.1f MiB for its graphs (decode calls %.1f MiB at %u tokens, a catch-up pass %.1f MiB at %u tokens, %u%% of it held), "
                       "behind %.1f MiB of the target's h_nextn rows; a bigger graph grows it while it runs\n", __func__, ggml_backend_dev_name(dev),
                       (c > f ? c - f : 0) / 1048576.0, tg[bi] / 1048576.0, dt, tm[bi] / 1048576.0, n_tokens, pct, f / 1048576.0);
    }
    return n_tokens;
}

// fork: the pool refused a draft pass: the share of it that fits (0: none refused, or not known). decode takes the call back and runs it in smaller passes
static std::atomic<double> g_draft_refused { 0.0 };
size_t llama_moe_cache_draft_most_fork(ggml_backend_dev_t dev);   // src/llama-moecache-fork.cpp
// fork: a draft graph that does not fit its area takes a bigger one (exactly its size on each card), placed again by the caller. false: no area to grow
bool llama_context::draft_area_grow_fork(ggml_cgraph * gf) {
    if (!cparams.ctx_other || cparams.moe_cache || llama_moe_cache_alias_buffers_fork().empty()) { return false; }
    const int64_t t0 = ggml_time_us();
    std::vector<size_t> sz(backend_ptrs.size(), 0);
    ggml_backend_sched_reserve_size(sched.get(), gf, sz.data());
    cparams.ctx_other->synchronize();
    const int64_t t1 = ggml_time_us();
    bool grew = false;
    for (size_t bi = 0; bi < backend_ptrs.size(); ++bi) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[bi]);
        if (!ggml_backend_dev_is_gpu(dev) || sz[bi] == 0) { continue; }
        // in larger steps: at least twice the area it has, so a prompt whose passes keep growing moves the pool's layout (the target's
        // graph start, the dense split's copies, the KV zone behind them) a few times, not at every pass; the pool refuses more than half of what it lends
        const size_t f   = pool_front_fork(dev);   // the target's h_nextn rows hold the area's start
        const size_t all = llama_moe_cache_draft_area_fork(dev, 0, nullptr);
        const size_t cur = all > f ? all - f : 0;
        ggml_backend_buffer_t buf = nullptr;
        const size_t want = poolx_draft_need(0, sz[bi], llama_moe_cache_graph_scratch_fork(sched.get(), dev));   // its scratch too, when the pool can hold both
        size_t c = llama_moe_cache_draft_area_set_fork(dev, f + std::max(want, 2 * cur), &buf);
        if (c < f + want) { c = llama_moe_cache_draft_area_set_fork(dev, f + want, &buf); }
        if (c < f + sz[bi]) { c = llama_moe_cache_draft_area_set_fork(dev, f + sz[bi], &buf); }
        c = c > f ? c - f : 0;
        if (c >= sz[bi] && buf) {
            ggml_backend_sched_set_external_buffer(sched.get(), backend_ptrs[bi], buf, f, c);
            grew = true;
        } else {
            g_draft_refused = poolx_draft_share(llama_moe_cache_draft_most_fork(dev), f, want);
        }
        // the cost of a resize: measure + wait for the target, then the pool's move
        // (its own line names the experts evicted and the KV rows moved)
        LLAMA_LOG_WARN("%s: draft area on %s %.1f -> %.1f MiB for a graph of %.1f MiB: %.2f ms (measure and wait %.2f ms)\n", __func__, ggml_backend_dev_name(dev),
                       cur / 1048576.0, c / 1048576.0, sz[bi] / 1048576.0, (ggml_time_us() - t0) / 1e3, (t1 - t0) / 1e3);
    }
    return grew;
}

// fork: the --mmproj file's graphs run in the pool. A picture or a sound is encoded between the target's calls: the area at the pool's start
// grows to what this input's graph and its CUDA scratch need, the experts leave those blocks, and after the encode the area is what it was (a draft's, or none).
// Before: the worst case of every input and the weights were kept free beside the pool for the whole run
size_t llama_moe_cache_draft_span_fork(ggml_backend_dev_t dev);                                               // src/llama-moecache-fork.cpp (no header edit)
size_t llama_moe_cache_media_area_fork(ggml_backend_dev_t dev, size_t need, ggml_backend_buffer_t * buf);
size_t llama_moe_cache_draft_scratch_fork(ggml_backend_sched_t sched, ggml_backend_dev_t dev, size_t f, size_t area, bool lend);
void   llama_moe_cache_draft_scratch_done_fork(ggml_backend_dev_t dev);
size_t llama_moe_cache_ring_fork(ggml_backend_sched_t sched, ggml_backend_dev_t dev, size_t at, size_t cap, bool say);
LLAMA_API size_t llama_layer_pool_front_fork(ggml_backend_dev_t dev);
LLAMA_API bool llama_media_pool_fork(ggml_backend_dev_t dev) { return dev && llama_moe_cache_draft_span_fork(dev) > 0; }
// the same before the pool is laid out: the vision or sound file loads after the target's context and before its first pass, which starts the pool. Asked for the
// pool alone, it always got "none": its weights and its worst-case graph went to the card beside the pool
static bool pre_pool_alias_fork(int moe_predict);   // below
LLAMA_API bool llama_media_pool_due_fork(ggml_backend_dev_t dev) {
    if (!dev || !ggml_backend_dev_is_gpu(dev)) { return false; }
    if (llama_media_pool_fork(dev)) { return true; }
    std::lock_guard<std::mutex> lk(g_live_ctx_mtx);
    return std::any_of(g_live_ctx.begin(), g_live_ctx.end(), [&](llama_context * o) {
        const llama_cparams & cp = o->get_cparams();
        return cp.moe_cache && !cp.moe_cache_started && pre_pool_alias_fork(cp.moe_predict);
    });
}
// places sched's next graph (measured: `bytes`) in the pool; *was: the area to give back to. false: the pool has no room for it
LLAMA_API bool llama_media_lend_fork(ggml_backend_sched_t sched, ggml_backend_t backend, size_t bytes, size_t * was) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    {
        std::lock_guard<std::mutex> lk(g_live_ctx_mtx);
        for (llama_context * o : g_live_ctx) { o->synchronize(); }   // their graphs are done with the blocks
    }
    const size_t f    = pool_front_fork(dev);
    const size_t need = f + poolx_draft_need(0, bytes, llama_moe_cache_graph_scratch_fork(sched, dev));
    const size_t end  = GGML_PAD(need, (size_t) 256), ring = llama_moe_cache_ring_fork(sched, dev, end, std::max(llama_moe_cache_draft_span_fork(dev), llama_layer_pool_front_fork(dev)), false);   // weights that wait in RAM go ahead of their matmul
    ggml_backend_sched_set_prefetch_region_dev(sched, dev, nullptr, 0, 0, true);
    *was = llama_moe_cache_draft_area_fork(dev, 0, nullptr);
    ggml_backend_buffer_t buf = nullptr;
    size_t c = ring > 0 ? llama_moe_cache_media_area_fork(dev, end + ring, &buf) : 0;
    if (c < end + ring || !buf) { c = llama_moe_cache_media_area_fork(dev, need, &buf); }
    if (c < need || !buf) {
        ggml_backend_sched_set_external_buffer(sched, backend, nullptr, 0, 0);
        return false;
    }
    ggml_backend_sched_set_external_buffer(sched, backend, buf, f, c - f);
    return true;
}
// the graph is placed: its CUDA scratch goes behind it, and the ring for the weights it sends behind that
LLAMA_API void llama_media_scratch_fork(ggml_backend_sched_t sched, ggml_backend_dev_t dev) {
    ggml_backend_buffer_t buf = nullptr;
    const size_t f = pool_front_fork(dev), c = llama_moe_cache_draft_area_fork(dev, 0, &buf);
    const size_t end = GGML_PAD(f + llama_moe_cache_draft_scratch_fork(sched, dev, f, 0, false), (size_t) 256);
    (void) llama_moe_cache_draft_scratch_fork(sched, dev, f, c > f ? c - f : 0, true);
    const size_t ring = llama_moe_cache_ring_fork(sched, dev, end, c, true);
    if (ring > 0) { ggml_backend_sched_set_prefetch_region_dev(sched, dev, buf, end, ring, true); }
}
LLAMA_API void llama_media_return_fork(ggml_backend_sched_t sched, ggml_backend_dev_t dev, size_t was) {
    ggml_backend_sched_set_prefetch_region_dev(sched, dev, nullptr, 0, 0, true);
    llama_moe_cache_draft_scratch_done_fork(dev);
    if (was != SIZE_MAX) { llama_moe_cache_draft_area_set_fork(dev, was, nullptr); }   // SIZE_MAX: the next frame of the same sound takes the room again, llama_media_drop_fork gives it back
}
// fork: weights that several encodes in a row read (the image model over the steps of a picture) take `bytes` at the front of the pool, from *at in *buf. The graphs lent above
// go behind them, as behind a draft's weights, until llama_media_drop_fork gives the place back. was: the front and the area to give back to. false: no room
LLAMA_API bool llama_media_hold_fork(ggml_backend_dev_t dev, size_t bytes, ggml_backend_buffer_t * buf, size_t * at, size_t was[2]) {
    {
        std::lock_guard<std::mutex> lk(g_live_ctx_mtx);
        for (llama_context * o : g_live_ctx) { o->synchronize(); }   // their graphs are done with the blocks
    }
    was[0] = pool_front_fork(dev);
    was[1] = llama_moe_cache_draft_area_fork(dev, 0, nullptr);
    *at = GGML_PAD(was[0], (size_t) 4096);
    const size_t need = *at + GGML_PAD(bytes, (size_t) 4096);
    *buf = nullptr;
    if (llama_moe_cache_media_area_fork(dev, need, buf) < need || !*buf) { return false; }
    std::lock_guard<std::mutex> lk(g_draft_need_mtx);
    g_pool_front[dev] = need;
    return true;
}
LLAMA_API void llama_media_drop_fork(ggml_backend_dev_t dev, const size_t was[2]) {
    {
        std::lock_guard<std::mutex> lk(g_draft_need_mtx);
        if (was[0] > 0) { g_pool_front[dev] = was[0]; } else { g_pool_front.erase(dev); }
    }
    llama_moe_cache_draft_area_set_fork(dev, was[1], nullptr);
}

// fork: the answer starts: the draft's area goes back to its decode calls on every card (the prompt catch-up's growth is given back to the experts)
LLAMA_API void llama_draft_area_shrink_fork(llama_context * ctx) {
    if (ctx) { ctx->draft_area_shrink_fork(); }
}
void llama_context::draft_area_shrink_fork() {
    std::map<ggml_backend_dev_t, size_t> need;
    {
        std::lock_guard<std::mutex> lk(g_draft_need_mtx);
        auto it = g_draft_decode_need.find(this);
        if (it == g_draft_decode_need.end()) { return; }
        need = it->second;
    }
    const int64_t t0 = ggml_time_us();
    synchronize();
    if (cparams.ctx_other) { cparams.ctx_other->synchronize(); }
    const int64_t t1 = ggml_time_us();
    for (size_t bi = 0; bi < backend_ptrs.size(); ++bi) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[bi]);
        auto it = need.find(dev);
        if (it == need.end()) { continue; }
        const size_t f   = pool_front_fork(dev);   // the target's h_nextn rows hold the area's start
        const size_t all = llama_moe_cache_draft_area_fork(dev, 0, nullptr);
        const size_t cur = all > f ? all - f : 0;
        if (cur <= it->second) { continue; }
        ggml_backend_buffer_t buf = nullptr;
        size_t c = llama_moe_cache_draft_area_set_fork(dev, f + it->second, &buf);
        c = c > f ? c - f : 0;
        if (c > 0 && buf) { ggml_backend_sched_set_external_buffer(sched.get(), backend_ptrs[bi], buf, f, c); }
        LLAMA_LOG_WARN("%s: draft area on %s %.1f -> %.1f MiB when the answer starts: %.2f ms (wait %.2f ms)\n", __func__, ggml_backend_dev_name(dev),
                       cur / 1048576.0, c / 1048576.0, (ggml_time_us() - t0) / 1e3, (t1 - t0) / 1e3);
    }
    gf_res_prev_active = nullptr;
}

// fork: the draft is gone for good (the server unloaded it: it did not pay). The target stops making the rows a draft reads, and the start of each card's pool
// (the draft's weights, those rows, its graphs) goes back to the experts: the blocks return at the next release and the refill at the next answer's start fills
// them with the hottest experts not cached. Call it after the draft's context and model are freed: nothing may read or write that range any more
double llama_moe_cache_draft_price_ms_fork(size_t * bytes);   // src/llama-moecache-fork.cpp (no header edit)
LLAMA_API double llama_draft_price_ms_fork(size_t * bytes) { return llama_moe_cache_draft_price_ms_fork(bytes); }
LLAMA_API void llama_draft_unload_fork(llama_context * ctx) {
    if (ctx) { ctx->draft_unload_fork(); }
}
static uint32_t ub_without_draft_fork(const llama_context * tgt);   // below
void llama_context::draft_unload_fork() {
    synchronize();
    g_draft_w_ref.clear();
    g_draft_w_host.clear();
    {
        std::lock_guard<std::mutex> lk(g_live_ctx_mtx);
        for (llama_context * o : g_live_ctx) { GGML_ASSERT(!(o != this && o->get_cparams().ctx_other == this) && "the draft's context must be freed before its pool area"); }
    }
    set_embeddings_nextn(false, false);   // the rows' tensor goes with it: no graph writes the pool's start
    h_nextn_tail_state_fork().R = 0;
    if (cparams.embeddings_layer_inp_dev) { set_embeddings_layer_inp_dev(false); }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) { if (cparams.embeddings_layer_inp[il]) { set_embeddings_layer_inp(il, false); } }
    set_embeddings_layer_inp_last(0);
    set_embeddings_layer_inp_attn(false);
    size_t freed = 0;
    std::map<ggml_backend_dev_t, size_t> back;
    for (const auto & ab : moe_alias_bufs) {
        back[ab.dev] = llama_moe_cache_draft_area_fork(ab.dev, 0, nullptr);
        freed += back[ab.dev];
        llama_moe_cache_draft_fixed_fork(ab.dev, 0);
        llama_moe_cache_draft_area_set_fork(ab.dev, 0, nullptr);
    }
    {
        std::lock_guard<std::mutex> lk(g_draft_need_mtx);
        if (g_pool_front_owner == this) { g_pool_front.clear(); g_pool_weights.clear(); g_draft_w.clear(); g_pool_front_owner = nullptr; }
    }
    tgt_park_drop(this, false);   // graphs built with the draft's rows, placed behind its area
    for (auto & res : gf_res_prev) { if (res) { res->reset(); } }
    gf_res_prev_active = nullptr;
    g_ub_beside = 0;
    LLAMA_LOG_WARN("%s: the draft left the pool: %.1f MiB go back to the experts\n", __func__, freed / 1048576.0);
    llama_moe_cache_refill_fork(back, true);
    if (const uint32_t up = ub_without_draft_fork(this)) {
        LLAMA_LOG_WARN("%s: micro-batch %u -> %u tokens in the draft's room\n", __func__, cparams.n_ubatch, up);
        cparams.n_ubatch = up;
    }
    // the target's graphs lost the draft's rows: planned again here, not in the next request. MiMo V2.6 Flash: 359 ms between request 1's start and its
    // prompt pass, 938 -> 843 i/s, after the start check had dropped the draft
    if (sched_need_reserve) { sched_reserve(); }
}

// fork: the target sizes its pool: this draft's compute buffers go back to the card first (the pool takes that memory; draft_area_fork lends it back)
void llama_context::pool_release_fork() {
    synchronize();
    draft_park_drop(this, false); tgt_park_drop(this, false);
    for (auto & be : backends) {
        if (ggml_backend_dev_is_gpu(ggml_backend_get_device(be.get()))) {
            ggml_backend_sched_set_external_buffer(sched.get(), be.get(), nullptr, 0, 0);
        }
    }
    gf_res_prev_active = nullptr;
    sched_need_reserve = true;
}

// --moe mirror-pool, before a graph is placed: a pass that splits goes behind the dense split's copies in each card's pool, any other graph to the start
// of the pool (over the copies, which are then gone). A change only costs the allocator a new placement plan of that graph, nothing is allocated or freed.
void llama_context::moe_mirror_offsets() {
    for (size_t i = 0; i < moe_alias_bufs.size() && i < moe_alias_off.size(); ++i) {
        const auto & ab = moe_alias_bufs[i];
        const size_t ds  = llama_dsplit_mirror_offset_fork(model, ab.dev, false);
        const size_t off = std::min(ab.capacity, llama_moe_cache_draft_area_fork(ab.dev, 0, nullptr) + ds);   // behind the draft's area
        if (ds == 0) {
            llama_dsplit_mirror_invalidate_fork(model, ab.dev);
        }
        if (off == moe_alias_off[i]) {
            continue;
        }
        moe_alias_off[i] = off;
        tgt_park_drop(this, false, true);   // the parked schedulers sit at the old offset: placed again when they come back
        llama_moe_cache_alias_offset_fork(ab.dev, off);
        for (auto & be : backends) {
            if (ggml_backend_get_device(be.get()) == ab.dev) {
                ggml_backend_sched_set_external_buffer(sched.get(), be.get(), ab.buf, off, ab.capacity - off);
            }
        }
    }
}

void llama_moe_cache_ledger_fork(ggml_backend_dev_t dev, const char * kind, const void * ptr, size_t bytes, const char * who);   // llama-moecache-fork.cpp (no header edit)
extern "C" uint64_t ggml_cuda_xstage_pin_us_fork(void);   // ggml-backend.cpp (no header edit): staging-block pin time so far, never reset

// --moe mirror-pool, after the pool lent this graph its blocks: copies that the region lost since they were last filled are copied in again from the cards
// that hold the originals (card to card). The graph runs only after this on the receiving card's stream. Every card's copies are issued before anything waits:
// a copy runs on its source card's stream, so the cards fill each other at once, both directions of a link in use (one card after the other
// with a wait after each, GLM-5.3-Flash took 848 + 750 ms per request on x16 + x4).
void llama_context::moe_mirror_fill() {
    const int64_t t0 = ggml_time_us();
    const uint64_t pin0 = ggml_cuda_xstage_pin_us_fork();
    std::string txt;
    size_t total = 0;
    for (size_t i = 0; i < moe_alias_bufs.size(); ++i) {
        const auto & ab = moe_alias_bufs[i];
        // a pass that does not split has its graph at the start of the pool, where the copies are: filling them now would overwrite that graph's tensors
        if (i < moe_alias_off.size() && moe_alias_off[i] <= llama_moe_cache_draft_area_fork(ab.dev, 0, nullptr)) {
            continue;
        }
        auto todo = llama_dsplit_mirror_take_upload_fork(model, ab.dev);
        if (todo.empty()) {
            continue;
        }
        // largest first: the first big copies grow the staging ring's slots to the largest size once, every later copy fits a block already pinned
        // (smallest-first grew each slot 2 -> 34 -> 52 -> 68 MiB, ~30 pins of 0.45 s each beside rampool's locked memory: 7.7 s of an 8.9 s fill)
        std::sort(todo.begin(), todo.end(), [](const auto & a, const auto & b) { return ggml_nbytes(a.first) > ggml_nbytes(b.first); });
        ggml_backend_t bd = nullptr;
        for (auto & be : backends) {
            if (ggml_backend_get_device(be.get()) == ab.dev) { bd = be.get(); }
        }
        size_t bytes = 0;
        for (const auto & pr : todo) {
            ggml_backend_dev_t ds = pr.first->buffer ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(pr.first->buffer)) : nullptr;
            ggml_backend_t bs = nullptr;
            for (auto & be : backends) {
                if (ggml_backend_get_device(be.get()) == ds) { bs = be.get(); }
            }
            llama_moe_cache_ledger_fork(ab.dev, "mirror", pr.second->data, ggml_nbytes(pr.second), pr.second->name);   // --moe ledger=1
            if (bs != nullptr && bd != nullptr) {
                ggml_backend_tensor_copy_async(bs, bd, pr.first, pr.second);
            } else {
                ggml_backend_tensor_copy(pr.first, pr.second);
            }
            // the copy sits in pool blocks that held experts until now: the row padding behind a quantized copy holds their bytes, and the matmuls read
            // past the last row there (a WEIGHTS buffer is not cleared at use): zeros behind it (see ggml_backend_tensor_zero_tail_fork)
            if (bd != nullptr && ggml_is_quantized(pr.second->type)) {
                ggml_backend_tensor_zero_tail_fork(bd, pr.second);
            }
            // the card's link traffic of this prompt's first pass (the split pass report: from host memory, or from the card that holds the weight)
            ggml_backend_sched_link_add_fork(ab.dev, ds && ggml_backend_dev_is_gpu(ds) ? ds : nullptr, ggml_nbytes(pr.first));
            bytes += ggml_nbytes(pr.first);
        }
        txt += format("%s%.1f MiB on %s", txt.empty() ? "" : ", ", bytes / 1048576.0, ggml_backend_dev_name(ab.dev));
        total += bytes;
    }
    if (total == 0) {
        return;
    }
    ggml_backend_sched_synchronize(sched.get());
    for (auto & be : backends) {
        ggml_backend_synchronize(be.get());
    }
    const double ms = (ggml_time_us() - t0) / 1e3, pin_ms = (ggml_cuda_xstage_pin_us_fork() - pin0) / 1e3;
    LLAMA_LOG_WARN("%s: dense split: copies filled at once: %s in %.0f ms (%.0f ms of it staging-block pins, once per process; pool blocks lent to this prompt)\n",
            __func__, txt.c_str(), ms, pin_ms);
    // the split's per-prompt cost, kept apart from the pass's time (dsf): the wall and the pins go as measured, the planner defines what each sample takes
    // out (one place: llama_dsplit_note_fill_fork; rampool7: 8904 ms learned with the pins inside, 1.3 s real)
    llama_dsplit_note_fill_fork(ms, pin_ms);
}

void llama_context::sched_new(const sched_params & params) {
    draft_park_drop(this, false); tgt_park_drop(this, false);   // the graphs parked beside it were placed for the old one
    // fork: the same shape keeps the scheduler and its compute buffers (src/llama-schedreuse-fork.h): a new one freed and pinned the host buffer again
    if (sched_reusable(sched != nullptr, sched_params_cur.parallel, params.parallel, sched_params_cur.op_offload, params.op_offload)) {
        ggml_backend_sched_reset(sched.get());
        sched_params_cur.max_nodes = std::max(sched_params_cur.max_nodes, params.max_nodes);
        return;
    }
    if (sched) {   // fork: why a scheduler is built again (its compute buffers go and come back): tells whether growing it in place would pay
        LLAMA_LOG_WARN("%s: new scheduler: pipeline copies %d -> %d, op offload %d -> %d, graph nodes %zu -> %zu\n", __func__, (int) sched_params_cur.parallel,
                (int) params.parallel, (int) sched_params_cur.op_offload, (int) params.op_offload, (size_t) sched_params_cur.max_nodes, (size_t) params.max_nodes);
    }
    // a draft context becomes a child of its parent when its first scheduler is created
    llama_context * parent = sched == nullptr ? sched_shared_parent() : nullptr;

    // the children allocate their graphs in the compute buffers of this scheduler, and a child in the ones of its parent:
    // neither is replaced (only a pipeline parallelism fallback replaces a scheduler, and both run without it)
    GGML_ASSERT(!sched || (ctx_children.empty() && !sched_child));

    ggml_backend_sched_t sched_next = parent != nullptr
        ? ggml_backend_sched_new_child(parent->sched.get(),
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload)
        : ggml_backend_sched_new(
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload);

    sched.reset(sched_land_fork(sched_next));

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    if (parent != nullptr) {
        sched_child = true;

        LLAMA_LOG_INFO("%s: sharing the compute buffers of the parent context\n", __func__);

        // the first reservation can grow the shared compute buffers
        sched_sync_family();
    }

    sched_params_cur = params;
}

// qkv-ram-fallback: the tier a request of n_tokens (prompt + answer) needs, and the rebuild when it differs from the cache's. Returns the tier (KVX_* of llama-kvtier-fork.h),
// -1 when no enabled tier holds it (note says why), -2 when the pool does not exist yet (the first decode starts it: this request runs as the cache is). Bit 8 is set when the cache was
// rebuilt (the caller drops what it knew of the old one).
int32_t llama_context::kv_fit_select(uint32_t n_tokens, int32_t min_tier, char * note, size_t note_size) {
    if (min_tier >= 0) { g_request_tokens_fork = n_tokens; }   // the server asks at a request's start, with its whole size (--moe attn-split=2, decode)
    bool llama_dsplit_state_get_fork(const char * what, std::string & v);   // llama-dsplit-fork.cpp: this model's, cards' and build's state section
    void llama_dsplit_state_set_fork(const char * what, const std::string & v);
    // --moe kv-keep-experts correction: the request before this one ran with the KV type now in place; its measured prompt and answer us per token go to its size bucket
    static struct { bool on = false; int bucket = 0; int64_t tp = 0, te = 0; int32_t np = 0, ne = 0; } kvm;
    static kvx_ring ring;   // the last 10 requests' prompt tokens computed and answer tokens decoded (the server's prompt_n and predicted_n)
    const auto meas_key = [](int b, int ty) { return format("kvkeep.b%d.%s", b, ty == 0 ? "f16" : "q8_0"); };
    if (min_tier >= 0) {
        const int32_t dp = n_p_eval - kvm.np, de = n_eval - kvm.ne;
        if (kvm.on && dp >= 0 && de >= 0 && dp + de > 0) { kvx_ring_add(ring, (double) dp, (double) de); }
        if (kvm.on && (kv_tier == 0 || kv_tier == 1) && dp >= 0 && de >= 0 && dp + de > 0) {
            std::string v;
            kvx_meas m;
            if (llama_dsplit_state_get_fork(meas_key(kvm.bucket, kv_tier).c_str(), v) && sscanf(v.c_str(), "%lf %lf %d", &m.pp, &m.dec, &m.n) != 3) { m = kvx_meas(); }
            m = kvx_meas_add(m, dp > 0 ? (double) (t_p_eval_us - kvm.tp) / dp : 0.0, de > 0 ? (double) (t_eval_us - kvm.te) / de : 0.0);
            llama_dsplit_state_set_fork(meas_key(kvm.bucket, kv_tier).c_str(), format("%.1f %.1f %d", m.pp, m.dec, m.n));
        }
        kvm.on = true; kvm.bucket = kvx_bucket(n_tokens); kvm.tp = t_p_eval_us; kvm.te = t_eval_us; kvm.np = n_p_eval; kvm.ne = n_eval;
    }
    auto say = [&](const char * fmt, auto... args) { if (note && note_size) { snprintf(note, note_size, fmt, args...); } };
    const llama_kv_fit_caps cp = llama_moe_cache_kv_fit_caps_fork();
    if (!cp.valid) { return -2; }
    const char * lst = llama_moe_get_opt("kv-fallback");
    std::string list = lst ? lst : KVX_DEFAULT;
    std::vector<std::string> unknown;
    std::vector<int> allowed = kvx_allowed(list, &unknown);
    kvx_prefer pref;   // --prefer / --moe prefer= (validated at parse; unset: the workload ring decides)
    { const char * e = llama_moe_get_opt("prefer"); if (e) { kvx_prefer_parse(e, pref); } }
    allowed = kvx_prefer_allowed(pref, allowed);
    if (model.arch == LLM_ARCH_ERNIE5_5) { allowed = { 0 }; }   // fork: its MLA layers read K unquantized (src/models/ernie5-5.cpp): f16 only, the passes shrink instead
    {   // fork: a tier whose K-V pair the CUDA build has no flash-attention kernel for would run attention on the CPU: left out (the default list never names one)
        std::vector<int> unbuilt;
        allowed = kvx_drop_unbuilt(allowed, llama_fork_fa_quants(), &unbuilt);
        static bool warned_unbuilt = false;
        if (!unbuilt.empty() && !warned_unbuilt) {
            warned_unbuilt = true;
            std::string w; for (int t : unbuilt) { w += (w.empty() ? "" : ", ") + std::string(KVX_WORD[t]); }
            LLAMA_LOG_WARN("%s: --moe kv-fallback=%s: tier %s left out: this build has no flash-attention kernel for its K-V pair (GGML_CUDA_FA_QUANTS=%s)\n", __func__, list.c_str(), w.c_str(), llama_fork_fa_quants().c_str());
        }
    }
    static bool warned_list = false;
    if (!unknown.empty() && !warned_list) {   // once: the words that are no tier (k8v8, k4v4, ram, or none) are left out
        warned_list = true;
        std::string w; for (auto & u : unknown) { w += (w.empty() ? "'" : ", '") + u + "'"; }
        LLAMA_LOG_WARN("%s: --moe kv-fallback=%s: not a tier: %s (tiers are f16, k8v8, k8v4, k8tq, k4v4, tq, ram; none = f16 only)\n", __func__, list.c_str(), w.c_str());
    }   // the listed tiers, cheapest first: f16, q8_0, q4_0 in place in the pool, then whole layers' KV in host memory (llama-kvtier-fork.h)
    // the cheapest listed tier that holds the request with the experts at their floor (one layer per size class kept: f16, then q8_0 and q4_0 in place, RAM last).
    // The zone grows with the cells, so there is no start size to fill first (the zone-first rule went with the growth steps)....
    // beside a prompt pass that costs no time, where its size is known (llama_moe_cache_pp_even_pass_fork): the quant tiers come before the passes shrink
    // q8_0 from the start (kvx_start_tier): a request's start never picks a tier below the start tier (decode-time calls go above the cache's own anyway)
    if (min_tier >= 0) {
        const int32_t st = llama_moe_cache_kv_start_tier_fork();
        const int32_t sa = st > 0 ? kvx_start_allowed(st, allowed) : st;     // a start tier off the kv-fallback list: the nearest listed one by rank
        static bool warned_start = false;
        if (sa != st && !warned_start) {
            warned_start = true;
            LLAMA_LOG_WARN("%s: KV start tier %s is not in --moe kv-fallback=%s: starting at %s, the nearest listed tier\n", __func__, KVX_WORD[st], list.c_str(), sa >= 0 ? KVX_WORD[sa] : "(none)");
        }
        if (sa > 0) { min_tier = kvx_rank(sa) > kvx_rank(min_tier) ? sa : min_tier; }   // by rank, not id (llama-kvtier-fork.h)
        bool llama_moe_cache_dense_q8_pays_fork(uint32_t n_tokens);   // llama-moecache-fork.cpp (no header edit)
        if (kvx_rank(min_tier) < kvx_rank(KVX_K8V8) && !llama_moe_get_opt("kv-start") && std::find(allowed.begin(), allowed.end(), (int) KVX_K8V8) != allowed.end() &&
            llama_moe_cache_dense_q8_pays_fork(n_tokens)) { min_tier = KVX_K8V8; }
    }
    const uint32_t n_pass = llama_moe_cache_pp_even_pass_fork(n_tokens);
    const llama_kv_fit_caps cw = n_pass > 64 ? llama_moe_cache_kv_fit_caps_fork((int32_t) n_pass) : cp;
    const auto caps_at = [](size_t p) { return llama_moe_cache_kv_fit_caps_fork((int32_t) p); };
    int tier = n_pass > 64 && cw.valid ? kvx_select_pass_fewest(cw, cp, allowed, kv_tier, min_tier, n_tokens, std::min<size_t>(n_tokens, cparams.n_ubatch), caps_at)
                                             : kvx_select(cp, allowed, kv_tier, min_tier, n_tokens);
    llama_kv_fit_caps llama_moe_cache_kv_kept_caps_fork(void);   // llama-moecache-fork.cpp (no header edit)
    // --moe kv-keep-layers=0: a layer leaves for the KV in f16 already, as earlier
    const bool keep_layers = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("kv-keep-layers"); return !e || atoi(e) != 0; });
    if (const llama_kv_fit_caps kept = keep_layers ? llama_moe_cache_kv_kept_caps_fork() : llama_kv_fit_caps(); kept.valid) {
        const int t = kvx_select_layers(kept, allowed, tier, n_tokens);
        if (t != tier || (kvx_in_place(t) && n_tokens > kvx_cap(kept, t))) {
            LLAMA_LOG_WARN("%s: DECISION kv_layers: %u tokens: with every layer on the card f16 holds %zu, q8_0 %zu, q4_0 %zu tokens: %s, %s\n", __func__, n_tokens, kept.f16, kept.k8v8, kept.k4v4,
                           KVX_NAME[t], n_tokens <= kvx_cap(kept, t) ? "no layer leaves" : "layers leave the card for the KV");
        }
        tier = t;
    } else
    if (tier == 0 && std::find(allowed.begin(), allowed.end(), 1) != allowed.end()) {
        // --moe kv-keep-experts (default on, =0 off): f16 while the misses of the experts its KV takes beyond q8_0's cost less time than q8_0's slower attention
        // (llama-kvtier-fork.h, kvx_keep_by_time). the 8 GB laptop 8 GB Inkling 12k: q8_0 28.35/28.68 o/s against f16 26.10/26.59; the two-card machine Qwen3.8 12k: f16 2491/2788 i/s against
        // q8_0 2123/2299 for 65 MiB of the coldest experts (the byte rule took q8_0 there). Without the probe or the cache's blocks: the byte rule (kvx_keep_experts).
        const bool keep = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("kv-keep-experts"); return !e || atoi(e) != 0; });   // on: it acts only when f16 KV would push experts off the card, priced by their misses against q8_0 attention; =0: f16 until full
        if (keep) {
            size_t llama_moe_cache_kv_evict_bytes_fork(int32_t tier, size_t n_cells);   // llama-moecache-fork.cpp (no header edit)
            double llama_moe_cache_kv_blocks_fork(std::vector<kvx_blk> & out, bool * prior);
            bool   llama_dsplit_att_kv_fork(std::vector<kvx_att_pts> & pts, std::vector<int> & of);   // llama-dsplit-fork.cpp
            int32_t llama_dsplit_sparse_min_fork();
            const size_t e0 = llama_moe_cache_kv_evict_bytes_fork(0, n_tokens), e1 = llama_moe_cache_kv_evict_bytes_fork(1, n_tokens);
            const bool q8_holds = n_tokens <= cp.k8v8;
            std::vector<kvx_blk> blk;
            bool prior = false;
            std::vector<kvx_att_pts> att;   // one probe per distinct attention shape (heads and head sizes), att_of: each layer's shape
            std::vector<int> att_of;
            const double gbs = e0 > e1 && q8_holds ? llama_moe_cache_kv_blocks_fork(blk, &prior) : 0.0;
            bool probed = gbs > 0.0 && llama_dsplit_att_kv_fork(att, att_of);
            if (att.size() == 1) { att_of.assign(model.hparams.n_layer(), 0); for (uint32_t i = 0; i < model.hparams.n_layer(); ++i) { if (model.hparams.is_recr(i)) { att_of[i] = -1; } } }   // one shape: every attention layer of this model, as when one probed layer stood for all
            probed = probed && att_of.size() == model.hparams.n_layer();
            int t2 = tier;
            // the answer priced: the workload ring's median answer, at most this request's max_tokens (a cap, not a length); empty ring: max_tokens.
            // shortcut: an explicit preference (--prefer, next) is to override the ring
            const double n_max = (double) std::min<uint32_t>(g_request_out_fork, n_tokens), n_prompt = (double) n_tokens - n_max;
            const double n_dec = pref.set ? n_max : kvx_ring_answer(ring, n_max);   // an explicit preference overrides the ring
            double w_in, w_out;
            kvx_ring_weights(ring, n_prompt, n_max, w_in, w_out);
            const std::string wl = pref.set ? format("prefer %s%s%s%s, answer priced at max %.0f", pref.speed ? "speed " : "", pref.quality ? "quality " : "", pref.in ? "input " : "",
                                                     pref.out ? "output" : "", n_max)
                                            : format("workload: %d requests, prompt %.0f%% / answer %.0f%% of their tokens, answer priced at %.0f of max %.0f", ring.n, 100.0 * w_in, 100.0 * w_out,
                                          n_dec, n_max);
            kvx_meas ms[2];
            for (int ty = 0; ty < 2; ++ty) {
                std::string v;
                if (!llama_dsplit_state_get_fork(meas_key(kvx_bucket(n_tokens), ty).c_str(), v) || sscanf(v.c_str(), "%lf %lf %d", &ms[ty].pp, &ms[ty].dec, &ms[ty].n) != 3) { ms[ty] = kvx_meas(); }
            }
            // both measured at this size (prompt and answer): the measurement decides
            const bool measured = ms[0].pp > 0.0 && ms[0].dec > 0.0 && ms[1].pp > 0.0 && ms[1].dec > 0.0;
            if (e0 > e1 && q8_holds && measured) {
                const double f16_ms = (n_prompt * ms[0].pp + n_dec * ms[0].dec) / 1e3, q8_ms = (n_prompt * ms[1].pp + n_dec * ms[1].dec) / 1e3;
                t2 = pref.quality ? tier : kvx_keep_by_time(tier, q8_holds, f16_ms, q8_ms);
                LLAMA_LOG_WARN("%s: kv-keep-experts: %u tokens (%.0f prompt, %.0f answer): f16 takes %.0f MiB of experts more than q8_0; measured at this size (bucket %d): f16 %.1f / %.1f us "
                               "per prompt / answer token (%d requests) = %.0f ms, q8_0 %.1f / %.1f us (%d) = %.0f ms (%s): %s\n", __func__, n_tokens, n_prompt, n_dec, (e0 - e1) / 1048576.0,
                               kvx_bucket(n_tokens), ms[0].pp, ms[0].dec, ms[0].n, f16_ms, ms[1].pp, ms[1].dec, ms[1].n, q8_ms, wl.c_str(), t2 == 1 ? "q8_0, the experts stay" : "f16");
            } else if (e0 <= e1 || !q8_holds) {
                LLAMA_LOG_WARN("%s: kv-keep-experts: %u tokens: f16 takes %.0f MiB of experts, q8_0 %.0f MiB%s: f16\n", __func__, n_tokens, e0 / 1048576.0, e1 / 1048576.0,
                               q8_holds ? "" : " (q8_0 does not hold the request)");
            } else if (!probed || blk.empty()) {
                const bool byte_rule = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("kv-byte-rule"); return e && atoi(e) != 0; });   // =1: the byte rule decides without a time estimate, as earlier
                t2 = pref.quality ? tier : kvx_keep_no_estimate(tier, e0, e1, q8_holds, byte_rule);
                LLAMA_LOG_WARN("%s: kv-keep-experts: %u tokens: f16 takes %.0f MiB of experts, q8_0 %.0f MiB: %s (no time estimate: %s; %s)\n", __func__, n_tokens,
                               e0 / 1048576.0, e1 / 1048576.0, t2 == 1 ? "q8_0" : "f16", gbs <= 0.0 ? "no cached blocks or link rate" : "no attention probe",
                               byte_rule ? "the byte rule" : "the format in force stays");
            } else {
                const auto & hp = model.hparams;
                const double pass_tok = std::max(1.0, std::min(n_prompt, (double) (n_pass > 64 ? n_pass : cparams.n_ubatch)));
                const double passes   = std::ceil(n_prompt / pass_tok);
                std::vector<double> win;
                for (uint32_t i = 0; i < hp.n_layer(); ++i) { if (!hp.is_recr(i)) { win.push_back(hp.is_swa(i) ? (double) hp.n_swa : 0.0); } }
                const double gate = hp.indexer_top_k > 0 ? (double) llama_dsplit_sparse_min_fork() : 0.0;
                double m_pp, m_dec, a_pp = 0.0, a_dec = 0.0, at[4] = { 0.0, 0.0, 0.0, 0.0 };
                const size_t n_out = kvx_miss_ms(blk, (double) (e0 - e1), passes, pass_tok, n_dec, m_pp, m_dec);
                for (size_t s = 0; s < att.size(); ++s) {   // each shape's layers at its own curves
                    std::vector<double> win_s;
                    for (uint32_t i = 0; i < hp.n_layer(); ++i) { if (att_of[i] == (int) s) { win_s.push_back(hp.is_swa(i) ? (double) hp.n_swa : 0.0); } }
                    double s_pp, s_dec, s_at[4];
                    kvx_att_extra_ms(att[s], win_s, gate, n_prompt, n_dec, s_pp, s_dec, s_at);
                    a_pp += s_pp; a_dec += s_dec;
                    for (int j = 0; j < 4; ++j) { at[j] += s_at[j]; }
                }
                t2 = kvx_keep_prefer(pref, tier, q8_holds, m_pp, m_dec, a_pp, a_dec);
                LLAMA_LOG_WARN("%s: kv-keep-experts: %u tokens (%.0f prompt in %.0f passes of %.0f, %.0f answer): f16 takes %.0f MiB of experts more than q8_0 (%zu coldest of %zu "
                               "blocks, asked %.4f..%.4f per token%s, %.1f GB/s): f16 misses %.0f + %.0f ms; q8_0 attention %.0f + %.0f ms more (timed: prompt f16 %.0f, q8_0 %.0f ms; answer f16 %.0f, q8_0 %.0f ms; %zu layers at %.0f / %.0f cells%s; %s): %s\n",
                               __func__, n_tokens, n_prompt, passes, pass_tok, n_dec, (e0 - e1) / 1048576.0, n_out, blk.size(), blk.front().p, blk[n_out ? n_out - 1 : 0].p,
                               prior ? " (no uses counted yet: the uniform prior)" : "", gbs, m_pp, m_dec, a_pp, a_dec, at[0], at[1], at[2], at[3], win.size(), 0.5 * n_prompt, n_prompt + 0.5 * n_dec,
                               gate > 0.0 ? format(", above %.0f the sparse gather", gate).c_str() : "", wl.c_str(), t2 == 1 ? "q8_0, the experts stay" : "f16");
            }
            tier = t2;
        }
    }
    bool llama_moe_cache_dense_make_room_fork(ggml_backend_sched_t sched);   // llama-moecache-fork.cpp (no header edit)
    if (kvx_refused_step(false, n_tokens, 0, 0, tier, true) == KVX_STEP_LAYER && llama_moe_cache_dense_make_room_fork(sched.get())) {
        gf_res_prev_active = nullptr;   // a layer's weights moved
        // the last format in place holds the request now: no further layer (Glimmer 30B on 8 GB lost all 19 layers and went to q4_0 for 2 tokens). Layers leave behind the last
        // format, not before it (kvx_last_in_place); --moe kv-keep-layers=0: the format in force stays
        const int low = keep_layers ? kvx_last_in_place(allowed, kv_tier) : kv_tier;
        if (!kvx_keeps_format(low, min_tier, n_tokens, kvx_cap(llama_moe_cache_kv_fit_caps_fork(), low))) {
            const int32_t r = kv_fit_select(n_tokens, min_tier, note, note_size);
            return r >= 0 ? r | 256 : r;   // the room changed, the tier maybe not: the caller tries its batch again
        }
        if (low == kv_tier) { return kv_tier | 256; }
        tier = low;
    }
    if (tier < 0) {
        say("kv-fit: %u tokens fit no enabled tier: f16 %zu, q8_0 %zu, k8v4 %zu, k8tq %zu, q4_0 %zu, tq %zu, RAM %zu tokens (list %s; --moe kv-fallback=f16,k8v8,k8v4,k8tq,k4v4,tq)",
            n_tokens, cp.f16, cp.k8v8, cp.k8v4, cp.k8tq, cp.k4v4, cp.tq, cp.ram, list.c_str());
        return -1;
    }
    // fork: the KV's halves come home before its rows change their format or their place, and the call that is running goes on with whole layers
    const auto kv_home = [&] { if (split_by_pass_on()) { MATRIX_SPLIT_CTX(ms); matrix_merge_fork(ms, true); matrix_split_drop_kv_fork(ms, false); } };
    if (tier == KVX_RAM) {   // q4_0 in the pool first (if the list has it and the cache is above q4_0's bytes), then whole layers to host memory until the request fits
        synchronize();
        kv_home();
        char why[384] = { 0 };
        if (kvx_ram_needs_q4(allowed, kv_tier)) {
            if (!llama_moe_cache_kv_retype_fork(sched.get(), KVX_K4V4, why, sizeof(why))) { say("%s", why); return -1; }
            kv_tier = KVX_K4V4;
        }
        if (!llama_moe_cache_kv_ram_fork(sched.get(), n_tokens, why, sizeof(why))) { say("%s", why); return -1; }
        kv_tier = KVX_RAM;
        say("kv-fit: %u tokens: %s", n_tokens, why);
        llama_moe_decision_fork("kv", "part in RAM", why);   // shown live by run.py (decided kv ...)
        return KVX_RAM | 256;
    }
    if (tier == kv_tier) { return tier; }
    if (kv_tier == KVX_RAM) { return kv_tier; }   // layers in host memory stay there for now (moving them back: not written yet)
    synchronize();
    kv_home();
    char why[256] = { 0 };
    if (!llama_moe_cache_kv_retype_fork(sched.get(), tier, why, sizeof(why))) {
        if (kvx_rank(tier) < kvx_rank(kv_tier)) {   // back down (a shorter request) while the cache still holds more than the lower tier fits: stay, nothing is lost
            say("kv-fit: staying %s: %s", KVX_NAME[kv_tier], why);
            return kv_tier;
        }
        say("%s", why[0] ? why : "kv-fit: the KV could not change tier");
        return -1;
    }
    kv_tier = tier;
    char pass[200] = { 0 };   // the planner explains its pick: what each tier holds beside the pass that costs no time
    if (n_pass > 64) { snprintf(pass, sizeof pass, "; beside a prompt pass of %u tokens (its upload hidden behind its compute): f16 %zu, q8_0 %zu, k8v4 %zu, k8tq %zu, q4_0 %zu, tq %zu",
                                n_pass, cw.f16, cw.k8v8, cw.k8v4, cw.k8tq, cw.k4v4, cw.tq); }
    say("kv-fit: %u tokens: KV now %s in place (f16 holds %zu, q8_0 %zu, k8v4 %zu, k8tq %zu, q4_0 %zu, tq %zu%s)%s", n_tokens, KVX_NAME[tier], cp.f16, cp.k8v8, cp.k8v4, cp.k8tq, cp.k4v4, cp.tq,
        pass, tier ? ", small quality loss" : "");
    { char why[400]; snprintf(why, sizeof why, "%u tokens: f16 holds %zu, q8_0 %zu, k8v4 %zu, k8tq %zu, q4_0 %zu, tq %zu tokens%s%s", n_tokens, cp.f16, cp.k8v8, cp.k8v4, cp.k8tq, cp.k4v4, cp.tq,
                      pass, tier ? " (small quality loss)" : "");
      llama_moe_decision_fork("kv", KVX_NAME[tier], why); }
    return tier | 256;
}

// fork: what the scheduler was last reserved with, per context: the kinds of its backend samplers (each adds its own nodes to the graph)
struct sampler_reserve_fork {
    bool        dirty = false;   // a sampler was attached or dropped since
    std::string reserved;        // sampler_sig_fork at the last reserve
};
static std::map<const llama_context *, sampler_reserve_fork> g_sampler_reserve_fork;
static std::string sampler_sig_fork(const std::map<llama_seq_id, llama_sampler *> & samplers) {
    std::string sig;
    for (const auto & [seq_id, smpl] : samplers) {
        sig += std::to_string(seq_id) + ":";
        const int32_t n = llama_sampler_chain_n(smpl);
        for (int32_t i = 0; i < n; ++i) { sig += llama_sampler_name(llama_sampler_chain_get(smpl, i)); sig += ","; }
        sig += ";";
    }
    return sig;
}

// fork: does the decode team compute every token? Then it spins through the token (OpenMP's KMP_BLOCKTIME, 200 ms, ggml-cpu.c) beside the bell pool's
// workers, and the pool sizes itself beside it (src/llama-bellsize-fork.h). A CPU node of the decode graph that ggml-cpu runs on more than one thread starts
// the team; ggml_get_n_tasks runs views, SCALE, SET, CLAMP, DIAG, a copy up to 64 KiB, a one-row SOFT_MAX and a gather of few rows (under 256 indices or a float table) on one.
// Hy4-Flash: 12 lightning indexers a token; a model whose CPU nodes are the token gather alone (Qwen3.8, GLM): the team waits.
// Read from an allocated graph: the nodes' backends are set by ggml_backend_sched_alloc_graph (a reserve resets them). The first node that starts the
// team, nullptr: none; *known false: no node has a backend (not allocated: nothing to say yet)
static const ggml_tensor * decode_graph_team_node(ggml_backend_sched_t sched, ggml_backend_t cpu, ggml_cgraph * gf, bool * known) {
    *known = false;
    if (!sched || !cpu || !gf) { return nullptr; }
    for (int k = 0; k < ggml_graph_n_nodes(gf); ++k) {
        ggml_tensor * t = ggml_graph_node(gf, k);
        ggml_backend_t b = ggml_backend_sched_get_tensor_backend(sched, t);
        if (!b) { continue; }
        *known = true;
        if (b != cpu || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) { continue; }   // a branch ggml_build_forward_select did not pick never computes (the mixed-batch DUP)
        switch (t->op) {
            case GGML_OP_NONE: case GGML_OP_VIEW: case GGML_OP_RESHAPE: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE:
            case GGML_OP_SCALE: case GGML_OP_SET: case GGML_OP_CLAMP: case GGML_OP_DIAG: continue;
            case GGML_OP_CPY: case GGML_OP_DUP: case GGML_OP_CONT: if (ggml_nbytes(t) <= 64*1024) { continue; } break;   // ggml_get_n_tasks: a small copy runs on one thread
            case GGML_OP_GET_ROWS: if (!(ggml_is_quantized(t->src[0]->type) && ggml_nelements(t->src[1]) >= 256)) { continue; } break;
            case GGML_OP_SOFT_MAX: if (ggml_nrows(t->src[0]) < 2) { continue; } break;
            default: break;
        }
        return t;
    }
    return nullptr;
}

// fork: a matmul the CPU computes although its weight belongs to a card (the unexpected ones): its layer is the card's and the weight
// lies in the card's memory, or in RAM as a layer that comes and goes. Said once per weight type and kind of graph, in red (an error line), with what the scheduler was asked.
// Bonsai with 30 card layers in the pool answered at 7.4 instead of 9.5 o/s and nothing in the log said why.
bool llama_moe_cache_dense_is_movable_fork(const ggml_tensor * t);   // llama-moecache-fork.cpp (no header edit)
static void warn_cpu_fallback_fork(const llama_model & model, ggml_backend_sched_t sched, ggml_backend_t cpu, ggml_cgraph * gf, uint32_t n_tokens) {
    if (!cpu) { return; }
    static std::set<std::string> said;
    std::map<std::string, std::pair<int, const ggml_tensor *>> bad;
    for (int k = 0; k < ggml_graph_n_nodes(gf); ++k) {
        ggml_tensor * t = ggml_graph_node(gf, k);
        const ggml_tensor * w = t->op == GGML_OP_MUL_MAT ? t->src[0] : nullptr;
        int il = -1;
        if (!w || !w->buffer || sscanf(w->name, "blk.%d.", &il) != 1 || il < 0 || il >= (int) model.hparams.n_layer_all || strstr(w->name, "_exps")) { continue; }
        if (!ggml_backend_dev_is_gpu(model.dev_layer(il))) { continue; }
        if (ggml_backend_sched_get_tensor_backend(sched, t) != cpu) {   // the card computes it: so must the matmul that makes its input (a rotation left in RAM, Bonsai)
            ggml_tensor * x = t->src[1];
            while (x && (x->op == GGML_OP_RESHAPE || x->op == GGML_OP_VIEW || x->op == GGML_OP_PERMUTE)) { x = x->src[0]; }
            if (x && x->op == GGML_OP_MUL_MAT && x->src[0]->op == GGML_OP_NONE && strncmp(x->src[0]->name, "blk.", 4) != 0 && ggml_backend_sched_get_tensor_backend(sched, x) == cpu) {
                auto & b = bad[std::string(x->src[0]->name) + " before " + ggml_type_name(w->type)];
                if (b.first++ == 0) { b.second = t; }
            }
            continue;
        }
        // expected: a weight an override put into RAM, a layer that left the card for the KV (an answer or a short prompt computes it on the CPU)
        if (poolx_cpu_matmul_expected(ggml_nrows(t->src[1]), ggml_backend_buffer_is_host(w->buffer), llama_moe_cache_dense_is_movable_fork(w))) { continue; }
        auto & b = bad[ggml_type_name(w->type)];
        if (b.first++ == 0) { b.second = t; }
    }
    // an operation the card REFUSES (a quantization, a format, a precision it has no kernel for), wherever its weight lies
    ggml_backend_dev_t gpu = nullptr;
    for (const auto & d : model.devices) { if (ggml_backend_dev_is_gpu(d.dev)) { gpu = d.dev; break; } }
    std::map<std::string, std::pair<int, const ggml_tensor *>> no;
    for (int k = 0; gpu && k < ggml_graph_n_nodes(gf); ++k) {
        ggml_tensor * t = ggml_graph_node(gf, k);
        if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || ggml_is_empty(t) || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) { continue; }
        // a table kept in RAM is looked up there (a per-layer table whose rows are no multiple of 256 has no card kernel, Qwen3.8 IQ1_M)
        if (t->op == GGML_OP_GET_ROWS && t->src[0]->buffer && ggml_backend_buffer_is_host(t->src[0]->buffer)) { continue; }
        // a function of the host (the expert cache picks its slots, DeepSeek V4.1's tables of word groups are read from RAM or the drive): no card can have a kernel for it
        const void * fun = nullptr; // none: an op inside ggml that cards have kernels for
        if (t->op == GGML_OP_CUSTOM) { memcpy(&fun, t->op_params, sizeof(fun)); }
        if (t->op == GGML_OP_MAP_CUSTOM1 || fun) { continue; }
        if (ggml_backend_sched_get_tensor_backend(sched, t) != cpu || ggml_backend_dev_supports_op(gpu, t)) { continue; }
        auto & b = no[std::string(ggml_op_desc(t)) + " " + ggml_type_name(t->src[0] ? t->src[0]->type : t->type) + (t->src[1] ? std::string(" with ") + ggml_type_name(t->src[1]->type) : "") + " to " + ggml_type_name(t->type)];
        if (b.first++ == 0) { b.second = t; }
    }
    bool told = false;
    for (const auto & kv : no) {
        if (!said.insert("refused " + kv.first).second) { continue; }
        const ggml_tensor * t = kv.second.second;
        LLAMA_LOG_ERROR("CPU FALLBACK: %s REFUSES %d x %s in a %u-token graph: the CPU runs them, slow. First: %s of %s, %lld x %lld x %lld\n", ggml_backend_dev_name(gpu), kv.second.first, kv.first.c_str(), n_tokens, t->name,
                t->src[0] ? t->src[0]->name : "-", (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2]);
        told = true;
    }
    for (const auto & kv : bad) {
        const ggml_tensor * t = kv.second.second, * w = t->src[0], * x = t->src[1];
        if (!said.insert(kv.first + (n_tokens > 1 ? "/prompt" : "/answer")).second) { continue; }
        ggml_backend_dev_t dev = model.dev_layer(atoi(w->name + 4));
        LLAMA_LOG_ERROR("CPU FALLBACK: %d %s matmuls of the card's layers run on the CPU in a %u-token graph: slow. First: %s, %lld x %lld times %s %lld x %lld x %lld, weight in %s (usage %d), %s can run it: %s\n",
                kv.second.first, kv.first.c_str(), n_tokens, w->name, (long long) w->ne[0], (long long) w->ne[1], ggml_type_name(x->type), (long long) x->ne[0], (long long) x->ne[1], (long long) x->ne[2],
                ggml_backend_buffer_name(w->buffer), (int) ggml_backend_buffer_get_usage(w->buffer), ggml_backend_dev_name(dev), ggml_backend_dev_supports_op(dev, t) ? "yes" : "NO");
        told = true;
    }
    static const bool strict = getenv("LLAMA_STRICT_FORK") && atoi(getenv("LLAMA_STRICT_FORK")) != 0;   // a run of ours ends here: a slow way nobody saw stays for weeks
    if (strict && told) { GGML_ABORT("CPU FALLBACK, see the line above (LLAMA_STRICT_FORK)"); }
}

// fork: will the expert pool lend the graphs their memory once it exists (the rule of the cache's start in decode)? --moe alias=0, pool=0 and the
// predictor's per-layer layout (pred-pool=0) keep the graphs' own buffers
static bool pre_pool_alias_fork(int moe_predict) {
    const char * alias_opt = llama_moe_get_opt("alias");
    const char * pool_opt  = llama_moe_get_opt("pool");
    const char * ppool_opt = llama_moe_get_opt("pred-pool");
    return (!alias_opt || atoi(alias_opt) != 0) && (!pool_opt || atoi(pool_opt) != 0) && (moe_predict <= 0 || !ppool_opt || atoi(ppool_opt) != 0);
}

std::vector<std::pair<ggml_backend_t, size_t>> llama_context::moe_cache_borrow_reserve(const llama_memory_context_i * mctx) {
    std::vector<std::pair<ggml_backend_t, size_t>> res;

    const std::vector<ggml_backend_t> backends = moe_cache->borrow_backends();
    if (backends.empty()) {
        return res;
    }

    // a decode step (one token per sequence) must be a small ubatch
    const uint32_t n_tokens = moe_cache->borrow_n_tokens();
    if (n_tokens == 0) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: every ubatch copies the host experts to the device\n", __func__);
        return res;
    }
    if (std::min(cparams.n_ctx, cparams.n_ubatch) <= n_tokens || cparams.n_seq_max > n_tokens) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: needs n_ubatch > %u and n_seq_max <= %u\n", __func__, n_tokens, n_tokens);
        return res;
    }

    // the buffers of the new scheduler are still empty, so this reserve gives the size that the small ubatches need
    // a ubatch of all the sequences works with a unified KV cache and with a stream per sequence, the size grows about linearly with its tokens
    const uint32_t n_seqs     = cparams.n_seq_max;
    const uint32_t n_measured = n_tokens/n_seqs*n_seqs;
    // without allocations, the reserve gives the sizes that the buffers would have
    std::vector<size_t> sizes(backend_ptrs.size(), 0);
    if (!graph_reserve(n_measured, n_seqs, std::min(n_measured, cparams.n_outputs_max), mctx, model.no_alloc(), model.no_alloc() ? sizes.data() : nullptr)) {
        LLAMA_LOG_WARN("%s: the MoE cache does not use the compute buffer: failed to reserve a small ubatch graph\n", __func__);
        return res;
    }
    for (ggml_backend_t backend : backends) {
        const size_t ib   = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t size = model.no_alloc() ? sizes[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        res.emplace_back(backend, (size_t) ((uint64_t) size*n_tokens/n_measured));
    }
    return res;
}

// what sched_shared_parent needs of each of the two contexts
bool llama_context::sched_shareable() const {
    // also without allocations, where the MoE cache only tells what it would keep in the compute buffers
    if (moe_cache && moe_cache->borrow_size(nullptr) > 0) {
        return false;
    }

    {
        const char * env = getenv("LLAMA_SHARE_COMPUTE_BUFFERS");
        if (env && atoi(env) == 0) {
            return false;
        }
    }

    // pipeline parallelism keeps several copies of the split inputs in flight
    return !cparams.pipeline_parallel;
}

// a context with a parent (the target of a draft context: MTP, DFlash, Eagle3, a draft model) never computes at the same
// time as it, so it can allocate its graphs in the compute buffers of the parent
llama_context * llama_context::sched_shared_parent() const {
    llama_context * parent = ctx_parent;
    if (parent == nullptr) {
        return nullptr;
    }

    // a draft graph can overwrite the experts that the parent keeps between decode steps
    if (parent->moe_cache && parent->moe_cache->borrow_active()) {
        LLAMA_LOG_INFO("%s: the MoE cache uses the parent compute buffers, not sharing them\n", __func__);
        return nullptr;
    }

    // fork: off unless LLAMA_SHARE_COMPUTE_BUFFERS=1. The fork parks and swaps a context's schedulers per graph shape (draft_park_drop, tgt_park_drop) and
    // lends each context its compute memory from the pool (ggml_backend_sched_set_external_buffer): a child scheduler would place its graphs in buffers
    // the parent parks, replaces or lends again
    {
        const char * env = getenv("LLAMA_SHARE_COMPUTE_BUFFERS");
        if (!(env && atoi(env) == 1)) {
            LLAMA_LOG_INFO("%s: not sharing the compute buffers of the parent context: the fork lends each context its own (LLAMA_SHARE_COMPUTE_BUFFERS=1 shares)\n", __func__);
            return nullptr;
        }
    }

    if (!sched_shareable() || !parent->sched_shareable()) {
        return nullptr;
    }

    // the meta backend (split mode tensor) keeps the per-device tensors of a graph in the compute buffer and recycles them
    // when it builds another graph, so every allocation in a shared buffer would force both contexts to rebuild their graphs
    if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || parent->get_model().split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        LLAMA_LOG_INFO("%s: split mode tensor, not sharing the parent compute buffers\n", __func__);
        return nullptr;
    }

    bool ok = parent->sched != nullptr && parent->backend_ptrs.size() == backend_ptrs.size();

    for (size_t i = 0; ok && i < backend_ptrs.size(); i++) {
        ok = ggml_backend_get_device(backend_ptrs[i]) == ggml_backend_get_device(parent->backend_ptrs[i]) &&
            backend_buft[i] == parent->backend_buft[i];
    }

    if (!ok) {
        LLAMA_LOG_INFO("%s: the parent context uses other backends, not sharing its compute buffers\n", __func__);
        return nullptr;
    }

    return parent;
}

void llama_context::sched_sync_family() {
    llama_context * root = sched_child ? ctx_parent : this;
    if (root != this) {
        ggml_backend_sched_synchronize(root->sched.get());
    }
    for (llama_context * child : root->ctx_children) {
        if (child != this) {
            ggml_backend_sched_synchronize(child->sched.get());
        }
    }
}

void llama_context::sched_reserve() {
    // the contexts that share the compute buffers must be done with them, before this context uses or grows them
    sched_sync_family();

    sampler_reserve_fork & sr = ctx_rec_fork(g_sampler_reserve_fork, this);
    if (!sched_need_reserve && sr.dirty) {
        // fork: only the backend samplers changed. The server attaches a new chain at every request and drops it at the end, and each change asked for a
        // whole reserve: the worst-case graphs again (754k nodes on Qwen3.8 at a 16384-token micro-batch), a new scheduler, the graph buffers zero-filled:
        // 0.7 s before every request's first pass (one RTX 3090), the decode graph built and captured again. A set of the same kinds builds the
        // graph the scheduler was reserved with; a graph that needs more (a larger top-k) is placed as any graph is.
        sr.dirty = false;
        // with the expert cache no kind of sampler needs one either: each graph gets its compute memory when it runs (the pool's lend; a separate
        // buffer grows once in the allocator). The startup reserve has no samplers, so every first -bs request still paid a whole one: two cards,
        // 4k prompt, 1303 t/s against 1830 without -bs
        if (cparams.moe_cache || sampler_sig_fork(sampling.samplers) == sr.reserved) {
            return;
        }
        sched_need_reserve = true;
    }
    if (!sched_need_reserve) {
        return;
    }
    if (split_by_pass_on()) { MATRIX_SPLIT_CTX(ms); matrix_merge_fork(ms, false); }   // fork: a reserve is for the whole layers, whoever asks (a new sampler between two answer tokens too)

    sched_need_reserve = false;
    sr.dirty    = false;
    sr.reserved = sampler_sig_fork(sampling.samplers);

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    // fork: the size the first micro-batch cut below came from (ub_asked): fit_ub goes back up to it once the pools exist, so the reserve graphs are sized for it
    const size_t max_nodes = this->graph_max_nodes(std::max({ n_tokens, ub_asked_ctx == this ? ub_asked : 0u, g_ub_found.ctx == this ? g_ub_found.asked : 0u }));

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev_active = nullptr;

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        res->set_max_nodes(max_nodes);
        res->reset();
    }

    // with the MoE cache only the first reserve creates the scheduler (no pipeline parallelism), the later ones reuse it
    const bool sched_created = !sched;

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });
    apply_moe_alias();

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    // auto flash attention is resolved only in the first reserve, before anything is stored in the memory
    const bool fa_auto_disabled = resolve_fused_ops(mctx.get(), n_seqs);

    // the memory was created before auto flash attention was resolved, with V laid out for flash attention;
    // without it that layout costs a full V transpose per layer and token, so recreate the (still empty) memory
    if (fa_auto_disabled && memory) {
        LLAMA_LOG_INFO("%s: flash attention disabled, recreating the memory with transposed V\n", __func__);
        mctx.reset();
        memory.reset();
        memory.reset(model.create_memory(params_mem, cparams));
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // only the recreate above uses the memory parameters
    params_mem.mem_other = nullptr;

    // the MoE cache borrows the part of the compute buffer that only the large ubatches use
    // only the main decoder uses the borrowed layers
    // without allocations nothing is borrowed, the cache only tells what it would borrow (see llama_get_moe_cache_borrow_size)
    std::vector<std::pair<ggml_backend_t, size_t>> borrow_need;
    if (sched_created && !sched_child && moe_cache && memory && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training) {
        borrow_need = moe_cache_borrow_reserve(mctx.get());
    }

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    // fork: a prompt pass outputs one token per sequence (the last token's logits; embeddings pool per sequence). With the expert cache the compute buffers
    // are sized for that: before the pool exists they are given back to the cards when it is sized, and after it each graph gets its lend when it runs (a
    // graph with more outputs too). The default n_outputs_max (n_batch, 131072 in the server cells) sized GLM 3.0's 16384-token reserve with 16384 x 151552
    // logits: a 30 GiB buffer, refused, and the retry halved the micro-batch for good.
    const uint32_t n_outputs_pp = cparams.moe_cache ? n_seqs : std::min(n_tokens, cparams.n_outputs_max);

    // fork: with the pool lending the graphs, the micro-batch is the largest prompt pass whose graph every card's pool holds, computed
    // (before, a reserve that did not fit was cut by a fixed 0.78 and 0.97: GLM 3.0 8192 -> 6176 where 8192 and 16384
    // had run). Each size is checked with a measure-only reserve (nothing allocated) of the real graph, plus the CUDA scratch its nodes take on each card
    // (computed from them), against llama_moe_cache_alias_room_fork: the pool up to the KV zone of those cells, behind the dense split's copies. The first
    // probe below the configured size is the line through two measured sizes (graph bytes = a + b x tokens per card) against each card's room; then
    // bisection in 32-token steps between the largest size that fit and the smallest that did not. 0: not even 512 tokens fit.
    // once per process: what the prompt graph of each card is made of (its largest tensors), so a size that does not fit names its cause (GLM 3.0: 1.84 MiB per
    // token at the start, 0.5 in the real passes)
    std::vector<size_t> lt(backend_ptrs.size(), 0);
    auto list_top = [&](ggml_cgraph * mg, uint32_t u, bool again = false) {   // again: a graph that failed a check names what it holds too
        static bool listed = false;
        if ((listed && !again) || !mg) { return; }
        listed = true;
        for (size_t bi = 0; bi < backend_ptrs.size(); ++bi) {
            ggml_backend_dev_t dv = ggml_backend_get_device(backend_ptrs[bi]);
            // the CPU backend too: its graph inputs sit in the pinned host buffer of a pass (GLM 3.5-bit: 5.1 GiB at 10400 tokens, a pin that stalled)
            const bool cpu = ggml_backend_dev_type(dv) == GGML_BACKEND_DEVICE_TYPE_CPU;
            if (!ggml_backend_dev_is_gpu(dv) && !cpu) { continue; }
            std::vector<const ggml_tensor *> ts;
            for (int k = 0; k < ggml_graph_n_nodes(mg); ++k) {
                ggml_tensor * t = ggml_graph_node(mg, k);
                if (ggml_backend_sched_get_tensor_backend(sched.get(), t) == backend_ptrs[bi]) { ts.push_back(t); }
            }
            for (int k = 0; cpu && k < ggml_graph_n_nodes(mg); ++k) {   // the inputs (leafs) through the nodes that read them
                for (const ggml_tensor * t : ggml_graph_node(mg, k)->src) {
                    if (t && (t->flags & GGML_TENSOR_FLAG_INPUT) && std::find(ts.begin(), ts.end(), t) == ts.end()) { ts.push_back(t); }
                }
            }
            // views take no memory of the graph (the KV's 5 GiB cache views led every list): left out; per op, the bytes of all its tensors over the layers
            ts.erase(std::remove_if(ts.begin(), ts.end(), [](const ggml_tensor * t) { return t->view_src != nullptr; }), ts.end());
            std::sort(ts.begin(), ts.end(), [](const ggml_tensor * x, const ggml_tensor * y) { return ggml_nbytes(x) > ggml_nbytes(y); });
            std::map<std::string, std::pair<int, size_t>> by_op;
            for (const ggml_tensor * t : ts) { auto & e = by_op[ggml_op_desc(t)]; e.first++; e.second += ggml_nbytes(t); }
            std::vector<std::pair<std::string, std::pair<int, size_t>>> ops(by_op.begin(), by_op.end());
            std::sort(ops.begin(), ops.end(), [](const auto & x, const auto & y) { return x.second.second > y.second.second; });
            std::string top, per_op;
            for (size_t k = 0; k < ts.size() && k < 8; ++k) {
                top += format("%s %s [%lld,%lld,%lld,%lld] %.0f MiB; ", ts[k]->name, ggml_op_desc(ts[k]), (long long) ts[k]->ne[0], (long long) ts[k]->ne[1],
                        (long long) ts[k]->ne[2], (long long) ts[k]->ne[3], ggml_nbytes(ts[k]) / 1048576.0);
            }
            for (size_t k = 0; k < ops.size() && k < 8; ++k) { per_op += format("%s x%d %.0f MiB; ", ops[k].first.c_str(), ops[k].second.first, ops[k].second.second / 1048576.0); }
            // what is alive at this card's peak, in node order: a tensor lives from its node to its last reader (a view's readers keep its source; outputs to the end).
            // An estimate of the allocator's peak (no fragmentation, no in-place reuse, no split-input copies), to name what piles up
            std::string at_peak;
            if (!cpu) {
                const int nn = ggml_graph_n_nodes(mg);
                auto root = [](const ggml_tensor * t) { while (t->view_src) { t = t->view_src; } return t; };
                std::unordered_map<const ggml_tensor *, int> last;
                for (int k = 0; k < nn; ++k) {
                    const ggml_tensor * n = ggml_graph_node(mg, k);
                    last[root(n)] = std::max(last[root(n)], (n->flags & GGML_TENSOR_FLAG_OUTPUT) ? nn : k);
                    for (const ggml_tensor * s : n->src) { if (s) { last[root(s)] = std::max(last[root(s)], k); } }
                }
                size_t cur = 0, peak = 0; int peak_k = 0;
                std::vector<size_t> freed(nn + 1, 0);
                for (int k = 0; k < nn; ++k) {
                    ggml_tensor * n = ggml_graph_node(mg, k);
                    if (!n->view_src && ggml_backend_sched_get_tensor_backend(sched.get(), n) == backend_ptrs[bi]) { cur += ggml_nbytes(n); freed[std::min(last[n], nn)] += ggml_nbytes(n); }
                    if (cur > peak) { peak = cur; peak_k = k; }
                    cur -= freed[k];
                }
                std::vector<const ggml_tensor *> alive;
                for (int k = 0; k <= peak_k; ++k) {
                    ggml_tensor * n = ggml_graph_node(mg, k);
                    if (!n->view_src && ggml_backend_sched_get_tensor_backend(sched.get(), n) == backend_ptrs[bi] && last[n] >= peak_k) { alive.push_back(n); }
                }
                std::sort(alive.begin(), alive.end(), [](const ggml_tensor * x, const ggml_tensor * y) { return ggml_nbytes(x) > ggml_nbytes(y); });
                at_peak = format(" | alive at the peak (node %d of %d, %.0f MiB, %zu tensors): ", peak_k, nn, peak / 1048576.0, alive.size());
                for (size_t k = 0; k < alive.size() && k < 10; ++k) {
                    at_peak += format("%s %s %.0f MiB (last read at node %d); ", alive[k]->name, ggml_op_desc(alive[k]), ggml_nbytes(alive[k]) / 1048576.0, last[alive[k]]);
                }
                // what this card reads from elsewhere: the scheduler copies each such input in (a view with its parent's strides, a weight whole when the card
                // cannot read its buffer), and these copies are not among the graph's own tensors above
                std::map<const ggml_tensor *, size_t> xin;
                for (int k = 0; k < nn; ++k) {
                    ggml_tensor * n = ggml_graph_node(mg, k);
                    if (n->view_src || ggml_backend_sched_get_tensor_backend(sched.get(), n) != backend_ptrs[bi]) { continue; }
                    for (ggml_tensor * s : n->src) {
                        if (!s) { continue; }
                        ggml_tensor * r = s; while (r->view_src) { r = r->view_src; }
                        bool cross = false;
                        if (r->buffer) { cross = !ggml_backend_supports_buft(backend_ptrs[bi], ggml_backend_buffer_get_type(r->buffer)); }
                        else { ggml_backend_t sb = ggml_backend_sched_get_tensor_backend(sched.get(), r); cross = sb && sb != backend_ptrs[bi]; }
                        if (cross) { xin[s] = ggml_nbytes(s); }
                    }
                }
                // tensors built and never read (not outputs): the allocator frees a tensor when its last reader ran, so these stay to the end of the graph
                std::unordered_map<const ggml_tensor *, int> readers;
                for (int k = 0; k < nn; ++k) { for (const ggml_tensor * s : ggml_graph_node(mg, k)->src) { if (s) { readers[root(s)]++; readers[s]++; } } }
                std::vector<const ggml_tensor *> dang;
                size_t dsum = 0;
                for (int k = 0; k < nn; ++k) {
                    ggml_tensor * n = ggml_graph_node(mg, k);
                    if (n->view_src || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || readers.count(n) || ggml_backend_sched_get_tensor_backend(sched.get(), n) != backend_ptrs[bi]) { continue; }
                    dang.push_back(n); dsum += ggml_nbytes(n);
                }
                std::sort(dang.begin(), dang.end(), [](const ggml_tensor * x, const ggml_tensor * y) { return ggml_nbytes(x) > ggml_nbytes(y); });
                at_peak += format("| never read: %zu tensors, %.0f MiB: ", dang.size(), dsum / 1048576.0);
                for (size_t k = 0; k < dang.size() && k < 8; ++k) { at_peak += format("%s %s %.0f MiB; ", dang[k]->name, ggml_op_desc(dang[k]), ggml_nbytes(dang[k]) / 1048576.0); }
                // parents of views that have no memory yet (no buffer, no data): the allocator places them in the graph's buffer, e.g. a KV the pool has not attached yet
                std::set<const ggml_tensor *> bare;
                size_t bsum = 0;
                for (int k = 0; k < nn; ++k) {
                    ggml_tensor * n = ggml_graph_node(mg, k);
                    for (const ggml_tensor * s : n->src) {
                        if (!s) { continue; }
                        const ggml_tensor * r = root(s);
                        if (r != s && r->op == GGML_OP_NONE && !r->buffer && !r->data && ggml_backend_sched_get_tensor_backend(sched.get(), n) == backend_ptrs[bi] && bare.insert(r).second) { bsum += ggml_nbytes(r); }
                    }
                    if (n->view_src) { const ggml_tensor * r = root(n); if (r->op == GGML_OP_NONE && !r->buffer && !r->data && ggml_backend_sched_get_tensor_backend(sched.get(), n) == backend_ptrs[bi] && bare.insert(r).second) { bsum += ggml_nbytes(r); } }
                }
                std::vector<const ggml_tensor *> bv(bare.begin(), bare.end());
                std::sort(bv.begin(), bv.end(), [](const ggml_tensor * x, const ggml_tensor * y) { return ggml_nbytes(x) > ggml_nbytes(y); });
                at_peak += format("| leaves under views with no memory yet: %zu, %.0f MiB", bv.size(), bsum / 1048576.0);
                for (size_t k = 0; k < bv.size() && k < 4; ++k) { at_peak += format("; %s %.0f MiB", bv[k]->name, ggml_nbytes(bv[k]) / 1048576.0); }
                std::vector<std::pair<const ggml_tensor *, size_t>> xv(xin.begin(), xin.end());
                std::sort(xv.begin(), xv.end(), [](const auto & x, const auto & y) { return x.second > y.second; });
                size_t xsum = 0; for (const auto & x : xv) { xsum += x.second; }
                at_peak += format("| read from elsewhere: %zu inputs, %.0f MiB in all: ", xv.size(), xsum / 1048576.0);
                for (size_t k = 0; k < xv.size() && k < 10; ++k) {
                    at_peak += format("%s %s%s %.0f MiB; ", xv[k].first->name, ggml_op_desc(xv[k].first), xv[k].first->buffer ? " (weight)" : "", xv[k].second / 1048576.0);
                }
            }
            LLAMA_LOG_WARN("%s: prompt graph of %u tokens on %s: largest tensors: %s| by op (all layers): %s%s\n", __func__, u, ggml_backend_dev_name(dv), top.c_str(), per_op.c_str(), at_peak.c_str());
        }
    };
    const bool opoff_due = opoff_check_due_fork(cparams.op_offload, model.n_gpu_layers(), n_tokens);
    if (cparams.moe_cache && !model.no_alloc() && opoff_due) {   // before the first real reserve (which allocates): the list, measure-only
        list_top(graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), true, lt.data()), n_tokens);
    }
    // The first micro-batch from free VRAM (fork/docs/crash-oom29g.md): common.cpp asks for min(ctx, 16384) blind to the cards, the first reserve of that graph
    // failed on every big model (GLM: 29.7 GiB on one card) and common.cpp bisected it with a new context per step, each step pinning 4-5 GiB of host memory
    // again (seven pins of 200-600 MB/s in one GLM 3.5 load, the memory stall). The graph's bytes are linear in tokens through the origin, so
    // the measure-only sizes above give the largest pass each card's free VRAM holds behind its margin; the pools' own fit (fit_ub) runs after they exist.
    if (cparams.moe_cache && moe_alias_bufs.empty() && !model.no_alloc() && opoff_due && ub_capped != this) {
        ub_capped = this;
        uint32_t u = n_tokens;
        std::string why;
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_dev_t d = ggml_backend_get_device(backend_ptrs[i]);
            if (!ggml_backend_dev_is_gpu(d) || lt[i] == 0) { continue; }
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(d, &free_b, &total_b);
            // the KV arena comes after the graph on this card: its margin, fixed part and the cells of one pass stay free too (graph and KV per token both linear)
            size_t kv_margin = 0, kv_fixed = 0, kv_row = 0;
            llama_moe_cache_kv_arena_shape_fork(d, &kv_margin, &kv_fixed, &kv_row);
            const size_t margin = std::max(llama_moe_cache_vram_margin_fork(d), kv_margin) + kv_fixed;
            const uint32_t cap = ub_cut_fork(free_b, margin, (double) lt[i] / n_tokens, kv_row, n_tokens, !cparams.op_offload);
            why += format("%s%s free %.0f MiB, margin %.0f (KV fixed %.0f, %.3f MiB a cell), graph %.0f MiB at %u -> %u", why.empty() ? "" : "; ", ggml_backend_dev_name(d),
                          free_b / 1048576.0, margin / 1048576.0, kv_fixed / 1048576.0, kv_row / 1048576.0, lt[i] / 1048576.0, n_tokens, cap);
            u = std::min(u, cap);
        }
        // the graph is linear in tokens but not through the origin: op offload copies the host expert weights of a pass into the graph's buffer, a part
        // no smaller pass sheds (Inkling 2 Mini on a real 8 GB 4060: 6869 MiB at 768 tokens, 6971 at 1024, 401 with --no-op-offload; the card read 0 MiB
        // free and the KV had no room). A second measure at half the tokens gives that fixed part; a card where it does not fit beside its
        // margin and a 512-token pass runs this context without op offload (the expert matmuls of a pass stay on the CPU: slower prompt, it runs)
        if (cparams.op_offload) {
            std::vector<size_t> lt2(backend_ptrs.size(), 0);
            graph_reserve(n_tokens / 2, n_seqs, std::min(n_outputs_pp, n_tokens / 2), mctx.get(), true, lt2.data());
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                ggml_backend_dev_t d = ggml_backend_get_device(backend_ptrs[i]);
                if (!ggml_backend_dev_is_gpu(d) || lt[i] == 0 || lt2[i] >= lt[i]) { continue; }
                size_t free_b = 0, total_b = 0;
                ggml_backend_dev_memory(d, &free_b, &total_b);
                size_t kv_margin = 0, kv_fixed = 0, kv_row = 0;
                llama_moe_cache_kv_arena_shape_fork(d, &kv_margin, &kv_fixed, &kv_row);
                const opoff_plan_fork pl = opoff_plan_fork_calc(lt[i], lt2[i], n_tokens, free_b, llama_moe_cache_vram_margin_fork(d), kv_margin, kv_fixed, kv_row);
                bool off = pl.off;
                std::string meas;
                if (!off && pl.ubatch_on < u) {   // op offload stays: the cut counts its copies
                    why += format("; %s with op offload: %.0f MiB fixed + %.3f MiB a token, KV of %u cells -> %u", ggml_backend_dev_name(d), pl.fixed / 1048576.0, pl.per_tok / 1048576.0, n_tokens, pl.ubatch_on);
                    u = pl.ubatch_on;
                    // the two-point line misses at small passes (fixed part 6.4-7.1 GiB by where it is measured; 12 GB: the 800-token pass left the KV 108 MiB
                    // short): the pass is measured at its size, and when it does not fit beside the KV the copies do not fit
                    std::vector<size_t> lu(backend_ptrs.size(), 0);
                    graph_reserve(u, n_seqs, std::min(n_outputs_pp, u), mctx.get(), true, lu.data());
                    const double need_u = (double) lu[i] + std::max(llama_moe_cache_vram_margin_fork(d), kv_margin) + kv_fixed + (double) n_tokens * kv_row;
                    if ((double) free_b < need_u) {
                        off = true;
                        meas = format("; measured: graph %.0f MiB at %u tokens, %.0f MiB needed beside the KV, %.0f free", lu[i] / 1048576.0, u, need_u / 1048576.0, free_b / 1048576.0);
                    }
                }
                if (off) {
                    const std::string w = format("%s: graph %.0f MiB at %u tokens, %.0f at %u: %.0f MiB fixed (op offload's weight copies) + %.3f MiB a token; free %.0f MiB < %.0f MiB for a 512-token pass and the KV of a micro-batch",
                                                 ggml_backend_dev_name(d), lt[i] / 1048576.0, n_tokens, lt2[i] / 1048576.0, n_tokens / 2, pl.fixed / 1048576.0, pl.per_tok / 1048576.0, free_b / 1048576.0, pl.need / 1048576.0);
                    // fork: the copies do not fit,
                    // so every expert matmul of a prompt pass would run on the CPU (Inkling 2 Mini, 8 GB 4060: the card idle, 30 t/s). An error, not that run.
                    // with the expert cache placed (cparams.moe_cache) the prompt's experts reach the card through the cache's stream, not through op offload's
                    // copies: op offload goes off and the run goes on (Inkling 2 Mini fused cache, 8 GB sim: the exit stopped a run the cache serves)
                    if (opoff_oom_exits_fork(model.n_gpu_layers(), cparams.moe_cache)) {   // a GPU run (layers on the card) without the cache; -ngl 0 asked for the CPU and keeps the old way
                    LLAMA_LOG_ERROR("%s: out of GPU memory for op offload (%s%s): not moving the prompt's expert matmuls to the CPU (--no-op-offload does that)\n", __func__, w.c_str(), meas.c_str());
                    throw std::runtime_error("out of GPU memory for op offload's weight copies");
                    }
                    llama_moe_decision_fork("op offload", "off", w.c_str());
                    cparams.op_offload = false;
                    // the pass without the copies: its graph takes at most half of what the margins leave, the KV the other half (opoff_plan_fork_calc)
                    if (pl.ubatch > 0) {
                        cparams.n_ubatch = pl.ubatch;
                        LLAMA_LOG_WARN("%s: micro-batch without op offload: %u tokens (configured %u; %.3f MiB a token, half of %.0f MiB left beside the margins goes to the KV)\n",
                                       __func__, cparams.n_ubatch, n_tokens, pl.per_tok / 1048576.0, pl.left / 1048576.0);
                        llama_moe_decision_fork("ubatch", std::to_string(cparams.n_ubatch).c_str(), "without op offload: the graph takes half of the VRAM beside the margins, the KV the rest");
                    }
                    sched_need_reserve = true;
                    sched_reserve();
                    return;
                }
            }
        }
        if (u >= 512 && u < n_tokens) {
            LLAMA_LOG_WARN("%s: micro-batch from free VRAM: %u tokens (configured %u; %s)\n", __func__, u, n_tokens, why.c_str());
            llama_moe_decision_fork("ubatch", std::to_string(u).c_str(), ("free VRAM at the first reserve: " + why).c_str());
            // on by default (ubup1c: Qwen3.8 15k on one 8 GB card, the cut priced op offload's weight copies the cache stream never makes: passes
            // 5248+5248+4992 -> 7936+7552, PPL 1.01633 -> 1.01522); --moe ub-up=0 keeps the free-VRAM cut
            const bool ub_up = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("ub-up"); return !e || atoi(e) != 0; });
            // a sliding-window ring made for the configured micro-batch is made again for this one (kvx_ring_remake); no later fit goes back up past it
            const bool ring = memory && kvx_ring_remake(model.hparams.n_expert, model.hparams.n_swa, model.hparams.swa_type != LLAMA_SWA_TYPE_NONE, n_tokens, u);
            if (ub_up && !ring) { ub_asked_ctx = this; ub_asked = n_tokens; }
            cparams.n_ubatch = u;
            if (ring) {
                LLAMA_LOG_WARN("%s: the sliding-window KV is made again for passes of %u tokens (it was made for %u: %u cells no pass reaches)\n", __func__, u, n_tokens, n_tokens - u);
                mctx.reset();
                memory.reset();
                memory.reset(model.create_memory(params_mem, cparams));
            }
            sched_need_reserve = true;
            sched_reserve();
            return;
        }
    }
    // fork: a run without the expert cache has no pool to size its first micro-batch: the same cut from the graph (a fixed part and a part per token, measure-only reserves at
    // n_tokens and half of it) against the card's free VRAM less the margin (the KV is allocated by now). Inkling 2 Mini, --moe-expert-cache 0 on a 7154 MiB card: a 13 GB
    // compute buffer at 8192 tokens, "failed to create context" (an explicit -ub is a clamp: this only cuts it)
    if (!cparams.moe_cache && !model.no_alloc() && model.n_gpu_layers() > 0 && ub_capped != this && n_tokens > 256) {
        ub_capped = this;
        std::vector<size_t> la(backend_ptrs.size(), 0), lb(backend_ptrs.size(), 0);
        graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), true, la.data());
        graph_reserve(n_tokens / 2, n_seqs, std::min(n_outputs_pp, n_tokens / 2), mctx.get(), true, lb.data());
        uint32_t u = n_tokens;
        std::string why;
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_dev_t d = ggml_backend_get_device(backend_ptrs[i]);
            if (!ggml_backend_dev_is_gpu(d) || la[i] == 0) { continue; }
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(d, &free_b, &total_b);
            const size_t margin = llama_moe_cache_vram_margin_fork(d);
            const uint32_t cap = ub_fit_nocache_fork(la[i], lb[i], n_tokens, free_b, margin);
            why += format("%s%s free %.0f MiB, margin %.0f, graph %.0f MiB at %u and %.0f at %u -> %u", why.empty() ? "" : "; ", ggml_backend_dev_name(d), free_b / 1048576.0, margin / 1048576.0,
                          la[i] / 1048576.0, n_tokens, lb[i] / 1048576.0, n_tokens / 2, cap);
            u = std::min(u, cap);
        }
        if (u < n_tokens && u >= 128) {
            LLAMA_LOG_WARN("%s: micro-batch from free VRAM (no expert cache): %u tokens (configured %u; %s)\n", __func__, u, n_tokens, why.c_str());
            cparams.n_ubatch = u;
            sched_need_reserve = true;
            sched_reserve();
            return;
        }
    }
    // refused: a size the real reserve refused (llama_moe_cache_alias_fit_fork), 0: none. The fit then learns each card's gap from it and only steps down.
    auto fit_ub = [&](uint32_t hi, uint32_t refused) -> uint32_t {
        std::vector<std::pair<size_t, ggml_backend_dev_t>> gi;   // backends whose card has a pool
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_dev_t d = ggml_backend_get_device(backend_ptrs[i]);
            if (ggml_backend_dev_is_gpu(d) && llama_moe_cache_alias_room_fork(d, 1) > 0) { gi.push_back({ i, d }); }
        }
        if (gi.empty()) {
            return hi;
        }
        if (cparams.moe_cache && g_ub_found.ctx != this) { g_ub_found = {}; g_ub_found.ctx = this; g_ub_found.asked = std::max(hi, ub_asked_ctx == this ? ub_asked : 0u); }
        std::vector<size_t> s(backend_ptrs.size(), 0);
        if (ub_gap_ctx != this || ub_gap.size() != backend_ptrs.size()) { ub_gap.assign(backend_ptrs.size(), 0); ub_gap_ctx = this; }
        int probes = 0;
        // fork: the probes so far (tokens, each card's bytes): a size whose line through the two smallest predicts more than its whole card is never reserved
        // (Llama 4 under the pipeline: the 16384-token probe asked 64.5 GB of a 24 GB card, SIZE ALARM)
        std::vector<std::pair<uint32_t, std::vector<size_t>>> pts;
        std::vector<size_t> card_tot(backend_ptrs.size(), 0);
        for (const auto & [i, d] : gi) { size_t fr = 0; ggml_backend_dev_memory(d, &fr, &card_tot[i]); }
        auto fits = [&](uint32_t u) {
            if (pts.size() >= 2) {
                const auto & p0 = pts[0], & p1 = pts[1];
                for (const auto & [i, d] : gi) {
                    const double pred = probe_predict_fork(p0.first, p0.second[i], p1.first, p1.second[i], u);
                    if (card_tot[i] > 0 && pred > (double) card_tot[i]) {
                        LLAMA_LOG_WARN("%s: probe %u tokens skipped: %s predicted at %.0f MiB (line through %u and %u tokens), the card holds %.0f MiB\n", __func__, u,
                                ggml_backend_dev_name(d), pred / 1048576.0, p0.first, p1.first, card_tot[i] / 1048576.0);
                        return false;
                    }
                }
            }
            std::fill(s.begin(), s.end(), 0);
            llama_moe_cache_measure_stream_fork(true);    // --moe staging=0: the graph of a prompt pass, not a plain call's (whose host experts count as graph inputs)
            ggml_cgraph * mg = graph_reserve(u, n_seqs, n_seqs, mctx.get(), true, s.data());
            probes++;
            list_top(mg, u);
            if (mg && backend_cpu) {   // which ops of this pass size the scheduler put on the CPU (k31: at 6560 tokens 4.4 GiB of CPU buffer, the prompt 7x slower)
                std::map<std::string, int> on_cpu;
                for (int k = 0; k < ggml_graph_n_nodes(mg); ++k) {
                    ggml_tensor * t = ggml_graph_node(mg, k);
                    if (ggml_backend_sched_get_tensor_backend(sched.get(), t) == backend_cpu) { on_cpu[ggml_op_desc(t)]++; }
                }
                std::string l;
                for (const auto & [op, c] : on_cpu) { l += format(" %s x%d", op.c_str(), c); }
                size_t cb = 0;
                for (size_t i = 0; i < backend_ptrs.size(); ++i) { if (backend_ptrs[i] == backend_cpu) { cb = s[i]; } }
                LLAMA_LOG_WARN("%s: probe %u tokens: CPU buffer %.0f MiB, nodes on the CPU:%s\n", __func__, u, cb / 1048576.0, l.empty() ? " none" : l.c_str());
            }
            if (mg) {
                std::string parts;   // each card's two parts, to hold against a pass's own lend line (--moe log=w): the estimate came 1.47 x a real stream pass (Qwen3.8)
                for (const auto & [i, d] : gi) {
                    const size_t scr = llama_moe_cache_graph_scratch_fork(sched.get(), d);   // the reserve's splits are still in the scheduler
                    parts += format("%s%s graph %.1f + CUDA scratch %.1f MiB", parts.empty() ? "" : ", ", ggml_backend_dev_name(d), s[i] / 1048576.0, scr / 1048576.0);
                    // far above the first reserve per token: a graph tensor lives too long (the galloc UNREAD lines name it); run.py fails the row
                    if (llama_graph_jump_fork(lt[i], n_tokens, s[i], u)) {
                        static int n_jump = 0;
                        if (n_jump++ < 2) {
                            LLAMA_LOG_ERROR("%s: GRAPH JUMP: the %u-token probe asks %.0f MiB on %s, the first reserve %.0f MiB at %u tokens: a graph tensor lives too long\n",
                                    __func__, u, s[i] / 1048576.0, ggml_backend_dev_name(d), lt[i] / 1048576.0, n_tokens);
                            if (n_jump == 1) { list_top(mg, u, true); }   // what this probe holds at its peak (the first list was the first reserve's)
                        }
                    }
                    {   // a graph bigger than its whole card is never a plan (the pipeline's 4 input copies of every card hand-off: 28 GB at 512 tokens on 24 GB)
                        size_t fr = 0, tot = 0;
                        ggml_backend_dev_memory(d, &fr, &tot);
                        static int n_alarm = 0;
                        if (size_unreasonable(s[i], s[i], tot) && n_alarm++ < 4) {
                            LLAMA_LOG_ERROR("%s: SIZE ALARM: the %u-token probe's graph asks %.0f MiB on %s, the card holds %.0f MiB (scheduler copies %d)\n",
                                    __func__, u, s[i] / 1048576.0, ggml_backend_dev_name(d), tot / 1048576.0, ggml_backend_sched_get_n_copies(sched.get()));
                        }
                    }
                    s[i] += scr;
                }
                LLAMA_LOG_WARN("%s: probe %u tokens: %s\n", __func__, u, parts.c_str());
            }
            llama_moe_cache_measure_stream_fork(false);   // behind the scratch: it is computed from the reserve's splits
            if (mg) {
                pts.push_back({ u, s });
                std::sort(pts.begin(), pts.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
            }
            for (const auto & [i, d] : gi) { llama_moe_cache_note_graph_fork(d, u, s[i]); }
            for (const auto & [i, d] : gi) { if (s[i] + ub_gap[i] > llama_moe_cache_alias_room_fork(d, u)) { return false; } }
            return true;
        };
        if (refused > 0) {   // the probe at the refused size against the real reserve's shortfall: what the probes missed on each card
            ub_asked_ctx = nullptr;   // a refused size: the fit steps down only, no back-up to the free-VRAM cut's size
            fits(refused);
            std::string g;
            for (const auto & [i, d] : gi) {
                ub_gap[i] = std::max(ub_gap[i], ub_fit_gap_fork(s[i], llama_moe_cache_alias_room_fork(d, refused), llama_moe_cache_alias_short_fork(d)));
                g += format(" %s %.1f MiB", ggml_backend_dev_name(d), ub_gap[i] / 1048576.0);
            }
            LLAMA_LOG_WARN("%s: the real reserve refused %u tokens: the probes add%s from now on\n", __func__, refused, g.c_str());
        }
        std::string line;
        auto say = [&](uint32_t u, const char * how) {
            if (cparams.moe_cache) {
                g_ub_found.u = u;
                g_ub_found.need.clear();
                for (const auto & [i, d] : gi) { g_ub_found.need.push_back({ d, s[i] + ub_gap[i] }); }
            }
            for (const auto & [i, d] : gi) {
                line += format(" | %s: graph + scratch %.0f MiB%s, room %.0f MiB", ggml_backend_dev_name(d), s[i] / 1048576.0,
                               ub_gap[i] ? format(" + gap %.0f", ub_gap[i] / 1048576.0).c_str() : "", llama_moe_cache_alias_room_fork(d, u) / 1048576.0);
            }
            LLAMA_LOG_WARN("%s: micro-batch from the pools: %u tokens (%s, %d measure-only reserves)%s\n", __func__, u, how, probes, line.c_str());
            llama_moe_decision_fork("stage", "micro-batch size chosen", "");
            if (u >= 512 && memory && cparams.n_ctx > u) {   // the same pass at the context's end: a pass at more cells than the reserve's takes at least the line between the two (none without memory: Clef-2)
                const std::vector<size_t> s0 = s;
                std::fill(s.begin(), s.end(), 0);
                llama_kv_reserve_override_fork(cparams.n_ctx);
                auto mc_end = memory->init_full();
                llama_moe_cache_measure_stream_fork(true);
                ggml_cgraph * me = mc_end ? graph_reserve(u, n_seqs, n_seqs, mc_end.get(), true, s.data()) : nullptr;
                if (me) { for (const auto & [i, d] : gi) { s[i] += llama_moe_cache_graph_scratch_fork(sched.get(), d); } }
                llama_moe_cache_measure_stream_fork(false);
                llama_kv_reserve_override_fork(0);
                if (me) { for (const auto & [i, d] : gi) { llama_moe_cache_note_graph_cells_fork(d, u, s0[i], s[i], cparams.n_ctx); } }
                s = s0;
            }
        };
        // the largest pass without token pieces first: when it fits, pieces cannot cut the pass count (they only cost); else they go on and raise the cap
        void llama_graph_cs_pieces_set_fork(bool on);   // llama-graph.cpp (no header edit)
        llama_graph_cs_pieces_set_fork(false);
        // under the pipeline the scheduler's copies make the graph grow fast with the pass: two small probes first, so the line can rule out sizes no card holds
        // the same when the first reserve's graph was larger than a card (several users of DeepSeek V4.1: a mask over the whole context each)
        const bool huge = std::any_of(gi.begin(), gi.end(), [&](const auto & g) { return card_tot[g.first] > 0 && lt[g.first] > card_tot[g.first]; });
        if ((cparams.pipeline_parallel || huge) && hi > 1024) { fits(512); fits(1024); }
        int n_probe = probes;
        const bool hi_plain = fits(hi);
        bool hi_ok = hi_plain, pieces_on = false;
        if (!hi_plain) {
            const bool measured = probes > n_probe;
            const std::vector<size_t> s_plain = s;
            n_probe = probes;
            llama_graph_cs_pieces_set_fork(true);
            hi_ok = fits(hi);
            pieces_on = true;
            if (!hi_ok && measured && probes > n_probe) {   // both measured: pieces that save nothing where the room is short only slow the experts
                std::vector<size_t> pv, sv, gv, rv;
                for (const auto & [i, d] : gi) { pv.push_back(s_plain[i]); sv.push_back(s[i]); gv.push_back(ub_gap[i]); rv.push_back(llama_moe_cache_alias_room_fork(d, hi)); }
                pieces_on = ub_pieces_help_fork(hi, pv.data(), sv.data(), gv.data(), rv.data(), sv.size());
                if (!pieces_on) { llama_graph_cs_pieces_set_fork(false); s = s_plain; }
            }
        }
        LLAMA_LOG_WARN("%s: token pieces %s (a %u-token pass %s without them%s)\n", __func__, pieces_on ? "on" : "off", hi, hi_plain ? "fits" : "does not fit",
                hi_plain || pieces_on ? "" : ", and they save nothing on the tightest card");
        if (hi_ok) {
            // The free-VRAM cut of the first reserve is made before the pools lend anything and can sit well below what they hold (two cards, GLM 3.0: 10144 tokens where 13024 fit, so a
            // 12k prompt took two passes, each with the whole fixed cost of a pass). Back up along the line through the origin per card, at most to the size asked; a probe that does not fit steps down 1/32.
            const uint32_t asked = ub_asked_ctx == this ? ub_asked : 0;
            std::vector<size_t> sv, gv, rv;
            for (const auto & [i, d] : gi) { sv.push_back(s[i]); gv.push_back(ub_gap[i]); rv.push_back(llama_moe_cache_alias_room_fork(d, hi)); }
            uint32_t up = ub_up_fork(hi, asked, sv.data(), gv.data(), rv.data(), sv.size());
            if (up > 0) {
                for (int k = 0; k < 3 && up >= hi + 32; ++k, up -= std::max<uint32_t>(32, up / 32 / 32 * 32)) {
                    if (fits(up)) { say(up, "above the free-VRAM cut"); return up; }
                }
                fits(hi);   // the sizes of the answer for the log line
            }
            say(hi, "the configured size fits");
            return hi;
        }
        const std::vector<size_t> s_hi = s;
        uint32_t lo = 0, bad = hi;
        const uint32_t u1 = std::max<uint32_t>(512, hi / 2 / 32 * 32);
        if (u1 < hi) {
            if (fits(u1)) { lo = u1; } else { bad = u1; }
        }
        if (lo == 0 && bad <= 512) {
            say(0, "not even 512 tokens fit");
            return 0;
        }
        if (lo > 0) {   // the line through the two sizes, per card, against the card's room at each size: the first probe
            uint32_t a0 = lo, b0 = bad;
            while (b0 - a0 > 32) {
                const uint32_t m = (a0 + b0) / 2 / 32 * 32;
                bool ok = true;
                for (const auto & [i, d] : gi) {
                    const double b = s_hi[i] > s[i] ? (double) (s_hi[i] - s[i]) / (double) (hi - u1) : (double) s_hi[i] / (double) hi;
                    const double a = (double) s_hi[i] - b * (double) hi;
                    if (a + b * (double) m + (double) ub_gap[i] > (double) llama_moe_cache_alias_room_fork(d, m)) { ok = false; }
                }
                if (ok) { a0 = m; } else { b0 = m; }
            }
            if (a0 > lo && a0 < bad) {
                if (fits(a0)) { lo = a0; } else { bad = a0; }
                if (lo == a0 && a0 + 32 < bad) {   // the line was right if the next step does not fit
                    if (fits(a0 + 32)) { lo = a0 + 32; } else { bad = a0 + 32; }
                }
            }
        }
        while (bad - lo > 32) {
            const uint32_t m = std::max<uint32_t>(512, (lo + bad) / 2 / 32 * 32);
            if (m <= lo || m >= bad) { break; }
            if (fits(m)) { lo = m; } else { bad = m; }
        }
        if (lo > 0) { fits(lo); }   // the sizes of the answer for the log line
        say(lo, lo > 0 ? "the largest that fits" : "not even 512 tokens fit");
        return lo;
    };
    if (!moe_alias_bufs.empty() && !model.no_alloc() && ub_fitted != this && n_tokens > 512) {
        ub_fitted = this;
        const uint32_t u = fit_ub(n_tokens, 0);
        // the largest pass a call may take is what the pool holds; each call takes its own by the pass planner (decode). Earlier it was fixed here at the best one of a prompt as
        // long as the context, from one probe layer's times: 1225 tokens for Qwen3.8 27B where 4096 fit. --moe pipe-dense-pass=N: every pass N tokens (a sweep)
        const uint32_t pd_force = [] { const char * o = llama_moe_get_opt("pipe-dense-pass"); return o ? (uint32_t) std::max(0, atoi(o)) : 0u; }();
        if (const uint32_t p = llama_pipe_dense(cparams.pipeline_parallel && cparams.moe_cache, model.hparams.n_expert == 0, llama_moe_get_opt("dense-split")) ? (pd_force ? (u >= pd_force ? pd_force : 0) : u) : 0; p > 0) {
            llama_moe_decision_fork("pipeline", "on", format("a dense model on several cards: they overlap passes of %u tokens (%u fit)", p, u).c_str());
            void llama_graph_cs_pieces_set_fork(bool on);   // llama-graph.cpp (no header edit)
            llama_graph_cs_pieces_set_fork(false);
            llama_moe_cache_pipe_set_fork(true);
            cparams.n_ubatch = p;
            sched_need_reserve = true;
            sched_reserve();
            return;
        }
        // the pipeline's input copies (one set per card) leave room for a smaller pass than the configured one: its overlap then costs more than it gains
        // (Llama 4 Scout two-card dense split: 6624-token passes with it, 16384 without; 91 against 176 prompt t/s). Off, and measured again
        if (cparams.pipeline_parallel && u < n_tokens) {
            llama_moe_decision_fork("pipeline", "off", format("its input copies leave room for %u-token passes, %u without them", u, n_tokens).c_str());
            cparams.pipeline_parallel = false;
            if (cparams.moe_cache) { llama_dsplit_resident_fork(model, false); llama_moe_cache_pipe_set_fork(false); }
            sched_new({
                /*.max_nodes  =*/ max_nodes,
                /*.parallel   =*/ false,
                /*.op_offload =*/ cparams.op_offload,
            });
            apply_moe_alias();
            llama_moe_cache_drop_estimates_fork();
            ub_fitted = nullptr;
            sched_need_reserve = true;
            sched_reserve();
            return;
        }
        if (u >= 512 && u != n_tokens) {
            cparams.n_ubatch = u;
            sched_need_reserve = true;
            sched_reserve();
            return;
        }
    }

    // fork: a draft's graphs go into its area of the target's pool
    if (cparams.ctx_other && !cparams.moe_cache && !model.no_alloc() && !llama_moe_cache_alias_buffers_fork().empty()) {   // only with a pool to lend from
        (void) draft_area_fork(n_tokens, n_seqs, n_outputs_pp, mctx.get());
    }
    const bool draft_in_area = cparams.ctx_other && !cparams.moe_cache && !model.no_alloc() && !llama_moe_cache_alias_buffers_fork().empty();
    // fork: nothing is allocated for a prompt graph before the pool can lend it. The context is made before the expert cache starts, and its
    // reserve of the full prompt graph took real buffers the pool's start then gave back: the 8 GB laptop Qwen4 (no page file: the commit limit is the RAM) 3283 MiB on the
    // card and 662 MiB of pinned host memory at 16384 tokens, and 4.5 GiB of the commit stayed taken after it, so the RAM pool stopped at 6.4 of the 11.7 GiB
    // its experts need and decode fell from 35-38 to 26 o/s. Until the cache has started the prompt reserves only measure (as a draft in its area); the decode
    // graph is reserved for real, and a graph that runs before the pool exists grows the allocator once. Not when the pool will not lend (pre_pool_alias_fork).
    const bool pre_pool = cparams.moe_cache && !cparams.moe_cache_started && !model.no_alloc() && pre_pool_alias_fork(cparams.moe_predict);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        // fork, --moe staging=0: the reserve is the graph the fit measured, a prompt pass's stream into the cache's blocks (a plain call's graph of that size does
        // not fit the lent blocks: the fit stepped down 32 tokens per failed reserve, from 7936 to the plain graph's 4704)
        if (!moe_alias_bufs.empty()) { llama_moe_cache_measure_stream_fork(true); }
        // a draft in its area: the prompt reserve only measures (the area grows to a graph when it runs)
        extern std::map<ggml_backend_dev_t, size_t> g_dense_graph_b_fork;   // llama-moecache-fork.cpp: the pool of a dense model is sized with it (dense_pool_start)
        const bool dense_sz = pre_pool;   // with experts: the room behind the dense split's copies (split_copies_fit_fork)
        std::vector<size_t> pp_sz(backend_ptrs.size(), 0);
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc() || draft_in_area || pre_pool, model.no_alloc() ? backend_buf_exp_size.data() : dense_sz ? pp_sz.data() : nullptr);
        if (dense_sz) { for (size_t i = 0; i < pp_sz.size(); ++i) { size_t & g = g_dense_graph_b_fork[ggml_backend_get_device(backend_ptrs[i])]; g = std::max(g, pp_sz[i]); } }
        { void llama_mem_ledger_fork(const char *); llama_mem_ledger_fork("after the first prompt reserve"); }
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                if (cparams.moe_cache) { llama_dsplit_resident_fork(model, false); llama_moe_cache_pipe_set_fork(false); }   // the dense split may take passes again
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                apply_moe_alias();
                // the micro-batch fit measured the pipeline's graphs (4 input copies of every card hand-off): measure again without it. Kept, those
                // sizes starved the KV of every cell (Llama 4 Scout two-card dense split: 28 GB fixed on CUDA0 at 512 tokens, the request failed)
                if (ub_fitted == this) {
                    llama_moe_cache_measure_stream_fork(false);
                    llama_moe_cache_drop_estimates_fork();
                    ub_fitted = nullptr;
                    sched_need_reserve = true;
                    sched_reserve();
                    return;
                }
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            llama_moe_cache_measure_stream_fork(false);
            if (!gf && !moe_alias_bufs.empty()) {   // the graph does not fit in the lent blocks: the largest that does (computed), or the alias off
                // measure-only fits (fit_ub) can pass where the real reserve fails; every retry pins the host inputs again (GLM 3.0, mirror-pool=0: 3.7 s each, 11 steps of 32 tokens = 41 s of load)
                // shortcut: a fixed 1/32 step gives up to 3% of the pass, replace with the real reserve's own shortfall when it reports one
                ub_asked_ctx = nullptr;   // a refused size: the fit steps down only
                const uint32_t u = n_tokens > 512 ? fit_ub(std::max<uint32_t>(512, n_tokens - std::max<uint32_t>(32, n_tokens / 32 / 32 * 32)), 0) : 0;
                if (u >= 512) {
                    cparams.n_ubatch = u;
                    sched_need_reserve = true;
                    sched_reserve();
                    return;
                }
                if (moe_alias_shrink_fork(false, true, 0, 0)) {
                    sched_reserve();
                    return;
                }
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        llama_moe_cache_measure_stream_fork(false);
        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // the margin covers the small graphs that need more than the measured one, and the alignment and padding of the banks
    for (const auto & [backend, need] : borrow_need) {
        const size_t ib     = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t have   = model.no_alloc() ? backend_buf_exp_size[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        const size_t margin = need/4;
        LLAMA_LOG_INFO("%s: %s compute buffer = %.2f MiB, the small ubatches need %.2f MiB + %.2f MiB margin\n", __func__,
                ggml_backend_name(backend), have/1024.0/1024.0, need/1024.0/1024.0, margin/1024.0/1024.0);
        moe_cache->borrow(backend, have > need + margin ? have - need - margin : 0, model.no_alloc());
    }

    // fill the MoE cache after borrowing, before the first graph; no_alloc probes skip it
    if (sched_created && !sched_child && moe_cache && memory &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training && !model.no_alloc()) {
        moe_cache->warmup();
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
        { void llama_mem_ledger_fork(const char *); llama_mem_ledger_fork("after the decode graph's reserve"); }
    }

    // The pinned host buffer of a pass (the attention masks and other inputs that live in host memory) grows with the pass tokens u and the cells k. Measure how, from the real graph of this
    // model, with three small measure-only reserves (nothing is allocated, so nothing can stall): (256, k1) and (512, k1) give c and the per-token bytes at k1; (256, k2) gives how they grow
    // with the cells. H = u * (a * k + b) + c then holds for any model (any mask type, any number of masks) and the pass cap divides the live pinnable budget by it.
    if (!g_host_cal) {
        static int said = 0;
        if (said++ < 3) { LLAMA_LOG_WARN("%s: host calibration check: moe_cache %d, no_alloc %d, memory %d\n", __func__, (int) cparams.moe_cache, (int) model.no_alloc(), (int) (memory != nullptr)); }
    }
    if (cparams.moe_cache && !model.no_alloc() && !g_host_cal && memory) {
        int cpu_i = -1;
        for (size_t bi = 0; bi < backend_ptrs.size(); ++bi) {
            if (ggml_backend_dev_type(ggml_backend_get_device(backend_ptrs[bi])) == GGML_BACKEND_DEVICE_TYPE_CPU) { cpu_i = (int) bi; break; }
        }
        if (cpu_i >= 0) {
            g_host_cal = true;   // measured once, when the cache is on and the memory exists
            auto measure = [&](uint32_t u, uint32_t k) -> double {
                llama_kv_reserve_override_fork(k);
                auto mc = memory->init_full();
                std::vector<size_t> sz(backend_ptrs.size(), 0);
                graph_reserve(u, n_seqs, n_seqs, mc.get(), true, sz.data());   // every user in it, as the full memory: DeepSeek keeps a store per user
                llama_kv_reserve_override_fork(0);
                return (double) sz[cpu_i];
            };
            // four points: H = u x (a x k + b) + d x k + c; d holds what grows with the cells alone (the k-pool indexer's pool index lists, GLM-5.3 and
            // Qwen3.8-Flash-Next), which three points would have folded into b
            const double k1 = 32768, k2 = 65536, u1 = 256, u2 = 512;
            const double h11 = measure((uint32_t) u1, (uint32_t) k1), h21 = measure((uint32_t) u2, (uint32_t) k1);
            const double h12 = measure((uint32_t) u1, (uint32_t) k2), h22 = measure((uint32_t) u2, (uint32_t) k2);
            const double s1 = (h21 - h11) / (u2 - u1);               // bytes per pass token at k1 cells
            const double s2 = (h22 - h12) / (u2 - u1);               // bytes per pass token at k2 cells
            g_host_a = std::max(0.0, (s2 - s1) / (k2 - k1));
            g_host_b = std::max(0.0, s1 - g_host_a * k1);
            const double r1 = h11 - u1 * s1, r2 = h12 - u1 * s2;     // what does not grow with the tokens, at k1 and k2
            g_host_d = std::max(0.0, (r2 - r1) / (k2 - k1));
            g_host_c = std::max(0.0, r1 - g_host_d * k1);
            g_host_ok = h21 > 0 && s1 > 0;
            if (g_host_ok) { llama_moe_cache_mask_bpc_fork(g_host_a); }
            {   // the logits: bytes a graph holds per output token, from the graph (512 tokens, every one an output against one output). The card whose compute
                // buffer grows with the outputs holds the head: the first GPU's buffer alone read 0 when the output layer sat on another card, and a pass with
                // many output rows was then lent no room for them (Inkling 2 Mini perplexity: NaN from an expert layer)
                auto all_bytes = [&](uint32_t nout) {
                    llama_kv_reserve_override_fork(4096);
                    auto mc = memory->init_full();
                    std::vector<size_t> sz(backend_ptrs.size(), 0);
                    graph_reserve(512, n_seqs, nout, mc.get(), true, sz.data());
                    llama_kv_reserve_override_fork(0);
                    return sz;
                };
                const std::vector<size_t> s_all = all_bytes(512), s_one = all_bytes(n_seqs);
                double row_b = 0.0;
                std::string per;
                for (size_t bi = 0; bi < backend_ptrs.size(); ++bi) {
                    const double d = s_all[bi] > s_one[bi] ? (double) (s_all[bi] - s_one[bi]) / (512.0 - n_seqs) : 0.0;
                    per += format("%s%s %.1f / %.1f MiB", per.empty() ? "" : ", ", ggml_backend_name(backend_ptrs[bi]), s_all[bi] / 1048576.0, s_one[bi] / 1048576.0);
                    if (ggml_backend_dev_is_gpu(ggml_backend_get_device(backend_ptrs[bi]))) { row_b = std::max(row_b, d); }
                }
                llama_moe_cache_out_row_fork(row_b);
                LLAMA_LOG_WARN("%s: a graph holds %.0f KiB per output token (the logits; 512 tokens with 512 outputs / with %u: %s)\n", __func__, row_b / 1024.0, n_seqs, per.c_str());
            }
            LLAMA_LOG_WARN("%s: host buffer of a pass: %.0f MiB at (%.0f tokens, %.0f cells), %.0f MiB at (%.0f, %.0f), %.0f MiB at (%.0f, %.0f), %.0f MiB at (%.0f, %.0f) -> %.3f bytes per token per cell + %.0f bytes per token + %.3f bytes per cell + %.0f KiB\n", __func__,
                    h11 / 1048576.0, u1, k1, h21 / 1048576.0, u2, k1, h12 / 1048576.0, u1, k2, h22 / 1048576.0, u2, k2, g_host_a, g_host_b, g_host_d, g_host_c / 1024.0);
            { void llama_mem_ledger_fork(const char *); llama_mem_ledger_fork("after the context's graph reserves"); }
        }
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        if (!moe_alias_bufs.empty()) { llama_moe_cache_measure_stream_fork(true); }   // fork, --moe staging=0: the stream graph again (see the first pp reserve); the alias fit below reads this reserve
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc() || draft_in_area || pre_pool);
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc() || draft_in_area || pre_pool);   // fork: a draft in its area measures only, and a context before its pool
        };
        llama_moe_cache_measure_stream_fork(false);

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    if (!moe_alias_bufs.empty() && !model.no_alloc()) {
        const llama_moe_alias_fit_fork fit = llama_moe_cache_alias_fit_fork(sched.get(), (int32_t) n_tokens);
        if (!fit.graph && n_tokens > 512) {   // the graph does not fit (the pool changed since the micro-batch was computed): the largest that does
            const uint32_t u = fit_ub(n_tokens - 32, n_tokens);
            if (u >= 512) {
                cparams.n_ubatch = u;
                sched_need_reserve = true;
                sched_reserve();
                return;
            }
        }
        if (moe_alias_shrink_fork(fit.graph, fit.stage, fit.need, fit.cap)) {
            sched_reserve();
            return;
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

// fork: the context whose decode call is running on this thread (decode sets it after counting the call's tokens, an RAII guard restores the one before).
// A synchronize inside the call waits for the GPU and books nothing: it booked the call as done at that moment, and the call's real end not at all.
// Inkling 2 Mini + DSpark 16k: a sync 23 ms into the call taught the pass planner 16380 tokens in 23 ms (714846 t/s); the same class as the
// sched_reserve sync before the count (decode, below)
static thread_local const llama_context * g_call_ctx_fork = nullptr;

static int64_t g_queued_call_fork = 0;   // fork: tokens of the last decode call that n_queued_tokens holds

void llama_context::synchronize() {
    if (!sched) {
        return;
    }
    if (g_call_ctx_fork == this) {
        ggml_backend_sched_synchronize(sched.get());
        return;
    }

    { extern int64_t g_st_sync_us; static const bool st = getenv("LLAMA_STEP_TIME") != nullptr; const int64_t t0 = st ? ggml_time_us() : 0;
      ggml_backend_sched_synchronize(sched.get());
      if (st) { g_st_sync_us += ggml_time_us() - t0; } }   // dev: GPU wait between decode calls, kept apart from the host's own work
    // fork: a wait in the middle of this context's own call (a nested draft call waits for the target's graphs): the call is not done, its report waits
    // for the synchronize after it (it reported the whole call after its first pass: planner learning and the KV zone took a wrong call)
    if (decode_in_progress_fork(this)) {
        return;
    }
    { void llama_tokdbg_done_fork(void); if (!(cparams.ctx_other != nullptr && !cparams.moe_cache)) { llama_tokdbg_done_fork(); } }   // fork: the token debugger: the call's result is on the host

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        thread_tune_feed(ggml_time_us() - t_compute_start_us);
        {   // planner log: one line per 64 decode tokens, the context position and the time per token there (tools/decision_db.py reads it; user
            // "tok pos and token time at that pos"); one formatted line per 64 tokens through the async log, nothing on the token's own path
            static int64_t win_us = 0; static int win_n = 0;
            win_us += ggml_time_us() - t_compute_start_us;
            if (++win_n == 64) {
                LLAMA_LOG_WARN("TOKTIME decode pos=%d n=%d ms_tok=%.3f threads=%u\n", memory ? (int) memory->seq_pos_max(0) : -1, win_n, win_us / 1e3 / win_n, cparams.n_threads);
                win_us = 0; win_n = 0;
            }
        }
        n_eval++;
        // fork: the rows the NEXT token gathers from lazy row tables (Qwen3.8's PLE n-grams: 16 rows of a 27 GB table, read by O_DIRECT on this thread in
        // set_inputs with the card idle, 80 to 610 us a token in a clean-state cell) are read on the row reader from here, while the caller samples and the
        // next call sets up: for the token the backend sampler picked, else for the 4 candidates with the highest logits. The next pass's fill takes what the
        // job holds and reads the rest as before; rows of candidates that were not picked are dropped with the job. LLAMA_ROWREAD_CAND=0: off (A/B).
        // shortcut: only with backend sampling (-bs: the candidates are on the host); from host logits when a helper thread finds the top ones
        static const bool cand_on = !getenv("LLAMA_ROWREAD_CAND") || atoi(getenv("LLAMA_ROWREAD_CAND")) != 0;
        if (cand_on && g_row_cand_ok && !cparams.ctx_other && memory && n_outputs == 1 && !sampling.samplers.empty()) {
            g_row_cand_ok = false;
            llama_token cand[4];
            uint32_t    n_cand = 0;
            if (sampling.sampled.has_data() && sampling.sampled.size >= 1 && sampling.sampled.data[0] >= 0) {
                cand[n_cand++] = sampling.sampled.data[0];
            } else if (sampling.candidates.has_data() && !sampling.candidates_count.empty() && sampling.candidates_count[0] > 0) {
                const uint32_t nc = sampling.candidates_count[0];
                const llama_token * ids = sampling.candidates.data;
                const float * lg = sampling.logits.has_data() && !sampling.logits_count.empty() && sampling.logits_count[0] == nc ? sampling.logits.data : nullptr;
                float best[4];
                for (uint32_t k = 0; k < nc; ++k) {
                    if (ids[k] < 0) { continue; }
                    const float v = lg ? lg[k] : -(float) k;   // no logits beside them: the order they came in
                    uint32_t at = n_cand;
                    while (at > 0 && best[at - 1] < v) { --at; }
                    if (at >= 4) { continue; }
                    for (uint32_t m = std::min<uint32_t>(n_cand, 3); m > at; --m) { best[m] = best[m - 1]; cand[m] = cand[m - 1]; }
                    best[at] = v; cand[at] = ids[k];
                    n_cand = std::min<uint32_t>(n_cand + 1, 4);
                }
            }
            if (n_cand > 0) {
                llama_pos      pos[4];
                int32_t        nsi[4];
                llama_seq_id   sid[4];
                llama_seq_id * sidp[4];
                for (uint32_t k = 0; k < n_cand; ++k) { pos[k] = g_row_cand_pos + 1; nsi[k] = 1; sid[k] = g_row_cand_seq; sidp[k] = &sid[k]; }
                llama_ubatch nxt = {};
                nxt.b_equal_seqs = 1; nxt.n_tokens = n_cand; nxt.n_seq_tokens = n_cand; nxt.n_seqs = 1; nxt.n_seqs_unq = 1; nxt.n_pos = 1;
                nxt.token = cand; nxt.pos = pos; nxt.n_seq_id = nsi; nxt.seq_id = sidp;
                llama_rowread_next_fork((int) model.arch, model, memory.get(), nxt);
            }
        }
    } else if (n_queued_tokens > 1 && !call_is_pass((int64_t) n_queued_tokens, (int64_t) n_outputs, cparams.ctx_other != nullptr, k_pass_granule, (int64_t) GGML_BELL_WIDE_TOK * cparams.n_seq_max)) {
        // fork: a decode call of a few tokens (the verify call of a draft window, a draft context's catch-up): tokens evaluated, no prompt pass to report
        // or to learn from (the split's and the pass planner's reports below read the cards' prompt counters and wrote the state file on every such call)
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval += n_queued_tokens;
    } else if (n_queued_tokens > 1) {
        llama_kernel_ab_feed_fork(-2);
        g_thr_cpu_bytes = -1;   // a prompt call's bytes are no decode token's work: the next token starts the thread search's byte counts afresh
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        if (!fork_resident && g_decode_depth == 0) {   // a draft's call inside the target's call: no sample of the target's split or pass planner
            llama_dsplit_report_fork(n_queued_tokens, ggml_time_us() - t_compute_start_us);   // fork: --moe dense-split=auto learns which configuration is faster
            // several users: calls of different lengths before one wait (3968 + 1664 + 2560) are no sample of a pass length
            if (cparams.n_seq_max == 1 || g_queued_call_fork <= 0 || n_queued_tokens % g_queued_call_fork == 0)
            llama_moe_cache_prefill_report_fork((uint32_t) n_queued_tokens, ggml_time_us() - t_compute_start_us);   // fork: the pass planner learns the compute per token
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        if (split_by_pass_on()) { MATRIX_SPLIT_CTX(ms); matrix_merge_fork(ms, false); }   // fork: a shift of the KV and the reserve after it run on the whole layers

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        draft_park_drop(this, false); tgt_park_drop(this, false, true);
        for (auto & res : gf_res_prev) {
            res->reset();
        }
        gf_res_prev_active = nullptr;

        // the memory update graphs use the compute buffer without the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        std::vector<size_t> sizes_prev;
        for (ggml_backend_t backend : backend_ptrs) {
            sizes_prev.push_back(ggml_backend_sched_get_buffer_size(sched.get(), backend));
        }

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }

        // the memory module can raise its worst case with an update
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            const size_t size = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
            if (size > sizes_prev[i]) {
                backend_buf_exp_size[i] = size;
                LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                        ggml_backend_buft_name(backend_buft[i]), size / 1024.0 / 1024.0);
            }
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

// fork (--moe mtp-fold=1): what the last call's graph picked: per output row its position, the card's top token and the MTP layer's draft behind it
struct mtp_fold_row { llama_pos pos; int32_t pick, draft; };
static std::mutex g_mtp_fold_mtx;
static std::unordered_map<const llama_context *, std::vector<mtp_fold_row>> g_mtp_fold_rows;
static void ctx_forget_fork(const llama_context * ctx) {
    { std::lock_guard<std::mutex> lk(g_mtp_fold_mtx); g_mtp_fold_rows.erase(ctx); }
    std::lock_guard<std::mutex> lk(g_ctx_rec_mtx);
    g_pipe_cells.erase(ctx); g_pipe_pass_cap.erase(ctx); g_pipe_wait_ctx.erase(ctx); g_sampler_reserve_fork.erase(ctx);
}
// the draft for the token after `tok`, when `tok` (the token sampled from the row at `pos`) is the one the card picked there; else -1
llama_token llama_mtp_fold_draft_fork(const llama_context * ctx, llama_pos pos, llama_token tok);
LLAMA_API llama_token llama_mtp_fold_draft_fork(const llama_context * ctx, llama_pos pos, llama_token tok) {
    std::lock_guard<std::mutex> lk(g_mtp_fold_mtx);
    const auto it = g_mtp_fold_rows.find(ctx);
    static int n_said = 0;   // why a round got no draft (each such round runs one row): the first 24 cases
    auto say = [&](const char * why, int32_t pick) {
        if (n_said++ < 24) {
            std::string have;
            if (it != g_mtp_fold_rows.end()) { for (const auto & r : it->second) { have += format(" %d:%d>%d", (int) r.pos, r.pick, r.draft); } }
            LLAMA_LOG_WARN("%s: no draft at pos %d behind token %d: %s (pick %d; rows pos:pick>draft%s)\n", __func__, (int) pos, tok, why, pick, have.c_str());
        }
    };
    if (it == g_mtp_fold_rows.end()) { say("no rows", -1); return -1; }
    for (const auto & r : it->second) {
        if (r.pos == pos) {
            if (r.pick != tok) { say("the sampled token is not the card's pick", r.pick); return -1; }
            return r.draft;
        }
    }
    say("no row at that position", -1);
    return -1;
}

float * llama_context::get_embeddings_span(int32_t span) {
    auto it = embd_span.find(span);
    if (it == embd_span.end()) {
        return nullptr;
    }

    return it->second.data();
}

void llama_context::output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span) {
    ggml_backend_t backend_embd = result_backend_fork(this, sched.get(), backend_cpu, t_embd_span);
    GGML_ASSERT(backend_embd != nullptr);

    const auto spans = llama_ubatch_get_spans(ubatch);
    GGML_ASSERT((int64_t) spans.size() <= t_embd_span->ne[1]);

    const size_t n_row = t_embd_span->ne[0];
    for (size_t s = 0; s < spans.size(); ++s) {
        auto & out = embd_span[spans[s].id];
        out.resize(n_row);
        ggml_backend_tensor_get_async(backend_embd, t_embd_span, out.data(), s*n_row*sizeof(float), n_row*sizeof(float));
    }
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_nextn();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

bool llama_context::set_mtp_dsa_index_share(bool enabled) {
    if (model.arch != LLM_ARCH_GLM5_NEXT || cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP || memory == nullptr) {
        return false;
    }

    enabled = enabled && model.hparams.indexer_index_share_mtp;

    auto * mem = static_cast<llama_memory_hybrid_idx *>(memory.get());
    if (mem->get_mtp_dsa_index_share() != enabled) {
        mem->set_mtp_dsa_index_share(enabled);
        sched_need_reserve = true;
    }

    return enabled;
}

bool llama_context::set_mtp_dsa_selection(const int32_t * data, size_t size) {
    if (model.arch != LLM_ARCH_GLM5_NEXT || cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP || memory == nullptr) {
        return false;
    }

    auto * mem = static_cast<llama_memory_hybrid_idx *>(memory.get());
    if (!mem->get_mtp_dsa_index_share()) {
        return false;
    }

    mem->set_mtp_dsa_selection(data, size);
    return true;
}

const int32_t * llama_context::get_mtp_dsa_selection(size_t * size) {
    if (size != nullptr) {
        *size = 0;
    }
    if (mtp_dsa_sel_raw.empty() || mtp_dsa_sel_raw.size() != mtp_dsa_sel_mask.size() || mtp_dsa_sel_width == 0) {
        return nullptr;
    }
    GGML_ASSERT(memory != nullptr && model.arch == LLM_ARCH_GLM5_NEXT);
    GGML_ASSERT(mtp_dsa_sel_raw.size() == mtp_dsa_sel_width*mtp_dsa_sel_seq.size());

    auto * mem = static_cast<llama_memory_hybrid_idx *>(memory.get());
    auto * mem_idx = mem->get_mem_idx();
    GGML_ASSERT(mem_idx != nullptr);

    mtp_dsa_sel.resize(mtp_dsa_sel_raw.size());
    for (size_t row = 0; row < mtp_dsa_sel_seq.size(); ++row) {
        const llama_seq_id seq_id = mtp_dsa_sel_seq[row];
        GGML_ASSERT(seq_id >= 0);
        const auto & cells = mem_idx->get_cache()->get_cells(seq_id);

        for (size_t j = 0; j < mtp_dsa_sel_width; ++j) {
            const size_t i = row*mtp_dsa_sel_width + j;
            const int32_t cell = mtp_dsa_sel_raw[i];
            if (mtp_dsa_sel_mask[i] != 0.0f) {
                mtp_dsa_sel[i] = -1;
                continue;
            }
            GGML_ASSERT(cell >= 0 && (uint32_t) cell < cells.size());
            GGML_ASSERT(!cells.is_empty((uint32_t) cell) && cells.seq_has((uint32_t) cell, seq_id));
            mtp_dsa_sel[i] = cells.pos_get((uint32_t) cell);
        }
    }
    if (size != nullptr) {
        *size = mtp_dsa_sel.size();
    }
    return mtp_dsa_sel.data();
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    layer_inp_slots_empty();
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

// Decode thread autotune. The default count is a formula (cores minus one per GPU); the best count depends on the CPU, its
// memory and how much of the model runs on it. Every `hold` tokens: candidates {base, base-2, base+2} in interleaved
// 32-token slices (3 rounds, 8 warm-up tokens each). Decode times are noisy and correlated, so the decision uses slice means
// paired by round: a candidate must beat the base in EVERY round (by half the base's own spread, 0.5-3%), the cycle is void when the base's own slices differ by
// more than 25%, and a candidate must win two cycles in a row before it replaces the base. The interval doubles (4096 ..
// 65536 tokens) while the base is confirmed. LLAMA_THREAD_AUTOTUNE=0 turns it off.
// the tuned thread counts of this model on this machine are kept in the state file as "<default> <tuned>", valid while the default
// is unchanged: a short session (one reply, no time for a cycle) starts from what an earlier one found
// how much of the expert work runs on the CPU, in quarters of the layers (4 = all of it, the --cpu-moe case)
// RAM the CPU computes from: also the CPU's repacked weights (their buffer is no host buffer; OLMoE Q4 without a card counted as "all on the cards" and got no search)
static bool buffer_in_ram(ggml_backend_buffer_t buf) {
    if (ggml_backend_buffer_is_host(buf)) { return true; }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf));
    return dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
}
static int threads_cpu_quarter(const llama_model & model) {
    int n = 0, host = 0;
    for (const auto & l : model.layers) {
        if (l.ffn_up_exps && l.ffn_up_exps->buffer) { n++; host += buffer_in_ram(l.ffn_up_exps->buffer) ? 1 : 0; }
    }
    return n > 0 ? (4 * host + n / 2) / n : 4;
}

// key of a tuned count: the card set and links it was tuned on (place.g<gpus>.<id>.v3) and the CPU share of the experts
static std::string threads_key(const llama_model & model, const char * key) {
    const std::string & pl = moe_state_place();
    const int q = threads_cpu_quarter(model);
    return (pl.empty() ? std::string() : pl + ".") + (q >= 4 ? std::string(key) : std::string(key) + "_cpu" + std::to_string(q));
}

static int threads_saved(const llama_model & model, const char * key, int dflt) {
    // ini-fix: no saved count: every start searches from the same default (a saved count, re-explored every 8th session, made a start depend on how
    // many sessions came before it)
    if (true) { (void) model; (void) key; (void) dflt; return 0; }
    std::string v;
    int d = 0, t = 0;
    return moe_state_get(moe_state_section(model), key, v) && sscanf(v.c_str(), "%d %d", &d, &t) == 2 && d == dflt && t >= 2 ? t : 0;
}

// how many sessions used this saved value: it is explored again every 8th session, the others start from it and measure nothing
static int threads_runs_bump(const llama_model & model, const char * key) {
    if (true) { (void) model; (void) key; return 0; }   // ini-fix: see threads_saved
    std::string v;
    int n = 0;
    if (moe_state_get(moe_state_section(model), key, v)) { n = atoi(v.c_str()); }
    n++;
    moe_state_set(moe_state_section(model), { { key, std::to_string(n) } });
    return n;
}

static void threads_save(const llama_model & model, const char * key, int dflt, int tuned) {
    if (true) { (void) model; (void) key; (void) dflt; (void) tuned; return; }   // ini-fix: see threads_saved
    moe_state_set(moe_state_section(model), { { key, std::to_string(dflt) + " " + std::to_string(tuned) } });
}

// The decode thread search's walk, stored per model under the card set's place key (threads_key: the cards and their backend), so the next server starts where this
// one got to: "<computed start> <count> <phase> <server starts> <comparisons>". Phase (thread_plan): w the next answer compares the count with its
// half, q with the count between, u with 3/2 of it, a with all the threads, s settled. Read only
// for the same computed start (a CPU mask or no GPUs change it); every 8th start walks again from the computed start, so a stored count is checked, not kept forever.
// Comparisons, the last 8, newest last: "<count>/<half><+ the half won, - it lost, = undecided>".
struct thread_walk { int start = 0, n = 0, starts = 0; char st = 'w'; std::string hist; };
static thread_walk g_thr_walk;   // one decoding context per process (as the search's own state)
// The thread search before the first request (llama_thread_start_begin_fork, src/llama-threadstart-fork.h). can: the context `ctx` may run it (set_thread_autotune);
// on: its tokens are running; fresh: the next token is its first (it ran on the count of before)
struct thread_start_state { const llama_context * ctx = nullptr; bool can = false, on = false, fresh = false; int tokens = 0, cores = 0, need = 0; thread_ladder lad; };
static thread_start_state g_thr_start;
// this context's thread search will run before the first request: the server is still before it (llama_kernel_pick_in_warmup_fork) and nothing switched it off
static bool thread_start_due(const llama_context * ctx) {
    bool llama_kernel_pick_in_warmup_fork(void);
    const char * o = moe_opt("thr-at-start");   // --moe thr-at-start=0: the search inside the answers, as earlier
    return g_thr_start.can && g_thr_start.ctx == ctx && !(o && atoi(o) == 0) && llama_kernel_pick_in_warmup_fork();
}
// --moe thr-start=sat (A/B): with GPUs the walk starts at the threads that
// saturate the RAM read rate (the start-up probe, measured at every start in this mode), not at the true cores; its walk is stored apart, and a stored walk
// counts when its start is within an eighth of this start's (the probe scatters: 21-25 on the two-card machine)
static bool g_thr_sat = false;
static const char * thread_walk_key() { return g_thr_sat ? "threads_walk_sat" : "threads_walk"; }

static bool thread_walk_load(const llama_model & model, thread_walk & w) {
    std::string v;
    if (!moe_state_get(moe_state_section(model), threads_key(model, thread_walk_key()), v)) { return false; }
    char st = 0; int used = 0;
    if (sscanf(v.c_str(), "%d %d %c %d %n", &w.start, &w.n, &st, &w.starts, &used) < 4 || !strchr("wquas", st) || w.n < 1) { return false; }
    w.st = st; w.hist = used > 0 && (size_t) used < v.size() ? v.substr((size_t) used) : std::string();
    return true;
}

static void thread_walk_store(const llama_model & model, const thread_walk & w) {
    moe_state_set(moe_state_section(model), { { threads_key(model, thread_walk_key()),
        std::to_string(w.start) + " " + std::to_string(w.n) + " " + w.st + " " + std::to_string(w.starts) + (w.hist.empty() ? "" : " " + w.hist) } });
}

static void thread_walk_note(thread_walk & w, int b, int c, char how) {
    w.hist += (w.hist.empty() ? "" : ",") + std::to_string(b) + "/" + std::to_string(c) + how;
    while (std::count(w.hist.begin(), w.hist.end(), ',') >= 8) { w.hist.erase(0, w.hist.find(',') + 1); }
}

void llama_context::set_thread_autotune(bool on) {
    const char * e = moe_opt("thread-tune");
    if (e && atoi(e) == 0) { on = false; }
    // no expert work on the CPU (everything on the GPUs): the decode threads only wait, so the default count costs nothing and there is nothing to tune or store.
    // (A count of 2 tuned in that state was later reused with experts on the CPU: 0.7x of stock decode on a small card.)
    if (on && threads_cpu_quarter(model) == 0 && !cparams.moe_cache) { on = false; }   // the expert cache computes its misses on the CPU
    thr.on    = on;
    thr.base0 = (int) cparams.n_threads;
    thr.base  = thr.base0;
    thr.hold  = 8;   // the first tokens run on the default (the counter runs across requests)
    // base0: the computed start (common_thread_start_fork); the pool holds every CPU the process may use, the walk only goes lower
    const char * tsm = moe_opt("thr-start");
    g_thr_sat = tsm && strcmp(tsm, "sat") == 0;
    const bool smt = thr.base0 < llama_cpu_allowed_count_fork();   // the computed start: the true cores, fewer than all threads with SMT
    const char * from = smt ? "the true cores" : "every thread";
    if (on && g_thr_sat && smt) {
        const int n_sat = llama_moe_cache_cpu_sat_threads_fork();
        if (n_sat > 0 && n_sat < thr.base0) { thr.base0 = thr.base = n_sat; cparams.n_threads = (uint32_t) n_sat; from = "the threads that saturate the RAM read rate"; }
    }
    // the search before the first request: without a card only (with the expert cache the CPU's work a token follows the cache's state, which a start cannot show)
    if (on && !cparams.moe_cache && thr.base0 >= 2 && llama_model_has_decoder(&model) && !llama_model_has_encoder(&model) &&
        std::all_of(model.devices.begin(), model.devices.end(), [](const auto & d) { return ggml_backend_dev_type(d.dev) == GGML_BACKEND_DEVICE_TYPE_CPU; })) {
        g_thr_start.ctx = this;   // a draft's context that comes later does not take it
        g_thr_start.can = true;
    }
    g_thr_walk = thread_walk();
    g_thr_walk.start = g_thr_walk.n = thr.base0;
    if (on) {
        thread_walk w;
        if (thread_walk_load(model, w) && (g_thr_sat ? 8 * std::abs(w.start - thr.base0) <= thr.base0 : w.start == thr.base0)) {
            w.start = thr.base0;
            w.starts++;
            if (w.starts % 8 == 0) { w.n = thr.base0; w.st = 'w'; from = "every 8th start: a fresh walk from the computed start"; }
            else { from = w.st == 's' ? "stored, settled" : "stored, walking on"; }
            g_thr_walk = w;
            thr.base = std::min(w.n, llama_cpu_allowed_count_fork());   // the walk may have gone above the computed start (thread_plan: u, a)
            cparams.n_threads = (uint32_t) thr.base;
            thread_walk_store(model, g_thr_walk);
        }
        LLAMA_LOG_WARN("%s: decode threads start at %d of %d (%s), prompt threads %d%s%s\n", __func__, thr.base, llama_cpu_allowed_count_fork(), from,
                       (int) cparams.n_threads_batch, g_thr_walk.hist.empty() ? "" : "; comparisons so far ", g_thr_walk.hist.c_str());   // run.py server_params
    }
}

// the startup probe knows how many reader threads saturate the RAM read rate; decode does arithmetic on every byte it reads (dequantizing), so it needs
// a few times that many (the two-card machine: saturated by 2, best decode 6) but not the cores-minus-GPUs formula's 60 on a 64-core host, where every thread adds a
// barrier to each small expert matmul. A tuned count saved by an earlier session stands.
void llama_context::thread_cap_from_probe(int32_t n_sat) {
    if (!thr.on || n_sat <= 0 || thr.base != thr.base0) {
        return;
    }
    const int cap = std::max(4, 3*(int) n_sat);
    if (cap < thr.base) {
        LLAMA_LOG_INFO("%s: decode threads %d -> %d (the RAM read rate is saturated by %d threads; the tuner starts from here)\n", __func__, thr.base, cap, (int) n_sat);
        thr.base = cap;
        cparams.n_threads = (uint32_t) cap;
    }
}

void llama_context::set_batch_thread_autotune(bool on, int32_t n_max) {
    const char * e = moe_opt("thread-tune");
    if (e && atoi(e) == 0) { on = false; }
    // off unless asked for (LLAMA_BATCH_THREAD_AUTOTUNE=1): a cycle needs 15 full batches after a two-batch hold, a prompt of up to ~16k tokens ends before it can decide
    // (and so before anything is saved), so every start explored five thread counts, SMT siblings included, and paid ~5% of the prompt (CPU only, OLMoE, 4k tokens)
    const char * b = moe_opt("batch-tune");
    if (!(b && atoi(b) != 0)) { on = false; }
    thrb.on    = on;
    thrb.n_max = n_max;
    thrb.base0 = (int) cparams.n_threads_batch;
    thrb.base  = thrb.base0;
    if (on) {
        if (const int s = threads_saved(model, threads_key(model, "threads_batch").c_str(), thrb.base0)) {
            thrb.base = std::min(s, std::max(n_max, thrb.base0));
            cparams.n_threads_batch = (uint32_t) thrb.base;
            // a count measured by an earlier session (adopted, or the default confirmed best) stands: exploring five thread counts costs a
            // few percent of every short prompt, so it is only repeated every 8th session
            if (threads_runs_bump(model, "threads_batch_runs") % 8 != 0) {
                thrb.hold_len = 1 << 30;
                thrb.hold = thrb.hold_len;
                return;
            }
        }
    }
    thrb.hold = 2;  // the first full batches run on the default
}

void llama_context::thread_tune_feed_batch(int64_t dt_us, int64_t n_tokens) {
    if (!thrb.on || cparams.n_threads_batch < 2 || n_tokens < 64) {
        return;
    }
    thrb.n_full = std::max(thrb.n_full, n_tokens);
    if (n_tokens < thrb.n_full*9/10) {
        return; // a short tail batch: its per-token time is not comparable
    }
    auto set = [&](int n) { cparams.n_threads_batch = (uint32_t) n; };
    if (thrb.cand.empty()) {
        if (thrb.hold > 0 && --thrb.hold > 0) { return; }
        const int hw   = std::max(2, llama_cpu_allowed_count_fork());   // fork: the CPUs this process may run on
        const int base = thrb.base;
        // an attached thread pool has a fixed size: never ask for more threads than it has (the caller says how many)
        const int cap = threadpool_batch ? std::max(base, thrb.n_max) : hw;
        std::vector<int> c = { base };
        for (int n : { base - 2, base + 2, base + 4, hw }) {
            n = std::min(n, cap);
            if (n >= 2 && n != base && std::find(c.begin(), c.end(), n) == c.end()) { c.push_back(n); }
        }
        if (c.size() < 2) { thrb.hold = thrb.hold_len; return; }
        thrb.cand = c; thrb.slot = 0;
        thrb.slice.assign(c.size(), {});
        set(c[0]);
        return;
    }
    // this batch ran on cand[slot % n]
    const size_t k = (size_t) thrb.slot % thrb.cand.size();
    thrb.slice[k].push_back((double) dt_us / (double) n_tokens);
    if (++thrb.slot < (int) thrb.cand.size()*3) {
        set(thrb.cand[(size_t) thrb.slot % thrb.cand.size()]);
        return;
    }
    // decide on paired rounds: a candidate must beat the base in EVERY round; two winning cycles in a row to replace it
    auto mean = [&](size_t i) { double m = 0; for (double x : thrb.slice[i]) { m += x; } return m/std::max<size_t>(1, thrb.slice[i].size()); };
    const auto & b0 = thrb.slice[0];
    const double bmin = *std::min_element(b0.begin(), b0.end()), bmax = *std::max_element(b0.begin(), b0.end());
    const bool noisy = bmax > 1.25*bmin;
    // same rule as the decode tuner: more threads must win in every round by the noise-scaled bar, fewer threads must not lose by more than 1%
    int best = -1, fewest = -1;
    const double win = std::min(0.03, std::max(0.005, 0.5*(bmax/bmin - 1))); // noise-scaled bar for more threads, 0.5% to 3%
    if (!noisy) {
        for (size_t i = 1; i < thrb.cand.size(); ++i) {
            const bool fewer = thrb.cand[i] < thrb.cand[0];
            bool all = thrb.slice[i].size() == b0.size();
            for (size_t r = 0; all && r < b0.size(); ++r) { all = thrb.slice[i][r] < (fewer ? 1.01 : 1.0 - win)*b0[r]; }
            if (!all) { continue; }
            if (fewer) { if (fewest < 0 || thrb.cand[i] < thrb.cand[(size_t) fewest]) { fewest = (int) i; } }
            else if (best < 0 || mean(i) < mean((size_t) best)) { best = (int) i; }
        }
    }
    if (best < 0) { best = fewest; }
    const int cand_best = best >= 0 ? thrb.cand[(size_t) best] : -1;
    const bool adopt = cand_best >= 0 && cand_best == thrb.pending;
    std::string msg;
    for (size_t i = 1; i < thrb.cand.size(); ++i) { msg += " | " + std::to_string(thrb.cand[i]) + ": " + std::to_string(1e6/mean(i)).substr(0, 6); }
    LLAMA_LOG_INFO("%s: batch thread autotune: base %d %.1f tokens/s%s%s -> %d%s\n", __func__, thrb.cand[0], 1e6/mean(0), msg.c_str(),
            noisy ? " (noisy, void)" : "", adopt ? cand_best : thrb.cand[0], (cand_best >= 0 && !adopt) ? " (leads, confirming)" : "");
    if (adopt) { thrb.base = cand_best; thrb.pending = -1; thrb.hold_len = 8; thrb.hold = thrb.hold_len; threads_save(model, threads_key(model, "threads_batch").c_str(), thrb.base0, cand_best); }
    else if (cand_best >= 0) { thrb.pending = cand_best; thrb.hold = 1; }   // confirm at the next full batch
    else {
        thrb.pending = -1; thrb.hold_len = std::min(thrb.hold_len*2, 64); thrb.hold = thrb.hold_len;
        // a clean cycle in which nothing beat the base: remember the base, the next sessions do not repeat the measurement
        if (!noisy) { threads_save(model, threads_key(model, "threads_batch").c_str(), thrb.base0, thrb.base); }
    }
    set(thrb.base);
    thrb.cand.clear();
}

void llama_context::thread_tune_feed(int64_t dt_us) {
    // The RAM pool's demand reads (--moe rampool) stall the token on the SSD before the kernel runs; the thread count does not change that time, but spinning
    // threads starve the readers, so with it inside the token time every lower count "won" (GLM 3.5 rampool3: 16 -> 8 -> 4 -> 2 -> 1 threads, decode 15.8 -> 6.5 t/s)
    {
        static uint64_t wait_seen = 0;
        const uint64_t w = ggml_rampool_wait_us_fork();
        dt_us -= std::min<int64_t>(dt_us, (int64_t) (w - wait_seen));
        wait_seen = w;
    }
    // the refill a prompt leaves behind (the expert cache's uploads into the blocks it borrowed) is a phase of its own: its tokens run slower whatever the thread
    // count, and the decode threads compete with its upload workers, so no search step and no drift sample until it is over
    // (GLM two-card Vulkan: every slow run 2 restarted the search during the refill, 11-14 t/s against 17-18). One line per refill, with
    // or without a search, so each run shows its refill and steady token times apart
    const bool refilling = llama_moe_cache_refilling_fork();
    {
        static int64_t held = 0, held_us = 0;
        if (refilling) {
            held++; held_us += dt_us;
        } else if (held > 0) {
            LLAMA_LOG_WARN("%s: refill phase: %" PRId64 " decode tokens in %.0f ms (%.1f ms/token) while the expert cache refilled the blocks the prompt borrowed%s\n",
                           __func__, held, held_us / 1e3, held_us / 1e3 / held, llama_moe_cache_refill_stats_fork().c_str());
            held = held_us = 0;
        }
    }
    if (!thr.on || cparams.n_threads < 2) {
        if (refilling || !llama_kernel_ab_feed_fork(dt_us)) { llama_moe_cache_split_feed_fork(dt_us); }   // the lookup tables' A/B, then the CPU/GPU split's: no thread search to wait for
        return;
    }
    // First tokens: find the decode thread count by ALTERNATING between the best count so far (b) and one candidate (c) on consecutive tokens.
    // The rule is thread_search (src/llama-estimate-fork.h, tested in tests/test-estimate-fork.cpp): each comparison is decided at the same CPU and upload work per token,
    // from the expert cache's byte counters (llama_moe_cache_counters_fork), since those bytes, not the thread count, make most of a token's scatter. Then the +-2 tuner
    // below stays off (settled, with the drift watch). File-local state: one decoding context per process.
    static thread_search ts;
    static thread_plan tp;   // which count the next comparison tries: the half, the count between, a count above (src/llama-estimate-fork.h, same tests)
    static drift_watch dw;   // the settled count stays until the box changes (src/llama-estimate-fork.h, tested in tests/test-estimate-fork.cpp)
    if (g_thr_start.on) {   // before the first request (llama_thread_start_begin_fork): the counts worth a visit, each timed after the threads of the one before sleep
        thread_ladder & lad = g_thr_start.lad;
        g_thr_start.tokens++;
        if (g_thr_start.fresh) {
            g_thr_start.fresh = false;
            lad.start(thread_start_counts(g_thr_start.need, g_thr_start.cores, llama_cpu_allowed_count_fork()));
            g_thr_walk = thread_walk(); g_thr_walk.start = g_thr_walk.n = thr.base0;
        } else {
            lad.feed((double) dt_us);
        }
        if (lad.done()) {   // the count stays for the session: nothing is searched or watched inside a request
            const int n = lad.best();
            std::string seen;
            for (size_t i = 0; i < lad.n.size(); ++i) {
                char b[64]; snprintf(b, sizeof b, "%s%d: %.2f", seen.empty() ? "" : ", ", lad.n[i], lad.v1[i] / 1000.0); seen += b;
                if (lad.v2[i] > 0.0) { snprintf(b, sizeof b, " and %.2f", lad.v2[i] / 1000.0); seen += b; }
            }
            const std::string why = "measured before the first request on " + std::to_string(g_thr_start.tokens) + " warm-up tokens, ms a token by threads, each after the last count's threads sleep (" + seen + "): it stays for the session";
            llama_moe_decision_fork("threads_decode", std::to_string(n).c_str(), why.c_str());
            thr.base = n;
            cparams.n_threads = (uint32_t) n;
            g_thr_walk.n = n; g_thr_walk.st = 's';
            thread_walk_store(model, g_thr_walk);
            ts.settle(n);
            g_thr_start.on = false;
            thr.on = false;
            { void llama_cpu_rows_pick_now_fork(const llama_model *, ggml_backend_t, int, bool); llama_cpu_rows_pick_now_fork(&model, backend_cpu, n, !cparams.moe_cache); }   // the kernel picks, on the count that runs
            return;
        }
        cparams.n_threads = (uint32_t) lad.now();
        return;
    }
    llama_moe_cache_threads_searching_fork(ts.sampling());   // the self-tuner's slices wait while the search samples (tune_slice_counts)
    const bool fresh = g_thr_cpu_bytes < 0;   // the first token, or the first after a prompt call: its bytes are unknown, not a sample
    double x_mib = 0.0, u_mib = 0.0;
    {
        int64_t v[8];
        if (llama_moe_cache_counters_fork(v, 8) >= 3) {
            if (!fresh) { x_mib = (double) (v[0] - g_thr_cpu_bytes) / 1048576.0; u_mib = (double) (v[1] - g_thr_up_bytes) / 1048576.0; }
            g_thr_cpu_bytes = v[0]; g_thr_up_bytes = v[1];
        } else {
            g_thr_cpu_bytes = 0;   // no byte counters: the work stays 0 and the next token is not fresh
        }
    }
    auto testing = [&]() {
        char v[48]; snprintf(v, sizeof v, "%d vs %d (testing)", ts.b, ts.c);
        llama_moe_decision_fork("threads_decode", v, "searching: alternating the count in use with another, token by token");
    };
    if (ts.st == 0) {   // the first decode token of the process, or after a drift restart: a settled stored count needs no comparison
        tp.resume(thr.base, llama_cpu_allowed_count_fork(), g_thr_walk.st == 's' && g_thr_walk.n != thr.base ? 'h' : g_thr_walk.st == 'w' ? 'h' : g_thr_walk.st, g_thr_walk.start);
        if (tp.settled()) { ts.settle(tp.b); } else { ts.start(tp.b, tp.cand()); if (!ts.settled()) { testing(); } }
    }
    if (fresh) {   // an answer's first token: an open comparison samples again (at most 12 tokens an answer); a finished one is followed by the walk's next
        if (ts.st == 1) { ts.resume(); } else if (!tp.settled()) { ts.start(tp.b, tp.cand()); if (!ts.settled()) { testing(); } }
    }
    if (!ts.settled()) {
        if (!fresh && !refilling && ts.feed((double) dt_us, x_mib, u_mib)) {
            const bool decided = std::fabs(ts.last_d) > ts.z * ts.last_se;
            LLAMA_LOG_WARN("%s: thread search: %d threads %.2f ms/token vs %d threads %.2f ms/token; at the same CPU and upload work the latter %+.2f +- %.2f ms/token over %d pairs -> %s\n",
                    __func__, ts.last_nb, ts.last_b/1000.0, ts.last_nc, ts.last_c/1000.0, ts.last_d/1000.0, ts.last_se/1000.0, ts.last_pairs,
                    ts.won ? "take it" : decided ? "keep (it is slower)" : "keep (undecided)");
            thread_walk_note(g_thr_walk, ts.last_nb, ts.last_nc, ts.won ? '+' : decided ? '-' : '=');
            tp.step(ts.won);
            if (ts.won) { llama_kernel_ab_feed_fork(-1); }   // its pairs ran on the old count
        }
        if (ts.settled()) {
            const std::string why = tp.settled() ? "settled (from the computed start or the stored count: the half, the count between, then above; at most 12 tokens an answer, decided at the same CPU and upload work)"
                                                 : "the next answer compares it with " + std::to_string(tp.cand());
            llama_moe_decision_fork("threads_decode", std::to_string(tp.b).c_str(), why.c_str());
            thr.base = tp.b;
            g_thr_walk.n = tp.b; g_thr_walk.st = tp.settled() ? 's' : tp.ph == 'h' ? 'w' : tp.ph;
            thread_walk_store(model, g_thr_walk);
            dw.reset();   // the count stays until the next comparison, or, settled, until the box changes (below)
        }
        {   // the lookup tables' A/B also runs while the search is open: it samples at most 5 pairs an answer and needs up to 64 when undecided (13 answers; the two-card machine
            // OLMoE CPU-only: 8 answers of 1024 tokens, the search never settled and the A/B never got a token). The tokens between its samples run on
            // one count (its lead): they feed the A/B, and a change of that count voids the A/B's samples
            static int ab_count = -1;
            const int ran = (int) cparams.n_threads;   // the count this token ran on
            if (!ts.sampling() && ran == ts.now()) {
                if (ran != ab_count) { if (ab_count >= 0) { llama_kernel_ab_feed_fork(-1); } ab_count = ran; }
                else if (!fresh && !refilling) { llama_kernel_ab_feed_fork(dt_us, x_mib, u_mib); }
            }
        }
        cparams.n_threads = (uint32_t) ts.now();
        return;
    }
    {   // settled: stay, and watch. Windows of 64 tokens; one 10% slower than the best at comparable CPU and upload work, twice in a row, means the box changed (other load):
        // search again from the default. A new request starts its own baseline (its context and expert mix are its own)
        if (refilling || !llama_kernel_ab_feed_fork(dt_us, x_mib, u_mib)) { llama_moe_cache_split_feed_fork(dt_us); }   // the lookup tables' A/B first; the CPU/GPU split's A/B runs on settled thread counts only: two searches at once confound each other
        if (fresh) { dw.reset(); return; }
        if (dw.feed((double) dt_us, x_mib + u_mib, tune_drift_held(refilling, llama_moe_cache_tuning_fork()))) {
            LLAMA_LOG_WARN("%s: thread search again: 64 tokens at %.2f ms/token against %.2f settled, at comparable CPU and upload work\n", __func__, dw.last_m/1000.0, dw.last_best/1000.0);
            thr.base = thr.base0;
            ts = thread_search();
            g_thr_walk.st = 'w';   // walk again from the computed start (not stored: the box changed for now)
            llama_moe_cache_split_feed_fork(-1);   // its samples ran on the old count
            llama_kernel_ab_feed_fork(-1);
        }
        return;
    }
    auto set = [&](int n) { cparams.n_threads = (uint32_t) n; };
    if (thr.cand.empty()) {
        if (thr.hold > 0) {
            if (--thr.hold > 0) { return; }
        }
        const int hw   = std::max(2, llama_cpu_allowed_count_fork());   // fork: the CPUs this process may run on
        const int base = thr.base;
        std::vector<int> c = { base };
        // an attached thread pool (llama-cli) has a fixed size: never ask for more threads than it has
        const int cap = (threadpool || threadpool_batch) ? base : hw;
        // climb by 2: the start is already bounded by the probe (thread_cap_from_probe), a win is followed at once by the next step (below)
        const int step = 2;
        const int lo = std::max(2, base - step), hi = std::min(cap, base + step), lo2 = std::max(2, base - 2*step);
        if (lo != base) { c.push_back(lo); }
        // a far lower count costs a slow slice per round: only when the nearer one looked close to the base
        if (thr.try_lo2 && lo2 != lo && lo2 != base) { c.push_back(lo2); }
        if (hi != base) { c.push_back(hi); }
        // far candidates (+4, +8, +16) only while the last cycle showed a trend (base+2 ahead in every round): a slow gradient shows at four to eight times the size,
        // but a far count costs a slice per round, so it is not tried blindly
        if (thr.try_far) {
            for (int d : { 4, 8, 16 }) {
                const int n = std::min(cap, base + d);
                if (n > base && std::find(c.begin(), c.end(), n) == c.end()) { c.push_back(n); }
            }
        }
        // the first cycle also tries base/2 and base/4: a start far above the useful count (container CPU quota, SMT siblings) costs every token until
        // the +-2 steps could walk down, and the first tokens are the ones a short request is made of
        if (thr.cycles == 0 && thr.pending < 0) {
            for (int d : { 2, 4 }) {
                const int n = std::max(2, base/d);
                if (n < base && std::find(c.begin(), c.end(), n) == c.end()) { c.push_back(n); }
            }
        }
        if (c.size() < 2) { thr.hold = thr.hold_len; return; }
        // the first cycle of a session is short (12-token slices, 3 skipped) so one-shot runs get a decision; later ones use 32 / 8
        thr.slice_len = thr.cycles == 0 ? 12 : 32; thr.warm_len = thr.cycles == 0 ? 3 : 8;
        thr.cand = c; thr.slot = 0; thr.tok = 0; thr.warm = thr.warm_len;
        thr.cur_sum.assign(1, 0.0);
        thr.slice.assign(c.size(), {});
        set(c[0]);
        return;
    }
    if (thr.warm > 0) { --thr.warm; return; }
    thr.cur_sum[0] += (double) dt_us;
    if (++thr.tok < thr.slice_len) { return; }
    const size_t k = (size_t) thr.slot % thr.cand.size();
    thr.slice[k].push_back(thr.cur_sum[0]/(double) thr.slice_len);
    thr.cur_sum[0] = 0.0; thr.tok = 0; thr.warm = thr.warm_len;
    if (++thr.slot < (int) thr.cand.size()*3) {
        set(thr.cand[(size_t) thr.slot % thr.cand.size()]);
        return;
    }
    // decide on paired slice means
    auto mean = [&](size_t i) { double m = 0; for (double x : thr.slice[i]) { m += x; } return m/std::max<size_t>(1, thr.slice[i].size()); };
    const auto & b0 = thr.slice[0];
    const double bmin = *std::min_element(b0.begin(), b0.end()), bmax = *std::max_element(b0.begin(), b0.end());
    const bool noisy = bmax > 1.25*bmin;
    // more threads must win in every round by a noise-scaled bar (0.5-3%); fewer threads only must not lose by more than 1% (a tie favors fewer: less power,
    // cores left for launches and uploads). The fastest winner with more threads beats the lowest count among the ties.
    int best = -1, fewest = -1;
    // the bar for more threads follows the measured noise: half the base's own round-to-round spread, between 0.5% and 3%
    const double win = std::min(0.03, std::max(0.005, 0.5*(bmax/bmin - 1)));
    if (!noisy) {
        for (size_t i = 1; i < thr.cand.size(); ++i) {
            const bool fewer = thr.cand[i] < thr.cand[0];
            // more threads must pay for the cores they take: at least 0.25% per added thread (+2: 0.5%, +8: 2%, +16: 4%), on top of the noise bar
            const double bar = fewer ? 0.0 : std::min(0.08, std::max(win, 0.0025*(thr.cand[i] - thr.cand[0])));
            bool all = thr.slice[i].size() == b0.size();
            for (size_t r = 0; all && r < b0.size(); ++r) { all = thr.slice[i][r] < (fewer ? 1.01 : 1.0 - bar)*b0[r]; }
            if (!all) { continue; }
            if (fewer) { if (fewest < 0 || thr.cand[i] < thr.cand[(size_t) fewest]) { fewest = (int) i; } }
            else if (best < 0 || mean(i) < mean((size_t) best)) { best = (int) i; }
        }
    }
    if (best < 0) { best = fewest; }
    thr.try_far = false;
    for (size_t i = 1; i < thr.cand.size(); ++i) {   // a trend: base+2 ahead of the base in every round, by any amount
        if (thr.cand[i] != thr.cand[0] + 2 || thr.slice[i].size() != b0.size()) { continue; }
        bool ahead = true;
        for (size_t r = 0; r < b0.size(); ++r) { ahead = ahead && thr.slice[i][r] < b0[r]; }
        thr.try_far = thr.try_far || ahead;
    }
    thr.try_lo2 = false;
    for (size_t i = 1; i < thr.cand.size(); ++i) {
        if (thr.cand[i] >= thr.cand[0] || thr.slice[i].size() != b0.size()) { continue; }
        bool close = true;
        for (size_t r = 0; r < b0.size(); ++r) { close = close && thr.slice[i][r] < 1.03*b0[r]; }
        thr.try_lo2 = thr.try_lo2 || close;
    }
    const int cand_best = best >= 0 ? thr.cand[(size_t) best] : -1;
    // two cycles in a row must win in the same direction (a win at +8 and then at +4 is still a gain): the more conservative of the two is adopted
    const bool coarse = cand_best >= 0 && std::abs(cand_best - thr.cand[0]) > 4 && mean((size_t) best) < 0.9*mean(0);   // a 10% win from a far count needs no confirmation
    const bool adopt = coarse || cand_best >= 0 && thr.pending >= 0 && ((cand_best > thr.cand[0]) == (thr.pending > thr.cand[0]));
    const int adopted = !adopt ? thr.cand[0] : coarse ? cand_best : (cand_best > thr.cand[0] ? std::min(cand_best, thr.pending) : std::max(cand_best, thr.pending));
    std::string msg;
    for (size_t i = 1; i < thr.cand.size(); ++i) { msg += " | " + std::to_string(thr.cand[i]) + ": " + std::to_string(mean(i)/1000.0).substr(0, 5); }
    LLAMA_LOG_INFO("%s: thread autotune: base %d %.2f ms/token%s%s -> %d%s\n", __func__, thr.cand[0], mean(0)/1000.0, msg.c_str(),
            noisy ? " (noisy, void)" : "", adopted, (cand_best >= 0 && !adopt) ? " (leads, confirming)" : "");
    // an adopted step keeps climbing: the next cycle follows after 128 tokens; a cycle without a win is the plateau, then the rest grows as before
    if (adopt) { thr.base = adopted; thr.hold_len = 4096; thr.pending = -1; thr.hold = 128; threads_save(model, threads_key(model, "threads").c_str(), thr.base0, adopted); }
    else if (cand_best >= 0) { thr.pending = cand_best; thr.hold = 128; }   // second cycle soon
    else { thr.pending = -1; thr.hold_len = noisy ? 4096 : std::min(thr.hold_len*2, 65536); thr.hold = noisy ? 1024 : thr.hold_len; }
    set(thr.base);
    thr.cycles++;
    thr.cand.clear();
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

// fork: whether the context hands out its hidden states. Who needs them for a while leaves the switch alone when it is on already: each change is a new reserve
LLAMA_API bool llama_embeddings_nextn_fork(const llama_context * ctx);
bool llama_embeddings_nextn_fork(const llama_context * ctx) {
    return ctx->get_cparams().embeddings_nextn;
}

// fork: the same question for the input of a layer
LLAMA_API bool llama_embeddings_layer_inp_fork(const llama_context * ctx, uint32_t lid);
bool llama_embeddings_layer_inp_fork(const llama_context * ctx, uint32_t lid) {
    const auto & on = ctx->get_cparams().embeddings_layer_inp;
    return lid < on.size() && on[lid];
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

// fork: a draft reads the inputs of these layers of the target (DFlash, DSpark, EAGLE3): does the target's graph record them? About 40 of the builders in
// src/models set res->t_layer_inp, the others leave it null, and the first graph with such a layer wanted ended the server (Kimi K3.1 with its DSpark
// draft: GGML_ASSERT "layer input tensor for the draft" at the draft's start). Asked before anything on the target changes: one graph of a decode step is
// built with the layers wanted and only its tensors are looked at (nothing is allocated); the draft's setup refuses on false. No list of architectures
static bool g_layer_inp_probe_fork = false;
bool llama_layer_inp_probing_fork() { return g_layer_inp_probe_fork; }   // llama-graph.cpp: a wanted layer without a tensor is the probe's answer, not an error
LLAMA_API bool llama_layer_inp_recorded_fork(llama_context * ctx, const int32_t * ids, uint32_t n) {
    ctx->synchronize();
    const std::vector<bool> was  = ctx->get_cparams().embeddings_layer_inp;
    const uint32_t        n_seqs = ctx->get_cparams().n_seq_max;
    if (ctx->get_cparams().embeddings_layer_inp_dev || ctx->get_memory() == nullptr) {
        return true;   // a reader is on already (its graphs were built), or a context without a decoder's memory: not asked
    }
    for (uint32_t k = 0; k < n; ++k) {
        if (ids[k] < 0 || (size_t) ids[k] >= was.size()) { return false; }
    }
    for (uint32_t k = 0; k < n; ++k) { ctx->set_embeddings_layer_inp((uint32_t) ids[k], true); }
    bool ok = false;
    {
        struct probing { probing() { g_layer_inp_probe_fork = true; } ~probing() { g_layer_inp_probe_fork = false; } } scope;
        const auto mctx = ctx->get_memory()->init_full();
        ok = mctx && ctx->graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), true) != nullptr;
    }
    for (uint32_t k = 0; ok && k < n; ++k) { ok = ctx->get_gf_res_reserve()->get_layer_inp(ids[k]) != nullptr; }
    // as before the question; set_embeddings_layer_inp leaves the reserve asked for, so no graph of the probe is run
    for (uint32_t k = 0; k < n; ++k) { ctx->set_embeddings_layer_inp((uint32_t) ids[k], was[ids[k]]); }
    return ok;
}

bool llama_context::set_embeddings_layer_inp_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // only the hyper-connection graphs have an attention input that differs from the layer input
    if (value && model.arch != LLM_ARCH_QWEN4EXP) {
        return false;
    }

    if (cparams.embeddings_layer_inp_attn != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_attn = value;

    return true;
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        if (cparams.moe_cache) {
            // fork: with the expert cache a graph gets its compute memory from the pool's lend when it runs, so no worst-case reserve: the one this asked
            // for ran in the first request (a draft turns the features on after the startup reserve), 0.58 s before its prompt pass (Inkling 2 Mini 16k
            // with its DSpark draft, day power). The graphs built without the features' nodes must not be reused
            synchronize();
            tgt_park_drop(this, false);
            for (auto & res : gf_res_prev) {
                if (res) {
                    res->reset();
                }
            }
            gf_res_prev_active = nullptr;
        } else {
            sched_need_reserve = true;
        }
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
    // without the cache the reserve runs now, at the draft's start, not in the first request
    sched_reserve();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    // fork: the rows in the target's pass graphs have no buffer of their own: the target output card's buffer type
    ggml_backend_buffer_type_t buft = src->buffer ? ggml_backend_buffer_get_type(src->buffer)
        : cparams.ctx_other->layer_inp_dev_dev ? ggml_backend_dev_buffer_type(cparams.ctx_other->layer_inp_dev_dev) : nullptr;
    if (buft == nullptr) {
        return false;
    }
    for (const auto & dev : model.devices) {
        if (ggml_backend_dev_supports_buft(dev.dev, buft)) {
            return true;
        }
    }

    if (backend_cpu && ggml_backend_supports_buft(backend_cpu, buft)) {
        return true;
    }

    // backends also includes the devices added only for ctx_other, e.g. the target's GPU when the draft is on another GPU.
    // On a simple device the rows are gathered there and only they are copied.
    // A meta (tensor split) buffer would be copied whole before GET_ROWS, the host copies are faster then.
    ggml_backend_dev_t src_dev = ggml_backend_buft_get_device(buft);
    // fork: rows inside the target's pass graphs (no buffer of their own) are not gathered there: the whole tensor would cross
    if (src->buffer == nullptr || src_dev == nullptr || ggml_backend_dev_type(src_dev) == GGML_BACKEND_DEVICE_TYPE_META) {
        return false;
    }
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

// fork: the draft's per-pass catch-up. A DSpark/DFlash draft that reads every prompt row registers a hook here; the target calls it after each pass
// (micro-batch) of a call with that pass's rows, so the features buffer holds one pass, not the whole call (n_batch is at least 65536 rows in the
// fork: 2304 MiB of an 8 GB card for Inkling 2 Mini), and the draft's catch-up of a long prompt starts after its first pass, not after the call
struct layer_inp_pass_hook_fork {
    const llama_context * ctx  = nullptr;
    void (*cb)(void * user, const llama_pos * pos, llama_seq_id seq, int32_t n_rows) = nullptr;
    void * user = nullptr;
};
static layer_inp_pass_hook_fork g_layer_inp_pass_fork;
// the draft reads leaf copies of the target's layer-input nodes (same shape, the same data): the nodes themselves would pull the target's whole graph into
// the draft's (ggml_build_forward_expand follows src[]: GGML_ASSERT(cgraph->n_nodes < cgraph->size) in the draft's first catch-up)
// one leaf set per target pass shape, kept: a draft graph built on a set stays valid when the target switches between its cached graphs of
// several call sizes (decode verify rounds of 1..n rows); the draft reuses a graph only on the set it was built on
struct layer_inp_leaf_set_fork { ggml_context * ctx = nullptr; ggml_tensor * t[GGML_MAX_SRC] = {}; int n = 0; };
static std::vector<layer_inp_leaf_set_fork> g_layer_inp_leaf_sets_fork;
static uint64_t g_layer_inp_leaf_epoch_fork = 0;   // moves when the sets are freed (a freed set's address may come back)

// does a prompt gain when the draft sits it out? Its passes overlap (the pipeline), or its weights do not all fit the cards: the draft's room makes longer passes
bool llama_moe_cache_dense_short_fork();   // src/llama-moecache-fork.cpp (no header edit)
LLAMA_API bool llama_prompt_wants_draft_out_fork(const llama_context * ctx);   // declared where it is called (common/speculative.cpp), no header edit
LLAMA_API bool llama_prompt_wants_draft_out_fork(const llama_context * ctx) { return ctx->get_cparams().pipeline_parallel || (ctx->get_cparams().moe_cache && llama_moe_cache_dense_short_fork()); }
LLAMA_API void llama_layer_inp_per_pass_fork(llama_context * ctx, void (*cb)(void *, const llama_pos *, llama_seq_id, int32_t), void * user) {
    g_layer_inp_pass_fork = { cb ? ctx : nullptr, cb, user };
}
static bool layer_inp_per_pass_on_fork(const llama_context * ctx) { return ctx != nullptr && g_layer_inp_pass_fork.ctx == ctx; }
// step 2 of the per-pass hand-over: no features buffer at all. The target's layer inputs are outputs of the pass's own graph (its compute area, which the
// pool lends per pass and takes back), layer_inp_dev is a tensor without memory whose src[] are those inputs, and the draft reads rows from them
// (dflash.cpp). --moe draft-graph-rows=0: the buffer of one pass (step 1)
static bool layer_inp_graph_rows_fork(const llama_context * ctx) {
    const bool on = llama_live_opt([]() -> bool { const char * o = llama_moe_get_opt("draft-graph-rows"); return o == nullptr || atoi(o) != 0; });
    return on && layer_inp_per_pass_on_fork(ctx);
}
bool llama_layer_inp_graph_rows_any_fork() { return g_layer_inp_pass_fork.ctx != nullptr && layer_inp_graph_rows_fork(g_layer_inp_pass_fork.ctx); }   // llama-graph.cpp
bool llama_layer_inp_per_pass_any_fork() { return g_layer_inp_pass_fork.ctx != nullptr; }   // llama-graph.cpp: the rows of the features buffer are the pass's

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    // per pass: the largest pass of a call (each call's passes are held to it below), else every row of a call
    const int64_t n_rows_inp = layer_inp_per_pass_on_fork(this) ? std::min(cparams.n_batch, cparams.n_ubatch) : cparams.n_batch;
    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, n_rows_inp);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    const bool graph_rows = layer_inp_dev_dev != nullptr && layer_inp_graph_rows_fork(this);
    if (graph_rows) {
        LLAMA_LOG_INFO("%s: the draft reads the target features from each pass's graph (no features buffer)\n", __func__);
    }
    // fork: no VRAM beside the block pool: with a pool the features sit at its start (h_nextn_front_fork); before the pool starts they take a buffer of
    // their own, which goes back to the card when the pool is sized (decode: the pool start)
    if (!graph_rows && !(layer_inp_dev_dev && h_nextn_front_fork())) {
        buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    }
    if (!graph_rows && !buf_layer_inp_dev && layer_inp_dev->buffer == nullptr) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    if (buf_layer_inp_dev) {
        LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
                ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);
    }

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

void llama_context::set_embeddings_layer_inp_last(uint32_t n) {
    cparams.embeddings_layer_inp_last = n;
    sched_need_reserve = true;   // the graph's outputs change (llm_graph_result::set_outputs)
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    // fork: --moe draft-rows=host: the rows go to host memory (no VRAM; each batch's rows copied down and back), to compare with the pool's start
    if (const char * o = llama_moe_get_opt("draft-rows"); o && strcmp(o, "host") == 0) {
        return fail("--moe draft-rows=host");
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    // fork: an MTP draft that keeps the last R rows of a call needs R + a spare row + one per seq, not n_batch (llama-nextnrows-fork.h)
    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_nextn(), h_nextn_tail_rows(cparams.n_batch, h_nextn_tail_state_fork().R, cparams.n_seq_max));
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    // fork: no VRAM beside the block pool: with a pool the rows sit at its start (h_nextn_front_fork); before the pool starts they take a buffer of their
    // own, which goes back to the card when the pool is sized (decode: the pool start)
    if (!h_nextn_front_fork()) {
        buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    }
    if (!buf_h_nextn_dev && h_nextn_dev->buffer == nullptr) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    if (buf_h_nextn_dev) {
        LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);
    }

    return true;
}

// fork: the draft model's weights take the start of each card's pool ("no vram outside pool"), in front of the h_nextn rows and the
// draft's graphs. They came off the card before the pool was sized (llama_model_dev_weights_out_fork). No room there: host memory, the draft then runs them from RAM
// --moe draft-check=1 (debug): the whole area with the poison at its edges and in its gaps is read back at the start of the first 8 calls, then of every 16th
static void draft_area_raw(ggml_backend_buffer_t buf, size_t at, void * p, size_t n, bool write) {
    ggml_tensor z = {};
    z.type = GGML_TYPE_I8; z.buffer = buf; z.data = (char *) ggml_backend_buffer_get_base(buf) + at;
    z.ne[0] = (int64_t) n; z.ne[1] = z.ne[2] = z.ne[3] = 1; z.nb[0] = 1; z.nb[1] = z.nb[2] = z.nb[3] = n;
    if (write) { ggml_backend_tensor_set(&z, p, 0, n); } else { ggml_backend_tensor_get(&z, p, 0, n); }
}
static void draft_weights_check(const char * where, int n_tokens) {
    static int n_calls = 0;
    if (++n_calls > 8 && n_calls % 16 != 0) { return; }
    std::vector<uint8_t> now;
    for (const auto & a : g_draft_w_ref) {
        const draft_w_place & dw = g_draft_w[a.dev];
        if (dw.out) { continue; }   // lent to the prompt
        now.resize(a.img.size());
        draft_area_raw(a.buf, dw.at, now.data(), now.size(), false);
        const auto bad = llama_draftw_diffs_fork(a, now.data());
        size_t n_edge = 0;
        for (const auto & d : bad) { n_edge += a.parts[d.part].gap; }
        for (size_t i = 0; i < bad.size() && i < 4; ++i) {
            LLAMA_LOG_ERROR("draft weights check: call %d (%s, %d tokens): %s on %s changed in [%zu, %zu) of the pool, now %02x %02x %02x %02x\n", n_calls, where, n_tokens,
                    a.parts[bad[i].part].name.c_str(), ggml_backend_dev_name(a.dev), bad[i].lo, bad[i].hi, now[bad[i].lo], now[std::min(bad[i].lo + 1, now.size() - 1)],
                    now[std::min(bad[i].lo + 2, now.size() - 1)], now[std::min(bad[i].lo + 3, now.size() - 1)]);
        }
        LLAMA_LOG_WARN("draft weights check: call %d (%s, %d tokens): %.1f MiB on %s: %zu of %zu parts changed, %zu of them edges or gaps\n", n_calls, where, n_tokens,
                now.size() / 1048576.0, ggml_backend_dev_name(a.dev), bad.size(), a.parts.size(), n_edge);
    }
}
// The draft's KV rows, its graphs' area and what lies at that area's edges, around every call of the draft. Only their owner writes them, in its own call: the
// KV rows and the graphs' area are the same at the start of a draft call as at the end of the one before (only the target ran between them), and the rows in
// front of the area (the target's h_nextn rows) and 1 MiB behind it are the same after a draft call as before it
struct draft_watch { std::vector<uint8_t> comp, front, behind; size_t lo = 0, hi = 0; };
static void draft_watch_kv(llama_context * c, size_t rows, std::vector<uint8_t> & out, std::vector<size_t> & at) {
    out.clear(); at.clear();
    if (rows == 0) { return; }
    llama_get_memory(c)->visit_tensors_fork([&](ggml_tensor * t) {
        if (!t->data || (!t->buffer && !(t->view_src && t->view_src->buffer)) || t->ne[1] < (int64_t) rows || t->ne[2] > 1) { return; }
        const size_t b = ggml_row_size(t->type, t->ne[0]), o = out.size();
        out.resize(o + b * rows);
        ggml_backend_tensor_get_2d(t, out.data() + o, 0, b, rows, t->nb[1], b);
        at.push_back(b);
    });
}
static void draft_watch_diff(const char * what, int n, const std::vector<uint8_t> & was, const std::vector<uint8_t> & now, int & bad) {
    if (was.size() != now.size() || was.empty() || memcmp(was.data(), now.data(), was.size()) == 0) { return; }
    size_t lo = 0, hi = was.size();
    while (was[lo] == now[lo]) { lo++; }
    while (was[hi - 1] == now[hi - 1]) { hi--; }
    if (bad++ < 8) { LLAMA_LOG_ERROR("draft memory check: draft call %d: %s changed in [%zu, %zu) of %zu bytes\n", n, what, lo, hi, was.size()); }
}
static std::deque<llama_draft_exps_fork> g_draft_exps;   // a deque: graphs keep pointers to its members
static void draft_use_count(ggml_cgraph * gf, int64_t n_tokens) {
    static std::map<int, llama_draft_use_fork> use;
    static int64_t n_tok = 0;
    if (n_tokens > 16) { return; }   // the prompt's rows, not a draft step
    std::vector<int32_t> ids;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        int il = -1;
        if (sscanf(t->name, "ffn_moe_topk-%d", &il) != 1 || t->type != GGML_TYPE_I32 || !t->data || !(t->flags & GGML_TENSOR_FLAG_OUTPUT)) { continue; }
        ids.resize(t->ne[0]);
        for (int64_t r = 0; r < std::min(t->ne[1], n_tokens); ++r) {
            ggml_backend_tensor_get(t, ids.data(), r * t->nb[1], ids.size() * sizeof(int32_t));
            if (!g_draft_w_ref.empty()) { for (int32_t e : ids) { use[il].add(e); } }
            for (auto & x : g_draft_exps) {
                if (x.il != il) { continue; }
                x.n_tok++;
                for (int32_t e : ids) { if (e >= 0 && e < (int32_t) x.cnt.size()) { x.cnt[e]++; } }
            }
        }
    }
    const int64_t was = n_tok;
    n_tok += n_tokens;
    if (was / 256 == n_tok / 256) { return; }
    for (const auto & [il, u] : use) {
        const size_t N = u.cnt.size();
        LLAMA_LOG_WARN("draft experts: layer %d, %lld draft tokens, %lld picks: %lld experts used; 50 / 80 / 90 / 95 / 99 %% of the picks by %d / %d / %d / %d / %d experts; a cache of "
                "128 / 192 / 256 / 384 slots holds %.1f / %.1f / %.1f / %.1f %% (highest expert %zu)\n", il, (long long) n_tok, (long long) u.picks, (long long) u.first,
                u.cover(0.5), u.cover(0.8), u.cover(0.9), u.cover(0.95), u.cover(0.99), 100 * u.held(128), 100 * u.held(192), 100 * u.held(256), 100 * u.held(384), N - 1);
    }
}
static void draft_watch_call(llama_context * c, bool end) {
    static std::map<ggml_backend_dev_t, draft_watch> watch;
    static std::pair<std::vector<uint8_t>, std::vector<size_t>> kv0;   // the KV rows at the end of the last draft call
    static size_t rows0 = 0;
    static int    n = 0, bad = 0;
    c->synchronize();
    c->get_cparams().ctx_other->synchronize();
    n += !end;
    const llama_pos pm = llama_get_memory(c)->seq_pos_max(0);
    const size_t rows = pm < 0 ? 0 : (size_t) pm + 1;
    if (end) {
        rows0 = rows;
        draft_watch_kv(c, rows, kv0.first, kv0.second);
    } else if (const size_t k = std::min(rows, rows0)) {   // a rollback drops rows at the end: the rows both have must be equal
        std::vector<uint8_t> now, was;
        std::vector<size_t> at;
        draft_watch_kv(c, k, now, at);
        if (at == kv0.second) {
            size_t o = 0;
            for (size_t b : at) { was.insert(was.end(), kv0.first.begin() + o, kv0.first.begin() + o + b * k); o += b * rows0; }
            draft_watch_diff("its KV rows, between two draft calls,", n, was, now, bad);
        }
    }
    for (const auto & a : g_draft_w_ref) {
        draft_watch & w = watch[a.dev];
        const size_t lo = pool_front_fork(a.dev), hi = llama_moe_cache_draft_area_fork(a.dev, 0, nullptr), W = g_draft_w[a.dev].at;   // W: the target's rows
        const size_t past = std::min((size_t) 1 << 20, ggml_backend_buffer_get_size(a.buf) - hi);
        const auto read = [&](size_t from, size_t to) { std::vector<uint8_t> v(to > from ? to - from : 0); if (!v.empty()) { draft_area_raw(a.buf, from, v.data(), v.size(), false); } return v; };
        const bool same = w.lo == lo && w.hi == hi;   // the area grew, shrank or moved: compared from the next call on
        if (end) {
            if (same) {
                draft_watch_diff("the target's rows in front of its weights, during a draft call,", n, w.front, read(0, W), bad);
                draft_watch_diff("the 1 MiB behind its graphs, during a draft call,", n, w.behind, read(hi, hi + past), bad);
            }
            w.comp = read(lo, hi);
        } else {
            if (same) { draft_watch_diff("its graphs' area, between two draft calls,", n, w.comp, read(lo, hi), bad); }
            w.front  = read(0, W);
            w.behind = read(hi, hi + past);
        }
        w.lo = lo; w.hi = hi;
        if (end && (n <= 4 || n % 64 == 0)) {
            LLAMA_LOG_WARN("draft memory check: draft call %d on %s: %d changes so far; KV %zu rows, %.1f MiB in %zu parts; graphs' area %.1f MiB, %.1f MiB in front, 1 MiB behind\n", n,
                    ggml_backend_dev_name(a.dev), bad, rows, kv0.first.size() / 1048576.0, kv0.second.size(), (hi - lo) / 1048576.0, W / 1048576.0);
        }
    }
}
struct draft_watch_scope {
    llama_context * c;
    explicit draft_watch_scope(llama_context * c) : c(c) { if (c) { draft_watch_call(c, false); } }
    ~draft_watch_scope() { if (c) { draft_watch_call(c, true); } }
};
// The draft's output layer is dropped where the target's own copy on the same card holds the same weights: 1.5 GB of NemoChonk Flash's draft. Its graphs are
// built again after pool_release_fork, with the target's tensor. --moe draft-head=own: the draft keeps its copy
static void draft_head_share(const llama_model & tgt, ggml_tensor *& head, std::vector<llama_dev_weight_fork> & ws) {
    const bool own = llama_live_opt([]() -> bool { const char * e = moe_opt("draft-head"); return e && strcmp(e, "own") == 0; });
    ggml_tensor * th = tgt.output, * dh = head;
    const auto w = std::find_if(ws.begin(), ws.end(), [&](const auto & x) { return x.t == dh; });
    if (own || !th || !dh || w == ws.end() || !th->buffer || !th->data || !ggml_are_same_shape(th, dh) || !ggml_is_contiguous(th) || !ggml_is_contiguous(dh) ||
            ggml_backend_buffer_is_host(th->buffer) || ggml_backend_buft_get_device(ggml_backend_buffer_get_type(th->buffer)) != w->dev) { return; }
    const auto rows_of = [](const ggml_tensor * t) { return t->type == GGML_TYPE_F32 || ggml_get_type_traits(t->type)->to_float; };
    if (!rows_of(th) || !rows_of(dh)) { return; }
    const_cast<llama_model &>(tgt).wait_loaded();
    const int64_t ne = th->ne[0], n = std::min<int64_t>(256, th->ne[1]);
    std::vector<float> a(ne * n), b(ne * n);
    std::vector<uint8_t> raw(th->nb[1]);
    const auto to_f = [&](const ggml_tensor * t, const void * src, float * dst) {
        if (t->type == GGML_TYPE_F32) { memcpy(dst, src, ne * sizeof(float)); } else { ggml_get_type_traits(t->type)->to_float(src, dst, ne); }
    };
    for (int64_t r = 0; r < n; ++r) {
        const int64_t row = r * th->ne[1] / n;
        ggml_backend_tensor_get(th, raw.data(), row * th->nb[1], th->nb[1]);
        to_f(th, raw.data(), a.data() + r * ne);
        to_f(dh, w->data.data() + row * dh->nb[1], b.data() + r * ne);
    }
    const double same = llama_draftw_same_rows_fork(a.data(), b.data(), n, ne);
    const bool   take = same > 0.99;
    LLAMA_LOG_WARN("DECISION draft_head: the draft's output layer (%s, %.1f MiB) against the target's (%s) on %s: median row cosine %.5f: %s\n", ggml_type_name(dh->type),
            w->data.size() / 1048576.0, ggml_type_name(th->type), ggml_backend_dev_name(w->dev), same, take ? "the draft reads the target's, its own copy is gone" : "other weights, both stay");
    if (!take) { return; }
    head = th;
    ws.erase(w);
}
const llama_draft_exps_fork * llama_draft_exps_lookup_fork(const ggml_tensor * up) {
    for (const auto & x : g_draft_exps) { if (x.up == up) { return &x; } }
    return nullptr;
}
// Only `draft-exps` experts of each of the draft's layers go to the card: the model's expert tensors move to host memory, smaller ones take their place in `ws`
static std::string draft_hot_section(const llama_model & draft) {
    const char * f = moe_opt("draft-file");
    return f && *f ? std::string(f) + " " + std::to_string(draft.size()) : std::string();
}
static void draft_exps_split(const llama_model & draft, std::vector<llama_dev_weight_fork> & ws) {
    g_draft_exps.clear();
    static const char * opt = moe_opt("draft-exps");
    const bool by_room = !opt || strcmp(opt, "auto") == 0;   // the default: a draft bigger than its share of the pool brings its most used experts only (0: all of them)
    const int n_opt = opt && !by_room ? atoi(opt) : 0;
    if (n_opt <= 0 && !by_room) { return; }
    std::map<ggml_backend_dev_t, std::pair<size_t, int64_t>> on;   // by_room: the draft's bytes on each card and its expert layers there
    for (const auto & w : ws) { on[w.dev].first += w.data.size(); }
    for (const auto & l : draft.layers) {
        const auto w = std::find_if(ws.begin(), ws.end(), [&](const auto & w) { return w.t == l.ffn_up_exps; });
        if (w != ws.end()) { on[w->dev].second++; }
    }
    const auto entry = [&](const ggml_tensor * t) { return std::find_if(ws.begin(), ws.end(), [&](const auto & w) { return w.t == t; }); };
    for (size_t il = 0; il < draft.layers.size(); ++il) {
        const auto & l = draft.layers[il];
        ggml_tensor * ts[3] = { l.ffn_up_exps, l.ffn_gate_exps, l.ffn_down_exps };
        if (!ts[0] || !ts[2] || l.ffn_gate_up_exps || l.ffn_up_exps_b || l.ffn_gate_exps_b || l.ffn_down_exps_b) { continue; }
        const int64_t E = ts[0]->ne[2];
        bool ok = true;
        size_t bytes = E * sizeof(int32_t) + 4096;
        ggml_backend_dev_t dev = entry(ts[0]) != ws.end() ? entry(ts[0])->dev : nullptr;
        for (ggml_tensor * t : ts) {
            if (!t) { continue; }
            const auto w = entry(t);
            ok = ok && w != ws.end() && w->dev == dev && t->ne[2] == E && !draft.w_scales.get(t);
            bytes += ggml_nbytes(t) + 4096;
        }
        if (!ok) { continue; }
        int n = n_opt;
        if (by_room) {
            size_t llama_moe_cache_draft_span_fork(ggml_backend_dev_t dev);   // src/llama-moecache-fork.cpp
            const size_t room = llama_moe_cache_draft_span_fork(dev), each = ts[0]->nb[2] + ts[2]->nb[2] + (ts[1] ? ts[1]->nb[2] : 0);
            const auto & [all, nl] = on[dev];
            const int pct = moe_opt("draft-share") ? std::min(std::max(atoi(moe_opt("draft-share")), 1), 100) : 50;
            size_t llama_moe_cache_draft_keep_fork(ggml_backend_dev_t dev);   // src/llama-moecache-fork.cpp
            const size_t keep = llama_moe_cache_draft_keep_fork(dev);
            n = llama_draft_exps_auto_fork(E, nl, each, all - std::min(all, (size_t) (E * nl) * each), room, pct, keep);
            LLAMA_LOG_WARN("DECISION draft_exps_auto: layer %zu: the draft takes %.1f MiB on %s, its share of the pool's room (%d %%, the model keeps %.1f MiB at least) is %.1f MiB: %s\n", il, all / 1048576.0,
                    ggml_backend_dev_name(dev), pct, keep / 1048576.0, std::min(room / 100 * pct, room - std::min(room, keep)) / 1048576.0, n > 0 ? "its most used experts only" : "all its experts stay on the card");
        }
        if (n <= 0 || n >= E) { continue; }
        if (host_avail_fork() < bytes + ram_margin_bytes()) {
            LLAMA_LOG_WARN("%s: no %.1f MiB of free RAM for the draft's experts of layer %zu: all of them stay on the card\n", __func__, bytes / 1048576.0, il);
            continue;
        }
        ggml_backend_buffer_type_t hb = ggml_backend_dev_host_buffer_type(dev);
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(hb ? hb : ggml_backend_cpu_buffer_type(), bytes);
        if (!buf) { continue; }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        llama_model_own_buffer_fork(draft, buf);
        ggml_context * ctx = ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true });   // the tensors live as long as the draft: a few hundred bytes a layer
        char * at = (char *) ggml_backend_buffer_get_base(buf);
        const auto host = [&](ggml_tensor * t) {
            const ggml_status st = ggml_backend_tensor_alloc(buf, t, at);
            GGML_ASSERT(st == GGML_STATUS_SUCCESS);
            at += GGML_PAD(ggml_nbytes(t), 4096);
        };
        g_draft_exps.emplace_back();
        llama_draft_exps_fork & x = g_draft_exps.back();
        x.il = (int) il; x.dev = dev; x.n_slots = n;
        x.cnt.assign(E, 0);
        x.slot_of.assign(E, n);
        for (int32_t e = 0; e < n; ++e) { x.slot_of[e] = e; }   // nothing counted yet: the first refresh brings the used ones
        x.key = "hot." + std::to_string(il);
        std::string llama_moe_shipped_hot_line_fork(const std::string & section, const std::string & key);   // src/llama-moecache-fork.cpp
        const std::string sec = draft_hot_section(draft);
        std::string hot;
        const char * from = "number (no hot map)";
        if (!sec.empty() && moe_state_get(sec, x.key, hot) && llama_draft_exps_parse_fork(hot, x.cnt)) { from = "the stored hot map"; }
        else if (!sec.empty() && llama_draft_exps_parse_fork(llama_moe_shipped_hot_line_fork(sec, x.key), x.cnt)) { from = "the shipped hot map"; }
        for (const auto & [e, s] : llama_draft_exps_swaps_fork(x.cnt, x.slot_of, n)) {
            *std::find(x.slot_of.begin(), x.slot_of.end(), s) = n;
            x.slot_of[e] = s;
        }
        ggml_tensor ** hp[3] = { &x.up, &x.gate, &x.down }, ** cp[3] = { &x.card_up, &x.card_gate, &x.card_down };
        for (int k = 0; k < 3; ++k) {
            ggml_tensor * t = ts[k];
            if (!t) { continue; }
            llama_dev_weight_fork c;
            c.dev = dev;
            c.t   = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], n + 1);
            ggml_format_name(c.t, "draft_exps_%s.%zu", k == 0 ? "up" : k == 1 ? "gate" : "down", il);
            c.data.assign(ggml_nbytes(c.t), 0);   // the last place: zeros
            const auto w = entry(t);
            for (int64_t e = 0; e < E; ++e) { if (x.slot_of[e] < n) { memcpy(c.data.data() + x.slot_of[e] * t->nb[2], w->data.data() + e * t->nb[2], t->nb[2]); } }
            host(t);
            memcpy(t->data, w->data.data(), w->data.size());
            *hp[k] = t; *cp[k] = c.t;
            ws.erase(w);
            ws.push_back(std::move(c));
        }
        x.host_table = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, E);
        ggml_format_name(x.host_table, "draft_exps_htbl.%zu", il);
        host(x.host_table);
        memcpy(x.host_table->data, x.slot_of.data(), E * sizeof(int32_t));
        llama_dev_weight_fork d;
        d.dev = dev;
        d.t   = x.dev_table = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, E);
        ggml_format_name(d.t, "draft_exps_tbl.%zu", il);
        d.data.resize(E * sizeof(int32_t));
        memcpy(d.data.data(), x.slot_of.data(), d.data.size());
        ws.push_back(std::move(d));
        LLAMA_LOG_WARN("DECISION draft_exps: layer %zu: %d of the draft's %lld experts on %s (%.1f of %.1f MiB), the rest on the CPU; places by %s\n", il, n, (long long) E,
                ggml_backend_dev_name(dev), (bytes / 1048576.0) * n / E, bytes / 1048576.0, from);
    }
}
// before a draft call: after 64, 128, 256... draft tokens the most used experts take the places of the least used ones. The draft context is synchronized here
static void draft_exps_save(const llama_model & draft) {
    std::vector<std::pair<std::string, std::string>> kv;
    for (const auto & x : g_draft_exps) { if (x.n_tok > 0) { kv.push_back({ x.key, llama_draft_exps_text_fork(x.cnt) }); } }
    const std::string sec = draft_hot_section(draft);
    if (!kv.empty() && !sec.empty()) { moe_state_set(sec, kv); }
}
// before each of the draft's calls. A prompt's call starts a new request: the counts of the last one are stored and halved, and the first draft step of the
// answer picks the places anew
static void draft_exps_refresh(llama_context * draft, int64_t n_tokens) {
    if (n_tokens > 16) {   // as in draft_use_count: the prompt's rows
        draft_exps_save(draft->get_model());
        for (auto & x : g_draft_exps) { if (x.n_tok > 0) { llama_draft_exps_halve_fork(x.cnt); x.n_tok = 0; x.next = 0; } }
        return;
    }
    for (auto & x : g_draft_exps) {
        if (x.n_tok < x.next) { continue; }
        x.next = std::max<int64_t>({ x.next, x.n_tok, 32 }) * 2;
        const auto sw = llama_draft_exps_swaps_fork(x.cnt, x.slot_of, x.n_slots);
        int64_t all = 0, held = 0;
        for (size_t e = 0; e < x.cnt.size(); ++e) { all += x.cnt[e]; if (x.slot_of[e] < x.n_slots) { held += x.cnt[e]; } }
        const int64_t t0 = ggml_time_us();
        draft->synchronize();
        draft_w_place & dw = g_draft_w[x.dev];
        const auto put = [&](ggml_tensor * t, const void * src, size_t off, size_t n) {   // the copy a prompt's lend restores from follows
            ggml_backend_tensor_set(t, src, off, n);
            for (const auto & [w, at] : dw.t) {
                if (w != t) { continue; }
                if (dw.img) { memcpy((char *) ggml_backend_buffer_get_base(dw.img.get()) + at + off, src, n); }
                for (auto & a : g_draft_w_ref) { if (a.dev == x.dev) { memcpy(a.img.data() + at + off, src, n); } }
            }
        };
        ggml_tensor * hs[3] = { x.up, x.gate, x.down }, * cs[3] = { x.card_up, x.card_gate, x.card_down };
        int64_t gain = 0;
        for (const auto & [e, s] : sw) {
            const int32_t old = (int32_t) (std::find(x.slot_of.begin(), x.slot_of.end(), s) - x.slot_of.begin());
            gain += x.cnt[e] - x.cnt[old];
            x.slot_of[old] = x.n_slots;
            x.slot_of[e]   = s;
            for (int k = 0; k < 3; ++k) { if (hs[k]) { put(cs[k], (const char *) hs[k]->data + e * hs[k]->nb[2], s * cs[k]->nb[2], hs[k]->nb[2]); } }
        }
        if (!sw.empty()) {
            memcpy(x.host_table->data, x.slot_of.data(), x.slot_of.size() * sizeof(int32_t));
            put(x.dev_table, x.slot_of.data(), 0, x.slot_of.size() * sizeof(int32_t));
        }
        LLAMA_LOG_WARN("draft experts: layer %d, %lld draft tokens: the %d on the card had %.1f %% of the picks, %zu replaced, now %.1f %%: %.1f ms\n", x.il, (long long) x.n_tok, x.n_slots,
                all ? 100.0 * held / all : 0.0, sw.size(), all ? 100.0 * (held + gain) / all : 0.0, (ggml_time_us() - t0) / 1e3);
    }
}
LLAMA_API bool llama_draft_no_room_fork() { return g_draft_no_room.load(); }
// --moe draft-type=auto (default): a draft over its share of a card's pool (--moe draft-share) becomes Q6_K, Q5_K, Q4_K, Q3_K or Q2_K, the first that fits; q6_k ... q2_k: that type
// whatever the room; 0: the file's types. Runs on the bytes in host memory, before the experts are split and the weights placed
static void draft_requant(const llama_model & draft, std::vector<llama_dev_weight_fork> & ws) {
    const char * opt = moe_opt("draft-type");
    if ((opt && strcmp(opt, "0") == 0) || ws.empty()) { return; }
    const bool by_room = !opt || strcmp(opt, "auto") == 0;
    size_t llama_moe_cache_draft_span_fork(ggml_backend_dev_t dev);   // src/llama-moecache-fork.cpp
    size_t llama_moe_cache_draft_keep_fork(ggml_backend_dev_t dev);
    bool experts = false;
    for (const auto & l : draft.layers) { experts = experts || l.ffn_up_exps; }
    // a dense draft may take all the target leaves; one with experts half: GLM 5.3 on 8 GB, half against the whole draft
    // 10.64 and 10.45 o/s against 8.85 and 9.35
    const int pct = moe_opt("draft-share") ? std::min(std::max(atoi(moe_opt("draft-share")), 1), 100) : experts ? 50 : 100;
    std::vector<ggml_backend_dev_t> devs;
    std::vector<size_t> own, part;
    for (const auto & w : ws) {
        size_t c = std::find(devs.begin(), devs.end(), w.dev) - devs.begin();
        if (c == devs.size()) {
            const size_t room = llama_moe_cache_draft_span_fork(w.dev);
            if (by_room && room == 0) { return; }   // no pool on the card: nothing to share
            devs.push_back(w.dev); own.push_back(0);
            part.push_back(std::min(room / 100 * pct, room - std::min(room, llama_moe_cache_draft_keep_fork(w.dev))));
        }
        own[c] += w.data.size();
    }
    const double least = by_room && experts ? 6 : 0;   // 4-bit files stay, the cold experts leave instead (draft_exps_split)
    const auto type_of = [&](const llama_dev_weight_fork & w, ggml_type k) {
        return draft.w_scales.get(w.t) ? GGML_TYPE_COUNT : llama_draft_requant_type_fork(w.t, ggml_get_name(w.t), k, least);
    };
    ggml_type to = GGML_TYPE_COUNT;
    if (by_room) {
        const std::vector<ggml_type> types = { GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_Q3_K, GGML_TYPE_Q2_K };
        std::vector<std::vector<size_t>> size;
        for (const ggml_type k : types) {
            size.emplace_back(devs.size(), 0);
            for (const auto & w : ws) {
                const ggml_type n = type_of(w, k);
                size.back()[std::find(devs.begin(), devs.end(), w.dev) - devs.begin()] += n == GGML_TYPE_COUNT ? w.data.size() : ggml_row_size(n, w.t->ne[0]) * ggml_nrows(w.t);
            }
        }
        to = llama_draft_requant_pick_fork(own, part, types, size);
    } else {
        for (const ggml_type k : { GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_Q3_K, GGML_TYPE_Q2_K }) { if (llama_dense_opt_is_fork(opt, ggml_type_name(k))) { to = k; } }
        if (to == GGML_TYPE_COUNT) { LLAMA_LOG_ERROR("%s: --moe draft-type=%s: auto, 0, q6_K, q5_K, q4_K, q3_K or q2_K; the draft keeps its types\n", __func__, opt); }
    }
    if (to == GGML_TYPE_COUNT) { return; }
    const int64_t t0 = ggml_time_us();
    size_t before = 0, after = 0;
    int n_conv = 0;
    ggml_quantize_init(to);
    for (auto & w : ws) {
        before += w.data.size();
        const ggml_type n = type_of(w, to);
        if (n != GGML_TYPE_COUNT) {
            const int64_t ne0 = w.t->ne[0], rows = ggml_nrows(w.t), n_thr = llama_dense_threads_fork(std::thread::hardware_concurrency(), rows);
            const ggml_type from = w.t->type;
            const size_t from_row = ggml_row_size(from, ne0), to_row = ggml_row_size(n, ne0);
            std::vector<uint8_t> q(to_row * rows);
            std::vector<std::thread> th;
            for (int64_t k = 0; k < n_thr; ++k) {
                th.emplace_back([&, k] {
                    std::vector<float> f(ne0);
                    for (int64_t r = rows * k / n_thr; r < rows * (k + 1) / n_thr; ++r) {
                        const uint8_t * src = w.data.data() + r * from_row;
                        if (from == GGML_TYPE_F32) { memcpy(f.data(), src, from_row); } else { ggml_get_type_traits(from)->to_float(src, f.data(), ne0); }
                        ggml_quantize_chunk(n, f.data(), q.data() + r * to_row, 0, 1, ne0, nullptr);
                    }
                });
            }
            for (auto & t : th) { t.join(); }
            w.data.swap(q);
            w.t->type  = n;
            w.t->nb[0] = ggml_type_size(n);
            w.t->nb[1] = to_row;
            for (int d = 2; d < GGML_MAX_DIMS; ++d) { w.t->nb[d] = w.t->nb[d - 1] * w.t->ne[d - 1]; }
            n_conv++;
        }
        after += w.data.size();
    }
    std::string cards;
    for (size_t c = 0; c < devs.size(); ++c) { cards += format("%s%s %.1f MiB, its share %.1f", c ? "; " : "", ggml_backend_dev_name(devs[c]), own[c] / 1048576.0, part[c] / 1048576.0); }
    LLAMA_LOG_WARN("DECISION draft_type: the draft's weights to %s (%s; %s): %d of %zu tensors, %.1f -> %.1f MiB in %.0f ms\n", ggml_type_name(to), by_room ? "too big for its share" : "as asked",
            cards.c_str(), n_conv, ws.size(), before / 1048576.0, after / 1048576.0, (ggml_time_us() - t0) / 1e3);
}
static void draft_weights_place(const llama_model & draft, std::vector<llama_dev_weight_fork> & ws, const void * owner) {
    draft_requant(draft, ws);
    draft_exps_split(draft, ws);
    std::map<ggml_backend_dev_t, std::vector<llama_dev_weight_fork *>> by;
    for (auto & w : ws) { by[w.dev].push_back(&w); }
    for (auto & [dev, v] : by) {
        const int64_t t0 = ggml_time_us();
        ggml_backend_buffer_type_t bt = ggml_backend_dev_buffer_type(dev);
        std::vector<size_t> off;
        const bool   check = moe_opt("draft-check") && atoi(moe_opt("draft-check")) != 0;
        const size_t edge  = check ? 65536 : 0;   // poison in front of the first weight and behind the last one
        const auto   room  = [&](size_t i) { return ggml_backend_buft_get_alloc_size(ggml_backend_dev_buffer_type(dev), v[i]->t); };
        const size_t end = llama_draftw_layout_fork(v.size(), ggml_backend_buft_get_alignment(bt), edge, room, off);
        const size_t W = GGML_PAD(end + edge, (size_t) 4096);
        ggml_backend_buffer_t buf = nullptr;
        llama_moe_cache_draft_fixed_fork(dev, W);
        const bool in_pool = llama_moe_cache_draft_area_fork(dev, W, &buf) >= W && buf;
        const char * where = "at the start of the pool";
        if (in_pool) {
            std::lock_guard<std::mutex> lk(g_draft_need_mtx);
            g_pool_weights[dev] = g_pool_front[dev] = W;
            g_pool_front_owner  = owner;
            draft_w_place & dw = g_draft_w[dev];
            dw = {};
            dw.buf = buf; dw.W = W;
            for (size_t i = 0; i < v.size(); ++i) { dw.t.emplace_back(v[i]->t, off[i]); }
            // the copy a prompt's lend needs. The weights are in host memory at this point (`data`, freed below) and the RAM pool was sized beside them. No room for
            // it beside the RAM margin: no lend, the prompt runs in more passes as before
            const bool lend_on = llama_live_opt([]() -> bool { const char * e = moe_opt("draft-lend"); return !e || atoi(e) != 0; });
            ggml_backend_buffer_type_t hb = ggml_backend_dev_host_buffer_type(dev);
            if (lend_on && hb && host_avail_fork() > (uint64_t) W + ram_margin_bytes()) {
                dw.img.reset(ggml_backend_buft_alloc_buffer(hb, W));
                if (dw.img) {
                    for (size_t i = 0; i < v.size(); ++i) { memcpy((char *) ggml_backend_buffer_get_base(dw.img.get()) + off[i], v[i]->data.data(), v[i]->data.size()); }
                }
            }
        } else {
            llama_moe_cache_draft_fixed_fork(dev, 0);
            where = "in a buffer of their own (no pool on the card)";
            buf = llama_moe_cache_alias_buffers_fork().empty() ? ggml_backend_buft_alloc_buffer(bt, W) : nullptr;
            if (!buf) {
                where = "in host memory (the pool has no room for them)";
                g_draft_no_room = true;
                bt  = ggml_backend_dev_host_buffer_type(dev) ? ggml_backend_dev_host_buffer_type(dev) : ggml_backend_cpu_buffer_type();
                buf = ggml_backend_buft_alloc_buffer(bt, W);
            }
            GGML_ASSERT(buf && "the draft's weights lost their buffer at the pool's start");
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            llama_model_own_buffer_fork(draft, buf);
        }
        if (check && in_pool) {
            g_draft_w_ref.emplace_back();
            auto & a = g_draft_w_ref.back();
            a.dev = dev;
            a.buf = buf;
            llama_draftw_image_make_fork(a, off, W, [&](size_t i) { return v[i]->data.size(); }, room, [&](size_t i) { return ggml_get_name(v[i]->t); });
            for (size_t i = 0; i < v.size(); ++i) { memcpy(a.img.data() + off[i], v[i]->data.data(), v[i]->data.size()); }
            for (size_t i = 0; i < a.parts.size(); ++i) {
                const size_t to = i + 1 < a.parts.size() ? a.parts[i + 1].at : W;
                if (a.parts[i].gap) { draft_area_raw(a.buf, a.parts[i].at, a.img.data() + a.parts[i].at, to - a.parts[i].at, true); }
            }
        }
        for (size_t i = 0; i < v.size(); ++i) {
            const ggml_status st = ggml_backend_tensor_alloc(buf, v[i]->t, (char *) ggml_backend_buffer_get_base(buf) + off[i]);
            GGML_ASSERT(st == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_set(v[i]->t, v[i]->data.data(), 0, v[i]->data.size());
            std::vector<uint8_t>().swap(v[i]->data);
        }
        LLAMA_LOG_WARN("%s: the draft's weights (%zu tensors, %.1f MiB) on %s sit %s: %.0f ms\n", __func__, v.size(), W / 1048576.0, ggml_backend_dev_name(dev), where,
                (ggml_time_us() - t0) / 1e3);
    }
}

// fork: the target's h_nextn rows at the start of the pool, in front of its draft's graphs:
// n_batch + n_seq rows of the model output, 640 MiB on Qwen3.8 at a 16384 batch (one row 2560 x 4 floats). The draft's area grows by them
// (llama_moe_cache_draft_area_fork: lent blocks no release gives back, the target's graphs start behind the area); the draft's graphs go behind them at
// its next reserve. false: no pool on the card, or no room for them there (the caller gives them a buffer of their own)
// the weights to `at` behind the target's rows. Both contexts are synchronized, the area holds both places
static void draft_weights_move(ggml_backend_dev_t dev, size_t at) {
    draft_w_place & dw = g_draft_w[dev];
    if (dw.at == at || dw.W == 0) { return; }
    std::vector<uint8_t> tmp;
    uint8_t * src = dw.img ? (uint8_t *) ggml_backend_buffer_get_base(dw.img.get()) : nullptr;
    for (auto & a : g_draft_w_ref) { if (a.dev == dev) { src = a.img.data(); } }   // --moe draft-check: with the poison between them
    if (!src) {
        tmp.resize(dw.W);
        draft_area_raw(dw.buf, dw.at, tmp.data(), dw.W, false);
        src = tmp.data();
    }
    draft_area_raw(dw.buf, at, src, dw.W, true);
    for (auto & [t, off] : dw.t) {
        t->buffer = nullptr;
        t->data   = nullptr;
        const ggml_status st = ggml_backend_tensor_alloc(dw.buf, t, (char *) ggml_backend_buffer_get_base(dw.buf) + at + off);
        GGML_ASSERT(st == GGML_STATUS_SUCCESS);
    }
    dw.at = at;
}

// the draft's part of the pool is free now: the largest pass the target may ask, from the fit made at the start beside that part. Without it lending freed the
// room and no pass used it: GLM 5.3 on 8 GB with 740 MiB of draft, 2 passes of at most 1984 tokens where 3178 fit one. Each pass is still held to
// what the pool lends at its own cells (llama_moe_request_pass_fork). 0: no more than now
static uint32_t ub_without_draft_fork(const llama_context * tgt) {
    if (g_ub_found.ctx != tgt || g_ub_found.u == 0) { return 0; }
    std::vector<size_t> s, gap, room;
    for (const auto & [d, b] : g_ub_found.need) { s.push_back(b); gap.push_back(0); room.push_back(llama_moe_cache_alias_room_fork(d, g_ub_found.u)); }
    const uint32_t up = ub_up_fork(g_ub_found.u, g_ub_found.asked, s.data(), gap.data(), room.data(), s.size());
    return up > tgt->get_cparams().n_ubatch ? up : 0;
}
static void ub_set_fork(llama_context * tgt, uint32_t u) { const_cast<llama_cparams &>(tgt->get_cparams()).n_ubatch = u; }

// A prompt pass runs no draft, but the draft's weights kept their part of the pool: NemoChonk Flash on two cards, 7.8 GB of weights on CUDA1, a 12.7k prompt ran as
// 2 passes on one card or 4 passes split, against one split pass without the draft. They leave for the prompt when it needs more than one pass
// beside them, and come back before the draft's next call. --moe draft-lend=0: they stay
LLAMA_API void llama_draft_lend_ok_fork(bool on) { g_draft_lend_ok = on; }
// The target's smallest prompt pass does not fit beside the draft's weights: a prompt runs no draft, so they go out now as for a prompt's lend, and every
// prompt takes their part from here on (llama_draft_lend_fork). They come back before the draft's next call. MiniMax-M3.1's drafts on two 8 GB cards
// left for good here. false: no copy to bring them back from, out already, or the third time: draft_weights_leave
static bool draft_weights_out_fork(llama_context * tgt) {
    if (g_pool_front_owner != tgt || g_draft_w.empty()) { return false; }
    std::vector<bool> img, out;
    for (const auto & [dev, dw] : g_draft_w) { if (dw.W) { img.push_back((bool) dw.img); out.push_back(dw.out); } }
    if (!llama_draft_out_first_fork(img, out, g_draft_out_n)) { return false; }
    g_draft_out_n++;
    {
        std::lock_guard<std::mutex> lk(g_live_ctx_mtx);
        for (llama_context * o : g_live_ctx) { if (o != tgt && o->get_cparams().ctx_other == tgt) { o->synchronize(); } }
    }
    for (auto & [dev, dw] : g_draft_w) {
        if (dw.W == 0) { continue; }
        dw.area = std::max(llama_moe_cache_draft_area_fork(dev, 0, nullptr), dw.at + dw.W);
        llama_moe_cache_draft_area_set_fork(dev, dw.at, nullptr);
        dw.out = true;
        { std::lock_guard<std::mutex> lk(g_draft_need_mtx); g_pool_front[dev] = dw.at; }
        LLAMA_LOG_WARN("DECISION draft_lend: the target's smallest prompt pass does not fit beside the draft on %s: its %.1f MiB go out for every prompt and come back for the answer\n",
                ggml_backend_dev_name(dev), dw.W / 1048576.0);
    }
    return true;
}
// the longest pass a start may time. A table of learned positions ends at n_ctx_train: 1024 tokens read behind the 512 rows of Kokoro's
static uint32_t start_pass_most_fork(const llama_context * ctx) {
    const uint32_t n = std::min({ llama_n_ubatch(ctx), llama_n_batch(ctx), llama_n_ctx_seq(ctx) }), t = ctx->get_model().hparams.n_ctx_train;
    return t > 0 ? std::min(n, t) : n;
}

// One pass of the whole graph timed at the start replaces the probe layer's line (common_warmup_decode_fork runs the passes): the probe layer holds norms and matrices only, so what a
// pass costs whatever its length (attention, recurrent states, the input copies) was missing and the calculated passes came out too small (Qwen3.8 27B on two RTX 3090: 612 tokens
// calculated 147 ms a card, measured 213; 304 tokens 90 against 136; 2394 i/s against stock's 2520). A single pass visits the cards one after the other: its time is the
// sum over the cards, which only scales every candidate's time. shortcut: measured on an empty context, so attention over a long one is not in it; add a term by cells when it moves a pick
static bool g_pipe_probe = false;   // the call is one pass, whatever the line says
static bool g_split_hold = false;   // the start times an answer's token on whole layers
// The start times one token of an answer on the matrices' parts and on whole layers (common_warmup_decode_fork), for matrix_split_pays_fork. us 0: the calls from here run there.
// false: this context has no such split
LLAMA_API int llama_split_ratio_pass_fork(llama_context * ctx, bool first, bool failed) {
    int64_t llama_dsplit_ratio_next_fork(bool first, int64_t n_max, int64_t min_tok, bool failed);   // llama-dsplit-fork.cpp (no header edit)
    const char * e = llama_moe_get_opt("split-preheat"), * o = llama_moe_get_opt("dense-split"), * m = llama_moe_get_opt("dense-split-min");
    if (first) {
        const auto & cp = ctx->get_cparams();
        if ((e && atoi(e) == 0) || (o && (strcmp(o, "0") == 0 || strcmp(o, "one") == 0)) || cp.pipeline_parallel || cp.ctx_other || !llama_dsplit_ready_fork(ctx->get_model())) { return 0; }
    }
    return (int) llama_dsplit_ratio_next_fork(first, start_pass_most_fork(ctx), m ? atoll(m) : 512, failed);
}
LLAMA_API bool llama_split_time_fork(llama_context * ctx, bool parts, double us) {
    const bool can = split_by_pass_on() && !ctx->get_cparams().ctx_other;
    g_split_hold = can && !parts && us <= 0.0;
    if (can && us > 0.0) { matrix_split_time_fork(ctx, parts, us); }
    return can;
}
// the pass lengths to time, at most cap of them; 0: this context has no dense pipeline or the line stays as it is
// The models whose passes the pass planner prices from whole passes measured at the start: dense ones, and expert models on the pipeline, which runs only while every expert lies on its
// layer's card (a pass more uploads nothing). Those took the stock tuner's passes, 2048 tokens at first, and it never tried longer ones there because it knows no fixed cost of a pass:
// Qwen4 35B, two RTX 3090, a pass costs each card 28 ms and 0.082 ms a token, so 2048 is right at 12k tokens and 4700 at 64k. --moe pipe-plan-experts=0: as before
static bool pipe_plan_model(const llama_model & model) {
    const char * e = llama_moe_get_opt("pipe-plan-experts");
    return model.hparams.n_expert == 0 || !e || atoi(e) != 0;
}
// the largest prompt pass every pool lends beside its experts and the KV of the call's own cells. It was fixed at the start, for the most cells a pass of 2048 tokens fits beside, so it was
// 2048 for every call (Qwen4 35B at 13.7k cells). 0: no limit of the pipeline's own (a dense pool)
static uint32_t pipe_pass_cap_fork(const llama_context * ctx, uint32_t cells) {
    const uint32_t start = ctx_rec_get_fork(g_pipe_pass_cap, ctx, 0);
    if (start == 0 || !pipe_plan_model(ctx->get_model())) { return start; }
    int64_t e = 0, h = 0;
    int short_n = 0;
    uint32_t most = 0;
    llama_moe_cache_pipe_inputs_fork(cells, 512, &e, &h, &short_n, nullptr, &most);
    return most > 0 ? most : start;
}
// the pass planner prices the passes of a model's pipeline (llama_moe_cache_pass_pipe_fork); false: this call runs none
static bool pipe_plan_set(const llama_model & model, const llama_cparams & cp) {
    void llama_moe_cache_pass_pipe_fork(const std::vector<int> & toks, const std::vector<double> & us, int cards, uint32_t step);   // llama-moecache-fork.cpp (no header edit)
    const bool on = cp.pipeline_parallel && cp.moe_cache && pipe_plan_model(model) && g_pipe_whole && !g_pipe_sync_call && !llama_moe_get_opt("pipe-dense-pass");
    llama_moe_cache_pass_pipe_fork(g_pipe_toks, g_pipe_us, on ? (int) layer_cards_fork(model).size() : 0, llama_pass_step_fork());
    return on;
}

// fork: does a prompt call run as a pipeline over several cards? Its plan knows tokens, not users: the server puts the long prompts of several users in one call
LLAMA_API bool llama_prompts_share_call_fork(const llama_context * ctx);
bool llama_prompts_share_call_fork(const llama_context * ctx) { return pipe_plan_set(ctx->get_model(), ctx->get_cparams()); }
static void pipe_matrices_measure_fork(const llama_model & model, uint32_t n_ubatch) {
    bool llama_gpu_matrices_us_fork(ggml_backend_dev_t dev, const llama_mat_shape_fork * m, int n_mat, const std::vector<int> & toks, std::vector<double> & us);   // llama-gpu-probe-fork.cpp
    const char * e = llama_moe_get_opt("pipe-matrices");
    if ((e && atoi(e) == 0) || !g_mats_us.empty()) { return; }   // once a process, as the other probes
    const int64_t t0 = ggml_time_us();
    std::vector<int> toks;
    for (uint32_t t = 128; t <= n_ubatch; t += 128) { toks.push_back((int) t); }
    if (toks.size() < 2) { return; }
    std::vector<double> most;
    for (ggml_backend_dev_t dev : layer_cards_fork(model)) {
        std::vector<llama_mat_shape_fork> m;
        for (const auto & [name, t] : model.tensors_by_name) {
            if (name.compare(0, 4, "blk.") != 0 || !ggml_is_quantized(t->type) || t->ne[1] < 2 || t->ne[2] > 1) { continue; }
            const int il = atoi(name.c_str() + 4);
            if (il >= (int) model.hparams.n_layer() || model.dev_layer(il) != dev) { continue; }
            const auto it = std::find_if(m.begin(), m.end(), [&](const llama_mat_shape_fork & x) { return x.type == (int) t->type && x.cols == t->ne[0] && x.rows == t->ne[1]; });
            if (it != m.end()) { it->count++; } else { m.push_back({ (int) t->type, t->ne[0], t->ne[1], 1 }); }
        }
        std::vector<double> us;
        if (m.empty() || !llama_gpu_matrices_us_fork(dev, m.data(), (int) m.size(), toks, us)) { return; }
        if (most.empty() || us[0] > most[0]) { most = us; }
    }
    if (most.size() < 2) { return; }
    toks.resize(most.size());
    g_mats_toks = toks; g_mats_us = most;
    std::string s;
    for (size_t i = 0; i < toks.size(); ++i) { s += format("%s%d: %.1f", i ? ", " : "", toks[i], most[i] / toks[i]); }
    LLAMA_LOG_WARN("%s: the model's own matrices timed in %.0f ms, us a token of one card's pass at each length: %s\n", __func__, (ggml_time_us() - t0) / 1e3, s.c_str());
}
LLAMA_API int llama_pipe_probe_begin_fork(const llama_context * ctx, int * lens, int cap) {
    const auto & cp = ctx->get_cparams();
    const char * e = llama_moe_get_opt("pipe-measure");
    if ((e && atoi(e) == 0) || !cp.pipeline_parallel || !cp.moe_cache || !pipe_plan_model(ctx->get_model()) || llama_moe_get_opt("pipe-dense-pass")) { return 0; }
    const uint32_t c = pipe_pass_cap_fork(ctx, llama_n_ubatch(ctx)), fit = std::min(c > 0 ? c : UINT32_MAX, start_pass_most_fork(ctx));
    int n = 0;
    // one step first: the shortest pass the pick may take is measured, never the line of the longer ones drawn on below them (Gemma 4 31B: 195 ms at 256 tokens and 1073 at 1408 left a
    // pass no fixed cost, so 128 tokens were picked: 1696-1721 i/s against 1752-1765 with 581). The other two far enough apart for the slope
    // An expert model's line bends: few tokens leave each expert's matrices a tile part empty (Qwen4 35B, ms a token: 256 0.41, 512 0.29, 1024 0.22, 2048 0.18): the lengths between too
    const std::vector<uint32_t> at = ctx->get_model().hparams.n_expert == 0 ? std::vector<uint32_t>{ g_pipe_step, fit / 8, fit / 2 } : std::vector<uint32_t>{ g_pipe_step, fit / 32, fit / 16, fit / 8, fit / 4, fit / 2 };
    for (const uint32_t t : at) { const uint32_t a = std::max(16u, g_pipe_step), l = t / a * a; if (n < cap && l >= 64 && (n == 0 || (int) l > lens[n - 1])) { lens[n++] = (int) l; } }
    g_pipe_probe = n >= 2;
    return g_pipe_probe ? n : 0;
}
LLAMA_API void llama_pipe_probe_end_fork(const int * lens, const double * us, int n) {
    g_pipe_probe = false;
    if (n < 2 || !(us[0] > 0.0)) { return; }
    for (int i = 1; i < n; ++i) { if (!(us[i] > us[i - 1])) { return; } }
    g_pipe_toks.assign(lens, lens + n);
    g_pipe_us.assign(us, us + n);
    llama_pipe_curve_by_matrices(g_pipe_toks, g_pipe_us, g_mats_toks, g_mats_us);
    g_pipe_whole = true;
    std::string s;
    for (size_t i = 0; i < g_pipe_toks.size(); ++i) { s += format("%s%d: %.1f", i ? ", " : "", g_pipe_toks[i], g_pipe_us[i] / g_pipe_toks[i]); }
    LLAMA_LOG_WARN("%s: one card's pass, us a token at each length: %s\n", __func__, s.c_str());
}
// the last call of a prompt on a dense model's pipeline (llama_pipe_last_call); 0: this context has none, the caller's own plan stays
LLAMA_API uint32_t llama_pipe_last_call_fork(const llama_context * ctx, uint32_t n, uint32_t end) {
    const auto & cp = ctx->get_cparams();
    if (!cp.pipeline_parallel || !cp.moe_cache || ctx->get_model().hparams.n_expert != 0 || g_pipe_sync_call || llama_moe_get_opt("pipe-dense-pass")) { return 0; }
    const bool on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("pipe-last-call"); return !e || atoi(e) != 0; });   // 0: the largest pass that fits, as before
    if (!on) { return 0; }
    if (!pipe_plan_set(ctx->get_model(), cp)) { return 0; }
    uint32_t llama_moe_cache_dense_pass_pick_fork(uint32_t n, uint32_t cells0, uint32_t fit, bool say, std::vector<uint32_t> * passes);   // llama-moecache-fork.cpp (no header edit)
    const uint32_t cap = ctx_rec_get_fork(g_pipe_pass_cap, ctx, 0);
    return llama_pipe_last_call(n, end, 256, llama_moe_cache_dense_pass_pick_fork(n, end > n ? end - n : 0, cap > 0 ? std::min(llama_n_ubatch(ctx), cap) : llama_n_ubatch(ctx), false, nullptr));
}
// between two requests: the KV and the weights go back to whole layers, where the next prompt runs, so that prompt does not wait for them (6.7 GiB of weights, 0.43 s of a
// 13746-token prompt's 6.0 s; Qwen3.8 27B). Nothing on the parts: nothing to do. --moe split-home=0: the next prompt moves them, as before
static constexpr uint32_t io_magic = 0xaf143cd8;

// ---- A prompt's state saved inside its call --------------------------------------------------------------------------------------------------------
// The server keeps a state from before a prompt's end, for a next request whose text differs there (a recurrent state or a window's cells cannot go back). It cut the prompt for it: a
// call of its own, both cards run empty before it and after it. Here the call saves on its way (llama_io_write_queued), the server takes the bytes when the request has ended
// the next call of n tokens shall save on its way. false: it will not (no pipeline, no fitting border): the caller cuts the prompt as before. --moe save-in-call=0: always false
LLAMA_API bool llama_state_mark_fork(llama_context * ctx, llama_seq_id seq, uint32_t n, uint32_t end, llama_state_seq_flags flags) {
    const char * e = llama_moe_get_opt("save-in-call");
    const auto & cp = ctx->get_cparams();
    if ((e && atoi(e) == 0) || !cp.pipeline_parallel || !cp.moe_cache || ctx->get_model().hparams.n_expert != 0 || g_pipe_sync_call || n < 2 || !pipe_plan_set(ctx->get_model(), cp)) { return false; }
    uint32_t llama_moe_cache_dense_pass_pick_fork(uint32_t n, uint32_t cells0, uint32_t fit, bool say, std::vector<uint32_t> * passes);   // llama-moecache-fork.cpp (no header edit)
    const uint32_t cap = ctx_rec_get_fork(g_pipe_pass_cap, ctx, 0);
    std::vector<uint32_t> lens;
    llama_moe_cache_dense_pass_pick_fork(n, end > n ? end - n : 0, cap > 0 ? std::min(llama_n_ubatch(ctx), cap) : llama_n_ubatch(ctx), false, &lens);
    if (llama_pipe_save_at(lens) == 0) { return false; }
    state_mark_fork & m = g_state_mark[ctx];
    m.seq = seq; m.flags = flags; m.armed = true; m.size = 0;
    return true;
}
// the bytes saved by the last marked call, once: their number, 0 for none. dst NULL: only the number and the positions. Waits for the cards if they still work
LLAMA_API size_t llama_state_mark_take_fork(llama_context * ctx, llama_seq_id seq, uint8_t * dst, llama_pos * pos_min, llama_pos * pos_max) {
    const auto it = g_state_mark.find(ctx);
    if (it == g_state_mark.end() || it->second.seq != seq || it->second.size == 0) { return 0; }
    state_mark_fork & m = it->second;
    *pos_min = m.pos_min; *pos_max = m.pos_max;
    const size_t n = m.size;
    if (dst) { ctx->synchronize(); memcpy(dst, ggml_backend_buffer_get_base(m.buf.get()), n); m.size = 0; }
    return n;
}
void llama_context::state_mark_save_fork(int64_t left) {
    state_mark_fork & m = g_state_mark[this];
    m.armed = false;
    const int64_t t0 = ggml_time_us();
    const size_t need = state_seq_get_size(m.seq, m.flags);
    if (need == 0) { return; }
    if (!m.buf || ggml_backend_buffer_get_size(m.buf.get()) < need) {
        ggml_backend_buffer_type_t host = nullptr;
        for (ggml_backend_t be : backend_ptrs) { if (!host) { host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(be)); } }
        m.buf.reset();
        m.buf.reset(host ? ggml_backend_buft_alloc_buffer(host, need) : nullptr);
        if (!m.buf) { LLAMA_LOG_WARN("%s: no pinned RAM of %.1f MiB: no state from inside this prompt\n", __func__, need / 1048576.0); return; }
    }
    const int64_t t1 = ggml_time_us();
    size_t n_copies = 0, n_pieces = 0;
    try {
        llama_io_write_queued io((uint8_t *) ggml_backend_buffer_get_base(m.buf.get()), need);
        io.write(&io_magic, sizeof(io_magic));
        io.write(&m.seq, sizeof(m.seq));
        m.size = state_seq_write_data(io, m.seq, m.flags);
        n_copies = io.queue([&](const ggml_tensor * t, uint8_t * dst, size_t offset, size_t size, size_t n, size_t from, size_t to) {
            const ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
            const ggml_backend_dev_t dev = buf ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf)) : nullptr;
            for (ggml_backend_t be : backend_ptrs) {
                if (dev && ggml_backend_get_device(be) == dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) { ggml_backend_tensor_get_2d_async(be, t, dst, offset, size, n, from, to); return; }
            }
            throw std::runtime_error(format("'%s' lies on no card", t->name));
        });
        n_pieces = io.n_pieces();
    } catch (const std::exception & err) {
        LLAMA_LOG_WARN("%s: %s: no state from inside this prompt\n", __func__, err.what());
        m.size = 0;
        return;
    }
    m.pos_min = memory->seq_pos_min(m.seq); m.pos_max = memory->seq_pos_max(m.seq);
    LLAMA_LOG_WARN("state saved inside the prompt: %.1f MiB up to position %d, %lld tokens before the call's end: %.1f ms of the host (%.1f for its place), the cards copy behind their pass: %zu pieces in %zu copies\n",
                   m.size / 1048576.0, m.pos_max, (long long) left, (ggml_time_us() - t0) / 1e3, (t1 - t0) / 1e3, n_pieces, n_copies);
}
void llama_context::split_home_fork() { MATRIX_SPLIT_CTX(ms); matrix_merge_fork(ms, true); }
LLAMA_API void llama_split_home_fork(llama_context * ctx) {
    const char * e = llama_moe_get_opt("split-home");
    if (ctx && !(e && atoi(e) == 0)) { ctx->split_home_fork(); }
}
LLAMA_API void llama_draft_lend_fork(llama_context * tgt, int32_t n_left, int32_t n_total, int32_t n_ubatch) {
    if (!tgt || g_pool_front_owner != tgt || n_left <= 1) { return; }
    if (!g_draft_lend_ok) {   // this draft runs during the prompt: the copies made at the start serve nothing
        if (g_draft_out_n > 0) {   // and beside it no prompt pass fits
            {
                std::lock_guard<std::mutex> lk(g_live_ctx_mtx);
                for (llama_context * o : g_live_ctx) { if (o != tgt && o->get_cparams().ctx_other == tgt) { o->synchronize(); draft_park_drop(o, false); } }
            }
            (void) draft_weights_leave(tgt);
            return;
        }
        for (auto & [dev, dw] : g_draft_w) { if (!dw.out) { dw.img.reset(); } }
        return;
    }
    bool can = false, gone = false;   // gone: out since the start's check (llama_draft_out_fork), the pass size still follows below
    for (const auto & [dev, dw] : g_draft_w) { can = can || (dw.img && !dw.out); gone = gone || dw.out; }
    if (!can && (!gone || g_ub_beside > 0 || n_left <= 16)) { return; }
    const int32_t pass = llama_moe_request_pass_fork(n_left, n_total, n_ubatch);
    bool llama_moe_cache_prompt_measured_fork();   // src/llama-moecache-fork.cpp (no header edit)
    const bool measured = llama_moe_cache_prompt_measured_fork();
    if (can && !(g_draft_out_n > 0 && n_left > 16) && !llama_draft_lend_wanted_fork(n_left, pass, measured, (int32_t) llama_moe_cache_max_batch_fork())) { return; }
    const int64_t t0 = ggml_time_us();
    {
        std::lock_guard<std::mutex> lk(g_live_ctx_mtx);
        for (llama_context * o : g_live_ctx) { if (o == tgt || o->get_cparams().ctx_other == tgt) { o->synchronize(); } }
    }
    for (auto & [dev, dw] : g_draft_w) {
        if (!dw.img || dw.out) { continue; }
        dw.area = llama_moe_cache_draft_area_fork(dev, 0, nullptr);
        const size_t c = llama_moe_cache_draft_area_set_fork(dev, dw.at, nullptr);
        dw.out = true;
        { std::lock_guard<std::mutex> lk(g_draft_need_mtx); g_pool_front[dev] = dw.at; }
        LLAMA_LOG_WARN("DECISION draft_lend: a prompt of %d tokens takes passes of %d beside the draft%s: its area on %s %.1f -> %.1f MiB until the answer, then passes of %d: %.1f ms\n",
                n_left, pass, measured ? "" : " (a guess, no prompt measured yet)", ggml_backend_dev_name(dev), dw.area / 1048576.0, c / 1048576.0, llama_moe_request_pass_fork(n_left, n_total, n_ubatch), (ggml_time_us() - t0) / 1e3);
    }
    // the stream's chunks were picked for passes beside the draft, and what they keep free counts against the room: picked again for the freed room first. GLM 5.3 with 1300 MiB
    // of draft kept 1000 MiB for a layer in 4 chunks (677 in 6), so the limit stopped at 2944 tokens and a prompt of 3178 took two passes
    if (g_ub_found.ctx == tgt && g_ub_found.asked > (uint32_t) n_ubatch) { (void) llama_moe_request_pass_fork(n_left, n_total, (int32_t) g_ub_found.asked); }
    if (const uint32_t up = ub_without_draft_fork(tgt)) {
        g_ub_beside = tgt->get_cparams().n_ubatch;
        ub_set_fork(tgt, up);
        LLAMA_LOG_WARN("%s: a pass may take %u tokens until the draft's weights are back (%u beside them): the prompt's now %d\n", __func__, up, g_ub_beside,
                llama_moe_request_pass_fork(n_left, n_total, (int32_t) up));
    }
}
// the server's start measures the target without its draft (server-context.cpp spec_start_check_fork): the weights leave the pool as for a prompt, the draft's next
// call brings them back. false: they stay (not in the pool, or no copy to bring them back from)
size_t llama_draft_leaves_fork(ggml_backend_dev_t dev) {
    const auto it = g_draft_w.find(dev);
    return it != g_draft_w.end() && it->second.img && !it->second.out ? it->second.W : 0;
}
LLAMA_API bool llama_draft_out_fork(llama_context * tgt) {
    if (!tgt || g_pool_front_owner != tgt || g_draft_w.empty()) { return false; }
    for (const auto & [dev, dw] : g_draft_w) { if (dw.W && (!dw.img || dw.out)) { return false; } }
    {
        std::lock_guard<std::mutex> lk(g_live_ctx_mtx);
        for (llama_context * o : g_live_ctx) { if (o == tgt || o->get_cparams().ctx_other == tgt) { o->synchronize(); } }
    }
    std::map<ggml_backend_dev_t, size_t> back;
    for (auto & [dev, dw] : g_draft_w) {
        if (dw.W == 0) { continue; }
        dw.area = llama_moe_cache_draft_area_fork(dev, 0, nullptr);
        back[dev] = dw.area - std::min(dw.area, llama_moe_cache_draft_area_set_fork(dev, dw.at, nullptr));
        dw.out = true;
        std::lock_guard<std::mutex> lk(g_draft_need_mtx);
        g_pool_front[dev] = dw.at;
    }
    llama_moe_cache_refill_fork(back, true);
    return true;
}
// the experts a prompt pushed out are back on the cards when this returns: what is timed next has the links and the cache as in the middle of an answer
LLAMA_API void llama_experts_back_fork(llama_context * tgt) {
    size_t llama_moe_cache_lend_down_fork();   // src/llama-moecache-fork.cpp (no header edit)
    tgt->synchronize();
    llama_moe_cache_lend_down_fork();
    llama_moe_cache_refill_fork({}, true);
}
// every slot is idle: a draft that sits out the prompts leaves now, so the next prompt starts on a full pool
LLAMA_API void llama_draft_idle_fork(llama_context * tgt) { if (g_draft_lend_ok) { (void) llama_draft_out_fork(tgt); } }
// the draft is about to run: its weights back to where they were. false: the pool has no room for them, the draft must not run
static bool draft_restore_fork(llama_context * tgt) {
    bool out = false;
    for (const auto & [dev, dw] : g_draft_w) { out = out || dw.out; }
    if (!out) { return true; }
    const int64_t t0 = ggml_time_us();
    size_t llama_moe_cache_lend_down_fork();   // src/llama-moecache-fork.cpp (no header edit)
    tgt->synchronize();
    llama_moe_cache_lend_down_fork();   // the prompt's lend ends: without it the area would count behind the last pass's graph
    if (g_ub_beside > 0) { ub_set_fork(tgt, std::min(tgt->get_cparams().n_ubatch, g_ub_beside)); g_ub_beside = 0; }
    for (auto & [dev, dw] : g_draft_w) {
        if (!dw.out) { continue; }
        ggml_backend_buffer_t buf = nullptr;
        const size_t c = llama_moe_cache_draft_area_fork(dev, dw.area, &buf);
        if (c < dw.area || buf != dw.buf) {
            LLAMA_LOG_ERROR("%s: no room on %s for the draft's %.1f MiB after the prompt: this answer runs without drafts\n", __func__, ggml_backend_dev_name(dev), dw.area / 1048576.0);
            return false;
        }
        uint8_t * src = (uint8_t *) ggml_backend_buffer_get_base(dw.img.get());
        for (auto & a : g_draft_w_ref) { if (a.dev == dev) { src = a.img.data(); } }
        draft_area_raw(dw.buf, dw.at, src, dw.W, true);
        dw.out = false;
        { std::lock_guard<std::mutex> lk(g_draft_need_mtx); g_pool_front[dev] = dw.at + dw.W; }
        LLAMA_LOG_WARN("%s: the draft's weights (%.1f MiB) are back on %s: %.1f ms\n", __func__, dw.W / 1048576.0, ggml_backend_dev_name(dev), (ggml_time_us() - t0) / 1e3);
    }
    llama_moe_cache_refill_fork({}, false);   // the experts it pushed out go into free blocks, if there are any
    return true;
}

bool llama_context::h_nextn_front_fork() {
    // the rows a draft reads from its target on the card: an MTP draft's h_nextn rows, else a DFlash/DSpark draft's target features (the layer inputs,
    // user "optimize wasteful": the host copies of every prompt row cost 0.7 s in the pass and the catch-up gathered them on the host again)
    ggml_tensor *       t    = h_nextn_dev;
    ggml_backend_dev_t  dev  = h_nextn_dev_dev;
    const char *        what = "the h_nextn rows";
    if (t == nullptr && layer_inp_dev != nullptr && !layer_inp_graph_rows_fork(this)) {
        t    = layer_inp_dev;
        dev  = layer_inp_dev_dev;
        what = "the draft's target features (layer inputs)";
    }
    if (!t || !dev || llama_moe_cache_alias_buffers_fork().empty()) { return false; }
    const size_t rows  = ggml_backend_buft_get_alloc_size(ggml_backend_dev_buffer_type(dev), t);
    synchronize();
    if (!draft_restore_fork(this)) { return false; }
    size_t graph = 0, front = 0;   // front: the draft's weights behind the rows
    {
        std::lock_guard<std::mutex> lk(g_draft_need_mtx);
        const size_t have = llama_moe_cache_draft_area_fork(dev, 0, nullptr);
        const size_t old  = g_pool_front.count(dev) ? g_pool_front[dev] : 0;
        graph = have > old ? have - old : 0;
        front = g_pool_weights.count(dev) ? g_pool_weights[dev] : 0;
    }
    // the rows first: the target writes them during a prompt, while the weights behind them may be lent (llama_draft_lend_fork)
    const size_t rows_a = front > 0 ? GGML_PAD(rows, (size_t) 4096) : rows;
    const size_t bytes = rows_a + front;
    ggml_backend_buffer_t buf = nullptr;
    const size_t c = llama_moe_cache_draft_area_fork(dev, bytes + graph, &buf);
    if (c < bytes + graph || !buf) {
        LLAMA_LOG_WARN("%s: the pool on %s has no %.1f MiB at its start for %s: they take a buffer of their own\n", __func__,
                ggml_backend_dev_name(dev), rows / 1048576.0, what);
        return false;
    }
    if (front > 0) {
        {
            std::lock_guard<std::mutex> lk(g_live_ctx_mtx);
            for (llama_context * o : g_live_ctx) { if (o != this && o->get_cparams().ctx_other == this) { o->synchronize(); draft_park_drop(o, false); } }
        }
        draft_weights_move(dev, rows_a);
    }
    t->buffer = nullptr;
    t->data   = nullptr;
    if (ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf)) != GGML_STATUS_SUCCESS) {
        t->buffer = nullptr;
        t->data   = nullptr;
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(g_draft_need_mtx);
        g_pool_front[dev] = bytes;
        g_pool_front_owner = this;
    }
    {   // the draft's graphs move behind the rows: its next decode reserves again (draft_area_fork places them there)
        std::lock_guard<std::mutex> lk(g_live_ctx_mtx);
        for (llama_context * o : g_live_ctx) { if (o != this && o->get_cparams().ctx_other == this) { o->sched_need_reserve = true; } }
    }
    LLAMA_LOG_WARN("%s: %s (%lld rows of %lld floats, %.1f MiB) hold the start of the pool on %s, in front of the draft's graphs\n", __func__,
            what, (long long) t->ne[1], (long long) t->ne[0], rows / 1048576.0, ggml_backend_dev_name(dev));
    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            ctx_rec_fork(g_sampler_reserve_fork, this).dirty = true;   // fork: reserved only if the kinds of samplers change (sched_reserve)
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        ctx_rec_fork(g_sampler_reserve_fork, this).dirty = true;   // fork: reserved only if the kinds of samplers change (sched_reserve)

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            ctx_rec_fork(g_sampler_reserve_fork, this).dirty = true;   // fork: reserved only if the kinds of samplers change (sched_reserve)
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    ctx_rec_fork(g_sampler_reserve_fork, this).dirty = true;   // fork: reserved only if the kinds of samplers change (sched_reserve)

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

bool llama_moe_cache_split_smaller_fork(uint32_t n, uint32_t c0);   // llama-moecache-fork.cpp
extern void llama_dsplit_veto_fork(int n_tokens);   // llama-dsplit-fork.cpp (declared here, no shared header)

// fork (llama-dsplit-fork.cpp): the balance step of the pass just run, and the helpers' experts dropped from a split pass that does not fit; declared here so
// that no shared header changes
bool llama_dsplit_prev_split_fork();
void llama_dsplit_pass_done_fork();
GGML_FORK_API void ggml_backend_sched_inputs_settle_fork(ggml_backend_sched_t sched);   // ggml-backend.cpp (bug-log 29)
// bug-log 29b class: a reused graph whose view still points at its source's old place (the source moved and no epoch told the reuse check). Every view in the
// graph must sit at view_src->data + view_offs now; the first that does not is named and the graph is built again. One pass over the nodes and their sources.
static const ggml_tensor * llama_graph_stale_view_fork(ggml_cgraph * gf) {
    auto bad = [](const ggml_tensor * t) {
        return t != nullptr && t->view_src != nullptr && t->data != nullptr && t->view_src->data != nullptr &&
               t->data != (const char *) t->view_src->data + t->view_offs;
    };
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * n = ggml_graph_node(gf, i);
        if (bad(n)) { return n; }
        for (int j = 0; j < GGML_MAX_SRC; ++j) { if (bad(n->src[j])) { return n->src[j]; } }
    }
    return nullptr;
}
static std::atomic<int64_t> g_stale_view_n{0};
GGML_FORK_API void ggml_backend_sched_inputs_settle_stats_fork(int64_t out[2], int reset);   // the settles that waited and their microseconds
GGML_FORK_API void ggml_backend_host_touch_stats_fork(int64_t out[2], int reset);   // the host hazard map: every host touch that waited for a copy in flight
GGML_FORK_API int64_t ggml_backend_host_map_peak_fork(void);                         // the most copies in the map at once
bool llama_dsplit_drop_experts_fork(int64_t n_tokens);

// fork: --moe idx-check=1 (debug, slow: the card is drained and every index input read back before each graph). Before a graph runs, in every context (the
// target and a draft): each row index the host set for it (SET_ROWS / GET_ROWS fed by an input tensor: the KV write rows, k_idxs / v_idxs, the DSV4 compressor's
// state and row indices, token ids) must lie inside the tensor it addresses, and each view must still point where its source lives (a graph built before its
// source moved reads and writes the old place). An index outside its tensor reads or writes the neighbour of that record in the pool: the DSpark draft's KV
// sits between the target's lend and the target's growing rows ('illegal memory access' at spec depth 2 and 3 that launch blocking hid). The
// first bad index or view is logged with its node and the run aborts before the kernel runs; a line per context for the first graphs and every 256th says
// the check runs.
static void fork_idx_check(ggml_backend_sched_t sched, ggml_cgraph * gf, const char * who, int64_t n_graph) {
    ggml_backend_sched_synchronize(sched);   // inputs set asynchronously are on the card before they are read back
    static std::vector<uint8_t> buf;
    int64_t n_idx = 0, n_view = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * t = ggml_graph_node(gf, i);
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE)) { continue; }   // a branch this graph does not run (the embeddings of a mixed batch): its inputs are never set (false alarm on every text prompt)
        if (t->view_src && t->data && t->view_src->data) {
            n_view++;
            if ((const char *) t->data != (const char *) t->view_src->data + t->view_offs) {
                LLAMA_LOG_ERROR("idx-check: %s graph %lld: node %d '%s' (%s) is a view of '%s' at %p, but its source now lives at %p + %zu = %p: the graph was built before the source moved\n",
                        who, (long long) n_graph, i, t->name, ggml_op_name(t->op), t->view_src->name, t->data, t->view_src->data, t->view_offs,
                        (const void *) ((const char *) t->view_src->data + t->view_offs));
                GGML_ABORT("idx-check: stale view");
            }
        }
        const ggml_tensor * idx = nullptr;
        const ggml_tensor * tab = nullptr;
        if (t->op == GGML_OP_SET_ROWS) { idx = t->src[1]; tab = t->src[2]; }   // set_rows: src[0] the rows, src[1] the indices, src[2] the destination
        if (t->op == GGML_OP_GET_ROWS) { idx = t->src[1]; tab = t->src[0]; }
        if (!idx || !tab || !(idx->flags & GGML_TENSOR_FLAG_INPUT) || !idx->buffer || !idx->data || !ggml_is_contiguous(idx) ||
                (idx->type != GGML_TYPE_I32 && idx->type != GGML_TYPE_I64)) {
            continue;
        }
        const int64_t n = ggml_nelements(idx);
        if (n == 0) {
            continue;
        }
        buf.resize(ggml_nbytes(idx));
        ggml_backend_tensor_get(idx, buf.data(), 0, buf.size());
        int64_t mn = INT64_MAX, mx = INT64_MIN;
        for (int64_t k = 0; k < n; ++k) {
            const int64_t v = idx->type == GGML_TYPE_I32 ? (int64_t) ((const int32_t *) buf.data())[k] : ((const int64_t *) buf.data())[k];
            mn = std::min(mn, v);
            mx = std::max(mx, v);
        }
        n_idx++;
        if (mn < 0 || mx >= tab->ne[1]) {
            LLAMA_LOG_ERROR("idx-check: %s graph %lld: node %d '%s' (%s): index input '%s' holds [%lld, %lld] (%lld values), but '%s' has %lld rows (data %p, row stride %zu B, %s): "
                    "the out-of-range rows lie in its neighbour's memory\n",
                    who, (long long) n_graph, i, t->name, ggml_op_name(t->op), idx->name, (long long) mn, (long long) mx, (long long) n, tab->name, (long long) tab->ne[1],
                    tab->data, tab->nb[1], tab->buffer ? ggml_backend_buffer_name(tab->buffer) : "no buffer");
            GGML_ABORT("idx-check: row index outside its tensor");
        }
    }
    if (n_graph < 4 || n_graph % 256 == 0) {
        LLAMA_LOG_WARN("idx-check: %s graph %lld: %lld index inputs inside their tensors, %lld views at their sources\n", who, (long long) n_graph, (long long) n_idx, (long long) n_view);
    }
}

// fork: --moe dynhot keys (the key of a request's hot map is the activations at the prompt's last token, "literally on prefill end", before
// the logits: every token before it is mixed in, nothing of the template; "pool all last token layers activations"). The pass that ends a prompt copies its
// last token's router input (the source of ffn_gate_inp) of every MoE layer and its final hidden state (result_norm, what the logits are made from) into
// small outputs (dynkey-0.., dynkey-final); after the pass they are fetched, and the next call hands them to the MoE cache (llama_moe_topic_act_fork).
// Other graphs stay as they were: an eval callback would turn the scheduler's prefetch off.
bool llama_moe_topic_key_wanted_fork(void);
int  llama_moe_topic_key_rows_fork(void);
bool llama_moe_topic_pp_ids_wanted_fork(void);
void llama_moe_topic_pp_ids_fork(int il, const int32_t * ids, int64_t k, int64_t n);
void llama_moe_topic_act_fork(const float * const * rows, int n_rows, int64_t n_embd);
namespace {
struct dynkey_state {
    std::vector<std::vector<float>> rows;   // the MoE layers' router inputs in layer order, then the final hidden state (empty: not in the graph)
    bool pending = false;                   // fetched after a prompt's last pass, not handed over yet
} g_dynkey;

// t's last row (a 2-D float tensor) copied out as an output named name
bool dynkey_out(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * t, const char * name) {
    if (t == nullptr || t->type != GGML_TYPE_F32 || t->ne[1] < 1 || t->ne[2] != 1 || t->ne[3] != 1 || t->nb[0] != sizeof(float)) { return false; }
    ggml_tensor * out = ggml_cont(ctx, ggml_view_1d(ctx, t, t->ne[0], (size_t) (t->ne[1] - 1) * t->nb[1]));
    ggml_set_name(out, name);
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    return true;
}

// the copies of a prompt's last pass: the router input of every MoE layer found in the graph, and the final hidden state
void dynkey_add(ggml_context * ctx, ggml_cgraph * gf, int n_layer) {
    std::vector<std::pair<int, ggml_tensor *>> rin;   // per MoE layer (once each): its router's input
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        int il = -1, end = 0;
        if (t->op != GGML_OP_MUL_MAT || t->src[0] == nullptr || sscanf(t->src[0]->name, "blk.%d.ffn_gate_inp.weight%n", &il, &end) != 1 || end == 0 || il < 0 || il >= n_layer) {
            continue;
        }
        bool seen = false;
        for (const auto & r : rin) { seen = seen || r.first == il; }
        if (!seen) { rin.emplace_back(il, t->src[1]); }
    }
    std::sort(rin.begin(), rin.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
    const int max_rows = llama_moe_topic_key_rows_fork();   // 0: every MoE layer's and the final state; the hot-MoE tree: the first MoE layer's only (every decode step)
    int n = 0;
    for (const auto & r : rin) {
        if (max_rows > 0 && n >= max_rows) { break; }
        char name[32];
        snprintf(name, sizeof(name), "dynkey-%d", n);
        n += dynkey_out(ctx, gf, r.second, name);
    }
    if (max_rows == 0) { dynkey_out(ctx, gf, ggml_graph_get_tensor(gf, "result_norm"), "dynkey-final"); }
}

// after the pass: the copies into host rows, queued on their backends (the next call synchronizes before it hands them over)
void dynkey_fetch(ggml_backend_sched_t sched, ggml_cgraph * gf) {
    std::vector<ggml_tensor *> rows;
    ggml_tensor * fin = nullptr;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        if (strncmp(t->name, "dynkey-", 7) != 0) { continue; }
        if (strcmp(t->name + 7, "final") == 0) { fin = t; continue; }
        const int k = atoi(t->name + 7);
        if (k >= (int) rows.size()) { rows.resize(k + 1, nullptr); }
        rows[k] = t;
    }
    rows.push_back(fin);
    g_dynkey.rows.resize(rows.size());
    bool any = false;
    for (size_t k = 0; k < rows.size(); ++k) {
        g_dynkey.rows[k].clear();
        if (rows[k] == nullptr) { continue; }
        g_dynkey.rows[k].resize((size_t) rows[k]->ne[0]);
        ggml_backend_tensor_get_async(ggml_backend_sched_get_tensor_backend(sched, rows[k]), rows[k], g_dynkey.rows[k].data(), 0, ggml_nbytes(rows[k]));
        any = true;
    }
    g_dynkey.pending = any;
}
}  // namespace


// --moe tokheat=DIR: a heat map per token id. Every pass adds, for each prompt/answer token and each MoE layer, one count per picked expert.
// Counters only go up; a dump adds to the files already on disk. DIR/<model>/<token id in hex, at least 4 digits>/heatmap.js holds one line per layer:
// layer3=[0,0,12,...];  (one count per expert). Dumped when the context is freed.
namespace {
struct tokheat_t {
    std::unordered_map<uint64_t, std::unordered_map<uint32_t, uint32_t>> c;   // token key (1-3 ids, see tokheat_key) -> (layer << 16 | expert) -> count
    int32_t h1 = -1, h2 = -1;   // the two tokens before the next one (one sequence: reset when a pass starts at position 0)
    std::mutex mu;
    int n_expert = 0, n_layer = 0;
    // --moe tokheat-trace=1: per request the token ids, every layer's picks (16 per token, -1 padded) and expert inputs (f16), the layout of --moe acts
    std::vector<int32_t> tr_tok;
    std::map<int, std::vector<int16_t>> tr_ids;
    std::map<int, std::vector<uint16_t>> tr_x;
    int tr_embd = 0, tr_seq = 0;
    bool trace = false;
    std::string dir;
};
tokheat_t g_tokheat;

// key = the last 1, 2 or 3 tokens, 21 bits each ((id + 1), 0 = absent), current token lowest
uint64_t tokheat_key(int32_t a, int32_t b, int32_t c) {
    return ((uint64_t) (a + 1) << 42) | ((uint64_t) (b + 1) << 21) | (uint64_t) (c + 1);
}

// rows 0..n-1 of `row` bytes each at r*nb[1] stay inside the tensor; a node that does not (a view of another shape) is skipped and named once
bool tokheat_rows_fit(const ggml_tensor * t, int64_t n, size_t row) {
    if (n <= 0 || (size_t) (n - 1)*t->nb[1] + row <= ggml_nbytes(t)) { return true; }
    static std::atomic<int> warned { 0 };
    if (warned++ < 4) {
        LLAMA_LOG_WARN("tokheat: %s skipped: %lld rows of %zu B at stride %zu pass its %zu B (ne %lld %lld %lld %lld, nb %zu %zu %zu %zu)\n", t->name, (long long) n, row,
                (size_t) t->nb[1], ggml_nbytes(t), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], t->nb[0], t->nb[1], t->nb[2], t->nb[3]);
    }
    return false;
}

void tokheat_collect(ggml_cgraph * gf, const llama_ubatch & ub, int n_expert) {
    if (ub.token == nullptr) { return; }
    std::vector<int32_t> ids;
    std::lock_guard<std::mutex> lk(g_tokheat.mu);
    const bool fresh = ub.pos && ub.pos[0] == 0;
    const int32_t h1s = fresh ? -1 : g_tokheat.h1, h2s = fresh ? -1 : g_tokheat.h2;
    const int64_t nt = ub.n_tokens;
    if (g_tokheat.trace) { g_tokheat.tr_tok.insert(g_tokheat.tr_tok.end(), ub.token, ub.token + nt); }
    g_tokheat.h1 = nt >= 1 ? ub.token[nt - 1] : h1s;
    g_tokheat.h2 = nt >= 2 ? ub.token[nt - 2] : (nt == 1 ? h1s : h2s);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        int il = -1;
        if (g_tokheat.trace && sscanf(t->name, "moe_in-%d", &il) == 1 && t->type == GGML_TYPE_F32 && t->buffer != nullptr) {
            std::vector<float> row(t->ne[0]); std::vector<uint16_t> h(t->ne[0]);
            if (!tokheat_rows_fit(t, std::min<int64_t>(t->ne[1], ub.n_tokens), row.size()*sizeof(float))) { continue; }
            auto & dst = g_tokheat.tr_x[il];
            for (int64_t r = 0; r < std::min<int64_t>(t->ne[1], ub.n_tokens); ++r) {
                ggml_backend_tensor_get(t, row.data(), (size_t) r*t->nb[1], row.size()*sizeof(float));
                ggml_fp32_to_fp16_row(row.data(), (ggml_fp16_t *) h.data(), (int64_t) row.size());
                dst.insert(dst.end(), h.begin(), h.end());
            }
            g_tokheat.tr_embd = (int) t->ne[0];
            continue;
        }
        if (sscanf(t->name, "ffn_moe_topk-%d", &il) != 1 || il < 0 || t->type != GGML_TYPE_I32 || t->buffer == nullptr) { continue; }
        const int64_t k = t->ne[0], n = std::min<int64_t>(t->ne[1], ub.n_tokens);
        if (!tokheat_rows_fit(t, n, (size_t) k*sizeof(int32_t))) { continue; }
        ids.resize((size_t) (k*n));
        for (int64_t r = 0; r < n; ++r) {   // rows may be strided (a view of the top-k)
            ggml_backend_tensor_get(t, ids.data() + r*k, (size_t) r*t->nb[1], (size_t) k*sizeof(int32_t));
        }
        int32_t h1 = h1s, h2 = h2s;   // every layer walks the same tokens from the same history
        for (int64_t r = 0; r < n; ++r) {
            const int32_t tk = ub.token[r];
            uint64_t keys[3] = { tokheat_key(-1, -1, tk), h1 >= 0 ? tokheat_key(-1, h1, tk) : 0, h1 >= 0 && h2 >= 0 ? tokheat_key(h2, h1, tk) : 0 };
            for (uint64_t key : keys) {
                if (key == 0) { continue; }
                auto & m = g_tokheat.c[key];
                for (int64_t j = 0; j < k; ++j) {
                    if (ids[r*k + j] >= 0 && ids[r*k + j] < n_expert) { ++m[(uint32_t) il << 16 | (uint32_t) ids[r*k + j]]; }
                }
            }
            h2 = h1; h1 = tk;
        }
        if (g_tokheat.trace) {
            auto & di = g_tokheat.tr_ids[il];
            for (int64_t r = 0; r < n; ++r) { for (int64_t j = 0; j < 16; ++j) { di.push_back(j < k ? (int16_t) ids[r*k + j] : (int16_t) -1); } }
        }
        g_tokheat.n_layer = std::max(g_tokheat.n_layer, il + 1);
    }
}

void tokheat_dump_trace() {
    if (!g_tokheat.trace || g_tokheat.tr_tok.empty()) { return; }
    const std::filesystem::path d = std::filesystem::path(g_tokheat.dir) / "trace";
    std::error_code ec; std::filesystem::create_directories(d, ec);
    int seq = 0; while (std::filesystem::exists(d / (std::to_string(seq) + ".json"))) { ++seq; }
    const std::string stem = (d / std::to_string(seq)).string();
    FILE * fj = fopen((stem + ".json").c_str(), "w"), * fx = fopen((stem + ".f16").c_str(), "wb"), * fi = fopen((stem + ".ids").c_str(), "wb"), * ft = fopen((stem + ".tok").c_str(), "wb");
    if (fj && fx && fi && ft) {
        fprintf(fj, "{\"n_embd\": %d, \"layers\": [", g_tokheat.tr_embd);
        bool first = true;
        for (auto & [il, ids] : g_tokheat.tr_ids) {
            auto itx = g_tokheat.tr_x.find(il);   // the expert inputs can have more rows than the picks (a one-token pass the top-k node was not named in)
            fprintf(fj, "%s[%d, %zu, %zu]", first ? "" : ", ", il, ids.size() / 16, itx != g_tokheat.tr_x.end() && g_tokheat.tr_embd > 0 ? itx->second.size() / (size_t) g_tokheat.tr_embd : (size_t) 0); first = false;
            fwrite(ids.data(), sizeof(int16_t), ids.size(), fi);
            auto it = g_tokheat.tr_x.find(il);
            if (it != g_tokheat.tr_x.end()) { fwrite(it->second.data(), sizeof(uint16_t), it->second.size(), fx); }
        }
        fprintf(fj, "]}\n");
        fwrite(g_tokheat.tr_tok.data(), sizeof(int32_t), g_tokheat.tr_tok.size(), ft);
    }
    for (FILE * f : { fj, fx, fi, ft }) { if (f) { fclose(f); } }
    g_tokheat.tr_tok.clear(); g_tokheat.tr_ids.clear(); g_tokheat.tr_x.clear();
}

void tokheat_dump() {
    std::lock_guard<std::mutex> lk(g_tokheat.mu);
    tokheat_dump_trace();
    if (g_tokheat.c.empty() || g_tokheat.dir.empty()) { return; }
    for (auto & [key, m] : g_tokheat.c) {
        // dir/<a>/<b>/<c>: the picks of token c after b after a (a, b absent for the plain token map)
        std::filesystem::path d = g_tokheat.dir;
        for (int sh = 42; sh >= 0; sh -= 21) {
            const uint32_t v = (uint32_t) ((key >> sh) & 0x1fffff);
            if (v == 0) { continue; }
            char hex[16]; snprintf(hex, sizeof hex, "%04x", (unsigned) (v - 1)); d /= hex;
        }
        std::error_code ec; std::filesystem::create_directories(d, ec);
        const std::string f = (d / "heatmap.js").string();
        std::vector<std::vector<uint32_t>> rows(g_tokheat.n_layer, std::vector<uint32_t>(g_tokheat.n_expert, 0));
        if (FILE * in = fopen(f.c_str(), "r")) {   // add to what earlier runs stored
            std::vector<char> buf(1 << 16); char * line = buf.data();   // fgets, not getline: Windows has no getline; a row is n_expert numbers, far below 64 KiB
            while (fgets(line, (int) buf.size(), in)) {
                int il = -1, pos = 0;
                if (sscanf(line, "layer%d=[%n", &il, &pos) < 1 || il < 0 || il >= (int) rows.size()) { continue; }
                const char * p = line + pos;
                for (int e = 0; e < g_tokheat.n_expert && *p && *p != ']'; ++e) { rows[il][e] += (uint32_t) strtoul(p, (char **) &p, 10); if (*p == ',') { ++p; } }
            }
            fclose(in);
        }
        for (auto & [ekey, n] : m) { if ((int) (ekey >> 16) < (int) rows.size()) { rows[ekey >> 16][ekey & 0xffff] += n; } }
        if (FILE * out = fopen(f.c_str(), "w")) {
            for (size_t il = 0; il < rows.size(); ++il) {
                fprintf(out, "layer%zu=[", il);
                for (size_t e = 0; e < rows[il].size(); ++e) { fprintf(out, e ? ",%u" : "%u", rows[il][e]); }
                fprintf(out, "];\n");
            }
            fclose(out);
        }
    }
    g_tokheat.c.clear();
}
}   // namespace

// the server calls it when a request ends (llama_moe_request_end_fork)
void llama_tokheat_dump_fork(void) { tokheat_dump(); }

extern "C" { void ggml_backend_tensor_set_batch_begin_fork(void); void ggml_backend_tensor_set_batch_end_fork(void); }   // ggml-backend.cpp (fork, declared here: no header edit)
// dev: LLAMA_STEP_TIME=1 also names pieces inside those sections (us a call, same line every 256 calls)
static const char * const g_st_pn[8] = { "memory apply", "kv tail", "graph params", "split decide", "reuse check", "pool lend", "", "" };
static int64_t g_st_pu[8] = {0};
struct st_piece {
    int k; int64_t t0;
    explicit st_piece(int k) : k(k), t0(on() ? ggml_time_us() : 0) {}
    static bool on() { static const bool v = getenv("LLAMA_STEP_TIME") != nullptr; return v; }
    ~st_piece() { if (t0) { g_st_pu[k] += ggml_time_us() - t0; } }
};
void     llama_kv_decode_pad_set_fork(uint32_t pad);   // llama-kv-cache.cpp (declared here, no header edit)
uint32_t llama_kv_decode_pad_get_fork(void);
// What one more cell costs a one-token pass of this model (us): each attention shape's probe slope (one layer, f16 or q8_0 as the cache is) times that shape's
// layers that read every cell (a sliding window's read stays at its window, a recurrent layer reads none). known: a value, so 0 is a cost of zero.
static double decode_cell_us(const llama_model & model, ggml_type type_k, bool & known) {
    bool llama_dsplit_att_kv_fork(std::vector<kvx_att_pts> & pts, std::vector<int> & of);   // llama-dsplit-fork.cpp (no header edit)
    known = false;
    double cell_us = 0.0;
    std::vector<kvx_att_pts> pts;   // one probe per distinct attention shape, of: each layer's shape (-1: recurrent)
    std::vector<int> of;
    bool ok = llama_dsplit_att_kv_fork(pts, of);
    if (pts.size() == 1) { of.assign(model.hparams.n_layer(), 0); for (uint32_t i = 0; i < model.hparams.n_layer(); ++i) { if (model.hparams.is_recr(i)) { of[i] = -1; } } }   // one shape: every attention layer of this model
    ok = ok && of.size() == model.hparams.n_layer();
    for (size_t s = 0; s < pts.size() && ok; ++s) {
        const kvx_att_pts & att = pts[s];
        ok = att.n >= 2 && att.C[att.n - 1] > att.C[0];
        if (!ok) { break; }
        const int ty = type_k == GGML_TYPE_Q8_0 ? 1 : 0;
        const double per_layer = (att.dec[ty][att.n - 1] - att.dec[ty][0]) / (att.C[att.n - 1] - att.C[0]);
        int n_full = 0;
        for (uint32_t il = 0; il < model.hparams.n_layer(); ++il) { n_full += of[il] == (int) s && !model.hparams.is_swa(il) ? 1 : 0; }
        cell_us += std::max(0.0, per_layer) * n_full;
    }
    if (!ok) { cell_us = 0.0; }
    // --moe pad-cell-any=0 (default 1): as before, a model without that probe (MLA layout: f16 only, no q8_0 to compare) had no cell cost and the 0 was
    // read as "unknown": the rule by rebuild share alone, which shrinks the pad when the token is slow (GLM 5.3 Flash: 226.1 ms a rebuild,
    // 282.32 ms a token, 1024 to 256). Now such a model's one-token attention read is timed at load (llama_dsplit_att_cell_us_fork) and a value of 0
    // (no layer reads every cell) is a known cost. Below 0: no value (no card probe, no buffer, no kernel for the shape, no rising time): as before.
    const bool pad_cell_any = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("pad-cell-any"); return !(e && atoi(e) == 0); });
    if (!(cell_us > 0.0) && pad_cell_any) {
        double llama_dsplit_att_cell_us_fork(const llama_model & model);   // llama-dsplit-fork.cpp (no header edit)
        const double c = llama_dsplit_att_cell_us_fork(model);
        if (c >= 0.0) { cell_us = c; known = true; }
    }
    return cell_us;
}
// The pad of the answer's reads, decided before the first request (llama_kv_decode_pad_start_fork, llama-kvpad-fork.h). us: the times of answer tokens the
// server's warm-up decoded one by one so far (common_warmup_decode_fork); returns how many it wants, 0 when the pad is set. --moe pad-at-start=0: in request 1
static bool g_pad_at_start = false;
LLAMA_API int llama_kv_pad_start_fork(const llama_context * ctx, const double * us, int n) {
    const char * off = getenv("LLAMA_KV_DECODE_PAD"), * o = llama_moe_get_opt("pad-at-start");
    if ((off && atoi(off) == 0) || (o && atoi(o) == 0) || ctx->get_cparams().ctx_other) { return 0; }
    bool known = false;
    uint32_t pad = 0;
    const double cell_us = decode_cell_us(ctx->get_model(), g_target_type_k, known);
    const int want = llama_kv_decode_pad_start_fork(us, n, cell_us, known, pad);
    if (want > n) { return want; }
    g_pad_at_start = true;
    llama_kv_decode_pad_set_fork(pad);
    LLAMA_LOG_WARN("%s: answer passes read the cells in use rounded up to %u (%d tokens timed: the first with its graph %.1f ms, the last %.2f ms; a cell %.3f us%s)\n",
            __func__, pad, n, n > 0 ? us[0] / 1e3 : 0.0, n > 0 ? us[n - 1] / 1e3 : 0.0, cell_us, known || cell_us > 0.0 ? "" : ", no value");
    return 0;
}
static int64_t g_lm_sync_us[3] = {};   // layer-major: of marks 1-2, the time the dsplit synchronizes waited for the previous graph (the GPU's work, not host overhead)
static std::atomic<int64_t> g_graph_built_us{0};
LLAMA_API int64_t llama_graph_built_us_fork();
int64_t llama_graph_built_us_fork() { return g_graph_built_us.load(std::memory_order_relaxed); }
static int64_t g_lm_prep_us[3] = {}, g_lm_ub_n[3] = {}, g_lm_step_us[3][7] = {}, g_lm_bld_us[3] = {};   // + build_graph, alloc_graph, allocs (all phases)   // layer-major: process_ubatch time before the compute, and graphs, per half (said at the call's head)
static int64_t g_st_m[8] = {0}, g_st_ms[8] = {0};   // dev: marks inside process_ubatch (entry, after apply+tail, graph decided, reuse/build done, inputs set, freeze/verify done)
llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    llama_kv_cache_set_mask_threads_fork(ubatch.n_tokens > 1 ? (int) cparams.n_threads_batch : (int) cparams.n_threads);   // the mask fill follows the compute threads
    g_st_m[0] = ggml_time_us();
    bool applied = true;
    if (mctx) { st_piece sp(0); applied = mctx->apply(); }
    if (!applied) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }
    // fork: the rows this pass gathers from lazy row tables (PLE, Engram) are read on the row reader from here, beside the graph build, the KV moves and the copy
    // fill (llama-rowread-fork.cpp); the cells hold this ubatch now, so the hashes see its tokens' predecessors
    if (mctx && ubatch.token && ubatch.n_tokens > 1) { llama_rowread_ahead_ubatch_fork((int) model.arch, model, mctx, ubatch); }
    if (!cparams.ctx_other) {
        g_row_cand_ok = mctx && ubatch.token && !ubatch.is_mixed() && ubatch.n_tokens == 1 && ubatch.n_seq_id[0] == 1;
        if (g_row_cand_ok) { g_row_cand_pos = ubatch.pos[0]; g_row_cand_seq = ubatch.seq_id[0][0]; }
    }

    // fork: --moe kv-tail: the KV zone of each card grows (cells past half of it) and makes room for the lend a graph of this size needed before, BEFORE the graph
    // is built: a graph never points at rows that move (a move changes the reuse epoch below)
    if (cparams.moe_cache) {
        st_piece sp(1);
        llama_moe_cache_kv_tail_prepare_fork(sched.get(), (int32_t) ubatch.n_tokens);
        // a card whose pool cannot hold the KV zone at all (no gap between the zero blocks takes the fixed part and a cell): the graph would point at records that were never
        // attached (the allocator then aborted: 'cache_kv_record already has a buffer', OLMoE with 0.47 GiB VRAM left). The request fails with the reason instead.
        extern const char * llama_moe_cache_kv_tail_unplaced_fork(int32_t n_tokens);
        if (const char * why = llama_moe_cache_kv_tail_unplaced_fork((int32_t) ubatch.n_tokens)) {
            LLAMA_LOG_ERROR("%s: %s\n", __func__, why);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }
    }

    // fork: a draft context takes the scheduler and graph of this call's shape (draft_park above)
    draft_park_slot * dslot = nullptr;
    tgt_park_slot * tslot = nullptr;   // fork: the target's slot of this call's size (target park below)
    if (cparams.ctx_other && !cparams.moe_cache && draft_park_on()) {
        uint32_t small = 0;
        {
            std::lock_guard<std::mutex> lk(g_draft_shape_mtx);
            if (auto it = g_draft_shape.find(&model); it != g_draft_shape.end()) { small = it->second.first; }
        }
        const int o   = n_outputs > 0;
        const int key = (ubatch.n_tokens <= small ? (int) ubatch.n_tokens : 0) * 2 + o;
        auto & p = g_draft_park[this];
        if (p.cur < 0) {   // the first call: the context's own scheduler and graph become this shape's
            auto & s = p.slots[key];
            s.res = std::make_unique<llm_graph_result>(gf_res_prev[o]->get_max_nodes());   // the slot's spare while it is the current one
            p.cur = key; p.cur_o = o;
        }
        if (p.cur != key) {
            // the draft area moved or changed size since this scheduler last ran (grown for a long catch-up, shrunk when the answer started): a new one
            std::vector<std::tuple<ggml_backend_buffer_t, size_t, size_t>> place(backends.size(), { nullptr, 0, 0 });
            for (size_t bi = 0; bi < backends.size(); ++bi) {
                ggml_backend_dev_t dev = ggml_backend_get_device(backends[bi].get());
                ggml_backend_buffer_t buf = nullptr;
                const size_t c = ggml_backend_dev_is_gpu(dev) ? llama_moe_cache_draft_area_fork(dev, 0, &buf) : 0;
                const size_t f = pool_front_fork(dev);
                place[bi] = { buf, f, c > f && buf ? c - f : 0 };
            }
            if (p.cur >= 0) {   // park the current one: its graph and scheduler go to its slot, the slot's spare comes back
                auto & s = p.slots[p.cur];
                std::swap(gf_res_prev[p.cur_o], s.res);
                std::swap(sched, s.sched);
                s.active = gf_res_prev_active != nullptr && gf_res_prev_active == s.res.get();
                s.place  = place;   // the current scheduler sits where the area is now (a grow or a shrink placed it there)
            }
            auto & s = p.slots[key];
            if (!s.res) { s.res = std::make_unique<llm_graph_result>(gf_res_prev[o]->get_max_nodes()); }
            bool active = s.active;
            std::swap(gf_res_prev[o], s.res);
            std::swap(sched, s.sched);
            if (gf_res_prev[o]->get_max_nodes() != (int64_t) sched_params_cur.max_nodes) { gf_res_prev[o]->set_max_nodes(sched_params_cur.max_nodes); active = false; }
            if (sched && s.place != place) { sched.reset(); }
            if (!sched) {   // a shape seen first: a scheduler of its own, placed in the draft's area as a new one is (apply_moe_alias)
                sched.reset(sched_land_fork(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), sched_params_cur.max_nodes,
                                                   sched_params_cur.parallel, sched_params_cur.op_offload)));
                ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
                ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);
                apply_moe_alias();
                active = false;
            }
            s.place = place;
            gf_res_prev_active = active ? gf_res_prev[o].get() : nullptr;
            p.cur = key; p.cur_o = o;
        }
        dslot = &p.slots[key];
    }
    // the park starts at the first verify call (several output rows in a call the bell runs: a draft's tokens checked); before it every call runs on the
    // context's own scheduler as without the park. Prompt passes and single-token decode of a context with no draft built a scheduler per shape, again
    // after every drop: ~0.5 s each, q35 prompt 4599 against 8123 t/s, GLM 5.3 two cards 878 against 1021 (bug-log 24 and 32, bisect: 9f8c6df10)
    const bool park_started = [&] { auto it = g_tgt_park.find(this); return it != g_tgt_park.end() && it->second.cur >= 0; }();
    // spec-on: the server holds a speculative decoder (set after common_speculative_init, a fact of this start; llama-park-fork.h, tests/test-park-fork.cpp)
    // draft-req: this request drafts (set at its start; unset: every request of a server with a decoder does)
    const bool spec_on = [] { const char * o = llama_moe_get_opt("spec-on"); return o && atoi(o) > 0; }() &&
                         [] { const char * o = llama_moe_get_opt("draft-req"); return !o || atoi(o) > 0; }();
    const bool park_run = tgt_park_runs(park_started, spec_on, (int32_t) ubatch.n_tokens, (int32_t) n_outputs, llama_bell_run_tok_fork(this));
    if (cparams.moe_cache && !cparams.ctx_other && cparams.moe_cache_started && !moe_alias_bufs.empty() && llama_moe_cache_tgt_park_fork() && park_run && !matrix_split_on_fork(this)) {   // the parts keep their graphs by themselves
        static bool said = false;
        if (!park_started && !said) { said = true; LLAMA_LOG_WARN("%s: target park starts: a verify call of %d tokens (%d output rows); calls before it ran on the context's own scheduler\n", __func__, (int) ubatch.n_tokens, (int) n_outputs); }
        const int o   = n_outputs > 0;
        const int key = tgt_park_key((int) ubatch.n_tokens, llama_bell_run_tok_fork(this), o, rs_plain_step_fork(mctx));
        auto & p = g_tgt_park[this];
        if (p.cur < 0) {   // the first call: the context's own scheduler and graph become the prompt passes' (key 0: a call above the bell's sizes, no logits; all a call's passes but its last)
            // It is the one reserved for the largest pass (sched_reserve); a prompt pass on a scheduler the park built grew its buffers at every pass and
            // drained the cards each time (ggml_backend_sched_alloc_graph): request 2 of Qwen4 16k with drafts ran its passes one card at a time, 3700
            // against 8100 prompt t/s (two cards). The verify call that starts the park gets a scheduler of its own below
            const int k_prompt = 0;
            p.slots[k_prompt].res = std::make_unique<llm_graph_result>(gf_res_prev[0]->get_max_nodes());
            p.cur = k_prompt; p.cur_o = 0;
        }
        if (p.cur != key) {
            {   // park the current one: its graph, scheduler and cache state go to its slot, the slot's spare comes back
                auto & s = p.slots[p.cur];
                s.active = gf_res_prev_active != nullptr && gf_res_prev_active == gf_res_prev[p.cur_o].get();
                std::swap(gf_res_prev[p.cur_o], s.res);
                std::swap(sched, s.sched);
                if (!s.st) { s.st = llama_moe_cache_tgt_state_new_fork(); }
                llama_moe_cache_tgt_state_swap_fork(s.st);
            }
            auto & s = p.slots[key];
            if (!s.res) { s.res = std::make_unique<llm_graph_result>(gf_res_prev[o]->get_max_nodes()); }
            bool active = s.active;
            std::swap(gf_res_prev[o], s.res);
            std::swap(sched, s.sched);
            if (s.st) { llama_moe_cache_tgt_state_swap_fork(s.st); }   // its graph's host chains and epochs back in force (the globals' empty set goes to the slot)
            if (gf_res_prev[o]->get_max_nodes() != (int64_t) sched_params_cur.max_nodes) { gf_res_prev[o]->set_max_nodes(sched_params_cur.max_nodes); active = false; }
            if (!sched) {   // a size seen first (or dropped): a scheduler of its own, placed in the pool as the context's (apply_moe_alias)
                const int64_t t_sn = ggml_time_us();
                sched.reset(sched_land_fork(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), sched_params_cur.max_nodes,
                                                   sched_params_cur.parallel, sched_params_cur.op_offload)));
                ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
                ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);
                g_alias_keep_off = true; apply_moe_alias(); g_alias_keep_off = false;
                active = false;
                llama_moe_cache_park_count_fork(key % TGT_PARK_PLAIN, ggml_time_us() - t_sn);   // hot path counter: schedulers the park built this request (log letter h)
            } else if (s.stale) {   // kept over a soft drop (tgt_park_drop): its graph is gone, its place may have moved
                ggml_backend_sched_reset(sched.get());
                g_alias_keep_off = true; apply_moe_alias(); g_alias_keep_off = false;
                active = false;
            }
            s.stale = false;
            gf_res_prev_active = active ? gf_res_prev[o].get() : nullptr;
            p.cur = key; p.cur_o = o;
        }
        tslot = &p.slots[key];
    }
    if (matrix_split_on_fork(this)) {   // fork: a cut graph is kept for every shape of a pass
        bool llama_mtp_fold_on_fork(const llama_model *);
        bool llama_mtp_fold_req_fork();
        int  llama_lm_window_key_fork();
        const int64_t fold = llama_mtp_fold_on_fork(&model) ? (int64_t) llama_mtp_fold_req_fork() : -1;
        matrix_split_pick_fork(this, n_outputs > 0, { (int64_t) ubatch.n_tokens, (int64_t) llama_lm_window_key_fork(), fold }, gf_res_prev[n_outputs > 0], gf_res_prev_active, std::max(1u, ubatch.n_seqs_unq));
    }
g_st_m[1] = ggml_time_us();     auto * res = get_gf_res_prev();
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = [&] { st_piece sp(2); return graph_params(res, ubatch, mctx, gtype); }();

    // fork: the pass before this one was a split pass: its card times are complete now (waited for), one balance step for it (llama-dsplit-fork.cpp)
    int llama_lm_phase_fork();
    const auto lm_sync = [&] { const int64_t t = ggml_time_us(); ggml_backend_sched_synchronize(sched.get()); const int ph = llama_lm_phase_fork(); if (ph >= 0 && ph < 3) { g_lm_sync_us[ph] += ggml_time_us() - t; } };
    const bool split_pass = g_decode_pass && g_decode_depth <= 1;   // a nested draft call is no pass of the target's split
    if (!fork_resident && split_pass && ubatch.n_tokens > 1 && llama_dsplit_prev_split_fork()) {
        lm_sync();
        llama_dsplit_pass_done_fork();
    }
    // fork: every prompt pass is timed for the split factors (llama-dsplit-fork.cpp, dsf): the pass decided last ends at this synchronize, one card or split.
    // Under the micro-batch pipeline a pass is no sample and gets no synchronize: it waited for the pass before on every card, so the cards never overlapped
    // (Qwen3.6 12k, two cards, --moe pipe-stock=1: passes of 2304 tokens at one card's 6.9k t/s against the stock split's 11.8k)
    if (!fork_resident && split_pass && ubatch.n_tokens > 1 && llama_dsplit_pass_open_fork()) {
        if (cparams.pipeline_parallel && !g_pipe_sync_call) {
            llama_dsplit_pass_abandon_fork();
        } else {
            lm_sync();
            llama_dsplit_pass_end_fork();
        }
    }
    if (!fork_resident && g_decode_depth <= 1) { llama_dsplit_note_pass_fork(g_decode_pass && ubatch.n_tokens > 1 && ubatch.pos ? (int64_t) ubatch.pos[0] : -1); }   // a decode call of a few tokens (a draft window's verify) is no pass of the split
    // fork: --moe dense-split: the configuration of this pass (one card or split over the cards), chosen before the graph is built; a changed choice rebuilds
    { void llama_moe_cache_lend_ahead_fork(bool); llama_moe_cache_lend_ahead_fork(cparams.pipeline_parallel && !cparams.ctx_other); }   // llama-moecache-fork.cpp (no header edit)
    { void llama_dsplit_ctx_set_fork(uint32_t, size_t); llama_dsplit_ctx_set_fork(llama_dsplit_rs_seq_fork(cparams.n_rs_seq, cparams.rs_replay, llm_arch_ranges_replay_fork(model.arch), model.arch == LLM_ARCH_DEEPSEEK4 || model.arch == LLM_ARCH_DEEPSEEK41 || model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP), loras ? loras->size() : 0); }   // qwen4exp runs the replay layout in ranges   // the split is weighed only for a context that can take ranges
    const bool ds_changed = [&] { st_piece sp(3); return !fork_resident && (g_decode_depth <= 1 && llama_dsplit_decide_fork(model, ubatch.n_tokens)); }();   // the per-pass split decision (and its log line) is part of what the exit skips
    // fork: the share controller of the expert split (llama-graph.cpp) moves the cards' expert counts from the measurement of an earlier pass; a changed count
    // needs a new graph
    const bool ctl_changed = ubatch.n_tokens >= 32 && llama_split_ctl_poll_fork((int64_t) model.hparams.n_expert, (int64_t) model.hparams.n_embd);
    const int64_t t_graph0 = ggml_time_us(); g_st_m[2] = ggml_time_us();
    const int64_t bld0[3] = { g_lm_bld_us[0], g_lm_bld_us[1], g_lm_bld_us[2] };   // this pass's build_graph us, alloc_graph us, attempts (the step line below)
    bool graph_rebuilt = false;
    int llama_lm_window_key_fork();
    static int lm_key_built = INT32_MIN;   // fork (layer-major): a graph of another layer window is no reuse
    // fork: a draft graph that reads the target's features from the target's pass graph (layer_inp_graph_rows_fork) holds those graph tensors: a new
    // target graph is no reuse
    // (a rebuilt target graph may put its tensors at the same addresses: the target's graph builds are counted)
    static uint64_t lip_target_gen = 0;
    const ggml_tensor * lip = ubatch.embd_row && cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    const bool lip_read = lip && lip->buffer == nullptr && lip->src[0] != nullptr;
    static std::map<const llama_context *, uint64_t> lip_built;
    static std::map<const llama_context *, std::pair<const ggml_tensor *, uint64_t>> lip_set_built;   // the leaf set the draft graph reads
    const int lm_key = llama_lm_window_key_fork();
    bool llama_mtp_fold_on_fork(const llama_model *);
    bool llama_mtp_fold_req_fork();   // src/models/qwen4exp.cpp: the request drafts, so the folded MTP layer is in the graph
    // per context: the target and its draft context build their graphs in turn, and only a model with the MTP layer folds it (Qwen3.8 MTP: the shared
    // value differed between the two, so every call built its graph again: 1 graph reused a request, 65 against 86 o/s)
    static std::map<const llama_context *, int> fold_req_built;
    const int fold_req = llama_mtp_fold_on_fork(&model) ? (int) llama_mtp_fold_req_fork() : -1;
    // fork: on the joint device (-sm tensor) a graph is run again only while no context on it has allocated a graph since (llama-jointreuse-fork.h: the
    // per-card tensors of a target's and its draft's KV views take turns in one buffer); --moe joint-reuse-rule=0: the old rule
    {   // a setting changed at a debugger stop (or by the planner module) since this graph was built: it is built again, or it would run the old setting
        static thread_local std::map<const void *, uint32_t> opts_built;
        uint32_t & was = opts_built[res];
        if (const uint32_t now = g_llama_opt_changes.load(); was != now) { was = now; if (gf_res_prev_active == res) { gf_res_prev_active = nullptr; } }
    }
    static uint64_t joint_seq = 0;
    static std::map<const void *, uint64_t> joint_built;   // per graph: a context's parked graphs come back
    const bool joint_rule = llama_live_opt([]() -> bool { const char * o = llama_moe_get_opt("joint-reuse-rule"); return o == nullptr || atoi(o) != 0; });
    const bool joint = joint_rule && (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR ||
                                      (cparams.ctx_other && cparams.ctx_other->get_model().split_mode() == LLAMA_SPLIT_MODE_TENSOR));
    // fork: the one door for a graph that will run: the host chains of its bells are made with it, and those of the graph before go. The parts' path built its graph without this:
    // its layers were served by the chains of an older graph of one token, and a call of 2 tokens stopped there (Qwen3.6 35B)
    const auto build_with_chains = [&]() -> ggml_cgraph * {
        if (cparams.moe_cache) { llama_moe_cache_bell_begin_fork(); }
        ggml_cgraph * g = nullptr;
        try {
            g = model.build_graph(gparams);
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("process_ubatch: failed to build graph: %s\n", err.what());
        }
        if (g && cparams.moe_cache) { llama_moe_cache_bell_expand_fork(g); }   // --moe bell=1: the bells' host chains go behind everything else
        if (g && ubatch.n_tokens >= 64 && cparams.ctx_other == nullptr) { att_graph_note(model, g, ubatch.n_tokens, (ubatch.pos ? (int64_t) ubatch.pos[0] : 0) + ubatch.n_tokens); }
        return g;
    };
    // fork: a pass on the matrices' parts (llama-matrix-split-fork.h). The scheduler neither places nor runs it: the graph is cut over the cards, each card runs
    // its part and the cards sum what they add up to; inputs and results lie in host memory. A graph of the same shape runs again without a new cut.
    // With a pool its nodes lie where the pool lends to every graph, and the pool is asked before every pass, as for a graph of the scheduler
    if (matrix_split_on_fork(this)) {
        bool llama_moe_cache_alias_cut_fork(ggml_backend_sched_t sched, int32_t n_tokens, const std::vector<lend_cut> & cut);   // llama-moecache-fork.cpp (no header edit)
        const auto fold   = fold_req_built.find(this);
        const bool pooled = cparams.moe_cache_started;   // where it lends no graph (--moe alias=0) it zeroes the KV rows behind the cells in use all the same
        const auto lend   = [&] { return pooled && llama_moe_cache_alias_cut_fork(sched.get(), (int32_t) ubatch.n_tokens, matrix_split_need_fork(this, gf)); };   // true: the KV moved behind this graph
        if (pooled) { uint32_t no = 0; for (uint32_t i = 0; i < ubatch.n_tokens; ++i) { no += ubatch.output[i] != 0; } llama_moe_cache_pass_outputs_fork(no); }
        if (!graph_reuse_disable && !ds_changed && !ctl_changed && lm_key == lm_key_built && fold != fold_req_built.end() && fold->second == fold_req &&
                gf_res_prev_active == res && res->can_reuse(gparams) && matrix_split_cut_has_fork(this, gf) && (!pooled || llama_moe_cache_graph_reusable_fork(gf, true)) && !lend()) {
            n_reused++;
        } else {
            gf_res_prev_active = nullptr;
            for (int attempt = 0; ; ++attempt) {
                res->reset();
                ggml_backend_sched_reset(sched.get());   // building a graph may name a tensor's backend to the scheduler: it forgets the graph before
                gf = build_with_chains();
                if (!gf) {
                    ret = GGML_STATUS_FAILED;
                    return nullptr;
                }
                std::vector<matrix_split_place> pool;
                if (pooled) {
                    moe_mirror_offsets();   // first: a graph's start that changes makes every record before it stale
                    llama_moe_cache_graph_built_fork(gf, true);
                    for (size_t i = 0; i < moe_alias_bufs.size(); ++i) {
                        const auto & ab = moe_alias_bufs[i];
                        pool.push_back({ ab.dev, ab.buf, moe_alias_off[i], ab.capacity - moe_alias_off[i] });
                    }
                }
                if (!matrix_split_cut_fork(this, gf, pool)) {
                    if (pooled && ubatch.n_tokens > 64) { llama_moe_cache_alias_refused_fork(ubatch.n_tokens); }   // decode runs the rest of the call in smaller passes
                    LLAMA_LOG_ERROR("%s: matrix split: the graph of %u tokens was not cut over the cards\n", __func__, ubatch.n_tokens);
                    ret = GGML_STATUS_ALLOC_FAILED;
                    return nullptr;
                }
                if (!lend()) { break; }
                if (graph_next_fork(attempt, true, false, llama_internal_get_tensor_map(&model).size()) == GRAPH_REFUSE) {
                    LLAMA_LOG_ERROR("%s: matrix split: the KV or a weight moved behind each of %d graphs of %u tokens\n", __func__, attempt + 1, ubatch.n_tokens);
                    ret = GGML_STATUS_FAILED;
                    return nullptr;
                }
            }
            gf_res_prev_active = res;
            lm_key_built = lm_key;
            fold_req_built[this] = fold_req;
            if (this == g_layer_inp_pass_fork.ctx) { lip_target_gen++; }   // a draft graph that holds this graph's tensors is built again
        }
        if (const char * why = pooled ? llama_moe_cache_alias_err_fork() : nullptr) {   // the graph and the KV do not fit the pool: this pass is refused
            LLAMA_LOG_ERROR("%s: %s\n", __func__, why);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
        res->set_inputs(&ubatch);   // after the cut: the inputs' host memory is the cut's
        const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
        if (status != GGML_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
            ret = status;
            return nullptr;
        }
        ret = GGML_STATUS_SUCCESS;
        return res;
    }
    // ggml_backend_sched_can_reuse (upstream): the graph is no longer allocated if its compute buffers were reallocated since
    const char * rebuild_why = nullptr;   // fork: LLAMA_GRAPH_WHY=1 logs each graph built again, its cause and its cost (the first condition that failed)
    bool reuse = [&] { st_piece sp(4);
        if (graph_reuse_disable)          { rebuild_why = "reuse off"; return false; }
        if (lm_key != lm_key_built)       { rebuild_why = "layer window"; return false; }
        if (auto it = fold_req_built.find(this); it == fold_req_built.end() || it->second != fold_req) { rebuild_why = "MTP fold request"; return false; }
        if (gf_res_prev_active != res)    { rebuild_why = "no graph"; return false; }
        if (lip_read && lip_built[this] != lip_target_gen + 1) { rebuild_why = "target pass graph"; return false; }
        if (lip_read && (lip_set_built[this].first != lip->src[0] || lip_set_built[this].second != g_layer_inp_leaf_epoch_fork)) { rebuild_why = "target pass shape"; return false; }
        if (!res->can_reuse(gparams))     { rebuild_why = "shape or inputs"; return false; }
        if (matrix_split_cut_has_fork(this, res->get_gf())) { rebuild_why = "cut for the matrices' parts"; return false; }
        if (!ggml_backend_sched_can_reuse(sched.get())) { rebuild_why = "compute buffers reallocated"; return false; }
        if (joint) { if (auto it = joint_built.find(res); !joint_graph_reusable(true, it == joint_built.end() ? 0 : it->second, joint_seq)) { rebuild_why = "joint device: a graph allocated since"; return false; } }
        if (!llama_moe_cache_graph_reusable_fork(dslot ? (const void *) dslot : tslot ? (const void *) tslot : this, cparams.ctx_other && !cparams.moe_cache)) { rebuild_why = "pool epoch (kv, lend, residency, split)"; return false; }
        if (ds_changed)                   { rebuild_why = "dense split choice"; return false; }
        if (ctl_changed)                  { rebuild_why = "split share"; return false; }
        return true; }();
    // fork (--moe dynhot): the pass that ends a prompt (its last token has the output) copies the key rows out; a reused graph without the copies is built again
    const bool want_key = cparams.moe_cache_started && !cparams.ctx_other && ubatch.output != nullptr && ubatch.output[ubatch.n_tokens - 1] &&
                          llama_moe_topic_key_wanted_fork();
    if (reuse) {   // bug-log 29b: a view at an old place is never reused (and the source that moved without an epoch is named)
        if (const ggml_tensor * sv = llama_graph_stale_view_fork(res->get_gf())) {
            if (g_stale_view_n.fetch_add(1) < 16) {
                LLAMA_LOG_ERROR("%s: STALE VIEW in a graph about to be reused: '%s' at %p, its source '%s' now at %p + %zu = %p (the source moved and no epoch stopped the reuse); built again\n",
                        __func__, sv->name, sv->data, sv->view_src->name, sv->view_src->data, sv->view_offs, (void *) ((const char *) sv->view_src->data + sv->view_offs));
            }
            reuse = false; rebuild_why = "stale view";
        }
    }
    if (reuse && want_key && ggml_graph_get_tensor(res->get_gf(), "dynkey-final") == nullptr && ggml_graph_get_tensor(res->get_gf(), "dynkey-0") == nullptr) {
        reuse = false; rebuild_why = "key copy";
    }
    if (cparams.moe_cache_started && !cparams.ctx_other && llama_moe_cache_pp_check_pass_fork(ubatch.n_tokens)) { reuse = false; }   // --moe pp-check
    if (reuse) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        n_reused++;
        // fork: only the context whose graphs live in the pool (moe_alias_bufs) lends from it. A draft context (DSpark) has its own compute buffers and its KV
        // in its own arena; its call set the lend to its small graph and the card's CUDA scratch just behind it, both over the target's graph: the blocks under the
        // target's graph went back to the free list, the after-prompt refill uploaded experts into them, and the draft's scratch writes (its own streams) raced
        // the target's verify step: illegal memory access at depth 2 and 3 (DeepSeek 4.1 + Lucebox draft, tetris prompt, reasoning off)
        // the pool's own context calls it with the lend dropped too (moe_alias_bufs cleared): the KV pad rows in the pool are zeroed there (poison NaN otherwise)
        if (cparams.moe_cache_started && !cparams.ctx_other) { uint32_t no = 0; for (uint32_t i = 0; i < ubatch.n_tokens; ++i) { no += ubatch.output[i] != 0; } llama_moe_cache_pass_outputs_fork(no); }
        { st_piece sp(5); if (cparams.moe_cache_started && !cparams.ctx_other && llama_moe_cache_alias_fork(sched.get(), (int32_t) ubatch.n_tokens)) { reuse = false; rebuild_why = "kv zone moved at the call"; } }   // the KV zone moved behind this graph: build it again
        if (!moe_alias_bufs.empty() && llama_moe_cache_pp_short_fork()) { reuse = false; rebuild_why = "prompt chain short"; }   // the lend left a layer of the prompt chain too few blocks
        if (const char * why = moe_alias_bufs.empty() ? nullptr : llama_moe_cache_alias_err_fork()) {   // fork: the graph and the KV do not fit the pool: this pass is refused (the request fails, the server lives)
            if (!fork_resident && llama_dsplit_cur_fork() == 1 && !llama_moe_cache_split_smaller_fork(ubatch.n_tokens, (uint32_t) std::max<llama_pos>(0, ubatch.pos[0]))) {   // a split pass: one card instead, as below
                LLAMA_LOG_WARN("%s: a split pass of %d tokens does not fit beside the KV: one card for passes of this size\n", __func__, (int) ubatch.n_tokens);
                llama_dsplit_veto_fork((int) ubatch.n_tokens);
                (void) (g_decode_depth <= 1 && llama_dsplit_decide_fork(model, ubatch.n_tokens));
                reuse = false;
            } else {
                LLAMA_LOG_ERROR("%s: %s\n", __func__, why);
                ret = GGML_STATUS_FAILED;
                return nullptr;
            }
        }
    }
    if (!reuse) {
        gf_res_prev_active = nullptr;
        res->reset();

        // fork: a split pass places its graph behind the dense split's copies, where the pool has less room than for a one-card pass. When that graph does not
        // fit (a request failed with "graph needs 2597 MiB, the external buffer holds 2366 MiB"), the passes of this size run on one card from now on and the graph
        // is built again, instead of the request failing.
        for (int attempt = 0; ; ++attempt) {
            ggml_backend_sched_reset(sched.get());
            set_eval_cb();

            //const auto t_start_us = ggml_time_us();

            // fork: the bells' host chains are the expert cache context's (one per process, global). A draft's graph build cleared them; the target then reused
            // its graph and rang bells with no chain: "a bell in the graph has no host chain" (Qwen3.8 + MTP draft once its prompt catch-up ran)
            {
                GGML_EV_SCOPE(GGML_EV_DECODE, "build_graph", (int64_t) ubatch.n_tokens);
                const int64_t tb0 = ggml_time_us();
                gf = build_with_chains();
                g_lm_bld_us[0] += ggml_time_us() - tb0;
            }
            if (gf != nullptr) {   // fork: a build that threw leaves no graph (upstream #34635); the expert cache takes only a built one
                llama_moe_cache_graph_built_fork(dslot ? (const void *) dslot : tslot ? (const void *) tslot : this, cparams.ctx_other && !cparams.moe_cache);
            }

            //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

            if (!gf) {
                LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
                ret = GGML_STATUS_FAILED;
                return nullptr;
            }
            if (want_key) {
                dynkey_add(res->get_ctx(), gf, (int) model.hparams.n_layer());
            }
            // fork (layer-major): a group of a few layers may hold no attention layer (or no recurrent one); the inputs only those read get no memory, and
            // their set_input asserts a host buffer (Qwen3.8 layer-major=1..3: "GGML_ASSERT(buffer) failed" at the first pass). They join the graph as leaves
            // on the CPU backend: host memory, filled and never copied to a card
            if (lm_key != 0xffff && backend_cpu) {
                std::unordered_set<const ggml_tensor *> rd;
                for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                    const ggml_tensor * n = ggml_graph_node(gf, i);
                    rd.insert(n);
                    for (int j = 0; j < GGML_MAX_SRC; ++j) { for (const ggml_tensor * x = n->src[j]; x; x = x->view_src) { rd.insert(x); } }
                    for (const ggml_tensor * x = n->view_src; x; x = x->view_src) { rd.insert(x); }
                }
                for (ggml_tensor * t = ggml_get_first_tensor(res->get_ctx()); t; t = ggml_get_next_tensor(res->get_ctx(), t)) {
                    if ((t->flags & GGML_TENSOR_FLAG_INPUT) && !rd.count(t)) {
                        ggml_build_forward_expand(gf, t);
                        ggml_backend_sched_set_tensor_backend(sched.get(), t, backend_cpu);
                    }
                }
            }

            if (llama_dense_stream_fork() && cparams.moe_cache_started && !cparams.ctx_other && model.hparams.n_expert > 0) {
                const bool token = ubatch.n_tokens < 64;   // a prompt's pass takes them as the dense spill does, and its rings hold experts
                ggml_backend_sched_set_dense_pf_fork(sched.get(), token);
                for (int i = 0; token && i < ggml_graph_n_nodes(gf); ++i) {
                    ggml_tensor * t = ggml_graph_node(gf, i);
                    int il = -1;
                    if (t->op != GGML_OP_MUL_MAT || !t->src[0]->buffer || !ggml_backend_buffer_is_host(t->src[0]->buffer) || sscanf(t->src[0]->name, "blk.%d.", &il) != 1) { continue; }
                    for (auto & be : backends) { if (ggml_backend_get_device(be.get()) == model.dev_layer(il)) { ggml_backend_sched_set_tensor_backend(sched.get(), t, be.get()); break; } }
                }
            }

            moe_mirror_offsets();   // fork: --moe mirror-pool: a pass that splits behind the dense split's copies, any other graph over them

            static const bool dbg_rb = getenv("LLAMA_REBUILD_DEBUG") != nullptr;   // squeeze repro (Qwen3.6, 4.7 GiB): which build of the graph the inputs belong to
            if (dbg_rb) { LLAMA_LOG_WARN("%s: graph build attempt %d: %d tokens, %d nodes, %d splits so far\n", __func__, attempt, (int) ubatch.n_tokens, ggml_graph_n_nodes(gf), ggml_backend_sched_get_n_splits(sched.get())); }
            const uint64_t ev_a0 = GGML_EV_ON(GGML_EV_DECODE) ? ggml_evlog_now() : 0;
            const int64_t ta0 = ggml_time_us();
            const bool ev_alloc_ok = ggml_backend_sched_alloc_graph(sched.get(), gf);
            g_lm_bld_us[1] += ggml_time_us() - ta0; g_lm_bld_us[2]++;
            if (ev_a0) { ggml_evlog_rec(GGML_EV_DECODE, "alloc_graph", ev_a0, ggml_evlog_now(), ggml_graph_n_nodes(gf), 0); }
            if (ev_alloc_ok) {
                warn_cpu_fallback_fork(model, sched.get(), backend_cpu, gf, ubatch.n_tokens);
                // fork: --moe alias=1 lends the pool blocks this graph's tensors reach to it; when the graph reached into the KV zone (kv-tail), the zone moved behind
                // it and this graph's views of the KV point at the old place: it is built again (the next graph of this size gets its lend before it is built)
                bool moved = cparams.moe_cache_started && !cparams.ctx_other && llama_moe_cache_alias_fork(sched.get(), (int32_t) ubatch.n_tokens);   // only the pool's own context (see above)
                if (const char * why = moe_alias_bufs.empty() ? nullptr : llama_moe_cache_alias_err_fork()) {   // the graph and the KV do not fit the pool: refuse this pass instead of aborting
                    // a split pass needs more than the planner's one-card fit (Qwen3.6 q8_0, 4.5 GiB per card: 3530 MiB for 10240 tokens, and the KV behind it did not fit): one card
                    // for passes of this size. A refusal after the first call of a prompt cannot be taken back on a recurrent hybrid (its memory refuses a partial removal).
                    if (attempt <= 1 && !fork_resident && llama_dsplit_cur_fork() == 1 && !llama_moe_cache_split_smaller_fork(ubatch.n_tokens, (uint32_t) std::max<llama_pos>(0, ubatch.pos[0]))) {   // (two smaller split passes are faster: decode runs them)
                        LLAMA_LOG_WARN("%s: a split pass of %d tokens does not fit beside the KV: one card for passes of this size\n", __func__, (int) ubatch.n_tokens);
                        llama_dsplit_veto_fork((int) ubatch.n_tokens);
                        (void) (g_decode_depth <= 1 && llama_dsplit_decide_fork(model, ubatch.n_tokens));
                        res->reset();
                        continue;
                    }
                    LLAMA_LOG_ERROR("%s: %s\n", __func__, why);
                    ret = GGML_STATUS_FAILED;
                    return nullptr;
                }
                if (dbg_rb) {
                    int n_use = 0, n_buf = 0;   // graph nodes reading a tensor named out_ids, and how many of those have a buffer
                    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                        for (int j = 0; j < GGML_MAX_SRC; ++j) {
                            const ggml_tensor * sj = ggml_graph_node(gf, i)->src[j];
                            if (sj && strncmp(sj->name, "out_ids", 7) == 0) { n_use++; n_buf += sj->buffer != nullptr; if (n_use <= 3) { LLAMA_LOG_WARN("   reader %s <- src %d '%s' %p buffer %p data %p flags 0x%x\n", ggml_graph_node(gf, i)->name, j, sj->name, (const void *) sj, (void *) sj->buffer, sj->data, (unsigned) sj->flags); } }
                        }
                    }
                    LLAMA_LOG_WARN("%s: attempt %d allocated, alias_fork %s; nodes reading out_ids %d (with a buffer %d)\n", __func__, attempt, moved ? "moved the zone: build again" : "no move", n_use, n_buf);
                }
                const bool short_of = !moe_alias_bufs.empty() && llama_moe_cache_pp_short_fork();   // the lend left a layer of the prompt chain too few blocks: the prompt path instead
                const graph_next next = graph_next_fork(attempt, moved, short_of, llama_internal_get_tensor_map(&model).size());
                if (next == GRAPH_AGAIN) {
                    res->reset();
                    continue;
                }
                if (next == GRAPH_REFUSE) {
                    LLAMA_LOG_ERROR("%s: the KV or a weight moved behind each of %d graphs of %u tokens\n", __func__, attempt + 1, ubatch.n_tokens);
                    ret = GGML_STATUS_FAILED;
                    return nullptr;
                }
                if (attempt > 4) { LLAMA_LOG_WARN("%s: the graph of %u tokens was built %d times until no weight left its place\n", __func__, ubatch.n_tokens, attempt + 1); }
                break;
            }
            // fork: a draft graph bigger than its area (a prompt catch-up of a long batch): the area grows to exactly its size, placed again. Measured on a graph
            // built for the measure alone: the failed placement split gf, which points its nodes at the split's copies, and gf split once more had tensors no node
            // read (galloc: "UNREAD mtp_tok_embd-40 GET_ROWS 30 MiB: no node reads it", Qwen4 + MTP catch-up; the run itself never had it)
            if (attempt < 2 && cparams.ctx_other && !cparams.moe_cache && !llama_moe_cache_alias_buffers_fork().empty()) {
                res->reset();
                ggml_backend_sched_reset(sched.get());
                ggml_cgraph * gm = model.build_graph(gparams);
                const bool grew = gm != nullptr && draft_area_grow_fork(gm);
                res->reset();
                if (grew) {
                    continue;
                }
            }
            // fork: a split pass with experts on the helpers that does not fit: the experts go back to the expert card (the dense split alone) and the graph is
            // built again; only a dense split alone that does not fit gives the split up for passes of this size
            if (attempt == 0 && !fork_resident && llama_dsplit_cur_fork() == 1 && llama_dsplit_drop_experts_fork(ubatch.n_tokens)) {
                (void) (g_decode_depth <= 1 && llama_dsplit_decide_fork(model, ubatch.n_tokens));
                res->reset();
                continue;
            }
            if (attempt <= 1 && !fork_resident && llama_dsplit_cur_fork() == 1 && !llama_moe_cache_split_smaller_fork(ubatch.n_tokens, (uint32_t) std::max<llama_pos>(0, ubatch.pos[0]))) {   // (two smaller split passes are faster: decode runs them)
                LLAMA_LOG_WARN("%s: a split pass of %d tokens does not fit behind the dense-split copies: one card for passes of this size\n", __func__, (int) ubatch.n_tokens);
                llama_dsplit_veto_fork((int) ubatch.n_tokens);
                (void) (g_decode_depth <= 1 && llama_dsplit_decide_fork(model, ubatch.n_tokens));
                res->reset();
                continue;
            }
            if (cparams.moe_cache && ubatch.n_tokens > 64) {   // fork: decode runs the rest of the call in smaller passes
                llama_moe_cache_alias_refused_fork(ubatch.n_tokens);
                LLAMA_LOG_WARN("%s: the graph of a %u-token pass did not fit the blocks the pool lent (%zu alias buffers): recorded as a refusal, decode shrinks the pass\n", __func__, ubatch.n_tokens, moe_alias_bufs.size());
            }
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            // a failed allocation can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
            if (moe_cache) {
                moe_cache->borrow_invalidate();
            }
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        gf_res_prev_active = res;
        graph_rebuilt = true;
        matrix_split_cut_drop_fork(this, res->get_gf());
        if (joint) { joint_built[res] = ++joint_seq; }
        lm_key_built = lm_key;
        fold_req_built[this] = fold_req;
        if (lip_read) { lip_built[this] = lip_target_gen + 1; lip_set_built[this] = { lip->src[0], g_layer_inp_leaf_epoch_fork }; }
        if (this == g_layer_inp_pass_fork.ctx) { lip_target_gen++; }
    }
    if (graph_rebuilt && !cparams.ctx_other) { g_graph_built_us.fetch_add(ggml_time_us() - t_graph0, std::memory_order_relaxed); }
    if (graph_rebuilt) {   // fork: LLAMA_GRAPH_WHY=1: every graph built again, by context and cause, with its host cost (build + alloc) and the totals so far
        static const bool why_on = getenv("LLAMA_GRAPH_WHY") != nullptr;
        if (why_on) {
            static std::map<std::string, std::pair<int64_t, int64_t>> tot;   // key "context cause": builds, microseconds
            const char * who = cparams.ctx_other ? "draft" : "target";
            const int64_t us = ggml_time_us() - t_graph0;
            auto & t = tot[std::string(who) + " " + (rebuild_why ? rebuild_why : "?")];
            t.first++; t.second += us;
            LLAMA_LOG_WARN("graph-why: %s graph of %u tokens built again: %s, %.1f ms (this cause %lld builds, %.0f ms in all)\n", who, ubatch.n_tokens,
                    rebuild_why ? rebuild_why : "?", us / 1e3, (long long) t.first, t.second / 1e3);
            const auto * h = dynamic_cast<const llama_memory_hybrid_context *>(mctx);
            if (h) { LLAMA_LOG_WARN("graph-why: reads %u KV cells, mask from %u, state cell %u of %u, zeroed %d, undo rows %s\n", h->get_attn()->get_n_kv(), h->get_attn()->get_kq_mask_k0(), h->get_recr()->get_head(), h->get_recr()->get_n_rs(), (int) h->get_recr()->get_rs_z(), h->get_recr()->get_rs_plain() ? "left out" : "in"); }
        }
    }
    if (graph_rebuilt && ubatch.n_tokens >= 32) {
        // what a rebuild costs a pass (the share controller pays it every time it moves a count): LLAMA_SPLIT_CTL_DEBUG=1 prints it
        static const bool dbg = getenv("LLAMA_SPLIT_CTL_DEBUG") != nullptr;
        if (dbg) {
            LLAMA_LOG_WARN("prefill split: graph of %u tokens built and placed in %.1f ms%s\n", ubatch.n_tokens, (ggml_time_us() - t_graph0) / 1e3,
                    ctl_changed ? " (the expert counts changed)" : ds_changed ? " (one card / split choice changed)" : "");
        }
    }
g_st_m[3] = ggml_time_us();     const int64_t t_fill0 = ggml_time_us();   // fork: LLAMA_SPLIT_CTL_DEBUG=1 prints the steps between the built graph and its start
    moe_mirror_fill();   // fork: --moe mirror-pool: the dense split's copies, when the region lost them since they were last filled
    const int64_t t_in0 = ggml_time_us(); g_st_m[4] = ggml_time_us();

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        // the previous graph may still read the device input
        if (ubatch.has_embd() && cparams.embeddings_input_dev) {
            ggml_backend_sched_synchronize(sched.get());
        }
        {   // fork: the inputs go to their card as one batch (ggml-backend.cpp, ggml_backend_tensor_set_batch_begin_fork)
            struct set_batch { set_batch() { ggml_backend_tensor_set_batch_begin_fork(); } ~set_batch() { ggml_backend_tensor_set_batch_end_fork(); } } batch;
            GGML_EV_SCOPE(GGML_EV_DECODE, "set_inputs", (int64_t) ubatch.n_tokens);
            // the host input memory is written again only after the uploads an earlier graph queued from it ran (bug-log 29: layer-major queues its chunks'
            // graphs back to back; chunk 2's graph read the state rows chunk 3's set_inputs had written)
            ggml_backend_sched_inputs_settle_fork(sched.get());
            res->set_inputs(&ubatch);
        }
        g_st_m[5] = ggml_time_us();

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    // fork: --moe idx-check=1: every index input and view of this graph checked before it runs (fork_idx_check)
    const bool idx_check = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("idx-check"); return e && atoi(e) != 0; });
    if (idx_check) {
        static std::map<const llama_context *, int64_t> n_graphs;   // per context, here and not a member (no header edit for a debug switch)
        fork_idx_check(sched.get(), res->get_gf(), cparams.ctx_other ? "draft" : "target", n_graphs[this]++);
    }

    const int64_t t_fz0 = ggml_time_us(); g_st_m[6] = ggml_time_us();
    // fork: only the context that owns the cache: a draft's graph between the target's passes (llama_layer_inp_per_pass_fork) began a cstream pass
    // of its own (a drain, a pass counted, the stream's state reset): the 8 GB laptop Inkling 12k in 4 passes, 81 i/s against 600 without the draft
    if (cparams.moe_cache) {
        llama_moe_cache_pp_freeze_fork();   // a graph of the prompt mix: both cards' view of the home card's experts is fixed for the pass
    }
    {
        static const bool dbg = getenv("LLAMA_SPLIT_CTL_DEBUG") != nullptr;
        if (dbg && ubatch.n_tokens >= 32) {
            const int64_t t_fz1 = ggml_time_us();
            LLAMA_LOG_WARN("prefill split: graph of %u tokens starts: copy fill %.1f ms, inputs %.1f ms, freeze %.1f ms\n", ubatch.n_tokens,
                    (t_in0 - t_fill0) / 1e3, (t_fz0 - t_in0) / 1e3, (t_fz1 - t_fz0) / 1e3);
        }
    }
    if (cparams.moe_cache) { llama_moe_cache_verify_fork(sched.get(), (int32_t) ubatch.n_tokens); }   // --moe verify: the cached experts against the host's copy
g_st_m[7] = ggml_time_us();     if (!fork_resident && g_decode_pass && g_decode_depth <= 1 && ubatch.n_tokens > 1) { llama_dsplit_pass_compute_fork(); }
    if (ubatch.n_tokens > 1) { lm_graph_us_add((double) (g_st_m[7] - t_graph0)); }
    if (ubatch.n_tokens >= 4096) {   // one line a big pass: the host time before its compute, by step (a draft's prompt pass started 0.39 s later than without)
        LLAMA_LOG_WARN("%s: pass of %u tokens: host %.1f ms before compute: apply+tail %.1f, decide %.1f, build+alloc %.1f (build %.1f, alloc %.1f, %lld attempts), fill %.1f, inputs %.1f, freeze %.1f, verify %.1f ms\n", __func__,
                ubatch.n_tokens, (g_st_m[7] - g_st_m[0]) / 1e3, (g_st_m[1] - g_st_m[0]) / 1e3, (g_st_m[2] - g_st_m[1]) / 1e3, (g_st_m[3] - g_st_m[2]) / 1e3,
                (g_lm_bld_us[0] - bld0[0]) / 1e3, (g_lm_bld_us[1] - bld0[1]) / 1e3, (long long) (g_lm_bld_us[2] - bld0[2]),
                (g_st_m[4] - g_st_m[3]) / 1e3, (g_st_m[5] - g_st_m[4]) / 1e3, (g_st_m[6] - g_st_m[5]) / 1e3, (g_st_m[7] - g_st_m[6]) / 1e3);
    }
    { int llama_lm_phase_fork(); const int ph = llama_lm_phase_fork(); if (ph > 0 && g_st_m[5] - g_st_m[4] > 1000000) { int lo = 0, hi = 0; void llama_lm_window_fork(int, int &, int &); llama_lm_window_fork(1 << 20, lo, hi);
        LLAMA_LOG_WARN("%s: layer-major: inputs of a %u-token %s graph of layer %d took %.2f s\n", __func__, ubatch.n_tokens, ph == 1 ? "attention" : "FFN", lo, (g_st_m[5] - g_st_m[4]) / 1e6); } }
    { int llama_lm_phase_fork(); const int ph = llama_lm_phase_fork(); if (ph >= 0 && ph < 3) { g_lm_prep_us[ph] += g_st_m[7] - g_st_m[0]; g_lm_ub_n[ph]++; for (int q = 0; q < 7; ++q) { g_lm_step_us[ph][q] += std::max<int64_t>(0, g_st_m[q + 1] - g_st_m[q]); } } }   // layer-major: graph build, alloc and inputs per half
    if (cparams.ctx_other && !cparams.moe_cache && !llama_moe_cache_alias_buffers_fork().empty()) {
        // fork: a draft's graph takes its CUDA scratch in its area, behind its tensors (llama_moe_cache_draft_scratch_fork), when both fit; else CUDA's room.
        // The area never grows here: its graph is placed already, and a grow moves the pool's layout (the target's KV zone and graph start) under graphs built
        // on the old one (Inkling 2 Mini + DSpark: area 20.2 -> 32.3 MiB at a lend moved 1225.6 MiB of the target's KV up 32.3 MiB, the target's next call
        // gave NaN logits at token 0). A graph that needs more grows the area before it is placed (draft_area_grow_fork)
        size_t llama_moe_cache_draft_scratch_fork(ggml_backend_sched_t, ggml_backend_dev_t, size_t, size_t, bool);   // llama-moecache-fork.cpp (no header edit)
        for (size_t bi = 0; bi < backend_ptrs.size(); ++bi) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[bi]);
            if (!ggml_backend_dev_is_gpu(dev)) { continue; }
            const size_t f = pool_front_fork(dev), all = llama_moe_cache_draft_area_fork(dev, 0, nullptr);
            (void) llama_moe_cache_draft_scratch_fork(sched.get(), dev, f, all > f ? all - f : 0, true);
        }
    }
    void llama_moe_cache_kv_border_fork(ggml_backend_sched_t sched, bool after, int32_t pos0, int32_t n_tokens);   // llama-moecache-fork.cpp (--moe kv-border, debug)
    const bool kvb = cparams.moe_cache && !cparams.ctx_other && ubatch.pos && ubatch.n_tokens > 1;
    if (kvb) { llama_moe_cache_kv_border_fork(sched.get(), false, ubatch.pos[0], (int32_t) ubatch.n_tokens); }
    if (g_pipe_mark >= 0 && cparams.ctx_other == nullptr && ubatch.n_tokens > 1) {
        ggml_backend_sched_pipe_mark_fork(ubatch.n_tokens, ubatch.pos ? ubatch.pos[0] : 0, g_pipe_mark);
        g_pipe_mark = 0;
    }
    // every pass in token ranges is timed on each card, a dense model's too: the balancer corrects the cards' shares after it. --moe split-times=0: only passes that move experts, as before
    const bool card_times = ubatch.n_tokens > 1 && llama_dsplit_cur_fork() == 1 && !llama_moe_get_opt("pp-parts-all") &&
        llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("split-times"); return !e || atoi(e) != 0; });
    if (card_times) { ggml_backend_sched_card_stats_all(true); }
    ggml_backend_sched_inputs_direct_fork(llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("inputs-direct"); return !e || atoi(e) != 0; }));   // 0: a graph's inputs wait in the card's upload queue, behind the experts, as before
    ggml_backend_sched_send_early_fork(llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("send-early"); return !e || atoi(e) != 0; }));   // 0: a card sends when the other one asks, as before
    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (card_times) { ggml_backend_sched_card_stats_all(false); }
    if (kvb) { llama_moe_cache_kv_border_fork(sched.get(), true, ubatch.pos[0], (int32_t) ubatch.n_tokens); }
    if (cparams.ctx_other && !cparams.moe_cache && !llama_moe_cache_alias_buffers_fork().empty()) {
        void llama_moe_cache_draft_scratch_done_fork(ggml_backend_dev_t);   // llama-moecache-fork.cpp (no header edit)
        synchronize();   // the draft's kernels are done with the region before it goes back
        for (size_t bi = 0; bi < backend_ptrs.size(); ++bi) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[bi]);
            if (ggml_backend_dev_is_gpu(dev)) { llama_moe_cache_draft_scratch_done_fork(dev); }
        }
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }
    // fork: what building a decode graph again costs against a token (llama-kvpad-fork.h: how far ahead the decode graphs read). A rebuilt graph costs its
    // own pass and the next ones (the CUDA backend runs it node by node once and captures it on the pass after), so the first 4 passes from a rebuild are
    // weighed against 4 steady ones (passes at least 8 behind any rebuild, running mean) once 32 passes followed it. Decided once per process: the first
    // passes of a request are slow anyway (the cache refills, the thread search alternates), a later sample would only move the pad and build again.
    static const bool decode_pad_on = !getenv("LLAMA_KV_DECODE_PAD") || atoi(getenv("LLAMA_KV_DECODE_PAD")) != 0;   // =0: every pass rounds up to 256 (the A/B switch)
    // Only where no start decided it (llama_kv_pad_start_fork: a tool without the server's warm-up, or --moe pad-at-start=0). llama_kv_pad_sampler_fork
    // (llama-kvpad-fork.h) sees every pass of the target and times a token only between two consecutive one-token passes of one request: a request's start is
    // the server's slot launch (llama_cut_request_fork), a prompt call's pass is g_decode_pass. Timed from the last one-token pass whenever that was, the first
    // window held the prompt or the pause between two requests: "building a decode graph again costs 28139.2 ms against 29.39 ms a token" for a rebuild of
    // 2.0 to 4.3 ms (Gemma 4 31B on two RTX 3090). The decision is taken at the first valid window, once per process.
    if (decode_pad_on && !g_pad_at_start && !cparams.ctx_other) {
        static llama_kv_pad_sampler_fork smp;
        static uint32_t req_seen = 0;
        const uint32_t req = g_req_seq_fork.load();
        const bool other = g_decode_pass || req != req_seen;
        req_seen = req;
        double reb_us = 0.0, tok_us = 0.0;
        if (smp.pass(ubatch.n_tokens, ggml_time_us(), graph_rebuilt, other, reb_us, tok_us)) {
            bool cell_known = false;
            const double cell_us = decode_cell_us(model, kv_type_k, cell_known);
            const uint32_t was = llama_kv_decode_pad_get_fork(), pad = llama_kv_decode_pad_next_fork(was, reb_us, tok_us, cell_us, cell_known);
            LLAMA_LOG_WARN("%s: building a decode graph again costs %.1f ms against %.2f ms a token, a cell %.3f us%s: decode passes read the cells in use rounded up to %u%s\n",
                    __func__, reb_us / 1e3, tok_us / 1e3, cell_us, !cell_known && !(cell_us > 0.0) ? " (no value)" : "", pad, pad == was ? "" : " (1024 until now)");
            if (pad != was) { llama_kv_decode_pad_set_fork(pad); }
        }
    }
    if (want_key) {
        dynkey_fetch(sched.get(), res->get_gf());
    }
    if (cparams.moe_cache_started && !cparams.ctx_other && llama_moe_topic_pp_ids_wanted_fork()) {   // fork (--moe dynhot=tree): this prompt pass's router picks into the prompt's map
        synchronize();
        std::vector<int32_t> ids;
        for (int i = 0; i < ggml_graph_n_nodes(res->get_gf()); ++i) {
            ggml_tensor * t = ggml_graph_node(res->get_gf(), i);
            int il = -1;
            if (sscanf(t->name, "ffn_moe_topk-%d", &il) != 1 || il < 0 || t->type != GGML_TYPE_I32 || t->buffer == nullptr ||
                !(t->flags & GGML_TENSOR_FLAG_OUTPUT)) { continue; }   // not an output (a one-token pass): its memory may hold a later node's data
            const int64_t k = t->ne[0], n = std::min<int64_t>(t->ne[1], ubatch.n_tokens);
            ids.resize((size_t) (k*n));
            for (int64_t r = 0; r < n; ++r) {   // rows may be strided (a view of the top-k)
                ggml_backend_tensor_get(t, ids.data() + r*k, (size_t) r*t->nb[1], (size_t) k*sizeof(int32_t));
            }
            llama_moe_topic_pp_ids_fork(il, ids.data(), k, n);
        }
    }
    if (cparams.ctx_other && (!g_draft_w_ref.empty() || !g_draft_exps.empty())) {   // --moe draft-check=1, draft-exps=N
        synchronize();
        draft_use_count(res->get_gf(), ubatch.n_tokens);
    }
    static const char * tokheat_dir = moe_opt("tokheat");
    if (tokheat_dir && *tokheat_dir && model.hparams.n_expert > 0) {
        if (g_tokheat.dir.empty()) {
            std::string nm = model.name; for (char & ch : nm) { if (!isalnum((unsigned char) ch) && ch != '-' && ch != '.') { ch = '_'; } }
            g_tokheat.trace = [] { const char * e = moe_opt("tokheat-trace"); return e && atoi(e) != 0; }();
            g_tokheat.dir = std::string(tokheat_dir) + "/" + nm; g_tokheat.n_expert = (int) model.hparams.n_expert;
        }
        synchronize();
        tokheat_collect(res->get_gf(), ubatch, g_tokheat.n_expert);
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

//
// DFly2: a draft context without a KV cache of its own, its block attends to rows of the target's MLA cache
//

// the MLA cache of an HY4 Flash context
static llama_kv_cache * dfly_kv(const llama_context * target) {
    return static_cast<llama_memory_idx_iswa *>(target->get_memory())->get_mem_attn()->get_base();   // fork: the sparse layers' cache beside the pooled indexer
}

void llama_context::dfly_init(llama_context * target) {
    if (target == nullptr) {
        throw std::runtime_error("DFly2 requires ctx_other to be set (this warning is normal during memory fitting)");
    }
    if (target->model.arch != LLM_ARCH_HY_V4_FLASH || !dynamic_cast<llama_memory_idx_iswa *>(target->get_memory())) {
        throw std::runtime_error("DFly2 requires a paired HY4 Flash target with a DSA cache");
    }
    if (target->cparams.kv_quantized || !target->cparams.causal_attn) {
        throw std::runtime_error("DFly2 requires causal attention and an unquantized KV cache");
    }

    if (const char * o = llama_moe_get_opt("kv-token-major"); o && atoi(o) == 2) {
        throw std::runtime_error("DFly2 reads KV rows by cell, --moe kv-token-major=2 stores them in reverse");
    }

    const auto & hp    = target->model.hparams;
    const auto & draft = model.hparams;

    // the draft was trained on the cells that the target's indexer selects
    if (hp.n_embd != draft.n_embd || hp.n_lora_kv != draft.n_lora_kv || hp.n_rot() != draft.n_rot() ||
        hp.indexer_top_k != draft.indexer_top_k || hp.indexer_kpool == 0 || hp.indexer_top_k % hp.indexer_kpool != 0 ||
        !hp.indexer_kpool_select_tail || hp.rope_freq_base_train != draft.rope_freq_base_train ||
        (hp.use_mrope() && hp.rope_sections != draft.rope_sections)) {
        throw std::runtime_error("incompatible HY4 Flash DFly2 target geometry");
    }

    // Only the mask ID comes from the draft. All other IDs and both matrices belong to the target.
    const auto & vocab     = model.vocab;
    const auto & vocab_tgt = target->model.vocab;
    const llama_token mask = vocab.token_mask();
    if (vocab_tgt.n_tokens() != vocab.n_tokens() || vocab_tgt.get_type() != vocab.get_type() ||
        vocab_tgt.get_token_data(mask).text != vocab.get_token_data(mask).text) {
        throw std::runtime_error("incompatible DFly2 target vocabulary or mask token");
    }

    if (target->n_dfly > 0 && target->cparams.dfly_layers != model.target_layer_ids) {
        throw std::runtime_error("the target already has a DFly2 draft that reads other layers");
    }

    auto inputs = std::make_unique<llama_dfly_inputs>();
    inputs->cparams_tgt = &target->cparams;
    for (int il : model.target_layer_ids) {
        if ((uint32_t) il >= hp.n_layer() || !hp.is_indexer_full(il) || hp.is_swa(il)) {
            throw std::runtime_error("DFly2 requires sparse target layers");
        }
        auto * k = dfly_kv(target)->get_k_storage(il);
        if (!k || (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) ||
            k->ne[0] != hp.n_lora_kv + hp.n_rot() || !ggml_is_matrix(k)) {   // fork: rows of the growing record lie a whole record apart, the draft picks them by their stride
            throw std::runtime_error("DFly2 requires F16, BF16 or F32 MLA keys");
        }
        if (target->model.get_rope_params(target->cparams, il).n_rot != (int32_t) draft.n_rot()) {
            throw std::runtime_error("DFly2 requires matching rotary dimensions on every target layer");
        }
        inputs->keys.push_back(k);
    }

    dfly_inputs = std::move(inputs);
}

void llama_context::dfly_capture(const llama_ubatch & ubatch, const llm_graph_result & res) {
    auto * h = res.t_h_nextn;
    if (!h) {
        return; // a pass over a part of the layers: no draft from its rows
    }
    GGML_ASSERT(h->type == GGML_TYPE_F32 && h->ne[0] == model.hparams.n_embd);

    // the hidden rows are indexed by token when the graph does not mask them
    const bool      by_token = h->ne[1] == ubatch.n_tokens;
    const llama_pos top_k    = model.hparams.indexer_top_k;

    // the outputs of the ubatch share one host copy
    auto rows = std::make_shared<dfly_rows>();

    std::vector<int64_t> idx_h; // hidden row of each output
    bool sparse = false;
    for (uint32_t t = 0; t < ubatch.n_tokens; ++t) {
        if (!ubatch.output[t]) {
            continue;
        }
        const int64_t i = idx_h.size();
        // a sequence of at most top_k cells is visible in full
        const bool selected = ubatch.pos[t] >= top_k;
        sparse = sparse || selected;
        for (int j = 0; j < ubatch.n_seq_id[t]; ++j) {
            dfly_outputs[ubatch.seq_id[t][j]][ubatch.pos[t]] = { rows, i, selected };
        }
        idx_h.push_back(by_token ? t : i);
    }
    const int64_t n_out = idx_h.size();
    if (n_out == 0) {
        return;
    }

    auto read = [&](ggml_tensor * src, void * dst, int64_t i0, int64_t n) {
        GGML_ASSERT(i0 + n <= src->ne[1]);
        auto * backend = result_backend_fork(this, sched.get(), backend_cpu, src);
        ggml_backend_tensor_get_async(backend, src, dst, i0*src->nb[1], n*src->nb[1]);
    };

    // one read per run of adjacent rows, a verified block is a single run
    rows->hidden.resize(n_out*h->ne[0]);
    for (int64_t i0 = 0, i1 = 0; i0 < n_out; i0 = i1) {
        for (i1 = i0 + 1; i1 < n_out && idx_h[i1] == idx_h[i1 - 1] + 1; ++i1) {
        }
        read(h, rows->hidden.data() + i0*h->ne[0], idx_h[i0], i1 - i0);
    }

    if (sparse) {
        rows->cells.resize(cparams.dfly_layers.size());
        for (size_t i = 0; i < cparams.dfly_layers.size(); ++i) {
            auto it = res.t_dfly_cells.find(cparams.dfly_layers[i]);
            if (it != res.t_dfly_cells.end() && it->second->ne[0] == top_k) {
                rows->cells[i].resize(n_out*top_k);
                read(it->second, rows->cells[i].data(), 0, n_out);
            }
        }
    }
}

bool llama_context::dfly_take(llama_seq_id seq_id, llama_pos pos, llama_dfly_inputs::row & row) {
    auto seq = dfly_outputs.find(seq_id);
    if (seq == dfly_outputs.end()) {
        return false;
    }
    // the other rows belong to rejected tokens
    const auto outputs = std::move(seq->second);
    dfly_outputs.erase(seq);

    auto it = outputs.find(pos - 1);
    if (it == outputs.end()) {
        return false;
    }
    const auto & out = it->second;

    const auto * kv = dfly_kv(this);
    const auto & cells   = kv->get_cells(seq_id);
    const auto & ordered = cells.seq_pos_get(seq_id);
    if (ordered.empty() || ordered.rbegin()->first != pos - 1) {
        return false;
    }

    const size_t n_embd  = model.hparams.n_embd;
    const size_t top_k   = model.hparams.indexer_top_k;
    const size_t kpool   = model.hparams.indexer_kpool;
    const size_t n_layer = cparams.dfly_layers.size();

    const auto hidden = out.rows->hidden.begin() + out.i*n_embd;
    row.hidden.assign(hidden, hidden + n_embd);
    row.cells.assign(n_layer, {});

    if (ordered.size() <= top_k) {
        auto & all = row.cells[0];
        for (const auto & cell : ordered) {
            all.push_back(cell.second);
        }
        std::fill(row.cells.begin() + 1, row.cells.end(), all);
        return true;
    }
    if (!out.selected) {
        return false;
    }

    // The last pool repeats the boundary cell in its unused slots.
    const size_t n_sel = top_k - kpool + (ordered.size() - 1)%kpool + 1;
    for (size_t i = 0; i < n_layer; ++i) {
        const auto & src = out.rows->cells[i];
        if (src.size() < (out.i + 1)*top_k) {
            return false;
        }
        const auto first = src.begin() + out.i*top_k;
        row.cells[i].assign(first, first + n_sel);
        for (int32_t cell : row.cells[i]) {
            if ((uint32_t) cell >= kv->get_size() || cells.is_empty(cell) ||
                    !cells.seq_has(cell, seq_id) || cells.pos_get(cell) >= pos) {
                return false;
            }
        }
    }
    return true;
}

bool llama_context::dfly_draft(std::vector<llama_dfly_request> & requests, int32_t n_draft) {
    if (!dfly_inputs || n_draft <= 0 || (uint32_t) n_draft >= model.hparams.dflash_block_size) {
        return false;
    }
    auto * target = cparams.ctx_other;
    target->synchronize();
    for (size_t i = 0; i < dfly_inputs->keys.size(); ++i) {   // fork: a full card packs the KV to q8_0 while the server runs: those rows are rotated, no draft from them
        const auto * k = dfly_kv(target)->get_k_storage(model.target_layer_ids[i]);
        if (k != dfly_inputs->keys[i] || ggml_is_quantized(k->type)) {
            for (auto & r : requests) { r.tokens.clear(); r.confidence.clear(); }
            return true;
        }
    }
    dfly_inputs->n_draft = n_draft;
    llama_batch_ext batch(this);
    std::vector<llama_dfly_request *> active;
    auto run = [&]() {
        const int status = encode(batch);
        dfly_inputs->rows.clear();
        if (status != 0 || !gf_res_prev_active || !gf_res_prev_active->t_dfly_tokens || !gf_res_prev_active->t_dfly_conf) {
            return false;
        }
        synchronize();
        const size_t n = active.size();
        std::vector<llama_token> ids(n*n_draft);
        std::vector<float> confidence(n*n_draft);
        ggml_backend_tensor_get(gf_res_prev_active->t_dfly_tokens, ids.data(), 0, ids.size()*sizeof(llama_token));
        ggml_backend_tensor_get(gf_res_prev_active->t_dfly_conf, confidence.data(), 0, confidence.size()*sizeof(float));
        for (size_t s = 0; s < n; ++s) {
            for (int j = 0; j < n_draft; ++j) {
                active[s]->tokens.push_back(ids[j*n + s]);
                active[s]->confidence.push_back(confidence[j*n + s]);
            }
        }
        batch.clear();
        active.clear();
        return true;
    };

    for (auto & r : requests) {
        r.tokens.clear();
        r.confidence.clear();
        if (r.seq_id < 0 || (uint32_t) r.seq_id >= n_seq_max() || (uint32_t) r.seq_id >= target->n_seq_max() ||
            r.pos <= 0 || r.pos > INT32_MAX - n_draft || r.anchor < 0 || (uint32_t) r.anchor >= model.vocab.n_tokens()) {
            continue;
        }
        llama_dfly_inputs::row row;
        if (!target->dfly_take(r.seq_id, r.pos, row)) {
            continue;
        }
        const int idx = llama_batch_ext_add_token(&batch, r.seq_id, r.anchor);
        if (idx < 0 || !batch.set_token_pos(idx, &r.pos) || !batch.set_output(idx, true)) {
            dfly_inputs->rows.clear();
            return false;
        }
        dfly_inputs->rows.emplace_back(std::move(row));
        active.push_back(&r);
        if (active.size() == n_ubatch() && !run()) {
            return false;
        }
    }
    return active.empty() || run();
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    const_cast<llama_model &>(model).wait_loaded();   // fork: LLAMA_ASYNC_LOAD
    if (dfly_inputs && dfly_inputs->rows.empty()) {
        LLAMA_LOG_ERROR("%s: DFly2 requires llama_dfly_draft()\n", __func__);
        return -1;
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    if (!cparams.embeddings_input_dev && batch_inp.has_device_embd()) {
        cparams.embeddings_input_dev = true;
        sched_need_reserve = true;
    }

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    if (split_by_pass_on()) { MATRIX_SPLIT_CTX(ms); matrix_merge_fork(ms, true); }   // fork: an encoder's pass runs on the whole layers

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    g_decode_pass = true;   // fork: an encoder call's passes, as before (process_ubatch's split hooks ask)
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    auto * t_embd_span = ubatch.span ? res->get_embd_span() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = result_backend_fork(this, sched.get(), backend_cpu, t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd_span) {
        output_embd_spans(ubatch, t_embd_span);
    } else if (embd.data && t_embd) {
        ggml_backend_t backend_embd = result_backend_fork(this, sched.get(), backend_cpu, t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = result_backend_fork(this, sched.get(), backend_cpu, t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_nextn();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if ((model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    ggml_backend_t host,   // fork: not null: the results lie in host memory (a pass on the matrices' parts), the scheduler placed none of them
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = host ? host : ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

// fork: a CUDA out-of-memory
// inside a pass comes back from the backend as GGML_STATUS_ALLOC_FAILED (ggml_cuda_oom, ggml-cuda.cu) instead of killing the process. decode then takes
// the whole call back (every position the call added: its later passes cannot be redone on top of the earlier ones' outputs), lowers the pass ceiling
// below and returns 1, and llama_decode / llama_process run the same batch again at once (g_oom_retry): the caller never sees it. The ceiling is in
// tokens x cells, since the pass's attention, mask and their temporaries grow with both: after a failure at T tokens and C cells a pass may have
// T x C x s, s the share that fits (the pool's bytes and the card's free ones, ggml_cuda_oom_fit; 0.9 of it at most, 0.25 at least, 0.5 where it is not known): fewer
// tokens at that context and more at a shorter one (a later short prompt keeps its full passes). It is lowered again at every failure and holds until the next request
// (oom_ceiling_at_request_fork); a pass that cannot shrink any more (k_pass_granule) and still does not fit is an error, not a loop.
static std::atomic<uint64_t> g_oom_tc[2] = {};   // the ceiling, tokens x cells, 0 = none; [1]: a draft's own (its graph is another one: GLM 5.3's draft on 8 GB
                                                // set the target's passes to 1408 tokens)
static std::atomic<bool>     g_oom_lasts[2] = {};  // the ceiling comes from CUDA's own memory with its room at the most: it holds for later requests too
static const bool g_oom_tc_known = llama_var_add_fork("g_oom_tc", [] { return llama_var_text((double) g_oom_tc[0].load()); },   // the token debugger lifts it after a switch that met a refusal
        [](const std::string & s) { uint64_t v = 0; if (!llama_var_parse(s, v)) { return false; } g_oom_tc[0] = v; return true; });
static std::atomic<int>      g_oom_retry { 0 };   // set by decode: the call was taken back, run it again
bool llama_moe_cache_room_oom_fork(int cuda_device);   // llama-moecache-fork.cpp: CUDA's own memory ran out, its room at the pool's tail is to grow (false: at its most)
void llama_moe_cache_room_apply_fork();                 // llama-moecache-fork.cpp: the room asked for, once no graph runs
void llama_moe_cache_vram_oom_fork(int cuda_device, size_t bytes);   // llama-moecache-fork.cpp: the failed request counts as VRAM need outside the pool (declared here, no header edit)
static int fork_cuda_last_oom(int * device, size_t * bytes, double * fit) {   // ggml-cuda.cu: the number of out-of-memory errors it caught, the last one's device, size and the share of the pass that fits
    static int (*fn)(int *, size_t *, double *) = (int (*)(int *, size_t *, double *)) llama_fork_proc("ggml_backend_fork_last_oom_fork");
    return fn ? fn(device, bytes, fit) : 0;
}

// dev, LLAMA_STEP_TIME: host timestamps of a decode call (entry, the graph handed to the scheduler, back from it)
static int64_t g_st_entry = 0, g_st_submit = 0, g_st_back = 0, g_st_ret = 0;
static int64_t g_st_s_gap = 0, g_st_s_prep = 0, g_st_s_sub = 0, g_st_n = 0, g_st_s_tail = 0, g_st_gap_sync = 0, g_st_s_gsync = 0;
int64_t g_st_sync_us = 0;   // dev: time in synchronize() since the last decode call
static bool g_st_one = false, g_st_one_prev = false;   // dev: this call and the one before were 1-token decode calls (only those are counted)
// fork (layer-major FFN half): the super-chunk of a call
// the sub-chunk of the FFN half this call uses (lm-half-fork.h reads it when the graph is built)
static std::atomic<int64_t> g_lm_sub_call{2048};
extern "C" int64_t llama_lm_sub_fork(void) { return g_lm_sub_call.load(); }
// the FFN halves of the call in flight held on their cards (--moe lm-hold-fit), said with the call's upload line: halves held, the most super-chunks of one and
// the smallest, their uploads against their layers' expert bytes (1.0: each uploaded once a call) and the worst layer; the halves not held and why, their uploads
struct lm_hold_stats { int ffn = 0, held = 0, no_class = 0, no_room = 0, no_blocks = 0, ended = 0, ent_max = 0, worst_il = -1; uint32_t k_max = 0, S_min = 0; int64_t back = 0; double up = 0.0, layer = 0.0, worst = 0.0, up_rest = 0.0; };
static lm_hold_stats g_lm_hold;
// the rows a later layer group reads from an earlier one (llama-lmcarry-fork.h): one store, begun by a layer-major call and ended with it (shortcut: one
// store for the process, as the window; a store per context if two contexts ever run layer-major calls at once)
static lm_carry_store_fork g_lm_carry;
extern "C" void * llama_lm_carry_rows_fork(const char * name, size_t row_b, bool write) { return g_lm_carry.rows(name, row_b, write); }
static std::atomic<int64_t> g_lm_carry_in_b{0}, g_lm_carry_in_us{0};   // the carried rows' copies in this call (lm-half-fork.h set_input)
// --moe lm-carry-pin=1 (default off until A/B'd): the carried rows in pinned memory of the output card's host buffer type, as the state rows (llama-lmcarry-fork.h)
static ggml_backend_buffer_type_t g_lm_carry_hb = nullptr;
static const llama_context *      g_lm_carry_owner = nullptr;   // the context whose calls set the hooks: its destructor frees the blocks
static void * lm_carry_pin_alloc(size_t bytes, void ** h) {
    ggml_backend_buffer_t b = g_lm_carry_hb ? ggml_backend_buft_alloc_buffer(g_lm_carry_hb, bytes) : nullptr;
    *h = b;
    static int said = 0;
    if (said++ < 8) { LLAMA_LOG_WARN("%s: layer-major: carried rows: %.1f MiB of %s memory%s\n", __func__, bytes / 1048576.0, g_lm_carry_hb ? ggml_backend_buft_name(g_lm_carry_hb) : "no",
                                     b ? "" : ": not given, pageable rows instead"); }
    return b ? ggml_backend_buffer_get_base(b) : nullptr;
}
static void lm_carry_pin_free(void * h) { ggml_backend_buffer_free((ggml_backend_buffer_t) h); }
static void lm_carry_unpin_fork(const llama_context * ctx) {
    if (ctx != g_lm_carry_owner) { return; }
    g_lm_carry.unpin();
    g_lm_carry.pin_alloc = nullptr; g_lm_carry.pin_free = nullptr;
    g_lm_carry_owner = nullptr; g_lm_carry_hb = nullptr;
}
extern "C" void llama_lm_carry_in_stat_fork(size_t bytes, int64_t us) { g_lm_carry_in_b += (int64_t) bytes; g_lm_carry_in_us += us; }
// fork: a host buffer of a layer-major call (the state rows, the carried rows) asks the RAM pool first: the pool lends what the RAM over the margin does not
// cover (rp_give, repaid at decode start), and the bytes are marked lent for this thread's next allocation (ggml-outside-fork.h: inside the pool's account).
// One rule for every such buffer (bug-log 30, class pool-owner host side: the carried rows, 8 x 873 MiB on Kimi K3.1 32k, were never asked for, stayed for the
// context's life, and RAM fell under the floor inside the prompt with nothing named)
extern "C" void ggml_pheap_lent_fork(bool on);    // ggml-malloc-track-fork.cpp: this thread's next allocations were asked of the pool first
size_t llama_moe_cache_rp_give_fork(size_t bytes, ggml_backend_sched_t sched);   // llama-moecache-fork.cpp (no header edit): drains sched first
size_t llama_moe_mem_available_fork();
// the scheduler of the call that is running: the carried rows are first written after a pass's graph was queued (async); the give drains it first
static ggml_backend_sched_t g_lm_ask_sched = nullptr;
static size_t lm_host_ask_fork(size_t want, const char * what, ggml_backend_sched_t sched) {
    const size_t avail = llama_moe_mem_available_fork(), margin = (size_t) ram_margin_bytes();
    const size_t room = avail > margin ? avail - margin : 0;
    size_t got = 0;
    if (want > room) {
        got = llama_moe_cache_rp_give_fork(want - room, sched);
        LLAMA_LOG_WARN("%s: layer-major: %s %.1f MiB, RAM over the margin %.1f MiB: the RAM pool lent %.1f MiB\n", __func__, what, want / 1048576.0, room / 1048576.0, got / 1048576.0);
    }
    ggml_pheap_lent_fork(true);   // until the caller's allocation is made (ask_end, or the state rows' buffer)
    return got;
}
#if defined(__linux__)
#include <sys/mman.h>
// the carried rows' pageable memory: a mapping of its own, so the pool heap never serves them from the pool's blocks after the pool already gave their bytes
static void * lm_carry_mem_alloc(size_t bytes, void ** h) {
    void * p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { *h = nullptr; return nullptr; }
    *h = p;
    return p;
}
static void lm_carry_mem_free(void * h, size_t bytes) { if (h) { munmap(h, bytes); } }
#endif
static void lm_carry_hooks_fork() {   // once: every new block of the carried rows asks the pool first
    static std::once_flag once;
    std::call_once(once, [] {
        g_lm_carry.ask = [](size_t b, const char * what) -> size_t { return lm_host_ask_fork(b, what, g_lm_ask_sched); };
        g_lm_carry.ask_end = [] { ggml_pheap_lent_fork(false); };
#if defined(__linux__)
        g_lm_carry.mem_alloc = lm_carry_mem_alloc;
        g_lm_carry.mem_free = lm_carry_mem_free;
#endif
    });
}

struct lm_ffn_rows { double b_tok = 0.0, b_full = 0.0; bool one_sub = false; };   // lm_ffn_super's bytes a token (state rows, a sub-chunk's) and its guard
// fork (--moe lm-dense, llama-lmdense-fork.h; logged only for now): each card's dense weights as the compute windows would see them, once a process at the
// first layer-major call. The rule needs one weight buffer a card and the layers' and the head's byte ranges apart (Kimi K3.1: the head, output* created
// before the layers, at the start of CUDA1's buffer); a layer's range spans its tensors' first to last byte, holes are bytes between two ranges.
static void lm_dense_layout_log(const llama_model & model) {
    struct card_l { std::set<ggml_backend_buffer_t> bufs; std::map<int, lm_dense_range> layer; lm_dense_range head; size_t n_t = 0; };
    std::map<ggml_backend_dev_t, card_l> cards;
    auto grow = [](lm_dense_range & r, size_t lo, size_t hi) { if (r.empty()) { r = { lo, hi }; } else { r.lo = std::min(r.lo, lo); r.hi = std::max(r.hi, hi); } };
    for (const auto & nt : model.tensors_by_name) {
        const ggml_tensor * t = nt.second;
        if (!t || !t->buffer || !t->data || ggml_backend_buffer_is_host(t->buffer) || ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) { continue; }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
        if (!dev) { continue; }
        card_l & c = cards[dev];
        c.bufs.insert(t->buffer);
        c.n_t++;
        const size_t lo = (size_t) ((const char *) t->data - (const char *) ggml_backend_buffer_get_base(t->buffer)), hi = lo + ggml_nbytes(t);
        int il = -1;
        if (sscanf(nt.first.c_str(), "blk.%d.", &il) == 1 && il >= 0) { grow(c.layer[il], lo, hi); } else { grow(c.head, lo, hi); }
    }
    for (const auto & [dev, c] : cards) {
        std::vector<std::pair<lm_dense_range, int>> rs;   // -1: the head
        for (const auto & [il, r] : c.layer) { rs.push_back({ r, il }); }
        if (!c.head.empty()) { rs.push_back({ c.head, -1 }); }
        std::sort(rs.begin(), rs.end(), [](const auto & a, const auto & b) { return a.first.lo < b.first.lo; });
        size_t holes = 0, rmin = SIZE_MAX, rmax = 0;
        int overlaps = 0, out_of_order = 0, prev_il = -2;
        for (size_t i = 0; i < rs.size(); ++i) {
            if (i > 0) { if (rs[i].first.lo < rs[i - 1].first.hi) { overlaps++; } else { holes += rs[i].first.lo - rs[i - 1].first.hi; } }
            if (rs[i].second >= 0) { rmin = std::min(rmin, rs[i].first.hi - rs[i].first.lo); rmax = std::max(rmax, rs[i].first.hi - rs[i].first.lo); if (rs[i].second < prev_il) { out_of_order++; } prev_il = rs[i].second; }
        }
        const size_t size = c.bufs.size() == 1 ? ggml_backend_buffer_get_size(*c.bufs.begin()) : 0;
        LLAMA_LOG_WARN("%s: lm-dense layout %s: %zu weight buffer(s)%s, %zu tensors; layers %d-%d (%zu ranges of %.0f-%.0f MiB, %d out of layer order, %d overlaps, holes %.1f MiB)%s; "
                "the windows %s\n", __func__, ggml_backend_dev_name(dev), c.bufs.size(), size ? format(" of %.2f GiB", size / 1073741824.0).c_str() : "", c.n_t,
                c.layer.empty() ? -1 : c.layer.begin()->first, c.layer.empty() ? -1 : c.layer.rbegin()->first, c.layer.size(), rmin == SIZE_MAX ? 0.0 : rmin / 1048576.0,
                rmax / 1048576.0, out_of_order, overlaps, holes / 1048576.0,
                c.head.empty() ? ", no head" : format(", head [%.0f, %.0f) MiB", c.head.lo / 1048576.0, c.head.hi / 1048576.0).c_str(),
                c.bufs.size() == 1 && overlaps == 0 ? "can apply" : "cannot apply (one buffer a card, ranges apart)");
    }
}

static uint32_t lm_ffn_super(const llama_model & model, uint32_t n_all, uint32_t lm_super_opt, int64_t state_w, lm_ffn_rows * rows = nullptr) {
    // the FFN half's bytes a token (its rows of the k experts: gate, up, activation, down out; the state rows in and out and the mix), 10% over:
    // Qwen3.8 measured 0.278 MiB at 4096 tokens, this gives 0.317. state_w: the state's floats a token (hc x n_embd, K3.1 2 x n_embd)
    const auto & hp = model.hparams;
    const double hcm = (double) state_w / (double) hp.n_embd;
    // the shared experts' rows too (GLM5-Next, DeepSeek-V4.1, Qwen3.8 run them in the same half): gate, up, activation of n_ff_shexp each, one n_embd out
    const double shx = hp.n_ff_shexp > 0 ? (double) std::max<uint32_t>(1, hp.n_expert_shared) * (3.0 * (double) hp.n_ff_shexp + (double) hp.n_embd) : 0.0;
    const double b_full = 1.1 * 4.0 * ((double) hp.n_expert_used() * (3.0 * (double) hp.n_ff_exp() + (double) hp.n_embd) + shx + 3.0 * hcm * (double) hp.n_embd);
    // sub-chunks (every builder with the FFN halves builds the loop: lm_ffn_half_fork): a token costs its state rows (the input's device copy and the copy written
    // in place), one sub-chunk of s tokens costs the experts' rows, b_full x s. The room R the pool lends: S = (R - b_full x s) / b_tok tokens a super-chunk, and
    // each super-chunk uploads the layer's experts again: k = ceil(N / S) uploads of the expert set a call (Qwen3.8 14k, 6.8 GiB sim card:
    // FFN time = 25.5 s + uploads / 18 GB/s; k 2, 4, 20 = 119, 238, 1160 GB in 32, 35-55, 83-96 s). --moe lm-sub=s fixes s; --moe lm-pick=H the rule (test):
    //   0: s 2048;  1: the largest s of the minimum k;  2: s 256;  3: the minimum k, equal super-chunks, s the largest beside them;  4: as 3 at k + 1;  5: 3 rounded down to a power of 2
    const int64_t sub_opt = llama_live_opt([]() -> int64_t { const char * e = llama_moe_get_opt("lm-sub"); return e && atoi(e) > 0 ? (int64_t) atoi(e) : (int64_t) 0; });
    static const int     pick    = [] { const char * e = llama_moe_get_opt("lm-pick"); return e ? atoi(e) : 3; }();   // 3: the fewest super-chunks, equal sizes (Qwen3.8 1-card sim 14k, same session: 520/546 vs rule 0 456/481 i/s)
    const double b_tok = 1.1 * 4.0 * 2.0 * hcm * (double) hp.n_embd;
    uint32_t llama_moe_cache_lm_super_fork(uint32_t n, uint32_t cells_end, double bytes_tok, double fixed);
    // Suspected, not yet seen in a run: a layer larger than the card's pool (the planner's lm_chunk_max(in, 1) == 0: it does not stay even alone; K3.1, 5.5 GiB
    // a layer in 5-8 entries) goes through the ring entry by entry, a later entry taking an earlier one's blocks, while the stream plans, uploads and frees each
    // entry once a pass. A second sub-chunk visits the entries again in the same pass and could read experts already replaced (lm-plan-once assumes the layer
    // stays). Guard: such a layer runs one sub-chunk a super-chunk, the super-chunk sized with the experts' rows counted per token, each entry once a pass as in a
    // prompt pass. A layer that stays (Qwen3.8 at 2 or 6 entries) keeps the sub-chunks. An explicit --moe lm-sub keeps them too (the A/B of the guard:
    // K3.1 true PPL with and without lm-sub=2048). shortcut: a guard on the layer's size, upgrade to an entry-major FFN half (each entry over all sub-chunks)
    int llama_moe_cache_lm_entries_fork();
    const bool one_sub = sub_opt <= 0 && llama_moe_cache_lm_entries_fork() > 1 && [&] {
        lm_in in;
        return llama_moe_cache_lm_in_fork(n_all, 0, n_all, (uint32_t) hp.n_layer(), (double) state_w * sizeof(float), in) && lm_chunk_max(in, 1) == 0;
    }();
    if (rows) { rows->b_tok = b_tok; rows->b_full = b_full; rows->one_sub = one_sub; }
    if (lm_super_opt > 0) { const uint32_t S = std::min(lm_super_opt, n_all); g_lm_sub_call = one_sub ? (int64_t) S : sub_opt > 0 ? sub_opt : 2048; return S; }
    // the room with no sub-chunk, not capped at the call (a cap at n_all gave MiMo 12 GB 483 MiB of 1430, then 256-token super-chunks:)
    const uint32_t S0 = llama_moe_cache_lm_super_fork(1u << 30, 0, b_tok, 0.0);
    if (S0 == 0) { g_lm_sub_call = sub_opt > 0 ? sub_opt : 2048; return n_all; }
    const double R = (double) S0 * b_tok;
    if (one_sub) {
        // the fewest super-chunks the room allows, equal sizes (as rule 3): each one streams the layer once
        const uint32_t S_max = (uint32_t) std::max(256.0, std::min((double) n_all, std::floor(R / (b_tok + b_full))));
        const uint32_t k = (n_all + S_max - 1) / S_max, S = (n_all + k - 1) / k;
        g_lm_sub_call = S;
        LLAMA_LOG_WARN("%s: a layer larger than the pool, in %d entries: one sub-chunk a super-chunk, room %.0f MiB: super-chunk %u (%u a call)\n", __func__, llama_moe_cache_lm_entries_fork(), R / 1048576.0, S, (n_all + S - 1) / S);
        return S;
    }
    auto S_of = [&](double s) { return (uint32_t) std::max(256.0, std::min((double) n_all, std::floor((R - b_full * s) / b_tok))); };
    auto k_of = [&](double s) { const uint32_t S = S_of(s); return (n_all + S - 1) / S; };
    int64_t s = 2048;
    uint32_t S = 0;
    const int64_t s_min = 256;
    const uint32_t k_min = k_of((double) s_min);
    auto bal = [&](uint32_t k, bool pow2) {   // equal super-chunks of k, the largest s beside one of them
        const uint32_t Sb = (n_all + k - 1) / k;
        int64_t sb = (int64_t) std::floor((R - b_tok * (double) Sb) / b_full);
        if (pow2) { int64_t p2 = s_min; while (p2 * 2 <= sb) { p2 *= 2; } sb = p2; }
        sb = std::max<int64_t>(s_min, std::min<int64_t>(sb, Sb));
        s = sb; S = Sb;
    };
    if (sub_opt > 0)    { s = sub_opt; }
    else if (pick == 1) { s = s_min; for (int64_t c = 8192; c >= s_min; c /= 2) { if (k_of((double) c) == k_min) { s = c; break; } } }
    else if (pick == 2) { s = s_min; }
    else if (pick == 3) { bal(k_min, false); }
    else if (pick == 4) { bal(k_min + 1, false); }
    else if (pick == 5) { bal(k_min, true); }
    if (S == 0) { S = S_of((double) s); }
    g_lm_sub_call = s;
    LLAMA_LOG_WARN("%s: lm-pick %d: room %.0f MiB, k_min %u: sub-chunk %lld, super-chunk %u (%u a call)\n", __func__, pick, R / 1048576.0, k_min, (long long) s, S, (n_all + S - 1) / S);
    LLAMA_LOG_WARN("layer-major chunks: pick=%d room_mib=%.0f k_min=%u sub=%lld super=%u per_call=%u\n", pick, R / 1048576.0, k_min, (long long) s, S, (n_all + S - 1) / S);
    return S;
}

// every prompt call's estimator inputs and both estimates, forced rows too (estimator per strategy, unit tests from winning runs): one line a
// call that a test can rebuild an lm_in from (sums over the layers, per card the pool line and link), whatever rule picked the mode
static void lm_est_log(const char * rule, const lm_in & in, uint32_t pass_cap, double t_lm, double t_pass, uint32_t k_lm, uint32_t chunk) {
    double S = 0, M = 0, D = 0, Df = 0, Smax = 0, sb = 0;
    for (const auto & x : in.layers) { S += x.S; M += x.M; D += x.D; Df += x.Df; Smax = std::max(Smax, x.S); sb = std::max(sb, x.state_b); }
    std::string cards;
    for (size_t c = 0; c < in.cards.size(); ++c) {
        int nl = 0; for (const auto & x : in.layers) { nl += x.card == (int) c; }
        cards += format(" card%zu=%.0f/%.0f/%.4f/%.2f/%d", c, in.cards[c].free_b / 1048576.0, in.cards[c].lend_a / 1048576.0, in.cards[c].lend_b / 1048576.0, in.cards[c].link_gbs, nl);
    }
    LLAMA_LOG_WARN("DECISION lm_inputs: rule=%s n=%u cap=%u pass_cap=%u layers=%zu S_gb=%.3f M_gb=%.3f D_gb=%.3f Df_gb=%.3f Smax_gb=%.3f state_b=%.0f ssd_gbs=%.2f tok_us=%.2f entry_us_tok=%.3f graph_us=%.0f hold_gb=%.3f churn_fix=%.2f max_entries=%d est_lm_s=%.2f k_lm=%u chunk=%u est_passes_s=%.2f cards(free_mib/lend_a_mib/lend_b_mib_tok/link_gbs/layers):%s\n",
            rule, in.n, in.cap, pass_cap, in.layers.size(), S / 1e9, M / 1e9, D / 1e9, Df / 1e9, Smax / 1e9, sb, in.ssd_gbs, in.tok_us, in.entry_us_tok, in.graph_us, in.hold_b / 1e9, in.churn_fix,
            in.max_entries, t_lm / 1e6, k_lm, chunk, t_pass / 1e6, cards.c_str());
}

// fork: the pass planner for a context on the joint device (every matrix cut over the cards; --moe pass-planner=0: the stock rule's passes)
static bool joint_plan_on_fork(const llama_model & model, const llama_cparams & cparams) {
    const bool on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("pass-planner"); return !e || atoi(e) != 0; });
    return on && !cparams.moe_cache && !cparams.ctx_other && !cparams.embeddings && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR;
}
// Asked before every prompt pass: the length of the next pass of `left` tokens behind cells0 cells, none above fit (the reserved pass). The shared planner
// (plx_schedule, llama-passbalance-fork.h) searches the passes with the least time by the model fitted to this context's own passes (ppx_cut_model: a fixed
// part, a token, the cells its attention kinds read at this position); the next pass is one of that many equal passes (a pass of another length has its
// graph built again). No model yet (the first passes of a start): the fewest passes that fit.
static uint32_t joint_pass_next_fork(const llama_context * ctx, const llama_model & model, const llama_cparams & cparams, uint32_t left, uint32_t cells0, uint32_t fit, int pass_i) {
    std::lock_guard<std::mutex> lk(g_joint_plan_mu);
    joint_plan_state & st = g_joint_plan[ctx];
    const pass_att_elems e = pass_att_elems_of(model);
    const double win = (double) model.hparams.n_swa;
    const ppx_cut_model m = ppx_cut_fit(st.ran, st.host_us + st.one_us);
    const auto cost = [&](uint32_t done, uint32_t p) { plx_pass x; x.us = ppx_cut_us(m, p, ppx_cut_elems(e.whole, e.win, win, (double) cparams.n_ubatch, (double) cells0 + done + p)); return x; };
    uint32_t k = (left + fit - 1) / fit;
    if (m.ok) { const std::vector<plx_pass> v = plx_schedule(left, fit, KVZ_LEAST_PASS, llama_pass_border_step_fork(), 0.0, cost); if (!v.empty()) { k = (uint32_t) v.size(); } }
    const uint32_t len = (left + k - 1) / k;
    double all_us = 0.0;
    for (uint32_t done = 0; m.ok && done < left; done += len) { all_us += cost(done, std::min(len, left - done)).us; }
    st.est_us = m.ok ? cost(0, std::min(len, left)).us : 0.0;
    std::string res = "no cost of a cell measured yet";
    if (const uint32_t best = ppx_cut_best_pass(m, e.whole, e.win); best > 0) {
        const double now_us = ppx_cut_prompt_us(m, e.whole, e.win, win, cells0 + left, cparams.n_ubatch), best_us = ppx_cut_prompt_us(m, e.whole, e.win, win, cells0 + left, best);
        res = format("the best reserve by calculation %u tokens (this prompt %.0f ms against %.0f ms with the reserve now: %s)", best, best_us / 1e3, now_us / 1e3,
                now_us > 1.03 * best_us ? "more than 3 % apart" : "within 3 %, the reserve stays");
    }
    LLAMA_LOG_WARN("DECISION pass_planner: pass %d: tokens=%u cells=%u fit=%u passes=%u est_ms=%.0f by=%s next pass %u tokens (est %.0f ms, attention %s); a pass costs %.1f ms fixed "
            "(host %.1f + a one-token pass %.1f), %.1f us a token, %.3f ns a token and cell in %d whole-context layers, %.3f ns in %d window layers (window %u + reserve %u cells), "
            "%d recurrent layers; %s\n", pass_i, left, cells0, fit, k, all_us / 1e3, m.ok ? "measured passes" : "fit only (no pass measured yet)", std::min(len, left), st.est_us / 1e3,
            e.whole * ((double) cells0 + len) >= e.win * std::min((double) cells0 + len, win + cparams.n_ubatch) ? (e.whole + e.win > 0.0 ? "whole" : "recurrent") : "window",
            m.fixed_us / 1e3, st.host_us / 1e3, st.one_us / 1e3, m.tok_us, m.elem_us * e.whole * 1e3, e.n_whole, m.elem_us * e.win * 1e3, e.n_win, model.hparams.n_swa,
            cparams.n_ubatch, e.n_recr, res.c_str());
    return len;
}

// --moe pass-bias=N on a test server (run.py run -plannerbias): every prompt call runs the planner's pass N tokens longer or shorter (ppx_bias_pass), so one loaded model shows
// whether the pick was the best. Read at each call: /moe-opts changes it between requests
static bool pass_bias_on(int & bias) { const char * e = llama_moe_get_opt("pass-bias"); bias = e ? atoi(e) : 0; return e != nullptr; }
// --moe pass-len=N (the token debugger, the planner module): every pass of a prompt call has N tokens over all cards, as given (on no step), at most what
// fits. 0 or no value: the planner's own length. Read at each call, so a stretch of the prompt can run again with another length
static uint32_t pass_len_forced() { const char * e = llama_moe_get_opt("pass-len"); return e ? (uint32_t) std::max(0, atoi(e)) : 0u; }

static thread_local int g_tokdbg_depth = 0;   // decode calls itself for the stretches of a pass plan: the token debugger sees the outermost call only

llama_batch_ext llama_batch_part_fork(const llama_batch_ext & b, size_t from, size_t to);   // llama-batch.cpp
// fork: the cells the KV holds before a call. One user: up to its last position. Several users in one store (--kv-unified): their lengths add up (a start two of
// them share counts for both: an upper bound, a pass sized by it fits). A store each: the longest one
static uint32_t kv_cells_held_fork(const llama_memory_i * memory, const llama_cparams & cparams) {
    uint32_t sum = 0, most = 0;
    for (uint32_t sq = 0; sq < std::max<uint32_t>(1, cparams.n_seq_max); ++sq) {
        const uint32_t n = (uint32_t) (std::max<llama_pos>(memory->seq_pos_max((llama_seq_id) sq), -1) + 1);
        sum += n; most = std::max(most, n);
    }
    return cparams.kv_unified ? sum : most;
}
int llama_context::decode(const llama_batch_ext & batch_inp) {
    {   // fork: the token debugger (--moe token-debug, POST /moe/debug; src/llama-moestate-fork.cpp): the main context's outermost call is noted with its position
        // and time, for the figures of the stretch between two stops (the server waits before it puts a call together). A draft's context is not noted
        // The planner module (--moe planner-module, src/llama-planmod-fork.h) gets what the engine watches before this call reads its options
        void llama_tokdbg_call_fork(int64_t pos, int32_t n_tokens);   // src/llama-moestate-fork.cpp (no header edit)
        void llama_planmod_step_fork(int64_t cells, int64_t tokens);
        void llama_decision_pos_fork(int64_t pos);   // src/llama-impl.cpp
        const bool main_call = !(cparams.ctx_other != nullptr && !cparams.moe_cache) && !batch_inp.tokens.empty();
        const int64_t pos = main_call && memory ? (int64_t) kv_cells_held_fork(memory.get(), cparams) : 0;
        if (main_call) { llama_decision_pos_fork(pos); }   // a sub-call of a longer prompt call too: its lines carry its own position
        if (g_tokdbg_depth == 0 && main_call) {
            llama_planmod_step_fork(pos, (int64_t) batch_inp.tokens.size());
            llama_tokdbg_call_fork(pos, (int32_t) batch_inp.tokens.size());
        }
    }
    struct tokdbg_depth_t { tokdbg_depth_t() { g_tokdbg_depth++; } ~tokdbg_depth_t() { g_tokdbg_depth--; } } tokdbg_depth;
    // fork: the rows all passes of this prompt gather from lazy row tables, read from here on beside the planning and the passes (llama-rowread-fork.cpp). The outermost call only: its parts find them
    if (g_tokdbg_depth == 1 && !cparams.ctx_other && memory && batch_inp.tokens.size() > k_pass_granule && llama_rowread_call_has_fork((int) model.arch)) {
        const size_t n = batch_inp.tokens.size();
        std::vector<llama_token> tok(n);
        std::vector<llama_seq_id> sid(n);
        std::vector<llama_seq_id *> sidp(n);
        std::vector<int32_t> nsi(n, 1);
        // a call that runs as one pass has nothing to read ahead for: its pass asks for the same rows in one sorted read, which is faster than the call's pieces (Agnes on one card, table on
        // the drive: 3546 tokens/s against 3202)
        const bool passes = cparams.pipeline_parallel || n > cparams.n_ubatch || n > llama_moe_cache_pass_fit_fork(kv_cells_held_fork(memory.get(), cparams) + (uint32_t) n, cparams.n_ubatch);
        bool plain = passes;   // tokens of one sequence each; pictures and shared tokens: their passes ask for themselves
        for (size_t i = 0; i < n && plain; ++i) {
            const auto & t = batch_inp.tokens[i];
            plain = t.id >= 0 && !t.has_embd && t.seq_ids.size() == 1;
            if (plain) { tok[i] = t.id; sid[i] = *t.seq_ids.begin(); sidp[i] = &sid[i]; }
        }
        if (plain) {
            llama_ubatch call = {};
            call.n_tokens = (uint32_t) n; call.token = tok.data(); call.n_seq_id = nsi.data(); call.seq_id = sidp.data();
            llama_rowread_call_tokens_fork((int) model.arch, model, memory.get(), call);
        }
    }
    // --moe draft-check: 1 the weights and the memory below, 2 without the weights' read back (GB a call)
    if (cparams.ctx_other && !cparams.moe_cache && !g_draft_w.empty() && !draft_restore_fork(cparams.ctx_other)) { return -1; }   // fork: the weights back from the prompt's lend
    if (cparams.ctx_other && !g_draft_exps.empty()) { draft_exps_refresh(this, (int64_t) batch_inp.tokens.size()); }
    if (!g_draft_w_ref.empty() && atoi(moe_opt("draft-check")) == 1) { synchronize(); draft_weights_check(cparams.ctx_other ? "draft" : "target", (int) batch_inp.tokens.size()); }
    const draft_watch_scope watch(!g_draft_w_ref.empty() && cparams.ctx_other ? this : nullptr);
    llama_force_window_call_fork((int64_t) batch_inp.tokens.size());   // --moe force-from/force-len: the call the forced options are weighed against
    GGML_EV_SCOPE(GGML_EV_DECODE, "llama_decode", (int64_t) batch_inp.tokens.size());   // dev event log: one span a decode call, tokens in a0
    { size_t llama_moe_cache_bell_room_fork(ggml_backend_sched_t sched); if (cparams.moe_cache) { llama_moe_cache_bell_room_fork(sched.get()); } }   // bells short of memory: the RAM pool gives room, graphs drained first (bug-log 37)
    static const bool st_on_d = getenv("LLAMA_STEP_TIME") != nullptr;
    if (st_on_d) { g_st_entry = ggml_time_us(); g_st_submit = 0; g_st_one_prev = g_st_one; g_st_one = batch_inp.tokens.size() == 1; g_st_gap_sync = g_st_sync_us; g_st_sync_us = 0; }
    moe_decoded = true;
    // fork: the shared pass planner (llama-passbalance-fork.h). A call runs one pass length (the KV cache cuts all of its passes at once), so a plan with several
    // lengths runs one stretch of equal passes a sub-call; the rest is planned again after each, with the cards' speeds measured by then. A prompt only: one sequence, the output on its last token
    const bool joint_loop = joint_plan_on_fork(model, cparams);   // the joint device: one pass a sub-call, the planner asked before each (joint_pass_next_fork)
    int bias = 0;
    const bool bias_on = pass_bias_on(bias);   // a biased call runs one length: no stretches of the plan
    const uint32_t pass_len = pass_len_forced();   // so does a call with a forced length
    if (bias == 0 && pass_len == 0 && !g_split_sub && g_plan_len == 0 && (cparams.moe_cache || joint_loop) && memory && !cparams.ctx_other && !cparams.embeddings && batch_inp.tokens.size() >= 1024 && !pipe_plan_set(model, cparams)) {   // the pipeline: one call, its passes overlap
        const auto & tk = batch_inp.tokens;
        const uint32_t n = (uint32_t) tk.size();
        bool ok = tk[0].seq_ids.size() == 1;
        for (uint32_t i = 0; ok && i < n; ++i) { ok = tk[i].seq_ids == tk[0].seq_ids && (!tk[i].output || i == n - 1); }
        uint32_t off = 0, last_off = 0;
        int joint_i = 0;
        while (ok && off < n) {
            uint32_t llama_moe_cache_dense_pass_pick_fork(uint32_t n, uint32_t cells0, uint32_t fit, bool say, std::vector<uint32_t> * passes);   // llama-moecache-fork.cpp (no header edit)
            const uint32_t left = n - off, cells0 = kv_cells_held_fork(memory.get(), cparams);
            const uint32_t call_cap = g_pass_cap_fork > 0 ? std::min(cparams.n_ubatch, g_pass_cap_fork) : cparams.n_ubatch;   // after a refusal the plan itself keeps to the smaller pass: cut at the cap behind it, 6656 planned tokens ran as 6592 and 64
            uint32_t call_fit = 0;
            std::vector<uint32_t> plan;
            uint32_t run = 0, len = 0;
            if (joint_loop) {
                len = joint_pass_next_fork(this, model, cparams, left, cells0, cparams.n_ubatch, ++joint_i);
                run = std::min(left, len);
                plan.assign(1, run);
            } else {
            pass_att_set(model, kv_type_k);
            llama_moe_cache_pp_cells_fork((uint64_t) cells0 + left);
            (void) llama_dsplit_plan_get_fork(model, std::min(left, cparams.n_ubatch));   // the split model's inputs at this call's cells: the passes are priced with them
            if (left >= 1024) {
                call_fit = std::min(call_cap, llama_moe_cache_pass_fit_fork(cells0 + left, call_cap));
                llama_moe_cache_dense_pass_pick_fork(left, cells0, call_fit, off > 0, &plan);
            }
            len = plan.empty() ? 0 : plan[0];
            for (uint32_t v : plan) { if (v + 1 < len || v > len + 1) { break; } run += v; len = std::max(len, v); }   // the grid rounds by one token
            }
            if (off == 0 && (plan.empty() || run == left)) { break; }   // one length: the call as it is
            if (off == 0 && !joint_loop) { llama_moe_cache_dense_pass_pick_fork(left, cells0, call_fit, true, nullptr); }   // the whole plan in the log: only its rest was
            if (run == 0) { run = left; len = left; }
            llama_batch_ext sub = llama_batch_part_fork(batch_inp, off, off + run);
            g_plan_len = len;
            const int r = decode(sub);
            g_plan_len = 0;
            if (r != 0) {
                if (off == 0) { return r; }
                LLAMA_LOG_ERROR("%s: the pass plan's stretch of %u tokens failed (%d) after %u tokens of this call ran: the call fails\n", __func__, run, r, off);
                return -2;
            }
            last_off = off; off += run;
        }
        if (off > 0) {
            if (last_off > 0 && tk[n - 1].output) {   // the output of the last stretch: its index in the call
                std::vector<int32_t> head(output_ids.begin(), output_ids.begin() + (n - last_off));
                std::fill(output_ids.begin(), output_ids.end(), -1);
                std::copy(head.begin(), head.end(), output_ids.begin() + last_off);
            }
            return 0;
        }
    }
    // fork (--moe split-pass, default 1; 2 = equal passes, 0 = the old pass, A/B; dense split forced): a prompt pass of the dense split was cut by the ONE-card limit, so
    // with two cards each computed about half of what its buffers hold, for every upload of the experts. Here a call is run pass by pass, each pass sized
    // just before it runs: the expert card (fastest link) takes the whole one-card limit, every other card what it finishes in the expert card's time
    // (the zero-wait rule, llama-dsplit-fork.cpp dsplit_zw; llama_dsplit_pass_size_fork), the last pass what is left. The step of the pass before runs
    // first, so the other cards' tokens follow the measured times pass by pass.
    // (The KV cache cuts every pass of a call when the call starts, so per-pass sizes need one call per pass.) Only for one sequence whose only output
    // is its last token (a prompt): the earlier passes' outputs would be lost, and a failed later pass cannot take back the earlier ones (KDA state).
    if (!g_split_sub && cparams.moe_cache && memory && !cparams.embeddings && batch_inp.tokens.size() > cparams.n_ubatch) {
        // default OFF now: with the equal dense-time shares the share-cut split beat the loop (Qwen3.8 60k 1991 vs 1843, GLM 3.0 708-755 vs 696
        // prompt t/s), and the loop's big lends left GLM's pools short: a 10336-token call at 62.5k cells found no KV slot and failed (bug log). --moe split-pass=1: on
        static const int  split_pass = [] { const char * e = llama_moe_get_opt("split-pass"); return e ? atoi(e) : 0; }();
        static const bool forced     = [] { const char * e = llama_moe_get_opt("dense-split"); return e && strcmp(e, "1") == 0; }();
        const auto & tk = batch_inp.tokens;
        const int32_t n = (int32_t) tk.size();
        // llama_dsplit_max_pass_fork says whether passes beyond the micro-batch are allowed at all: it is also what the sliding-window ring was sized for
        // (no bigger pass for models with sliding-window layers: their ring holds n_swa + the micro-batch, a bigger pass finds no slot)
        bool ok = split_pass > 0 && forced && llama_dsplit_ready_fork(model) && tk[0].seq_ids.size() == 1 && llama_dsplit_max_pass_fork(&model, cparams.n_ubatch) > cparams.n_ubatch;
        for (int32_t i = 0; ok && i < n; ++i) {
            ok = tk[i].seq_ids == tk[0].seq_ids && (!tk[i].output || i == n - 1);
        }
        if (ok) {
            const uint32_t cap = cparams.n_ubatch;
            llama_dsplit_note_limit_fork(cap);
            llama_dsplit_note_card_max_fork(cap);
            int32_t off = 0, last_off = 0, k = 0;
            int32_t cnt_fit = 0;   // set when the pool refused a pass: the largest pass that fit since (0: none refused in this call)
            int oom_k = 0;         // passes a CUDA out-of-memory took back in this call (each runs again under the ceiling, g_oom_tc)
            bool ran = false;      // a pass ran since the last balance step (a refused pass is no measurement)
            g_split_sub = true;
            while (off < n) {
                if (ran && llama_dsplit_prev_split_fork()) {   // the pass just run: its balance step now, before the next pass is sized
                    ggml_backend_sched_synchronize(sched.get());
                    llama_dsplit_pass_done_fork();
                }
                ran = false;
                // the biggest pass now: the expert card (fastest link) takes the whole one-card limit, every other card what it keeps up with (its balanced
                // tokens, at most the limit). split-pass=1: every pass that big, the rest of the call in a last pass. split-pass=2: the fewest passes that
                // size allows, all of the same size (the measured 60k GLM 3.0 run: a short last pass costs the experts' whole upload, 3.2 s for 1974
                // tokens, where 15k-token passes take 6.5 s; equal passes leave no pass that short and need no more passes).
                const int32_t R = n - off;
                // The card limit of THIS pass: the most tokens the expert card's range can take now. The pool holds the cached experts, the pass's graph (lent)
                // and the request's KV, which grows with every pass (15 KiB per token per card on Qwen3.8-Flash-Next): the pass of the context's card limit can
                // stop fitting as the prompt goes on (a 31k pass at 68k cells needed 20.5 GiB lent + the KV, refused). Every pool's fit
                // (llama_moe_cache_pass_fit_fork, the planner's per-pool cap: measured graph bytes per token against what the pool lends beside the KV of the
                // pass's cells) bounds the pass; when it binds, the card limit is scaled down until the pass it gives fits, so the expert card still takes its
                // whole (smaller) limit and the others their balanced share. Each step shrinks the limit, so the walk ends.
                uint32_t cap_p = cap;
                uint32_t W = llama_dsplit_pass_size_fork(cap_p);
                for (uint32_t fit = llama_moe_cache_pass_fit_fork(W, W); fit < W && cap_p > 1; fit = llama_moe_cache_pass_fit_fork(W, W)) {
                    cap_p = std::max<uint32_t>(1, (uint32_t) ((uint64_t) cap_p * fit / W));
                    W = llama_dsplit_pass_size_fork(cap_p);
                }
                if (cnt_fit > 0 && (int32_t) W > cnt_fit) {   // a pool refused a bigger pass in this call
                    cap_p = std::max<uint32_t>(1, (uint32_t) ((uint64_t) cap_p * (uint64_t) cnt_fit / W));
                    W = llama_dsplit_pass_size_fork(cap_p);
                }
                llama_dsplit_note_limit_fork(cap_p);
                int32_t cnt = std::min<int32_t>((int32_t) W, R);
                if (split_pass == 2) {
                    const int32_t k_r = (R + (int32_t) W - 1) / (int32_t) W;
                    cnt = (R + k_r - 1) / k_r;
                }
                LLAMA_LOG_WARN("%s: dense split pass %d: %d tokens (pass limit %u = the expert card's card limit %u + what the others keep up with%s%s%s), %d of %d left\n",
                        __func__, ++k, cnt, W, cap_p, split_pass == 2 ? "; equal passes" : "", "",
                        cap_p < cap ? format("; the card limit %u of the context does not fit the pools now", cap).c_str() : "", R - cnt, n);
                llama_batch_ext sub = llama_batch_part_fork(batch_inp, off, off + cnt);
                const int r = decode(sub);
                size_t need = 0, room = 0;
                if (r != 0 && llama_moe_cache_refusal_fork(&need, &room) && room > 0 && room < need) {
                    // A pool refused the pass (its graph and the KV of its cells do not fit). Not the call: the same pass again, smaller by room / need (the graph
                    // grows about linearly with the tokens; a second refusal shrinks again), so the server never halves the whole call (a refused
                    // 31k pass sent the server into calls of 3-19k tokens, every pass of them small). The failed sub-call took its cells back (decode's rollback).
                    const int32_t c2 = (int32_t) ((double) cnt * (double) room / (double) need);
                    if (c2 > 0 && c2 < cnt) {
                        LLAMA_LOG_WARN("%s: dense split pass %d refused by a pool (needs %.0f MiB, room %.0f MiB): again with %d tokens\n", __func__, k, need / 1048576.0, room / 1048576.0, c2);
                        cnt_fit = c2;
                        --k;
                        continue;
                    }
                }
                if (r == 1 && g_oom_retry.exchange(0) && ++oom_k <= 8) {   // a CUDA out-of-memory took this pass back (decode): the same pass again, under the ceiling
                    --k;
                    continue;
                }
                if (r != 0) {
                    g_split_sub = false;
                    if (off == 0) { return r; }
                    LLAMA_LOG_ERROR("%s: dense split pass %d failed (%d) after %d tokens of this call ran: the call fails\n", __func__, k, r, off);
                    return -2;
                }
                last_off = off;
                off += cnt;
                ran = true;
            }
            g_split_sub = false;
            if (last_off > 0 && tk[n - 1].output) {   // the output of the last pass: its index in the call, not in the pass
                const int32_t cnt = n - last_off;
                std::vector<int32_t> head(output_ids.begin(), output_ids.begin() + cnt);
                std::fill(output_ids.begin(), output_ids.end(), -1);
                std::copy(head.begin(), head.end(), output_ids.begin() + last_off);
            }
            return 0;
        }
    }
    if (!fork_resident_checked) {
        fork_resident_checked = true;
        bool all_gpu = !cparams.moe_cache && !model.tensors_by_name.empty();
        for (const auto & kv : model.tensors_by_name) {
            const ggml_tensor * t = kv.second;
            if (!all_gpu) { break; }
            if (!t || !t->buffer || kv.first == "token_embd.weight") { continue; }   // the input embedding stays in host memory in stock too
            ggml_backend_dev_t d = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
            all_gpu = d != nullptr && ggml_backend_dev_is_gpu(d);
        }
        const char * rx = moe_opt("resident-exit");   // --moe resident-exit=0 keeps the hooks for a model that sits in VRAM (A/B of this exit)
        const char * fo = moe_opt("fork-off");        // --fork off: the same exit whatever the placement is
        if ((all_gpu && (!rx || atoi(rx) != 0)) || (fo && atoi(fo) != 0)) {
            fork_resident = true;
        }
        if (fork_resident) {
            thr.on  = false;   // the decode and batch thread tuners: no CPU op in the graph
            thrb.on = false;
            LLAMA_LOG_INFO("%s: the fork's per-call hooks are skipped (stock path): %s\n", __func__, fo && atoi(fo) != 0 ? "--fork off" : "all weights are on the GPU and there is no expert cache");
        }
    }
    { void llama_moe_rows_fork(const llama_model &); llama_moe_rows_fork(model); }   // a row table left in the no-access space: rows from the file (once)
    {   // lookup-table rows in the CPU backend's own multiplies (llama-moecache-fork.cpp). A server whose start measures the decode thread count (thread_start_due)
        // gets the hook alone here: its picks are timed when that count is known, on it (thread_tune_feed)
        void llama_cpu_rows_hook_fork(const llama_model *, ggml_backend_t, int, bool);
        llama_cpu_rows_hook_fork(thread_start_due(this) ? nullptr : &model, backend_cpu, (int) cparams.n_threads, !cparams.moe_cache);
    }
    if (!cparams.moe_cache) { void llama_moe_cpu_pool_fork(const llama_model &); llama_moe_cpu_pool_fork(model); }   // no card: RAM pool + streamed dense (once; llama-moecache-fork.cpp)
    llama_moe_uniq_start(model);   // --moe uniqdump=PATH: the full expert set of every request (llama-moecache-fork.cpp)
    llama_moe_uniq_step((int) batch_inp.tokens.size());
    if (!fork_resident && !cparams.moe_cache && !moe_observe_started && !moe_cache_defer) {
        moe_observe_started = true;
        llama_moe_observe_start(model);
    }
    if (moe_observe_started && batch_inp.tokens.size() <= 8) {   // the answer, not the question: prompt batches are not counted (and do not use up the step budget)
        llama_moe_observe_step();
    }
    if (cparams.moe_cache && !cparams.moe_cache_started && !moe_cache_defer) {
        cparams.moe_cache_started = true;
        // default on; the pool decides whether there is anything to lend. Not without the block pool (--moe pool=0, or router prediction: per-layer cache tensors,
        // llama_moe_cache_init_fork): nothing lends the graphs back, so their buffers stay (Kimi K3.1 with pred-top: the cache filled them, the reserve crashed the load)
        // the predictor keeps the block pool, which lends as without it; --moe pred-pool=0: the old per-layer layout (pre_pool_alias_fork)
        const bool   alias     = pre_pool_alias_fork(cparams.moe_predict);
        { void llama_mem_ledger_fork(const char *); llama_mem_ledger_fork("the cache's start, before the graphs' buffers go back"); }
        extern std::map<ggml_backend_dev_t, size_t> g_dense_graph_b_fork; extern size_t g_dense_pass_fork; extern std::map<ggml_backend_dev_t, size_t> g_dense_draft_b_fork;   // llama-moecache-fork.cpp (dense_pool_start)
        g_dense_pass_fork = cparams.n_ubatch;
        g_dense_draft_b_fork.clear();
        if (buf_h_nextn_dev) { g_dense_draft_b_fork[ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf_h_nextn_dev.get()))] += ggml_backend_buffer_get_size(buf_h_nextn_dev.get()); }   // the rows an MTP draft reads
        if (alias) {   // the compute buffers go back to the devices first: the pool is sized with that memory and lends it back to the graphs
            for (auto & be : backends) {
                if (ggml_backend_dev_is_gpu(ggml_backend_get_device(be.get()))) {
                    ggml_backend_sched_set_external_buffer(sched.get(), be.get(), nullptr, 0, 0);
                }
            }
        }
        std::vector<std::pair<const llama_model *, std::vector<llama_dev_weight_fork>>> draft_ws;
        {   // a draft's compute buffers go back to the card too: its graphs get an area of the pool at its next reserve (llama_context::draft_area_fork)
            std::lock_guard<std::mutex> lk(g_live_ctx_mtx);
            for (llama_context * o : g_live_ctx) {
                if (o != this && o->get_cparams().ctx_other == this && !o->get_cparams().moe_cache) {
                    for (auto & be : o->backends) { g_dense_draft_b_fork[ggml_backend_get_device(be.get())] += ggml_backend_sched_get_buffer_size(o->sched.get(), be.get()); }
                    o->pool_release_fork();
                    const llama_model * dm = &o->get_model();
                    if (alias && dm != &model && std::none_of(draft_ws.begin(), draft_ws.end(), [&](const auto & d) { return d.first == dm; })) {   // a draft file: its weights too
                        // shortcut: host memory for all of them at once until the pool stands (NemoChonk Flash 9 GB); load the draft after the pool if a box runs short
                        draft_ws.emplace_back(dm, std::vector<llama_dev_weight_fork>());
                        llama_model_dev_weights_out_fork(*dm, draft_ws.back().second);
                        auto & dmw = const_cast<llama_model &>(*dm);
                        draft_head_share(model, dmw.output, draft_ws.back().second);
                        for (auto & l : dmw.layers) { draft_head_share(model, l.nextn.shared_head_head, draft_ws.back().second); }   // GLM, MiMo, DeepSeek, Hy, Step: the MTP layer's own name for it
                        for (const auto & w : draft_ws.back().second) { g_dense_draft_b_fork[w.dev] += w.data.size(); }
                    }
                }
            }
        }
        { void llama_mem_ledger_fork(const char *); llama_mem_ledger_fork("the graphs' buffers went back to the cards"); }
        llama_moe_cache_kv_tail_detach_fork();   // --moe kv-tail=1: the KV records' small buffers go back to the card before the pool is sized
        for (auto & be : backends) {   // every stream's cuBLAS handle before the pool reads the free VRAM (ggml_backend_cuda_warm_cublas_fork)
            ggml_backend_dev_t d = ggml_backend_get_device(be.get());
            ggml_backend_reg_t r = d ? ggml_backend_dev_backend_reg(d) : nullptr;
            if (auto warm = r && ggml_backend_dev_is_gpu(d) ? (void (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(r, "ggml_backend_cuda_warm_cublas_fork") : nullptr) { warm(be.get()); }
        }
        // the h_nextn rows' own buffer (an MTP draft's target) goes back to the card: the pool is sized with that memory and the rows take its start
        const bool h_rows_move = alias && buf_h_nextn_dev != nullptr && h_nextn_dev != nullptr;
        if (h_rows_move) {
            buf_h_nextn_dev.reset();
            h_nextn_dev->buffer = nullptr;
            h_nextn_dev->data   = nullptr;
        }
        // the same for a DFlash/DSpark draft's target features (layer inputs)
        const bool f_rows_move = alias && !h_rows_move && buf_layer_inp_dev != nullptr && layer_inp_dev != nullptr;
        if (f_rows_move) {
            buf_layer_inp_dev.reset();
            layer_inp_dev->buffer = nullptr;
            layer_inp_dev->data   = nullptr;
        }
        extern std::function<void()> g_moe_pool_ready_fork;   // src/llama-moecache-fork.cpp
        bool draft_placed = false, h_rows_in = false, f_rows_in = false;
        const auto place_draft = [&]() {
            if (draft_placed) { return; }
            draft_placed = true;
            for (auto & [dm, ws] : draft_ws) { draft_weights_place(*dm, ws, this); }
            h_rows_in = h_rows_move && h_nextn_front_fork();
            f_rows_in = f_rows_move && h_nextn_front_fork();
        };
        g_moe_pool_ready_fork = place_draft;
        if (split_by_pass_on() && !cparams.ctx_other) { MATRIX_SPLIT_CTX(ms); matrix_split_prepare_fork(ms); }   // fork: its memory beside the whole layers, before the pool takes what the cards have left
        llama_moe_cache_init_fork(model, cparams.moe_cache_slots, cparams.moe_cache_inserts, cparams.prefetch_experts_slots < 0 ? 3 : cparams.prefetch_experts_slots, cparams.moe_cache_window,
                cparams.moe_predict, cparams.moe_predict_train);
        g_moe_pool_ready_fork = nullptr;
        if (cparams.moe_cache && !llama_moe_cache_active_fork() && model.hparams.n_expert > 0) {   // a dense model (rg-q27 regress cell): no experts, no cache, nothing left unread
            // the experts were left unread for the cache to stream (no RAM copy, no mapping): without it every expert read faults. the 8 GB laptop 4060 Ergo r1g_w10, r1h_w10:
            // "cache disabled", then an access violation in ggml-cpu-zen4.dll at the first graph (the buffer is not NoAccess there). Stop with the reason
            GGML_ABORT("the MoE expert cache could not start (see the lines above) and the experts are not in memory without it");   // in decode: a throw is uncaught here
        }
        if (alias) {
            moe_alias_bufs = llama_moe_cache_alias_buffers_fork();   // applied to every scheduler created from now on (sched_reserve makes a new one)
        }
        place_draft();   // no pool came up: a buffer of their own
        if (h_rows_move && !h_rows_in) {   // no room at the pool's start: a buffer of their own again (said above)
            buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
            GGML_ASSERT(buf_h_nextn_dev && "the h_nextn rows lost their buffer at the pool start");
        }
        if (f_rows_move && !f_rows_in) {
            buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), ggml_backend_dev_buffer_type(layer_inp_dev_dev)));
            GGML_ASSERT(buf_layer_inp_dev && "the draft's target features lost their buffer at the pool start");
        }
        // --moe mirror-pool: the dense split's copies get their places now that the pools exist (the start of each card's pool, or a buffer of their own);
        // the reserve below then sizes the worst case behind them
        moe_mirrors_placed = true;
        llama_dsplit_mirror_place_fork(model, moe_alias_bufs);
        if (alias) {
            apply_moe_alias();
            sched_need_reserve = true;
        }
        // the micro-batch pipeline (llama-pipe-fork.h): where the boot fill put every expert on its layer's card, on over the pool's blocks; the room for the whole
        // context beside the experts is checked behind the reserve below, which measures the pipeline's graphs (a failed reserve drops it as well)
        bool pipe_room_check = false;
        if ([&] { std::lock_guard<std::mutex> lk(g_ctx_rec_mtx); return g_pipe_wait_ctx.erase(this) > 0; }()) {
            llama_pipe_in pi;
            pi.stock_ok = true; pi.opt = pipe_stock_opt_fork(); pi.shared_bufs = !ctx_children.empty() || sched_child;
            llama_moe_cache_pipe_inputs_fork(0, 0, &pi.experts, &pi.at_home, &pi.cards_short, nullptr);
            pi.cards_short = 0;   // checked behind the reserve
            const std::string off = llama_pipe_why_off(pi);
            if (off.empty()) {
                cparams.pipeline_parallel = true;
                llama_dsplit_resident_fork(model, true);   // the layer split overlaps the cards: no pass splits by tokens, no split graph reserved
                llama_moe_cache_pipe_set_fork(true);
                sched_need_reserve = true;
                pipe_room_check = pi.opt != 1;
            }
            llama_moe_decision_fork("pipeline", off.empty() ? "on" : "off", off.empty() ? format("%lld of %lld experts on their layer's card%s", (long long) pi.at_home,
                    (long long) pi.experts, pi.opt == 1 ? ", --moe pipe-stock=1" : "; the room for the whole context is checked behind the reserve").c_str() : off.c_str());
        }
        // no cap from the RAM probe (3 x the threads that saturate the read rate): the decode search starts on every hardware thread and steps down
        // itself (start from the most threads; too many costs little, too few a lot)
        sched_reserve(); // the compute graph now includes the cache chain
        if (pipe_room_check && cparams.pipeline_parallel) {
            llama_pipe_in pi;
            pi.stock_ok = true; pi.opt = pipe_stock_opt_fork();
            std::string why;
            // the pipeline runs the stock tuner's passes (it starts at 2048 and doubles to the ceiling it is given: the largest pass every pool lends, below)
            uint32_t max_pass = 0;
            const uint32_t pass0 = std::min<uint32_t>(2048, cparams.n_ubatch);
            llama_moe_cache_pipe_inputs_fork(cparams.n_ctx, pass0, &pi.experts, &pi.at_home, &pi.cards_short, &why, &max_pass);
            // the most cells every card holds beside its experts with a pass (bisection, steps of 256): the pipeline runs every call that ends within them, a
            // longer call syncs after each pass (llama_pipe_call_cells). The whole context as the only bound left it off without -c: Qwen4's 1M cells did not
            // fit, its 16k prompts did (5476 against 7931 prompt t/s with the pipeline, two cards)
            uint32_t cells = cparams.n_ctx;
            if (pi.cards_short > 0) {
                uint32_t lo = 0, hi = cparams.n_ctx;
                while (hi - lo > 256) {
                    const uint32_t mid = (lo + hi) / 2 / 256 * 256;
                    if (mid <= lo) { break; }
                    int64_t e = 0, h = 0; int sh = 0;
                    llama_moe_cache_pipe_inputs_fork(mid, pass0, &e, &h, &sh, nullptr, nullptr);
                    (sh == 0 ? lo : hi) = mid;
                }
                if (lo >= 2 * pass0) {
                    cells = lo; why.clear(); max_pass = 0;
                    llama_moe_cache_pipe_inputs_fork(cells, pass0, &pi.experts, &pi.at_home, &pi.cards_short, &why, &max_pass);
                    why = format("calls that end within %u cells (of %u): ", cells, cparams.n_ctx) + why;
                }
            }
            ctx_rec_fork(g_pipe_cells, this) = cells;
            ctx_rec_fork(g_pipe_pass_cap, this) = max_pass;
            const std::string off = llama_pipe_why_off(pi);
            if (!off.empty()) {   // no room for the whole context beside the experts: the cache would evict and stream under passes in flight
                cparams.pipeline_parallel = false;
                llama_dsplit_resident_fork(model, false);
                llama_moe_cache_pipe_set_fork(false);
                sched_need_reserve = true;
                sched_reserve();
            }
            llama_moe_decision_fork("pipeline", off.empty() ? "on" : "off", (off.empty() ? why : off + ": " + why).c_str());
        }
    }
    // fork: LLAMA_ASYNC_LOAD: the graph buffers reserved above are final; pinned now, under the reads, not after them (ggml_backend_cuda_pin_defer).
    // The first decode only: the load has ended once it returns from wait_loaded, and the end of the load pins whatever is still deferred.
    static std::atomic<bool> graph_pinned{false};
    if (!graph_pinned.exchange(true)) {
        if (auto pin_defer = (void (*)(int)) llama_fork_proc("ggml_backend_fork_pin_defer")) { pin_defer(3); }
    }
    const_cast<llama_model &>(model).wait_loaded();   // fork: LLAMA_ASYNC_LOAD: the cache start above runs under the reads as far as its own barrier allows, nothing from here on may
    if (g_dynkey.pending && cparams.moe_cache_started && !cparams.ctx_other) {   // fork (--moe dynhot): the key rows of the prompt's last pass to the MoE cache
        synchronize();
        std::vector<const float *> rows;
        for (const auto & r : g_dynkey.rows) { rows.push_back(r.empty() ? nullptr : r.data()); }
        llama_moe_topic_act_fork(rows.data(), (int) rows.size(), (int64_t) model.hparams.n_embd);
        g_dynkey.pending = false;
    }
    if (cparams.moe_cache_started && !cparams.ctx_other) {   // fork (--moe dynhot=1, hot maps per topic): the first call of a prompt looks up the stored requests nearest to it
        std::vector<int32_t> ids;
        ids.reserve(batch_inp.tokens.size());
        for (const auto & t : batch_inp.tokens) { if (!t.has_embd && t.id != LLAMA_TOKEN_NULL) { ids.push_back(t.id); } }
        llama_moe_cache_topic_begin_fork(model, ids.data(), (int32_t) ids.size());
    }
    {   // --moe kv-tail=1: KV records no expert pool took (dense models) get their buffer, once, at the first real decode. Only this context's records: the records of
        // the context that expects the pool wait for it (a draft decoding at load took the target's records into a fixed full-context arena, 7 GiB on DeepSeek 4.1);
        // that context hands the ones its pool did not take to an arena once the pool started (or when it decodes with the start deferred, as before)
        extern void llama_moe_cache_kv_arena_start_own_fork(bool pool_records);
        llama_moe_cache_kv_arena_start_own_fork(cparams.moe_cache && (cparams.moe_cache_started || moe_cache_defer));
    }
    {
        extern const char * llama_moe_cache_kv_arena_unplaced_fork();
        if (const char * why = llama_moe_cache_kv_arena_unplaced_fork()) {   // no memory for the KV: refuse, do not build a graph over records that have none
            LLAMA_LOG_ERROR("%s: %s\n", __func__, why);
            return -2;
        }
    }
    if (!fork_resident && !cparams.moe_cache && !moe_mirrors_placed) {
        moe_mirrors_placed = true;
        llama_dsplit_mirror_place_fork(model, moe_alias_bufs);   // no pool: the copies get buffers of their own
        if (llama_dsplit_ready_fork(model)) {
            sched_need_reserve = true;   // the split may be used from now on: its worst case
            sched_reserve();
        }
    }
    if (cparams.moe_cache_started && !moe_probe_done) {   // --moe max-batch=auto: time the cache path once, before the first real batch
        moe_probe_done = true;
        if (llama_moe_cache_probe_wanted_fork() && memory && memory->seq_pos_max(0) < 0) {
            moe_probe_costs_fork();
        }
    }
    if (cparams.moe_cache_started && !moe_swap_test_done) {   // --moe swap-test=A:B: swap two layers once, before the first batch (test of the swap)
        moe_swap_test_done = true;
        if (const char * e = llama_moe_get_opt("swap-test")) {
            int a = -1, b = -1;
            if (sscanf(e, "%d:%d", &a, &b) == 2) {
                swap_layers_fork(a, b);
            }
        }
    }
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!cparams.embeddings_input_dev && batch_inp.has_device_embd()) {
        cparams.embeddings_input_dev = true;
        sched_need_reserve = true;
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    if (cparams.embeddings_nextn_dev) { h_nextn_tail_state_fork().n_call = n_tokens_all; }   // fork: the h_nextn rows keep this call's tail
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    if (n_tokens_all > cparams.n_batch) {
        LLAMA_LOG_ERROR("%s: n_tokens = %u exceeds n_batch = %u\n",
                __func__, n_tokens_all, cparams.n_batch);
        return -1;
    }
    if (cparams.moe_cache_started && !cparams.ctx_other) { llama_moe_cache_call_outputs_fork(n_outputs_all); }   // fork: the pool's passes carry the call's logits (ppx_need_for_outputs)

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    // a span cannot be split over two ubatches
    if (output_all && balloc->has_spans() && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: a batch with spans is read in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens_all, cparams.n_ubatch);
        return -1;
    }

    if (!cparams.causal_attn && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: non-causal attention requires n_ubatch >= n_tokens (n_ubatch = %u, n_tokens = %u)\n",
                __func__, cparams.n_ubatch, n_tokens_all);
        return -1;
    }

    if (cparams.moe_cache_started && !cparams.ctx_other && memory) {   // fork: --moe attn-split=2: from the threshold the attention runs on several cards, below half of it (the rows do not move around one size each time) back on one
        const int split_mode = llama_live_opt([]() -> int { const char * e = llama_moe_get_opt("attn-split"); return e ? atoi(e) : 0; });
        if (split_mode == 2) {
            static uint32_t refused_for = UINT32_MAX;   // a request whose rows cannot move does not ask at each call
            const size_t size = std::max<size_t>(g_request_tokens_fork, (size_t) kv_cells_held_fork(memory.get(), cparams) + n_tokens_all);
            const size_t t_on = llama_dsplit_attn_split_cells_fork(model);
            const bool   on   = llama_kv_parts_on_fork();
            if ((on ? size >= t_on / 2 : size >= t_on) != on && refused_for != g_request_tokens_fork) {
                synchronize();
                char why[384] = { 0 };
                const bool done = llama_moe_cache_kv_parts_fork(sched.get(), !on, why, sizeof(why));
                if (!done) { refused_for = g_request_tokens_fork; }
                LLAMA_LOG_WARN("%s: %zu cells (threshold %zu): %s\n", __func__, size, t_on, why);
            }
        }
    }

    // Retain every possible accepted boundary across microbatches. Other slots
    // may have completed their verification in an earlier decode call.
    if (!dfly_outputs.empty()) {
        synchronize();
        for (const auto & t : batch_inp.tokens) {
            for (auto seq_id : t.seq_ids) {
                dfly_outputs.erase(seq_id);
            }
        }
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    // fork: before this call's tokens are counted (as encode does): the reserve synchronizes, and a synchronize after the count reported this call as a
    // prompt call done in ~12 us (the pass planner and the dense split learned 341 million tokens a second) and the real call afterwards not at all
    // fork: matrix split by pass (llama-matrix-split-fork.h). Passes overlap on whole layers inside a call of several, so such a call runs card after card; a call of one pass
    // has nothing to overlap with and runs on the matrices' parts, all cards at once.
    // shortcut: the KV's way between the two places (about 0.1 s at 16k tokens) is not weighed, a chat turn of two passes pays it twice; the planner's times decide next
    // shortcut: a target whose draft reads the inputs of its layers (DSpark, Eagle) stays on whole layers: that draft's graph takes them from the pass' graph on a
    // card, and a graph cut over the cards has none there; goes once such a draft is measured on this mode. A draft that reads the KV (Gemma 4) runs beside the parts
    const bool layer_inputs = std::any_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](auto b) { return (bool) b; });
    const bool by_pass = split_by_pass_on() && memory && !cparams.ctx_other && !cparams.embeddings && !layer_inputs;
    // a call that wants no output is a piece of a prompt, not of an answer: it runs where the KV lies. (The server ends a prompt with such a call and saves the KV
    // behind it: the KV went to the parts, back for the save and to the parts again, three ways for one. Gemma 4 31B, 2.4 GiB a way)
    // The start's timing of the pipeline (g_pipe_probe) is a prompt's pass too: timed on the parts it gave the prompt's lengths another way's times
    // An answer's call wants the logits of every row, a prompt's last piece those of one: that piece runs where the KV lies, so the first token waits for no change of place (0.85 s of a
    // 12.7k prompt's 5.8 s: Muse Glimmer 30B). --moe split-after-token=0: every call of one pass that wants an output goes to the parts, as before (perplexity needs it)
    const auto answers = [&] {
        const bool after = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("split-after-token"); return !e || atoi(e) != 0; });
        return after ? n_outputs_all == n_tokens_all && matrix_split_pays_fork(this, g_request_out_fork) : n_outputs_all > 0;
    };
    if (by_pass) { matrix_split_call_fork(this, n_tokens_all == 1 && n_outputs_all == 1 ? (int64_t) memory->seq_pos_max(0) + 1 : -1); }   // shortcut: a server's first slot alone is timed, the others go by the start's timing
    const bool on_parts = by_pass && !g_pipe_probe && !g_split_hold && n_tokens_all <= cparams.n_ubatch && (matrix_split_on_fork(this) || answers());
    if (!on_parts && (split_by_pass_on() || matrix_split_on_fork(this))) { MATRIX_SPLIT_CTX(ms); matrix_merge_fork(ms, true); }
    sched_reserve();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;
    g_queued_call_fork = n_tokens_all;
    struct call_mark_t { const llama_context * prev; explicit call_mark_t(const llama_context * c) : prev(g_call_ctx_fork) { g_call_ctx_fork = c; } ~call_mark_t() { g_call_ctx_fork = prev; } } call_mark(this);   // fork: synchronize books nothing until the call returns

    output_swaps.clear();
    embd_batch_idxs.clear();

    if (!mtp_dsa_sel_raw.empty()) {
        synchronize();
    }
    mtp_dsa_sel_raw.clear();
    mtp_dsa_sel_mask.clear();
    mtp_dsa_sel_seq.clear();
    mtp_dsa_sel.clear();
    mtp_dsa_sel_width = 0;

    bool did_optimize = false;
    bool did_retier   = false;

    // handle any pending shifts/copies
    memory_update(false);

    if (on_parts) {
        MATRIX_SPLIT_CTX(ms);
        bool fresh = false;
        // layers that wait in RAM: those with room come back to their cards first, the others are the ones that are cut (--moe dense-ram=cut)
        bool llama_moe_cache_dense_layers_fork(ggml_backend_sched_t sched, uint32_t n_tokens, uint32_t ubatch);   // llama-moecache-fork.cpp (no header edit)
        if (cparams.moe_cache && !matrix_split_on_fork(this) && llama_moe_cache_dense_layers_fork(sched.get(), n_tokens_all, cparams.n_ubatch)) { gf_res_prev_active = nullptr; }
        // each card's memory for a graph's parts is taken when the graph is cut. Refused: this call runs on whole layers, the weights with it
        if (!matrix_split_fork(ms, fresh)) { matrix_merge_fork(ms, true); }
    }
    const bool parts = matrix_split_on_fork(this);   // nothing overlaps there: the call is one pass, or as few as the pool holds, and no plan of the pipeline cuts it

    llama_memory_context_ptr mctx;

    // prompt batches: equal passes sized from the number of new tokens, a tail the cache path can take is left to it (n_ubatch is the maximum)
    // The attention mask is a pinned host buffer of (pass tokens x cells the pass sees x 2 bytes), re-pinned whenever the horizon grows: a 255k-token prompt in passes of 13.6k
    // tokens wanted 6.5 GiB of it, and the kernel could not pin that beside the 108 GiB weight pool (PIN_STALL, exit 75). The pass planner weighs uploads and graph bytes but
    // not this buffer, so the pass size is capped here: mask budget / (2 x cells at the end of this call). --moe mask-mb=N overrides the calculated budget (0 = no cap).
    { static bool said = false; if (!said && n_tokens_all >= 64) { said = true; LLAMA_LOG_WARN("%s: pass cap inputs: moe_cache %d, memory %d, n_tokens_all %u, n_ubatch %u\n", __func__, (int) cparams.moe_cache, (int) (memory != nullptr), n_tokens_all, cparams.n_ubatch); } }
    uint32_t n_ubatch_lim = cparams.n_ubatch;
    {   // fork: --moe pass-max=N (debug): no prompt pass above N tokens, to run one prompt in several passes where memory would allow one (#495: Qwen4 recall)
        const uint32_t pass_max = llama_live_opt([]() -> uint32_t { const char * e = llama_moe_get_opt("pass-max"); return e ? (uint32_t) std::max(32, atoi(e)) / 32 * 32 : 0u; });
        if (pass_max > 0) { n_ubatch_lim = std::min(n_ubatch_lim, pass_max); }
    }
    // fork: a call that runs prompt passes, or a decode call of a few tokens (call_is_pass): the verify call of a draft window and a draft context's catch-up
    // take none of the prompt's pass sizing, progress lines, reports and planner samples (each was taken by every call above one token)
    size_t n_out_call = 0;
    for (const auto & t : batch_inp.tokens) { n_out_call += t.output ? 1 : 0; }
    const bool pass_call = call_is_pass((int64_t) n_tokens_all, (int64_t) n_out_call, cparams.ctx_other != nullptr, k_pass_granule, (int64_t) GGML_BELL_WIDE_TOK * cparams.n_seq_max);
    const bool nested = g_decode_depth > 1;   // a draft's call inside the target's pass hook: the prompt state belongs to the target's call
    const bool pass_report = pass_call && !nested;
    if (!nested) { g_decode_pass = pass_call; }
    if (g_cut_get() > 0.0 && pass_report) {   // --moe cut: the clock starts at the request (llama_cut_request_fork, the server's slot launch); without a server at the first pass
        if (g_cut_t0 == 0) { g_cut_t0 = ggml_time_us(); llama_cut_timer_fork(); }
        if (g_cut_call_all > 0) { g_cut_base += g_cut_call_all.load(); g_cut_call_all = 0; }   // a call starts: the one before ran whole
        g_cut_nm = 0; g_cut_tm = ggml_time_us();
    }
    {   // a new request: the limits an earlier one met are gone. --moe limits-stay=1: they hold until the server ends, as
        static std::atomic<uint32_t> seq { 0 };
        const uint32_t now = g_req_seq_fork.load();
        const char * e = seq.load() != now ? llama_moe_get_opt("limits-stay") : nullptr;
        if (seq.exchange(now) != now && !(e && atoi(e) != 0)) {
            void llama_moe_cache_refusals_forget_fork();   // llama-moecache-fork.cpp (no header edit)
            for (int i = 0; i < 2; ++i) { g_oom_tc[i] = oom_ceiling_at_request_fork(g_oom_tc[i].load(), g_oom_lasts[i].load()); }
            llama_moe_cache_refusals_forget_fork();
        }
    }
    const bool own_graph = cparams.ctx_other != nullptr && !cparams.moe_cache;
    auto & oom_tc = g_oom_tc[own_graph];
    if (const uint64_t tc = oom_tc.load(); tc > 0 && memory && n_tokens_all > 1) {   // after a CUDA out-of-memory (g_oom_tc): at most tc / cells tokens a pass
        llama_pos last = -1;
        for (const auto & x : batch_inp.tokens) { for (const auto & q : x.pos) { last = std::max(last, (llama_pos) q); } }
        const uint64_t n_kv_end = oom_pass_cells_fork((uint64_t) kv_cells_held_fork(memory.get(), cparams), n_tokens_all, last);
        const uint32_t lim = oom_pass_cap_fork(tc, n_kv_end, k_pass_granule, n_ubatch_lim);
        if (lim < n_ubatch_lim) {
            static uint32_t said = 0;
            if (said != lim) {
                said = lim;
                char v[64], why[200];
                snprintf(v, sizeof v, "%u tokens (CUDA out-of-memory ceiling)", lim);
                snprintf(why, sizeof why, "a pass at %llu cells may have %llu tokens x cells: half of the pass that ran out of VRAM", (unsigned long long) n_kv_end, (unsigned long long) tc);
                llama_moe_decision_fork("prompt pass", v, why);
                LLAMA_LOG_WARN("%s: prompt pass %s: %s\n", __func__, v, why);
            }
            n_ubatch_lim = lim;
        }
    }
    double   mask_budget_mib = 0.0;
    uint32_t pass_tok_max = 0;   // the largest pass the resources allow (passes_min): VRAM cap (n_ubatch), RAM beside the margin plus what the RAM pool can lend
    // only for a call with a pass to size: a decode token opened and parsed /proc/meminfo and two hugepage files here, 35 to 40 us of every token with the
    // card idle (perf of the decode thread, Qwen3.8), for a limit that one token never reaches
    const bool req_new = pass_report && g_req_new_fork.exchange(false);   // the first call of a request: a loan the last request never repaid comes back first
    if (cparams.moe_cache && memory && (!pass_call || req_new)) {   // what the block below keeps current for the RAM checks, without its file reads
        // fork: decode needs no layer-major state rows: they go back here, before the loan's repay reads the free RAM (Kimi K3.1 32k: 1787 MiB pinned beside
        // the RAM pool for the whole decode). The next layer-major prompt pins them again, asking the pool first (lm state below)
        if (!pass_call) {
            std::lock_guard<std::mutex> lk(lm_buf_mtx);
            if (auto it = lm_bufs.find(this); it != lm_bufs.end() && it->second) {
                synchronize();
                LLAMA_LOG_WARN("%s: layer-major: state rows released at decode start (%.1f MiB)\n", __func__, ggml_backend_buffer_get_size(it->second.get()) / 1048576.0);
                lm_bufs.erase(it);
            }
            // the carried rows too (bug-log 30: Kimi K3.1 32k kept 6.98 GiB of them beside the pool through every decode): the next prompt asks for them again
            if (g_lm_carry.held() > 0) {
                synchronize();   // their async copies out of the cards end first
                const size_t fr = g_lm_carry.release();
                LLAMA_LOG_WARN("%s: layer-major: carried rows released at decode start (%.1f MiB)\n", __func__, fr / 1048576.0);
            }
        }
        // a request that ended without decode (a prompt-only request, a cut test row) left its prompt passes' loan open (rp_give): repaid at the next request's
        // start, or the RAM pool shrank with every such request (Qwen4 matrix 12-05: the first request 1904-2004 i/s, the later ones 1100-1600 on the same server)
        if (backend_cpu && llama_moe_cache_rp_owed_fork()) {
            // the prompt passes borrowed RAM from the RAM pool for their host buffer (rp_give): the scheduler kept that buffer at its prompt size into decode, and
            // the loan came back only between requests, by what RAM was left beside it (the 8 GB laptop 8 GB Inkling 12k: pool 4.4 -> 1.0 GiB over five passes,
            // 27% of decode misses from the SSD, decode 25.6 -> 12.9 o/s, the grow after the request added 0.41 GiB). The buffer goes back now, as the expert
            // cache's start gives the cards' buffers back (set_external_buffer with none): the allocator reserves the decode graph's own size when it is placed,
            // and the pool takes its loan back before this token runs. The next prompt pins its buffer again (a pass that borrows, only).
            synchronize();
            const size_t released = ggml_backend_sched_get_buffer_size(sched.get(), backend_cpu);
            ggml_backend_sched_set_external_buffer(sched.get(), backend_cpu, nullptr, 0, 0);
            gf_res_prev_active = nullptr;   // no graph placed in the released buffer is reused
            const uint64_t k = (uint64_t) kv_cells_held_fork(memory.get(), cparams) + n_tokens_all;
            const double dec = g_host_ok ? (double) n_tokens_all * std::max(1.0, g_host_a * (double) k + g_host_b) + g_host_d * (double) k + g_host_c : 0.0;   // the startup fit
            llama_moe_cache_rp_repay_fork(released - std::min(released, ggml_backend_sched_get_buffer_size(sched.get(), backend_cpu)), (size_t) std::max(0.0, dec));
        }
        else if (backend_cpu && !pass_call && llama_moe_cache_rp_on_fork()) {
            // no loan, but the host buffer still has the prompt's size (the pool had nothing to lend: an 8 GB card's box): released the same way, its room to the
            // RAM pool for decode's misses (llama_moe_cache_rp_take_room_fork); the next prompt borrows it back. Once per prompt: after it the buffer is decode-sized
            const size_t held = ggml_backend_sched_get_buffer_size(sched.get(), backend_cpu);
            const uint64_t k = (uint64_t) kv_cells_held_fork(memory.get(), cparams) + n_tokens_all;
            const double dec = g_host_ok ? (double) n_tokens_all * std::max(1.0, g_host_a * (double) k + g_host_b) + g_host_d * (double) k + g_host_c : 0.0;
            if (g_host_ok && (double) held > dec + (double) ((size_t) 512 << 20)) {
                synchronize();
                ggml_backend_sched_set_external_buffer(sched.get(), backend_cpu, nullptr, 0, 0);
                gf_res_prev_active = nullptr;
                llama_moe_cache_rp_take_room_fork(held - std::min(held, ggml_backend_sched_get_buffer_size(sched.get(), backend_cpu)), (size_t) std::max(0.0, dec));
            }
        }
        g_host_held = backend_cpu ? (uint64_t) ggml_backend_sched_get_buffer_size(sched.get(), backend_cpu) : 0;
        g_host_ub   = cparams.n_ubatch;
    }
    if (cparams.moe_cache && memory && pass_call) {
        const char * mm = llama_moe_get_opt("mask-mb");
        // Calculated, not guessed: the mask is pinned host memory. A pin served by free 1 GiB pool pages is immediate and certain (a 5.0 GiB mask took 0.3 s from 5 free pages),
        // every page beyond that depends on the kernel finding pinnable memory (the 6.5 GiB request stalled for 180 s). So the budget is the free pool pages right now (at least 1 GiB),
        // or, with no pool, the available RAM less the 4 GiB margin the weight loader keeps. --moe mask-mb=N overrides.
        uint64_t budget = 0;
        uint64_t pool_free = 0, pool_total = 0, avail = 0, cma_b = 0;
        if (FILE * f = fopen("/sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages", "r")) { unsigned long long v = 0; if (fscanf(f, "%llu", &v) == 1) { pool_free = v; } fclose(f); }
        if (FILE * f = fopen("/sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages", "r"))   { unsigned long long v = 0; if (fscanf(f, "%llu", &v) == 1) { pool_total = v; } fclose(f); }
        (void) cma_b;
        avail = host_avail_fork();
        if (mm) {
            budget = (uint64_t) atoll(mm) << 20;
        } else if (const char * sr = getenv("GGML_SIM_RAM_MB")) {   // --moe sim-ram=MB: this much can be pinned (test runs)
            budget = (uint64_t) atoll(sr) << 20;
        } else {
            const uint64_t margin = (uint64_t) 4 << 30;
            // ONE pinned host buffer holds a pass's graph inputs (the startup fit measures it: 2 bytes per pass token per cell, one f16 mask; MiMo's 2.5 GiB pin of a
            // 16k pass at 32k cells is that buffer). It is pinned from free pool pages rounded up to whole pages, keeping one page spare
            // (ggml_cuda_host_malloc_registered); the old buffer is freed before the new one is pinned, so the pages free now, less one, are what it can have.
            // (Earlier the budget was divided by the number of GPUs, from a misread stall: the allocator rounded the pool part down and pinned the
            // tail from transparent huge pages, and that tail stalled. It halved the passes' size at long context: 63 passes instead of about 35 at 255k.)
            // The buffer the scheduler holds now is freed before the next one is pinned, so its pool pages count as free (they were budgeted from the pool when it
            // was pinned: whole pages, rounded up); before they did not, and the budget was short by the current buffer (2 GiB of 4 at MiMo's start).
            uint64_t held_p = 0;
            if (pool_total > 0 && backend_cpu) {
                const size_t hb = ggml_backend_sched_get_buffer_size(sched.get(), backend_cpu);
                held_p = hb > ((size_t) 512 << 20) ? (uint64_t) ((hb + ((size_t) 1 << 30) - 1) >> 30) : 0;
            }
#if defined(_WIN32)
            // the margin off the free RAM only, the commit left keeps a small reserve (host_budget_calc: the margin taken off both counted the OS twice)
            budget = std::max<uint64_t>((uint64_t) 1 << 30, (uint64_t) host_budget_fork((size_t) margin));
#else
            budget = pool_total > 0 ? std::max<uint64_t>((uint64_t) 1 << 30, (pool_free + held_p > 1 ? pool_free + held_p - 1 : 0) << 30)
                                    : std::max<uint64_t>((uint64_t) 1 << 30, avail > margin ? avail - margin : 0);
#endif
        }
        const uint64_t n_kv_end = (uint64_t) kv_cells_held_fork(memory.get(), cparams) + n_tokens_all;
        mask_budget_mib = budget / 1048576.0;
        g_host_held = backend_cpu ? (uint64_t) ggml_backend_sched_get_buffer_size(sched.get(), backend_cpu) : 0;
        g_host_ub   = cparams.n_ubatch;
        if (budget > 0 && n_kv_end > 0 && g_host_ok) {
            const double per_tok = std::max(1.0, g_host_a * (double) n_kv_end + g_host_b);   // bytes of host buffer per pass token at that many cells (fitted at startup)
            const uint64_t cap = std::max<uint64_t>(k_pass_granule, (uint64_t) std::max(0.0, ((double) budget - g_host_c - g_host_d * (double) n_kv_end) / per_tok) / k_pass_granule * k_pass_granule);
            // the pinned host buffer no longer caps the pass (GLM 3.0 with its weights pinned to the last GiB had a 1.0-1.9 GiB budget: its 12k
            // prompt ran as 5 passes instead of b13600's 3, 520 against 641 prompt t/s). The loader keeps the RAM of a full pass's host buffer free instead
            // (common_pass_buffer_reserve); --moe mask-cap=1 brings the cap back. The pinned-memory rewrite after this release replaces both.
            const bool mask_cap = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("mask-cap"); return e && atoi(e) != 0; });
            if (mask_cap && cap < n_ubatch_lim) { n_ubatch_lim = (uint32_t) cap; }
            // A slower prompt rather than none: the pass's host buffer grows with the context (the f16 mask is 2 bytes per pass token per cell: 6.3 GiB
            // for a 16384-token pass at 203k cells) and was pinned beside 108 GiB of pinned weights: RAM ran out, the box thrashed (PSI 97%) and the MiMo 200k prompt
            // failed. Pinning does not fail, the kernel swaps and stalls, so there is nothing to catch: the pass is cut BEFORE it is pinned, to the largest that fits, while its buffer (the
            // startup fit, the same numbers as the check below) would leave less than the RAM margin (4 GiB). RAM = available + free pool pages + the
            // buffer the scheduler holds now (freed before the new one is pinned). Each halving re-uploads the experts once more per pass: slower, never stuck.
            {
                uint64_t ram = avail + (pool_free << 30) + (backend_cpu ? (uint64_t) ggml_backend_sched_get_buffer_size(sched.get(), backend_cpu) : 0);
                if (const char * sr = getenv("GGML_SIM_RAM_MB")) { ram = (uint64_t) atoll(sr) << 20; }
                const uint64_t ram_margin = ram_margin_bytes();
                double room = ram > ram_margin ? (double) (ram - ram_margin) : 0.0;   // grows by what the RAM pool gives back below
                auto need = [&](uint32_t u) { return (double) u * per_tok + g_host_d * (double) n_kv_end + g_host_c; };
                {   // the check's bound: the same buffer fit, before any cut, with the whole pool as lendable (rp_give)
                    struct ggml_rampool_stats rs; ggml_rampool_stats_fork(&rs, false);
                    pass_room pr; pr.n_tokens = (uint32_t) n_tokens_all; pr.granule = k_pass_granule; pr.ub_max = n_ubatch_lim;
                    pr.ram_room = room; pr.pool_lend = (double) rs.bytes; pr.host_fixed = g_host_d * (double) n_kv_end + g_host_c; pr.host_per_tok = per_tok;
                    pass_tok_max = pass_tokens_max(pr);
                }
                uint32_t lim = n_ubatch_lim;
                if (need(lim) > room) { room += (double) ggml_backend_host_prompts_ask_fork((size_t) (need(lim) - room)); }   // stored prompts go first
                if (need(lim) > room && cparams.moe_cache) {
                    room += (double) llama_moe_cache_rp_give_fork((size_t) (need(lim) - room), sched.get());   // the RAM pool gives way before the pass is cut
                }
                if (need(lim) > room) {
                    // the largest pass that fits, not the next power of two down: the buffer is linear in the pass tokens (the startup fit above), so the pass
                    // that leaves exactly the margin is room less the fixed parts over the bytes per token. The caller cuts a call into equal passes of at most this many tokens
                    // (32768 tokens: 3 passes of 10944 for a limit of 12000, not 4 of 8192 as halving gave).
                    // A pass the buffer the scheduler holds already takes pins nothing new, so RAM cannot be what stops it: that pass is the floor. The floor was a bare 256:
                    // with no RAM left beside the margin every pass had 256 tokens and paid a whole upload (GLM and MiMo about 65 t/s where one pass gives 580 and 950).
                    const double u_fit  = (room - g_host_c - g_host_d * (double) n_kv_end) / per_tok;
                    const double u_held = ((backend_cpu ? (double) ggml_backend_sched_get_buffer_size(sched.get(), backend_cpu) : 0.0) - g_host_c - g_host_d * (double) n_kv_end) / per_tok;
                    lim = std::max<uint32_t>(k_pass_granule, (uint32_t) std::max(0.0, std::min((double) lim, std::max(u_fit, u_held))) / k_pass_granule * k_pass_granule);
                }
                if (lim < n_ubatch_lim) {
                    char v[64], why[256];
                    snprintf(v, sizeof v, "%u tokens (cut from %u to fit)", lim, n_ubatch_lim);
                    snprintf(why, sizeof why, "RAM: a %u-token pass needs %.0f MiB of host buffer at %llu cells, %.0f MiB of RAM is left beside the %.0f GiB margin",
                             n_ubatch_lim, need(n_ubatch_lim) / 1048576.0, (unsigned long long) n_kv_end, room / 1048576.0, ram_margin / 1073741824.0);
                    llama_moe_decision_fork("prompt pass", v, why);
                    LLAMA_LOG_WARN("%s: prompt pass %s: %s\n", __func__, v, why);
                    n_ubatch_lim = lim;
                }
            }
        }
    }
    if (cparams.moe_cache && memory) { llama_moe_cache_pp_cells_fork((uint64_t) kv_cells_held_fork(memory.get(), cparams) + n_tokens_all); }
    // a prompt call (several tokens, at most one with logits) never computes cache misses on the CPU, and it decides per call how far its cache path pays (the pass planner below asks)
    // a nested draft call (inside the target's pass hook) leaves the target's prompt call on: setting it off ended the target's call after its first pass
    // (stream flag cleared, ring back to its smallest, misses computed on the CPU: the 8 GB laptop Inkling 12k passes 2-4 at 64 t/s against 634 for pass 1)
    struct prompt_call_guard {
        bool mine;
        prompt_call_guard(bool on, bool nested) : mine(!nested) { if (mine) { llama_moe_cache_prompt_call_fork(on); } }
        ~prompt_call_guard() { if (mine) { llama_moe_cache_prompt_call_fork(false); } }
    } prompt_guard([&] {
        size_t n_out = 0;
        for (const auto & t : batch_inp.tokens) { n_out += t.output ? 1 : 0; }
        const bool prefill_cpu = llama_live_opt([]() -> bool { const char * e = moe_opt("prefill-cpu"); return e && atoi(e) != 0; });   // --moe prefill-cpu=1: comparison switch, a prompt pass runs as a decode call, misses computed on the CPU
        // a call with many outputs (llama-perplexity: every position scored) reads the cache's blocks as a prompt does. As a decode call its passes ran the plain
        // path: every pass uploaded the host expert weights again, also with every expert on the card (Inkling 2 Mini, 1k chunks in one pass: 1098 t/s without
        // the cache). --moe out-prompt=0: such a call runs as a decode call (the old rule)
        const bool out_prompt = llama_live_opt([]() -> bool { const char * e = moe_opt("out-prompt"); return !e || atoi(e) != 0; });
        // A verify call of a draft window (a few tokens, all with logits) is no such call (call_is_pass): it took the prompt path, its planner and
        // log lines, 10-20 ms a call against 7 ms for a token (Qwen4 16k, two cards, n-gram drafts: 85 against 136 o/s)
        return !prefill_cpu && n_tokens_all > 1 && (n_out <= 1 || (out_prompt && pass_call && !cparams.embeddings)) && !cparams.ctx_other;
    }(), nested);
    // fork: an expert model's dense weights that came to the card for the answer leave before the prompt is planned (the planner sees the pool the passes get)
    bool llama_moe_cache_tensors_leave_fork(ggml_backend_sched_t sched);   // llama-moecache-fork.cpp (no header edit)
    if (cparams.moe_cache && memory && !nested && llama_moe_cache_tensors_leave_fork(sched.get())) { gf_res_prev_active = nullptr; }   // its weights moved
    if (cparams.moe_cache && memory) { llama_moe_cache_pp_decide_fork(n_tokens_all, n_ubatch_lim); }
    if (!nested) { g_decode_n_tokens = n_tokens_all; }
    // fork: the dense split sizes its ranges against the one-card limit (no card gets more than it, ds_plan); a pass of a call sized pass by pass
    // (--moe split-pass=1, the loop at the top of decode) runs as ONE pass: the pass planner still runs for its claim of the prompt's KV (kv-tail)
    if (n_tokens_all >= 64 && cparams.moe_cache && memory && !g_split_sub) { llama_dsplit_note_limit_fork(n_ubatch_lim); }
    // fork: the KV zone holds this call's cells before find_slot asks for them, in whole pads, nothing ahead (no growth steps)
    bool llama_moe_cache_kv_tail_grow_fork(ggml_backend_sched_t sched, uint32_t n);   // llama-moecache-fork.cpp (no header edit)
    bool llama_moe_cache_dense_layers_fork(ggml_backend_sched_t sched, uint32_t n_tokens, uint32_t ubatch);   // llama-moecache-fork.cpp (no header edit)
    if (cparams.moe_cache && memory && !nested && llama_moe_cache_dense_layers_fork(sched.get(), n_tokens_all, cparams.n_ubatch)) { gf_res_prev_active = nullptr; }   // its weights moved
    if (cparams.moe_cache && memory) { llama_moe_cache_kv_tail_grow_fork(sched.get(), n_tokens_all); }
    // a draft whose KV records sit in the target's zone (MTP own head) writes cells ahead of the target: grown only by the target's calls, the zone
    // refused the draft's cell at each pad edge ("does not cover cell 15872 of a 1-token ubatch", Qwen4 MTP, 4 draft calls lost in 1024 tokens)
    else if (!nested && memory && cparams.ctx_other && cparams.ctx_other->get_cparams().moe_cache) {   // nested: the target's running call holds its zone
        cparams.ctx_other->synchronize();   // the target's graphs are done with the blocks a grown zone takes
        llama_moe_cache_kv_tail_grow_fork(sched.get(), n_tokens_all);
    }
    const uint32_t n_ubatch_split = g_split_sub && cparams.moe_cache ? (llama_moe_cache_prefill_ubatch_fork(n_tokens_all, n_tokens_all), n_tokens_all) : 0;
    // fork: the pipeline overlaps a call's passes across the cards, and a call of one pass leaves it nothing: the cache path plans one pass a call up to its ceiling
    // (Qwen3.6 12k: calls of 6912 tokens, one pass each). Under the pipeline every expert stays in its block (llama-pipe-fork.h), so a pass more uploads
    // nothing: the passes are the stock path's, its hill climb from 2048 in equal passes, never above the planner's pass (static Qwen3.6 12k: 4 x 1728 a call,
    // the pipeline fills (P + n - 1) / (n P) of the cards: 0.625 against 0.75 for the 2 halves the cache path ran).
    const bool pipe_cache = cparams.pipeline_parallel && cparams.moe_cache && n_tokens_all >= 1024 && !parts;
    const int pipe_stages = cparams.pipeline_parallel ? std::max(1, (int) layer_cards_fork(model).size()) : 1;   // fork: the cards the pipeline runs a call's passes over (ub_climb_step's estimate)
    const uint32_t pipe_cap = cparams.pipeline_parallel && memory && n_tokens_all > 32 ? pipe_pass_cap_fork(this, kv_cells_held_fork(memory.get(), cparams) + (uint32_t) n_tokens_all) : 0;
    if (cparams.pipeline_parallel && memory && n_tokens_all > 1) {   // a call past the cells the pipeline has room for: its passes run one after the other (g_pipe_cells)
        const uint32_t held = ctx_rec_get_fork(g_pipe_cells, this, UINT32_MAX);
        const uint64_t end = (uint64_t) kv_cells_held_fork(memory.get(), cparams) + (uint64_t) n_tokens_all;
        const bool sync_now = held != UINT32_MAX && end > held;
        if (sync_now && !g_pipe_sync_call) { LLAMA_LOG_WARN("%s: a call to %llu cells, past the %u the pipeline holds beside the experts: its passes run one after the other\n", __func__, (unsigned long long) end, held); }
        g_pipe_sync_call = sync_now;
    }
    if (cparams.ctx_other == nullptr) {
        llama_pipe_passes_look_fork(true);
        g_pipe_mark = cparams.pipeline_parallel && !g_pipe_sync_call && !g_pipe_probe && n_tokens_all > 1 && !parts ? 1 : -1;
    }
    // fork: the fewest-passes ceiling is what every card's pool can lend the last pass of the call (it ends at the most cells), the dense split's copies
    // included (pp_cap_to_pool counts mirror_b), not the pinned-mask budget alone: Qwen4 128k 12-05, ceiling 16384 gave 3 passes of 15296, the kv-tail refused
    // them (graph 5744 MiB over a 5552 MiB floor), "failed to prepare attention ubatches", and the call fell back to 11456 (layer-major forced: 718-token pieces)
    const uint32_t pool_ceil = cparams.moe_cache && memory && n_tokens_all >= 1024 && n_ubatch_split == 0
        ? std::min(g_pass_cap_fork > 0 ? std::min(n_ubatch_lim, g_pass_cap_fork) : n_ubatch_lim, llama_moe_cache_pass_fit_fork((kv_cells_held_fork(memory.get(), cparams) + (uint32_t) n_tokens_all), n_ubatch_lim))
        : n_ubatch_lim;
    uint32_t n_ubatch_call = n_ubatch_split > 0 ? n_ubatch_split
        : pipe_cache ? std::min(n_ubatch_lim, ppx_equal_pass((uint32_t) n_tokens_all, llama_moe_ubadapt_next_fork(n_tokens_all, pipe_cap > 0 ? std::min(pipe_cap, llama_moe_cache_prefill_ubatch_fork(n_tokens_all, n_ubatch_lim)) : llama_moe_cache_prefill_ubatch_fork(n_tokens_all, n_ubatch_lim), pipe_stages), 0))
        : cparams.moe_cache ? llama_moe_ubadapt_cache_fork(n_tokens_all, llama_moe_cache_prefill_ubatch_fork(n_tokens_all, n_ubatch_lim), pool_ceil) : ppx_equal_pass((uint32_t) n_tokens_all, llama_moe_ubadapt_next_fork(n_tokens_all, n_ubatch_lim, pipe_stages), 0);   // equal passes, same count: a short tail pass costs nearly a full one (Qwen3.6 split: 768 tokens 0.7 s, 2048 1.0 s)
    // fork: a context on the joint device (every matrix cut over the cards): the pass planner's samples (joint_pass_next_fork). The period of an answer's
    // one-token calls is a one-token pass: the cards' part of what a pass costs whatever its tokens
    const bool joint_plan = joint_plan_on_fork(model, cparams) && memory;
    if (joint_plan && !nested) {
        std::lock_guard<std::mutex> lk(g_joint_plan_mu);
        joint_plan_state & st = g_joint_plan[this];
        const int64_t now = ggml_time_us();
        if (n_tokens_all == 1 && st.t_one > 0 && now - st.t_one < 1000000) { st.one_us = st.one_us > 0.0 ? 0.9 * st.one_us + 0.1 * (double) (now - st.t_one) : (double) (now - st.t_one); }
        st.t_one = n_tokens_all == 1 ? now : 0;
    }
    if (n_ubatch_call == 0) {
        // the pool caps said no pass fits (pp_cap_to_pool's 0 passes through ubadapt under 512): the least pass, said, and the refusal path below shrinks or
        // fails it. Before, 0 reached the DECISION lines below, which divide by it (item 3 of the hardening list: no silent floor, no 0 read as a size).
        n_ubatch_call = std::min<uint32_t>(n_ubatch_lim, KVZ_LEAST_PASS);
        LLAMA_LOG_WARN("%s: the pool caps fit no pass for %lld tokens; trying the least pass of %u tokens\n", __func__, (long long) n_tokens_all, n_ubatch_call);
    }
    if (parts && pool_ceil > 0) { n_ubatch_call = std::min(pool_ceil, (uint32_t) n_tokens_all); }
    const bool pipe_plan = !g_pipe_probe && memory && cparams.ctx_other == nullptr && !parts && pipe_plan_set(model, cparams);
    if (!pipe_plan && !parts && cparams.moe_cache && memory && cparams.ctx_other == nullptr && n_tokens_all >= 1024 && n_ubatch_split == 0) {   // fork: a dense pool's passes by time (ppx_pass_pick); 0: no pick, the size above stays
        uint32_t llama_moe_cache_dense_pass_pick_fork(uint32_t n, uint32_t cells0, uint32_t fit, bool say, std::vector<uint32_t> * passes);   // llama-moecache-fork.cpp (no header edit)
        pass_att_set(model, kv_type_k);   // again: the KV may have changed its type in place since
        uint32_t fit = std::min(n_ubatch_lim, pool_ceil);
        if (pipe_cache && pipe_cap > 0) { fit = std::min(fit, pipe_cap); }
        const uint32_t pick = g_plan_len > 0 ? std::min(fit, g_plan_len) : llama_moe_cache_dense_pass_pick_fork((uint32_t) n_tokens_all, kv_cells_held_fork(memory.get(), cparams), fit, true, nullptr);
        if (pick > 0) { n_ubatch_call = pipe_cache ? std::min(n_ubatch_call, pick) : pick; }   // under the pipeline its own rule's size is the most
    }
    bool as_planned = false;           // fork: the call was cut by pipe_lens
    std::vector<uint32_t> pipe_lens;   // fork: this call's pass lengths, first to last (llama_batch_pass_lens_fork)
    if (g_pipe_probe) { n_ubatch_call = std::min(n_ubatch_lim, (uint32_t) n_tokens_all); }
    else if (pipe_plan && n_tokens_all > 32) {   // a dense model's pipeline: this call's own pass, the end of a prompt after a checkpoint too (one pass there overlapped nothing)
        uint32_t llama_moe_cache_dense_pass_pick_fork(uint32_t n, uint32_t cells0, uint32_t fit, bool say, std::vector<uint32_t> * passes);   // llama-moecache-fork.cpp (no header edit)
        const uint32_t cells0 = kv_cells_held_fork(memory.get(), cparams), fit = std::min(pool_ceil, pipe_cap > 0 ? std::min(n_ubatch_lim, pipe_cap) : n_ubatch_lim);
        pass_att_set(model, kv_type_k);
        if (const uint32_t p = llama_moe_cache_dense_pass_pick_fork((uint32_t) n_tokens_all, cells0, fit, true, &pipe_lens)) {
            n_ubatch_call = p;
            if (n_tokens_all >= 1024) {
                llama_moe_decision_fork("pass_planner", std::to_string(p).c_str(), format("%d tokens after %u cells in %d passes over %d cards that overlap them, the longest given, the least calculated time (measured: %.1f ms at %d "
                                        "tokens, %.1f at %d; %u tokens fit)", (int) n_tokens_all, cells0, (int) pipe_lens.size(), pipe_stages, g_pipe_us[0] / 1e3, g_pipe_toks[0], g_pipe_us.back() / 1e3, g_pipe_toks.back(), fit).c_str());
            }
        }
    }
    if (!g_pipe_probe && n_ubatch_split == 0) { n_ubatch_call = ppx_step_pass((uint32_t) n_tokens_all, n_ubatch_call, std::min(n_ubatch_lim, pool_ceil), llama_pass_step_fork()); }
    if (bias_on && !g_pipe_probe && n_ubatch_split == 0 && cparams.ctx_other == nullptr && n_tokens_all >= 1024) {
        const uint32_t pick = n_ubatch_call, most = std::min(n_ubatch_lim, pool_ceil), step = llama_pass_step_fork();
        n_ubatch_call = ppx_step_pass((uint32_t) n_tokens_all, ppx_bias_pass((uint32_t) n_tokens_all, pick, bias, most, step), most, step);
        LLAMA_LOG_WARN("DECISION pass_bias: tokens=%u planner=%u bias=%+d pass=%u passes=%u fit=%u\n", (uint32_t) n_tokens_all, pick, bias, n_ubatch_call,
                       ((uint32_t) n_tokens_all + n_ubatch_call - 1) / n_ubatch_call, most);
    }
    if (pass_len > 0 && !g_pipe_probe && n_ubatch_split == 0 && cparams.ctx_other == nullptr && n_tokens_all > 1) {
        const uint32_t pick = n_ubatch_call, most = std::min(n_ubatch_lim, pool_ceil);
        n_ubatch_call = std::max<uint32_t>(1, std::min(pass_len, most));
        if (n_tokens_all >= 64) {
            LLAMA_LOG_WARN("DECISION pass_len: tokens=%u planner=%u forced=%u pass=%u passes=%u fit=%u\n", (uint32_t) n_tokens_all, pick, pass_len, n_ubatch_call,
                           ((uint32_t) n_tokens_all + n_ubatch_call - 1) / n_ubatch_call, most);
        }
    }
    if (const char * e = llama_moe_get_opt("pass-lens"); e && *e && pipe_plan && !g_pipe_probe && n_tokens_all > 1) {   // 256;512;768: these lengths, the last one until the end (the token
        const uint32_t most = std::min(n_ubatch_lim, pool_ceil);                                                       // debugger, the planner module); read at each call
        std::vector<uint32_t> want;
        for (const char * p = e; *p; ) { char * q = nullptr; const long v = strtol(p, &q, 10); if (q == p) { break; } want.push_back((uint32_t) std::max(1l, std::min<long>(v, most))); p = *q == ';' ? q + 1 : q; }
        if (!want.empty()) {
            pipe_lens.clear();
            for (uint32_t left = (uint32_t) n_tokens_all; left > 0; left -= pipe_lens.back()) { pipe_lens.push_back(std::min(left, want[std::min(pipe_lens.size(), want.size() - 1)])); }
            n_ubatch_call = *std::max_element(pipe_lens.begin(), pipe_lens.end());
            LLAMA_LOG_WARN("DECISION pass_lens: tokens=%u asked=%s passes=%zu fit=%u\n", (uint32_t) n_tokens_all, e, pipe_lens.size(), most);
        }
    }
    if (g_pass_cap_fork > 0) { n_ubatch_call = std::min(n_ubatch_call, g_pass_cap_fork); }   // the rest of a call after the pool refused one of its passes (below)
    // --moe lm-chunk=N (an experiment's knob beside a fixed --moe layer-major=N): the call's chunks at most N tokens, equal; the ubatch sweep of a layer-major row
    const uint32_t lm_chunk_opt = llama_live_opt([]() -> uint32_t { const char * x = llama_moe_get_opt("lm-chunk"); return x ? (uint32_t) std::max(0, atoi(x)) : 0u; });
    if (lm_chunk_opt > 0 && n_tokens_all > (int64_t) lm_chunk_opt && n_ubatch_call > lm_chunk_opt) {
        const uint32_t k = (uint32_t) ((n_tokens_all + lm_chunk_opt - 1) / lm_chunk_opt);
        n_ubatch_call = (uint32_t) ((n_tokens_all + k - 1) / k);
    }
    // default (no --moe layer-major): -2, the FFN halves (lm-experts) when the call takes more than one pass and its experts are not all in RAM: each pass
    // would read the drive part again, layer by layer reads it once (the 8 GB laptop 4060 8 GB, 31 GiB RAM, Qwen3.8 14k: 120-135 i/s in passes, 305-320 layer by layer);
    // experts all in RAM: passes, as before (the two-card machine)
    const int lm_size_opt = [] { const char * x = llama_moe_get_opt("layer-major"); return !x ? -2 : strcmp(x, "auto") == 0 ? -1 : strcmp(x, "plan") == 0 ? -2 : atoi(x); }();
    const bool lm_size_set = llama_moe_get_opt("layer-major") != nullptr;   // per call: /moe-opts may switch it between requests (cut runs)
    // DeepSeek V4.1: off unless --moe layer-major is given: layer-major's true PPL still parts from token-major on 2 of 4 prompts after c21261ab23
    int lm_size = !lm_size_set && model.arch == LLM_ARCH_DEEPSEEK41 ? 0 : lm_size_opt;
    if (lm_size_set && lm_size_opt != -2 && !llama_force_window_now_fork()) { lm_size = -2; }   // outside --moe force-from/force-len: the planner's layer-major rule
    {   // --moe lm-check=2: every prompt call of more than one pass takes the next layer-major mode in turn (planner, passes, layer by layer), LMROT names it
        const bool lm_rot = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("lm-check"); return e && atoi(e) == 2; });
        static int lm_rot_call = 0;
        if (lm_rot && n_tokens_all > (int64_t) n_ubatch_call) {
            lm_size = pp_lm_rot_option(lm_rot_call);
            LLAMA_LOG_WARN("moe-cache: LMROT call %lld tokens: option %s\n", (long long) n_tokens_all, lm_size == -2 ? "planner" : lm_size == 0 ? "passes" : "layer");
        }
    }
    {   // --moe ds-check=2: every prompt call takes the next dense split choice in turn (planner, split, one card), DSROT names it.
        // =3: one card, the dense split with every expert on one card, the dense split with the experts on all cards
        // =4, 5, 6: every call takes the first, second or third of those, to measure one part of the planner with the others held fixed
        const int ds_rot = llama_live_opt([]() -> int { const char * e = llama_moe_get_opt("ds-check"); return e ? atoi(e) : 0; });
        static bool ds_rot_was = false;
        if (ds_rot_was && ds_rot < 2) { llama_dsplit_rot_set_fork(-1); ds_rot_was = false; }   // switched off while the server runs: the planner picks again
        static int ds_rot_call = 0;
        if (ds_rot >= 2 && n_tokens_all >= 64) {
            static const int    parts[] = { 0, 2, 3 };
            static const char * name[]  = { "planner", "one", "split", "split-experts-on-one", "split-experts-on-all" };
            const int r = ds_rot >= 4 ? parts[std::min(ds_rot, 6) - 4] : ds_rot == 3 ? parts[ds_rot_call++ % 3] : pp_ds_rot_option(ds_rot_call);
            llama_dsplit_rot_set_fork(r);
            ds_rot_was = true;
            LLAMA_LOG_WARN("moe-cache: DSROT call %lld tokens: option %s\n", (long long) n_tokens_all, name[r + 1]);
        }
    }
    std::vector<lm_group> lm_groups;
    double lm_est_total_us = 0.0;   // the estimator's layer-major time of the call (the default rule), the re-planning's reference (lm_next_pick)
    // GLM5-Next: a shared-indexer layer reads the picks of the full-indexer layer before it, carried across groups (lm-half-fork.h). Opt-in until its output
    // is checked: only with --moe layer-major given (the default does not take it); per call, the context of a draft model of another arch decodes too
    const bool lm_glm_ok = model.arch == LLM_ARCH_GLM5_NEXT && lm_size_set;
    // Kimi K3.1 (kimi-k31.cpp): the state rows are the stream and the FFN input, the residual checkpoints carried rows. Opt-in until its output is checked:
    // only with --moe layer-major=N given (not the default -2, not auto). Refused: a shared-indexer layer (it reads the selection of a layer before it,
    // not carried), and rollback snapshots (n_rs_seq: the recurrent memory cannot replay a chunk, the call would abort)
    // rollback states of the replay layout (rs_replay: one state plane, each view keeps what it replays) follow a pass view back; snapshots per token do not. A live
    // draft that reads the layers' rows keeps the passes. Copying alone gave every Kimi K3.1 prompt the passes (27 i/s at 12k)
    const bool lm_rs_ok = cparams.n_rs_seq == 0 || (cparams.rs_replay && !cparams.embeddings_nextn && !cparams.embeddings_layer_inp_dev &&
        std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool b) { return b; }));
    const bool lm_k31_ok = [&] {
        if (model.arch != LLM_ARCH_KIMI_K31 || lm_size == 0 || !lm_rs_ok) { return false; }
        for (uint32_t il = 0; il < model.hparams.n_layer(); ++il) { if (!model.hparams.is_recr(il) && !model.hparams.is_indexer_full(il)) { return false; } }
        return true;
    }();
    const bool lm_hc0 = model.arch == LLM_ARCH_QWEN4EXP || model.arch == LLM_ARCH_ERNIE5_5 || model.arch == LLM_ARCH_HY_V4_FLASH || model.arch == LLM_ARCH_DEEPSEEK41 || model.arch == LLM_ARCH_NEMOCHONK || lm_glm_ok;   // hc-wide residual state (ERNIE 5.5: DSV4 memory; HY4: iSWA + k-pool memory; both replay_fork)
    const bool lm_arch = lm_hc0 || model.arch == LLM_ARCH_MIMO2 || model.arch == LLM_ARCH_ERGO || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_MINIMAX_M3 || model.arch == LLM_ARCH_QWEN3NEXT || model.arch == LLM_ARCH_DEEPSEEK4 || model.arch == LLM_ARCH_QWEN3MOE || lm_k31_ok;   // builders with the FFN halves (lm-half-fork.h)
    // builders with whole-layer groups only (no FFN halves): Inkling 2 (its FFN output runs through a short conv over the token sequence, which a super-chunk
    // without the memory cannot run); the loop variant in one-visit groups (lm_visit_phys_fork)
    // OLMoE: off until fixed (the 8 GB laptop 3k prompt, k31rel_w10 rows 42487-42498: the answers differ run to run and from passes, the second call is garbage;
    // passes are the same every run). Suspect: a kept graph plan of the first call with stale KV addresses after the KV zone moved during the call
    const bool lm_whole = model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP;
    const bool lm_any   = lm_arch || lm_whole;
    struct lm_meas_t {   // a passes call's drive bytes and re-reads (the RAM pool's per-expert read epoch: read twice in a call = evicted and revisited), at its end
        bool on = false; double c0 = 0.0, h0 = 0.0, M = 0.0, later = 0.0; uint32_t k = 0;
        ~lm_meas_t() {
            if (!on) { return; }
            struct ggml_rampool_stats r1; ggml_rampool_stats_fork(&r1, false);
            if ((double) r1.cold_bytes < c0 || (double) r1.churn_bytes < h0) { return; }   // the stats were reset in between: no measure
            const double all = (double) r1.cold_bytes - c0, again = (double) r1.churn_bytes - h0, prev = g_lm_churn;
            g_lm_churn = lm_churn_feed(prev, all, M, later, k);
            LLAMA_LOG_WARN("DECISION layer_major_churn: passes=%u drive_gb=%.2f reread_gb=%.2f est_drive_gb=%.2f fix=%.2f->%.2f\n",
                    k, all / 1e9, again / 1e9, (M + (double) (k - 1) * later * prev) / 1e9, prev, g_lm_churn);
        }
    } lm_meas;
    struct lm_tfix_t {   // the call's measured time against the chosen mode's raw estimate, at its end (a cut call measures nothing)
        bool on = false, layer = false; int64_t t0 = 0; double est_us = 0.0;
        ~lm_tfix_t() {
            if (!on || est_us <= 0.0 || g_cut_abort.load()) { return; }
            const double r = (double) (ggml_time_us() - t0) / est_us;
            if (!(r > 0.05 && r < 50.0)) { return; }
            // the first prompt call of the process runs on an empty RAM pool (the fill and the drives' first reads): its time is no mode's. It set the passes'
            // fix to 11.74 on Qwen4 128k (rel_q5b 12-05) and the planner then took layer-major for every later call (passes never ran again to correct it):
            // 1073 i/s against passes' 1866. A fix is a blend from 1, within [0.5, 2]: one call never decides alone, and no mode is shut out by its fix
            static int calls = 0;
            if (calls++ == 0) { LLAMA_LOG_WARN("DECISION layer_major_timefix: mode=%s measured/estimated=%.2f skipped (the first prompt call: empty RAM pool)\n", layer ? "layer" : "passes", r); return; }
            double & f = layer ? g_lm_fix_lm : g_lm_fix_pass;
            const double prev = f;
            f = std::min(2.0, std::max(0.5, 0.5 * prev + 0.5 * r));
            LLAMA_LOG_WARN("DECISION layer_major_timefix: mode=%s measured/estimated=%.2f fix=%.2f->%.2f\n", layer ? "layer" : "passes", r, prev, f);
        }
    } lm_tfix;
    bool lm_said = false;   // this call's DECISION layer_major line went out (one a prompt call)
    // a memory that cannot replay a pass view (iSWA so far) keeps the passes, never the abort below. Rollback snapshots (n_rs_seq, a speculative draft on a
    // recurrent model) make the recurrent part refuse to replay: Qwen4 + its MTP draft aborted at the second request's first layer group
    const bool lm_replay = memory && memory->can_replay_fork() && lm_rs_ok;
    if (lm_size != 0 && !lm_replay && lm_any && n_tokens_all > (int64_t) n_ubatch_call) {
        static int said_nr = 0;
        lm_said = true; if (said_nr++ < 4) { LLAMA_LOG_WARN("DECISION layer_major: rule=memory tokens=%lld mode=passes (this memory cannot replay a pass view)\n", (long long) n_tokens_all); }
    }
    if (lm_size == 0 && lm_replay && !g_split_sub && !cparams.embeddings && lm_any && cparams.moe_cache && n_tokens_all > (int64_t) n_ubatch_call) {   // forced passes: the estimates too
        lm_in in;
        const uint32_t L = (uint32_t) model.hparams.n_layer();
        const double sb = (double) model.hparams.n_embd * (lm_hc0 ? (double) model.hparams.dsv4_hc_mult : 1.0) * sizeof(float);
        if (lm_in_dense(model, (uint32_t) n_tokens_all, 0, n_ubatch_call, L, sb, in)) {
            in.churn_fix = g_lm_churn; in.graph_us = g_lm_graph_us.load(std::memory_order_relaxed);
            const uint32_t c2 = lm_chunk_max(in), cm = c2 > 0 ? c2 : lm_chunk_max(in, 1), ch = cm > 0 ? std::min(cm, n_ubatch_call) : n_ubatch_call;
            lm_plan pl;
            const double t_l = estimate_layermajor_time(in, (uint32_t) ((n_tokens_all + ch - 1) / ch), &pl), t_p = lm_passes_time(in, n_ubatch_call, 0);
            lm_est_log("forced_passes", in, n_ubatch_call, t_l, t_p, pl.k, pl.chunk);
        }
    }
    if (lm_size != 0 && lm_replay && !g_split_sub && !cparams.embeddings && lm_any && n_tokens_all > (int64_t) n_ubatch_call) {   // the memory says at the first replay whether it can
        const uint32_t L = (uint32_t) model.hparams.n_layer();
        if (lm_size > 0) {
            lm_groups = lm_fixed_groups(L, (uint32_t) lm_size);
            if (lm_size == 1) {   // forced, one layer a group: held as in the default rule
                uint32_t llama_moe_cache_lm_one_entry_fork(uint32_t n, uint32_t ub, size_t cells_end);
                const uint32_t c1 = llama_moe_cache_lm_one_entry_fork((uint32_t) n_tokens_all, n_ubatch_call, memory ? (size_t) kv_cells_held_fork(memory.get(), cparams) + (size_t) n_tokens_all : 0);
                if (c1 > 0) { n_ubatch_call = std::min(n_ubatch_call, c1); }
            }
            {   // the estimates of the forced call too: its inputs replay in a test against what it measured
                lm_in in;
                const double sb = (double) model.hparams.n_embd * (lm_hc0 ? (double) model.hparams.dsv4_hc_mult : 1.0) * sizeof(float);
                if (cparams.moe_cache && lm_in_dense(model, (uint32_t) n_tokens_all, 0, n_ubatch_call, L, sb, in)) {
                    in.churn_fix = g_lm_churn; in.graph_us = g_lm_graph_us.load(std::memory_order_relaxed);
                    const uint32_t c2 = lm_chunk_max(in), cm = c2 > 0 ? c2 : lm_chunk_max(in, 1), ch = cm > 0 ? std::min(cm, n_ubatch_call) : n_ubatch_call;
                    lm_plan pl;
                    const double t_l = estimate_layermajor_time(in, (uint32_t) ((n_tokens_all + ch - 1) / ch), &pl), t_p = lm_passes_time(in, n_ubatch_call, 0);
                    lm_est_log("forced", in, n_ubatch_call, t_l, t_p, pl.k, pl.chunk);
                }
            }
            lm_said = true; LLAMA_LOG_WARN("DECISION layer_major: rule=forced tokens=%lld passes=%lld group=%d mode=layer\n", (long long) n_tokens_all, (long long) ((n_tokens_all + n_ubatch_call - 1) / n_ubatch_call), lm_size);
        } else if (lm_size == -2) {
            lm_in in;
            const double sb = (double) model.hparams.n_embd * (lm_hc0 ? (double) model.hparams.dsv4_hc_mult : 1.0) * sizeof(float);
            const bool cpu_only = std::all_of(model.devices.begin(), model.devices.end(), [](const auto & d) { return ggml_backend_dev_type(d.dev) == GGML_BACKEND_DEVICE_TYPE_CPU; });
            size_t llama_moe_mem_available_fork();
            if (cpu_only && !cparams.moe_cache && lm_any && llama_model_size(&model) > llama_moe_mem_available_fork()) {
                // no card and the model past RAM (pool or mmap alike): each pass reads every weight from the drive again, a layer walk reads each layer once a call
                // (the 8 GB laptop Ergo CPU only, 4087 tokens in passes of 512: 8 x 265 GB, 430 s a pass). One layer a group: it fits RAM while every chunk goes through it
                lm_groups = lm_fixed_groups(L, 1);
                lm_said = true; LLAMA_LOG_WARN("DECISION layer_major: rule=cpu_only tokens=%lld passes=%lld model_gb=%.1f ram_gb=%.1f mode=layer\n", (long long) n_tokens_all,
                        (long long) ((n_tokens_all + n_ubatch_call - 1) / n_ubatch_call), llama_model_size(&model) / 1e9, llama_moe_mem_available_fork() / 1e9);
            } else if (lm_any && cparams.moe_cache && !cparams.ctx_other && lm_in_dense(model, (uint32_t) n_tokens_all, 0, n_ubatch_call, L, sb, in)) {
                // fix B: a layer that cannot stay on any card alone while its share over the cards can turns the expert split on, at this
                // call's size; the compute is reserved again and the inputs are read again at each card's share (lm_in_split)
                bool llama_moe_cache_split_auto_fork(const lm_in & in, int64_t n_tokens);
                if (llama_moe_cache_split_auto_fork(in, n_tokens_all)) {
                    sched_need_reserve = true;
                    sched_reserve();
                    if (!lm_in_dense(model, (uint32_t) n_tokens_all, 0, n_ubatch_call, L, sb, in)) { in = lm_in{}; }
                }
                double M = 0.0;
                for (const auto & x : in.layers) { M += x.M; }
                const uint32_t passes = (uint32_t) ((n_tokens_all + n_ubatch_call - 1) / n_ubatch_call);
                // what the RAM pool can still keep is read once by the passes as well (the first pass fills it): only the rest is read again every pass
                double ms_lm = 0.0, ms_pass = 0.0;   // the estimators' ms per prompt token of both ways: the rule takes the passes when they are estimated faster
                {
                    lm_in e = in;
                    e.churn_fix = g_lm_churn;   // the churn measured on earlier passes calls (lm_churn_feed)
                    e.graph_us = g_lm_graph_us.load(std::memory_order_relaxed);
                    const uint32_t c2 = lm_chunk_max(e), cm = c2 > 0 ? c2 : lm_chunk_max(e, 1);
                    const uint32_t ch = cm > 0 ? std::min(cm, n_ubatch_call) : n_ubatch_call;
                    lm_plan pl;
                    const double t_l = estimate_layermajor_time(e, (uint32_t) ((n_tokens_all + ch - 1) / ch), &pl), t_p = lm_passes_time(e, n_ubatch_call, 0);
                    lm_est_total_us = t_l;
                    lm_est_log("default", e, n_ubatch_call, t_l, t_p, pl.k, pl.chunk);
                    ms_lm = t_l > 0.0 ? t_l / 1e3 / (double) n_tokens_all : 0.0; ms_pass = t_p > 0.0 ? t_p / 1e3 / (double) n_tokens_all : 0.0;
                    // the walk's estimate by part, as the auto rule says it (the default rule's pick showed totals only: Qwen3.6 1.2 GiB picked passes, the walk measured 28% faster, q36p)
                    LLAMA_LOG_WARN("decode: layer-major estimate: %u chunks of %u: drives %.1f, uploads %.1f, compute %.1f, graphs %.1f s (%zu groups) vs passes of %u %.1f s\n",
                            pl.k, pl.chunk, pl.ssd_us / 1e6, pl.link_us / 1e6, pl.comp_us / 1e6, pl.fixed_us / 1e6, pl.groups.size(), n_ubatch_call, t_p / 1e6);
                }
                const double raw_lm = ms_lm, raw_pass = ms_pass;
                ms_lm *= g_lm_fix_lm; ms_pass *= g_lm_fix_pass;   // each mode's measured / estimated time of earlier calls
                const bool take = lm_default_take(M, in.hold_b, passes, ms_lm * 1e3 * (double) n_tokens_all, ms_pass * 1e3 * (double) n_tokens_all);
                lm_tfix.on = true; lm_tfix.layer = take; lm_tfix.t0 = ggml_time_us(); lm_tfix.est_us = (take ? raw_lm : raw_pass) * 1e3 * (double) n_tokens_all;
                if (take) {
                    lm_groups = lm_fixed_groups(L, 1);
                    // the layer held over its chunks: one stream entry, chunks at most what fits beside it (llama_moe_cache_lm_one_entry_fork)
                    uint32_t llama_moe_cache_lm_one_entry_fork(uint32_t n, uint32_t ub, size_t cells_end);
                    const uint32_t c1 = llama_moe_cache_lm_one_entry_fork((uint32_t) n_tokens_all, n_ubatch_call, memory ? (size_t) kv_cells_held_fork(memory.get(), cparams) + (size_t) n_tokens_all : 0);
                    if (c1 > 0) { n_ubatch_call = std::min(n_ubatch_call, c1); }
                }
                else {   // passes: the call's re-reads teach the churn share at its end (lm_meas)
                    ggml_rampool_epoch_fork();
                    struct ggml_rampool_stats r0; ggml_rampool_stats_fork(&r0, false);
                    double R = 0.0; for (const auto & x : in.layers) { R += std::max(0.0, x.S - x.M); }
                    lm_meas.on = true; lm_meas.c0 = (double) r0.cold_bytes; lm_meas.h0 = (double) r0.churn_bytes; lm_meas.k = passes;
                    lm_meas.M = M; lm_meas.later = M > in.hold_b ? lm_passes_later_b(M, R, in.hold_b) : 0.0;
                }
                lm_said = true; LLAMA_LOG_WARN("DECISION layer_major: rule=default tokens=%lld passes=%u drive_gb=%.2f hold_gb=%.2f est_ms_tok_layer=%.3f est_ms_tok_passes=%.3f mode=%s ssd_gbs=%.2f tok_us=%.1f pass_tokens=%u\n", (long long) n_tokens_all, passes, M / 1e9, in.hold_b / 1e9, ms_lm, ms_pass, take ? "layer" : "passes", in.ssd_gbs, in.tok_us, n_ubatch_call);   // the last three: the gain curve's inputs (run.py lmcurve)
                LLAMA_LOG_WARN("%s: layer-major default: %lld tokens in %u passes, %.2f GB of experts on the drives only, %.2f GB of room in the RAM pool: %s\n", __func__,
                        (long long) n_tokens_all, passes, M / 1e9, in.hold_b / 1e9, take ? "layer by layer (--moe layer-major=0: passes)" : "passes");
            }
        } else {
            lm_in in;
            const double sb = (double) model.hparams.n_embd * (lm_hc0 ? (double) model.hparams.dsv4_hc_mult : 1.0) * sizeof(float);
            if (lm_in_dense(model, (uint32_t) n_tokens_all, 0, n_ubatch_call, L, sb, in)) {
                in.graph_us = g_lm_graph_us.load(std::memory_order_relaxed);
                // the chunk: the largest at which a layer stays on the card with the next one's uploads beside it (each layer streams once a call), else the call's pass
                const uint32_t c_max2 = lm_chunk_max(in), c_max = c_max2 > 0 ? c_max2 : lm_chunk_max(in, 1);   // a layer with the next beside it, else alone
                const uint32_t chunk = c_max > 0 ? std::min(c_max, n_ubatch_call) : n_ubatch_call;
                const uint32_t k = (uint32_t) ((n_tokens_all + chunk - 1) / chunk);
                lm_plan p;
                const double t_lm = estimate_layermajor_time(in, k, &p), t_pass = lm_passes_time(in, n_ubatch_call, 0);
                const bool take = t_lm > 0.0 && (t_pass <= 0.0 || t_lm < t_pass);
                if (take) { lm_groups = p.groups; n_ubatch_call = p.chunk; }
                lm_said = true; LLAMA_LOG_WARN("DECISION layer_major: rule=auto tokens=%lld chunks=%u est_ms_tok_layer=%.3f est_ms_tok_passes=%.3f mode=%s\n", (long long) n_tokens_all, k, t_lm / 1e3 / (double) n_tokens_all, t_pass / 1e3 / (double) n_tokens_all, take ? "layer" : "passes");
                LLAMA_LOG_WARN("%s: layer-major auto: %lld tokens, chunk max %u (a layer held %s), %u chunks of %u: %s %.1f s (%zu groups; drives %.1f, uploads %.1f, compute %.1f s) vs passes of %u %.1f s\n", __func__,
                        (long long) n_tokens_all, c_max, c_max2 > 0 ? "with the next beside it" : "alone", k, p.chunk, take ? "taken" : "not taken", t_lm / 1e6, p.groups.size(), p.ssd_us / 1e6, p.link_us / 1e6, p.comp_us / 1e6, n_ubatch_call, t_pass / 1e6);
                {   // the fit it computed: each group's kind (H2 held with room for the next, H held, S streamed, +R read again from the drives every chunk), layers, bytes
                    static const char * const kn[3] = { "S", "H", "H2" };
                    std::string gl;
                    double S_l = 0.0, M_l = 0.0;
                    for (const auto & x : in.layers) { S_l = std::max(S_l, x.S); M_l = std::max(M_l, x.M); }
                    for (const auto & g : p.groups) {
                        double S = 0.0, M = 0.0;
                        for (uint32_t l = g.a; l < g.b; ++l) { S += in.layers[l].S; M += in.layers[l].M; }
                        gl += format(" %s%s[%u-%u) %.2f/%.2f", kn[g.kind], g.reread ? "+R" : "", g.a, g.b, S / 1e9, M / 1e9);
                    }
                    const double R = p.groups.empty() || in.cards.empty() ? 0.0 : lm_ring_b(in.cards[(size_t) p.groups[0].card], p.chunk);
                    LLAMA_LOG_WARN("%s: layer-major fit: chunk %u tokens, ring %.2f GB, RAM hold %.2f GB, largest layer: upload %.2f GB, drives %.2f GB; groups (kind[layers) upload/drives GB):%s\n",
                            __func__, p.chunk, R / 1e9, in.hold_b / 1e9, S_l / 1e9, M_l / 1e9, gl.c_str());
                }
            }
        }
        if (lm_groups.size() < 2) { lm_groups.clear(); }
    }
    if (!lm_said && n_tokens_all > 32) {   // a prompt call the layer walk never weighed: the reason in the same line form
        const char * why = lm_size == 0 ? "off" : !lm_any ? "arch" : n_tokens_all <= (int64_t) n_ubatch_call ? "one_pass"
                         : cparams.embeddings ? "embeddings" : g_split_sub ? "split_sub" : !lm_replay ? "memory" : (lm_size == -2 && !cparams.moe_cache) ? "no_cache" : "no_input";
        LLAMA_LOG_WARN("DECISION layer_major: rule=%s tokens=%lld mode=passes\n", why, (long long) n_tokens_all);
    }
    // fork (--moe lm-experts=1, with layer-major on; qwen4exp): every layer in two halves, as a prompt engine that streams a layer's experts once for many
    // chunks: its attention half chunk by chunk (the memory replays each chunk), then its FFN half over super-chunks of the call's tokens (--moe lm-super=N,
    // default the whole call), so the experts of the layer go up once per super-chunk whatever the card holds; the head last. lm_phase: 0 whole, 1 attention, 2 FFN
    // default off (Ergo 8g p1s/p1t: the default rule's walk through the FFN super-chunks stopped after its first 7936- or 3968-token FFN graph in 3
    // cells of 2 builds, no layer finished; the whole-layer walk ran). --moe lm-experts=1 runs it
    // Kimi K3.1: no FFN halves (whole layers instead): the second 32k call of --moe lm-experts=1 ended in NaN logits (k31ds2 row 42468, 2x3090; the first
    // call's output matched passes and whole layers), and its layer (5.9 GB of experts) is larger than the lend, so the halves ran 10 super-chunks, slower
    // than 8 whole-layer chunks (69 vs 75 prompt i/s). Lifted when the NaN is found
    // --moe lm-experts=2: the halves on K3.1 too (the NaN hunt: suspect keep-hot moves at the lends of the second call, the first call has no decode-hot experts)
    const int lm_exp_opt = [] { const char * x = llama_moe_get_opt("lm-experts"); return x ? atoi(x) : 0; }();
    const bool lm_exp = lm_exp_opt == 2 || (lm_exp_opt != 0 && !lm_k31_ok);
    const uint32_t lm_super_opt = llama_live_opt([]() -> uint32_t { const char * x = llama_moe_get_opt("lm-super"); return x ? (uint32_t) std::max(0, atoi(x)) : 0u; });
    std::vector<int> lm_phase;
    // fork: the draft reads each pass's features right after the pass (layer_inp_per_pass_on_fork): a pass never has more rows than the buffer, and
    // no layer-major groups (a group writes the inputs of its own layers only, so a pass's rows are complete only after the last group)
    if (layer_inp_dev && layer_inp_per_pass_on_fork(this)) {
        if (!lm_groups.empty()) {
            static bool said = false;
            if (!said) { said = true; LLAMA_LOG_WARN("%s: the draft reads each pass's features: the call runs in passes, not layer-major groups\n", __func__); }
            lm_groups.clear();
        }
        if (!layer_inp_graph_rows_fork(this)) {
            n_ubatch_call = std::min<uint32_t>(n_ubatch_call, (uint32_t) layer_inp_dev->ne[1]);
        }
    }
    // a looped model: one visit a group (the cache knows a group by its physical layer, lm_visit_phys_fork)
    if (!lm_groups.empty()) { const uint32_t Lv = model.hparams.n_layer(); if (Lv > 0 && model.lm_visit_phys_fork((int) Lv - 1) != (int) Lv - 1) { lm_groups = lm_fixed_groups(Lv, 1); } }
    if (lm_exp && lm_arch && !lm_groups.empty()) {
        const uint32_t L = (uint32_t) model.hparams.n_layer();
        lm_groups.clear();
        for (uint32_t l = 0; l < L; ++l) { for (int ph : { 1, 2 }) { lm_group g; g.a = l; g.b = l + 1; lm_groups.push_back(g); lm_phase.push_back(ph); } }
        lm_group h; h.a = L; h.b = L; lm_groups.push_back(h); lm_phase.push_back(0);
    }
    lm_phase.resize(lm_groups.size(), 0);   // whole layers (--moe lm-experts=0): phase 0 each; the group loop reads lm_phase[lm_g - 1] (an empty vector: SIGSEGV at the second group)
    if (cparams.moe_cache && memory) { llama_moe_cache_pp_repass_fork(n_tokens_all, n_ubatch_call); }   // fork: the planner's features follow the pass size that runs
    if (cparams.moe_cache && memory && !cparams.ctx_other && n_tokens_all >= 64) { llama_moe_cache_call_lend_fork(sched.get(), (uint32_t) n_tokens_all, n_ubatch_call); }   // fork: the lend kept from the call before comes down to this call's pass
    if (pass_report) { llama_moe_prompt_begin_fork((uint32_t) n_tokens_all, n_ubatch_call); }
    if (cparams.moe_cache && memory && n_tokens_all >= 64) {   // the mask math, checkable against the host pins in the same log (--moe log=m not needed: one line per call)
        const uint64_t kv_end = (uint64_t) kv_cells_held_fork(memory.get(), cparams) + n_tokens_all;
        const uint64_t mask_b = (uint64_t) GGML_PAD(n_ubatch_call, 64) * GGML_PAD(kv_end, 256) * 2;
        LLAMA_LOG_WARN("%s: pass size: %u tokens in this call, %llu cells at its end, pass of %u (limit %u from the pinned-mask budget %.0f MiB), the mask of a full pass %.0f MiB\n", __func__,
                n_tokens_all, (unsigned long long) kv_end, n_ubatch_call, n_ubatch_lim, mask_budget_mib, mask_b / 1048576.0);
        if (pass_tok_max > 0 && lm_groups.empty()) {   // fewer passes than the resources allow is waste: every pass re-reads the experts
            const uint32_t k = (uint32_t) ((n_tokens_all + n_ubatch_call - 1) / n_ubatch_call), k0 = (uint32_t) ((n_tokens_all + pass_tok_max - 1) / pass_tok_max);
            LLAMA_LOG_WARN("DECISION pass_count: tokens=%lld passes=%u min=%u pass=%u pass_max=%u%s\n", (long long) n_tokens_all, k, k0, n_ubatch_call, pass_tok_max,
                    k > k0 ? " WASTE (a pass smaller than VRAM, RAM and the RAM pool's loan allow)" : "");
        }
        // the startup fit checked against the real graphs, every model: the host buffer the scheduler holds now (the largest graph reserved so far) against
        // the fit at this call's pass and cells. Actual well above predicted = an input the fit does not see (it grows with something the calibration did not vary).
        if (g_host_ok && backend_cpu) {
            const double pred = (double) n_ubatch_call * (g_host_a * (double) kv_end + g_host_b) + g_host_d * (double) kv_end + g_host_c;
            const double act  = (double) ggml_backend_sched_get_buffer_size(sched.get(), backend_cpu);
            LLAMA_LOG_WARN("%s: host buffer check: fit %.0f MiB for this call's pass, scheduler holds %.0f MiB (the largest graph so far)%s\n", __func__,
                    pred / 1048576.0, act / 1048576.0, act > 1.10 * pred + 64.0 * 1048576.0 ? " -- MORE than the fit: an input the calibration misses" : "");
        }
    }

    while (true) {
        {
            void llama_batch_pass_lens_fork(const std::vector<uint32_t> * lens);   // llama-batch.cpp (no header edit)
            as_planned = !pipe_lens.empty() && n_ubatch_call == *std::max_element(pipe_lens.begin(), pipe_lens.end());   // a cap, a bias or a forced length came after the plan: one length
            llama_batch_pass_lens_fork(as_planned ? &pipe_lens : nullptr);
            mctx = memory->init_batch(*balloc, rs_pass_least_fork(n_ubatch_call, cparams.n_rs_seq, n_ubatch_lim), embd_all);
            llama_batch_pass_lens_fork(nullptr);
        }
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        const bool mu = memory_update(true);
                        if (cparams.moe_cache) { LLAMA_LOG_WARN("%s: the memory refused the batch (pass of %u tokens%s): cache optimization %s\n", __func__, n_ubatch_call, lm_groups.empty() ? "" : ", layer-major", mu ? "changed it, the same pass again" : "changed nothing"); }
                        if (mu) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    if (cparams.moe_cache) {
                        const uint32_t need = kv_cells_held_fork(memory.get(), cparams) + n_tokens_all;
                        // the KV of this tier holds the request: the pass is too big for the cells the pool has room for beside its graph, not the KV too big. A smaller pass, never
                        // another tier: a tier loses quality, and with most models at 1M context at most, a KV that really cannot fit hardly ever happens. Nothing of this call ran yet.
                        const llama_kv_fit_caps cp = llama_moe_cache_kv_fit_caps_fork();
                        const size_t hold = kvx_cap(cp, kv_tier);
                        if (cp.valid && need <= hold) {
                            size_t llama_moe_cache_dense_layers_in_fork();   // llama-moecache-fork.cpp (no header edit)
                            const int next = did_retier ? -1 : kvx_next_step(kv_tier);   // the list decides in kv_fit_select
                            const kvx_step step = kvx_refused_step(true, n_tokens_all, n_ubatch_call, 64, next, llama_moe_cache_dense_layers_in_fork() > 0);
                            if (step == KVX_STEP_PASS) {
                                LLAMA_LOG_WARN("%s: the KV slot refused a pass of %u tokens: passes of %u instead%s\n", __func__, n_ubatch_call,
                                        std::max<uint32_t>(64, n_ubatch_call * 3 / 4 / 32 * 32), lm_groups.empty() ? "" : " (layer-major: the hold was sized for the refused pass)");
                                n_ubatch_call = std::max<uint32_t>(64, n_ubatch_call * 3 / 4 / 32 * 32);
                                llama_moe_cache_pp_repass_fork(n_tokens_all, n_ubatch_call);   // fork: the KV did not fit (a fact); the features follow the smaller pass
                                continue;
                            }
                            // the format holds it, the slot does not: a dense model sends a layer to RAM and tries again
                            bool llama_moe_cache_dense_make_room_fork(ggml_backend_sched_t sched);   // llama-moecache-fork.cpp (no header edit)
                            if (step == KVX_STEP_LAYER && llama_moe_cache_dense_make_room_fork(sched.get())) {
                                gf_res_prev_active = nullptr;   // a layer's weights moved
                                llama_moe_cache_kv_tail_grow_fork(sched.get(), n_tokens_all);
                                continue;
                            }
                            if (step != KVX_STEP_FORMAT) {
                                LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());
                                return 1;
                            }
                        }
                    }
                    if (cparams.moe_cache && !did_retier) {   // qkv-ram-fallback in place: the KV of this tier is full: the next tier, same batch again
                        char note[512] = { 0 };
                        const uint32_t need = kv_cells_held_fork(memory.get(), cparams) + n_tokens_all;
                        const int32_t r = kv_fit_select(need, -1, note, sizeof(note));
                        did_retier = kv_tier == KVX_RAM;   // each time a lower format or a layer less, so it ends; RAM repeats: once
                        if (note[0]) { LLAMA_LOG_WARN("%s: %s\n", __func__, note); }
                        if (r >= 0 && (r & 256)) {
                            if (model.hparams.n_expert == 0) { llama_moe_cache_kv_tail_grow_fork(sched.get(), n_tokens_all); }   // a layer may have left: the zone takes its room
                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // the first position of every sequence in this call: a CUDA out-of-memory takes the whole call back (g_oom_tc)
    std::vector<std::pair<llama_seq_id, llama_pos>> call_pos_min;
    for (uint32_t sq = 0; sq < cparams.n_seq_max && sq < (uint32_t) LLAMA_MAX_SEQ; ++sq) {
        const llama_pos p0 = balloc->seq_pos_min((llama_seq_id) sq);
        if (p0 >= 0) { call_pos_min.emplace_back((llama_seq_id) sq, p0); }
    }

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    // fork (layer-major prompt, --moe layer-major=N, fork/docs/layer-major-prompt.md): the call's passes run group by group, N layers a group, every pass through
    // one group before the next starts, so each expert streams once per call. The memory replays each pass's first view (replay_fork); the residual stream
    // between groups is kept in host memory; logits come from the last group only. A model whose builder reads the window (llama_lm_window_fork): OLMoE.
    // --moe layer-major=auto (-1): the planner's groups (lm_in from the cache, estimate_layermajor_time at the context's micro-batch) when its time is below the
    // equal passes' (lm_passes_time) from the same inputs; the pick and both times are logged
    size_t lm_n = lm_groups.empty() ? 1 : lm_groups.size();   // the re-planning may replace the rest (lm_next_pick)
    // the state rows in pinned memory of the output card's host type (as buf_output): the group graphs' copies out of the card run async, and set_input reads
    // them without a pageable bounce. One buffer per context, kept between calls and grown to the largest call (host memory only: a grow frees and allocates once)
    float * lm_state_p = nullptr;
    size_t  lm_state_n = 0;
    // hyper-connections: the state is hc x n_embd wide, a later group keeps its tokens (PLE) and reads the state through embd_state; K3.1 the same way, 2 x n_embd;
    // DeepSeek-V4.1: the hc pre-mix weights of the next collapse ride beside the residual (single-pass mHC, src/models/deepseek41.cpp)
    const bool lm_hc = lm_hc0 || lm_k31_ok;
    const int64_t lm_embd = (int64_t) model.hparams.n_embd * (lm_hc0 ? (int64_t) model.hparams.dsv4_hc_mult : lm_k31_ok ? 2 : 1) + (model.arch == LLM_ARCH_DEEPSEEK41 ? (int64_t) model.hparams.dsv4_hc_mult : 0)
                          + (model.arch == LLM_ARCH_NEMOCHONK ? (int64_t) model.hparams.n_embd : 0);   // NemoChonk: the experts' input, read before the attention
    if (lm_n > 1) {
        lm_state_n = (size_t) n_tokens_all * (size_t) lm_embd;
        std::lock_guard<std::mutex> lk(lm_buf_mtx);
        auto & lb = lm_bufs[this];
        if (!lb || ggml_backend_buffer_get_size(lb.get()) < lm_state_n * sizeof(float)) {
            lb.reset();
            ggml_backend_dev_t od = model.dev_output();
            ggml_backend_buffer_type_t hb = od ? ggml_backend_dev_host_buffer_type(od) : nullptr;
            // the RAM pool gives way first, as for a pass's host buffer (rp_give): only the part the RAM over the margin does not cover. Kimi K3.1 32k on two
            // cards (rel_ergo_t3): 1787 MiB pinned at 3.0 GiB available, the RAM guard killed the server; the pool had been asked only for the pass buffer
            if (cparams.moe_cache) { lm_host_ask_fork(lm_state_n * sizeof(float), "state rows", sched.get()); }   // one rule with the carried rows (lm_host_ask_fork)
            lb.reset(ggml_backend_buft_alloc_buffer(hb ? hb : ggml_backend_cpu_buffer_type(), lm_state_n * sizeof(float)));
            if (!lb && hb) { lb.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), lm_state_n * sizeof(float))); }   // no pinned memory left: pageable
            ggml_pheap_lent_fork(false);   // the mark covered this buffer only
        }
        if (!lb) {   // no host memory for them (a commit limit: Ergo 8g p1i, 493 MiB refused with 65 MiB left): this call runs as passes, not an abort
            LLAMA_LOG_WARN("%s: layer-major: no host memory for the state rows (%.1f MiB): this call of %lld tokens runs as passes\n", __func__,
                           lm_state_n * sizeof(float) / 1048576.0, (long long) n_tokens_all);
            lm_groups.clear(); lm_phase.clear();
            lm_n = 1; lm_state_n = 0;
        }
    }
    if (lm_n > 1) {
        std::lock_guard<std::mutex> lk(lm_buf_mtx);
        auto & lb = lm_bufs[this];
        lm_state_p = (float *) ggml_backend_buffer_get_base(lb.get());
        const bool carry_pin = llama_live_opt([]() -> bool { const char * x = llama_moe_get_opt("lm-carry-pin"); return x && atoi(x) != 0; });
        if (carry_pin && g_lm_carry_owner != this) {   // the carried rows pinned as the state rows: the copies in at the link's rate, out async
            ggml_backend_dev_t od = model.dev_output();
            if (ggml_backend_buffer_type_t hb = od ? ggml_backend_dev_host_buffer_type(od) : nullptr) {
                if (g_lm_carry_owner) { g_lm_carry.unpin(); }   // another context's blocks (one layer-major context at a time)
                g_lm_carry_hb = hb; g_lm_carry_owner = this;
                g_lm_carry.pin_alloc = lm_carry_pin_alloc; g_lm_carry.pin_free = lm_carry_pin_free;
            }
        }
        lm_carry_hooks_fork();            // every new block of them asks the RAM pool first (bug-log 30)
        g_lm_ask_sched = sched.get();     // ... after this call's queued graphs end (rp_give drains it)
        g_lm_carry.begin(n_tokens_all);   // carried rows of this call (llama-lmcarry-fork.h)
        static int said = 0;
        if (said++ < 4) { LLAMA_LOG_WARN("%s: layer-major: %lld tokens in %zu groups of %d layers, state %.1f MiB\n", __func__, (long long) n_tokens_all, lm_n, lm_size,
                                         lm_state_n * sizeof(float) / 1048576.0); }
    }
    void llama_lm_phase_set_fork(int ph);
    bool llama_moe_cache_lm_hold_fork(int il);
    void llama_kv_replay_call_set_fork(bool on);   // llama-kv-cache.cpp: the memory keeps each ubatch's window layout for the replays of this call only
    llama_kv_replay_call_set_fork(lm_n > 1);
    struct lm_reset_t { bool on; ~lm_reset_t() { llama_kv_replay_call_set_fork(false); if (on) { llama_lm_window_set_fork(0, -1); llama_lm_phase_set_fork(0); llama_moe_cache_lm_group_fork(-1, -1); llama_moe_cache_lm_hold_fork(-1); g_lm_carry.begin(0); g_lm_ask_sched = nullptr; } } } lm_reset { lm_n > 1 };   // every return
    // fork (--moe cut): the cut stops the call here, at a boundary: its positions leave the memory, the server frees the slot (decode returns 2)
    auto cut_stop = [&]() -> bool {
        if (!g_cut_abort.load()) { return false; }
        ggml_backend_sched_synchronize(sched.get());
        llama_dsplit_pass_abandon_fork();
        for (auto & pm : call_pos_min) { memory->seq_rm(pm.first, pm.second, -1); }
        n_queued_tokens = 0;
        t_compute_start_us = 0;
        g_cut_abort = false;
        return true;
    };
    for (size_t lm_g = 0; lm_g < lm_n; ++lm_g) {
    const bool lm_on = lm_n > 1;
    bool lm_last = lm_g + 1 == lm_n;                            // both again after the re-planning below (it may replace this group)
    int  lm_ph   = lm_g < lm_phase.size() ? lm_phase[lm_g] : 0;
    if (lm_on) {
        ggml_backend_sched_synchronize(sched.get());   // the group before has computed: its blocks may go, its state rows are in host memory
        if (lm_g == 0) { static bool said_dense = false; if (!said_dense) { said_dense = true; lm_dense_layout_log(model); } }
        {   // what each half uploaded this call (attention halves read no experts: what they upload is waste), said at the head
            int64_t llama_moe_cache_up_bytes_fork();
            static int64_t up_mark = 0, up_ph[3] = {};
            static int said_up = 0;
            const int64_t up = llama_moe_cache_up_bytes_fork();
            static int64_t t_mark = 0, t_ph[3] = {};   // wall time of each half (group start to the next group's start)
            const int64_t tn = ggml_time_us();
            if (lm_g == 0) { up_ph[0] = up_ph[1] = up_ph[2] = 0; t_ph[0] = t_ph[1] = t_ph[2] = 0; for (int q = 0; q < 3; ++q) { g_lm_bld_us[q] = 0; g_lm_prep_us[q] = 0; g_lm_ub_n[q] = 0; for (int w = 0; w < 7; ++w) { g_lm_step_us[q][w] = 0; } } } else { up_ph[lm_phase[lm_g - 1]] += up - up_mark; t_ph[lm_phase[lm_g - 1]] += tn - t_mark; }
            up_mark = up; t_mark = tn;
            // what the drive read in each half, what the reads made each half wait for (the read-ahead's lead, --moe lm-read), the read-aheads the RAM pool cut
            // short (out of blocks: a deeper lead cannot help) and the carried rows' copies in (llama-lmcarry-fork.h), said with the uploads
            int64_t llama_moe_cache_lm_ahead_cut_fork();
            static int64_t ssd_mark = 0, ssd_ph[3] = {}, wt_mark = 0, wt_ph[3] = {}, cut_mark = 0, cut_ph[3] = {};
            struct ggml_rampool_stats rps; ggml_rampool_stats_fork(&rps, false);
            const int64_t ssd = (int64_t) rps.cold_bytes, wt = (int64_t) ggml_rampool_wait_us_fork(), cut = llama_moe_cache_lm_ahead_cut_fork();
            if (lm_g == 0) { for (int q = 0; q < 3; ++q) { ssd_ph[q] = wt_ph[q] = cut_ph[q] = 0; } g_lm_carry_in_b = 0; g_lm_carry_in_us = 0; }
            else { const int q = lm_phase[lm_g - 1]; ssd_ph[q] += ssd >= ssd_mark ? ssd - ssd_mark : ssd; wt_ph[q] += wt - wt_mark; cut_ph[q] += cut - cut_mark; }   // a reset in between: the bytes since
            ssd_mark = ssd; wt_mark = wt; cut_mark = cut;
            if (lm_last && said_up++ < 8) {
                LLAMA_LOG_WARN("%s: layer-major: uploaded this call: attention halves %.2f GB in %.1f s, FFN halves %.2f GB in %.1f s\n", __func__,
                        up_ph[1] / 1e9, t_ph[1] / 1e6, up_ph[2] / 1e9, t_ph[2] / 1e6);
                const double G = 1073741824.0, cin_s = g_lm_carry_in_us.load() / 1e6;
                LLAMA_LOG_WARN("%s: layer-major: SSD this call: attention halves %.2f GiB (%.2f GB/s over their %.1f s), FFN halves %.2f GiB (%.2f GB/s over %.1f s), %.2f GiB "
                        "in all (the \"SSD read by layer\" line's total); reads waited for %.1f s in the attention halves, %.1f s in the FFN halves; read-aheads cut short "
                        "(RAM pool out of blocks): %lld, %lld; carried rows in: %.1f GB in %.1f s (%.1f GB/s)\n", __func__,
                        ssd_ph[1] / G, t_ph[1] > 0 ? ssd_ph[1] / (t_ph[1] * 1e3) : 0.0, t_ph[1] / 1e6, ssd_ph[2] / G, t_ph[2] > 0 ? ssd_ph[2] / (t_ph[2] * 1e3) : 0.0,
                        t_ph[2] / 1e6, (ssd_ph[0] + ssd_ph[1] + ssd_ph[2]) / G, wt_ph[1] / 1e6, wt_ph[2] / 1e6, (long long) cut_ph[1], (long long) cut_ph[2],
                        g_lm_carry_in_b.load() / 1e9, cin_s, cin_s > 0.0 ? g_lm_carry_in_b.load() / 1e9 / cin_s : 0.0);
                // whole-layer groups (one entry a layer, phase 0) land in index 0: the halves' lines above print zeros for them (q8e Ergo 8g walk)
                LLAMA_LOG_WARN("%s: layer-major: whole layers this call: uploaded %.2f GB, SSD %.2f GiB (%.2f GB/s over their %.1f s), reads waited for %.1f s, "
                        "read-aheads cut short (RAM pool out of blocks): %lld\n", __func__, up_ph[0] / 1e9, ssd_ph[0] / G, t_ph[0] > 0 ? ssd_ph[0] / (t_ph[0] * 1e3) : 0.0,
                        t_ph[0] / 1e6, wt_ph[0] / 1e6, (long long) cut_ph[0]);
                {   const lm_hold_stats & hd = g_lm_hold;
                LLAMA_LOG_WARN("%s: layer-major hold: %d of %d FFN halves held, %u super-chunks a call at most (the smallest %u tokens), one sub-chunk each, "
                        "%d entry a layer at most (1: held whole), %d ended by a lend; held uploads %.2f GB = %.2f x their layers' experts (worst layer %d: %.2f x); "
                        "not held: %d class short of a layer, %d room under 256 tokens, %d too few blocks for one entry after the lend came back, the rest's uploads "
                        "%.2f GB; %lld lent blocks given back before them\n", __func__, hd.held, hd.ffn, hd.k_max, hd.S_min, hd.ent_max, hd.ended, hd.up / 1e9,
                        hd.layer > 0.0 ? hd.up / hd.layer : 0.0, hd.worst_il, hd.worst, hd.no_class, hd.no_room, hd.no_blocks, hd.up_rest / 1e9, (long long) hd.back); }
                LLAMA_LOG_WARN("%s: layer-major: before the compute (build, alloc, inputs): attention halves %.1f s over %lld graphs, FFN halves %.1f s over %lld graphs\n", __func__,
                        g_lm_prep_us[1] / 1e6, (long long) g_lm_ub_n[1], g_lm_prep_us[2] / 1e6, (long long) g_lm_ub_n[2]);
                int64_t rs[4]; ggml_backend_sched_realloc_stats_fork(rs, true);
                void llama_moe_cache_hook_stats_fork(int64_t out[3], bool reset);
                int64_t hs[3]; llama_moe_cache_hook_stats_fork(hs, true);
                LLAMA_LOG_WARN("%s: layer-major: stream hooks this call: %lld, %.2f s in them, %.2f s of it planning\n", __func__, (long long) hs[0], hs[1] / 1e6, hs[2] / 1e6);
                LLAMA_LOG_WARN("%s: layer-major: this call built graphs in %.2f s, allocated them in %.2f s (%lld allocations); %lld reallocations: %.2f s waiting for the backends, %.2f s re-planning; %lld placed by a kept plan\n", __func__,
                        g_lm_bld_us[0] / 1e6, g_lm_bld_us[1] / 1e6, (long long) g_lm_bld_us[2], (long long) rs[0], rs[1] / 1e6, rs[2] / 1e6, (long long) rs[3]);
                {   // bug-log 29: the input writes that waited for an earlier graph's uploads from the same host memory (the measuring line of the fix)
                    int64_t is[2]; ggml_backend_sched_inputs_settle_stats_fork(is, 1);
                    int64_t ht[2]; ggml_backend_host_touch_stats_fork(ht, 0);
                    LLAMA_LOG_WARN("%s: layer-major: input writes that waited for the uploads of the graph before: %lld, %.3f s waiting (host hazard map since start: %lld waits, %.3f s, at most %lld copies in the map)\n", __func__,
                            (long long) is[0], is[1] / 1e6, (long long) ht[0], ht[1] / 1e6, (long long) ggml_backend_host_map_peak_fork());
                }
                for (int h = 1; h < 3; ++h) {   // the steps between process_ubatch's marks (g_st_m 0..7: entry, apply+tail, graph, alloc, inputs, set_inputs, ...)
                    LLAMA_LOG_WARN("%s: layer-major: %s halves, s between marks 0-1 %.2f 1-2 %.2f (%.2f of it waiting for the previous graph) 2-3 %.2f 3-4 %.2f 4-5 %.2f 5-6 %.2f 6-7 %.2f\n", __func__, h == 1 ? "attention" : "FFN",
                            g_lm_step_us[h][0] / 1e6, g_lm_step_us[h][1] / 1e6, g_lm_sync_us[h] / 1e6, g_lm_step_us[h][2] / 1e6, g_lm_step_us[h][3] / 1e6, g_lm_step_us[h][4] / 1e6, g_lm_step_us[h][5] / 1e6, g_lm_step_us[h][6] / 1e6);
                    g_lm_sync_us[h] = 0;
                }
                void llama_moe_cache_ssd_log_fork(const char * when);
                llama_moe_cache_ssd_log_fork("layer-major call");
            }
        }
        {   // bug-log 30: the RAM floor is kept inside a layer-major call too (one call of minutes: the guard after each call came too late)
            void llama_moe_cache_ram_floor_fork();
            llama_moe_cache_ram_floor_fork();
        }
        {   // progress (a cut run takes its token time from the log): after each layer's FFN half, the call's time so far over the layers done
            static int64_t lm_t0 = 0;
            if (lm_g == 0) { lm_t0 = ggml_time_us(); }
            else if (lm_phase[lm_g - 1] == 2 || (lm_phase[lm_g - 1] == 0 && lm_groups[lm_g - 1].b > lm_groups[lm_g - 1].a)) {
                const double el = (ggml_time_us() - lm_t0) / 1e6, L = (double) model.hparams.n_layer(), done = (double) lm_groups[lm_g - 1].b;
                void llama_moe_cache_hook_stats_fork(int64_t out[3], bool reset);
                int64_t hs[3]; llama_moe_cache_hook_stats_fork(hs, false);   // the stream hooks' time so far (waiting for the layer's experts: drive reads, uploads)
                LLAMA_LOG_WARN("llama_moe_prompt_progress_fork: layer-major layer %u/%u after %.1f s: %.3f ms a token (the call's %lld tokens at this rate); %.1f s of it in stream hooks\n",
                        (unsigned) lm_groups[lm_g - 1].b, (unsigned) model.hparams.n_layer(), el, el * 1e3 * (L / done) / (double) n_tokens_all, (long long) n_tokens_all, hs[1] / 1e6);
                llama_cut_mark_fork((int64_t) n_tokens_all * (int64_t) done / (int64_t) L, (int64_t) n_tokens_all, el * 1e3 * (L / done) / (double) n_tokens_all);
            }
        }
        // fork: re-planning at a layer boundary: the start of layer l's attention half; every token of the call is at layer l. The layer just walked
        // is measured (wall time from its attention half's start), the next layer's FFN kind (split or not, --moe lm-split=auto) and passes for the rest
        // (--moe lm-replan=1) are picked from measures (lm_next_pick, llama-layermajor-fork.h)
        if (lm_ph == 1) {
            const bool replan = [] { const char * x = llama_moe_get_opt("lm-replan"); return x && atoi(x) != 0; }();
            int  llama_lm_split_opt_fork();
            void llama_lm_split_now_fork(int on);
            static std::vector<lm_layer_meas> rp_done;
            static int64_t rp_t = 0;
            static bool    rp_split = false;
            static std::vector<double> rp_w;
            const uint32_t L = (uint32_t) model.hparams.n_layer(), l = lm_groups[lm_g].a;
            const int64_t now = ggml_time_us();
            if (lm_g == 0) {
                rp_done.clear();
                rp_w.assign(L, 1.0);
                lm_in w;
                const double sb = (double) model.hparams.n_embd * (lm_hc0 ? (double) model.hparams.dsv4_hc_mult : 1.0) * sizeof(float);
                if (lm_in_dense(model, (uint32_t) n_tokens_all, 0, n_ubatch_call, L, sb, w) && w.layers.size() == L) {
                    for (uint32_t i = 0; i < L; ++i) { rp_w[i] = w.layers[i].S; }   // a layer's work: its expert bytes (a dense-lead layer 0: left out of the rates)
                }
            } else if (l > 0 && l <= L) {
                rp_done.push_back({ (double) (now - rp_t), rp_w[l - 1], rp_split });
            }
            rp_t = now;
            const bool split_auto = llama_lm_split_opt_fork() == 2;
            if ((replan || split_auto) && l < L) {
                lm_next_in ni;
                ni.done = rp_done;
                ni.split_ok = split_auto && llama_dsplit_ready_fork(model);
                double w_all = 0.0, w_done = 0.0;
                for (uint32_t i = 0; i < L; ++i) { w_all += rp_w[i]; if (i < l) { w_done += rp_w[i]; } }
                ni.w_rest = w_all - w_done;
                if (replan && lm_est_total_us > 0.0 && w_all > 0.0 && l > 0) {
                    ni.est_lm_done = lm_est_total_us * w_done / w_all;
                    lm_in e;   // the environment now: the RAM pool's room, the cards, the drives (another program may have taken RAM since the call began)
                    const double sb = (double) model.hparams.n_embd * (lm_hc0 ? (double) model.hparams.dsv4_hc_mult : 1.0) * sizeof(float);
                    if (lm_in_dense(model, (uint32_t) n_tokens_all, 0, n_ubatch_call, L, sb, e) && e.layers.size() == L) {
                        e.layers.erase(e.layers.begin(), e.layers.begin() + l);
                        e.tok_us *= (double) (L - l) / (double) L;
                        e.churn_fix = g_lm_churn;
                        ni.est_pass_rest = lm_passes_time(e, n_ubatch_call, 0);
                    }
                }
                const lm_next_mode m = lm_next_pick(ni);
                if (m == LM_NEXT_PASSES) {   // the rest as passes: one group of layers [l, L) with the head, phase 0 (token-major, the memory replays each pass)
                    lm_groups.resize(lm_g); lm_phase.resize(lm_g);
                    lm_group g; g.a = l; g.b = L; lm_groups.push_back(g); lm_phase.push_back(0);
                    lm_n = lm_groups.size();
                    LLAMA_LOG_WARN("DECISION layer_major_replan: layer=%u mode=passes rest_layers=%u (passes estimate %.1f s x %.2f measured/estimated < walk)\n",
                            l, L - l, ni.est_pass_rest / 1e6, ni.est_lm_done > 0.0 ? [&] { double u = 0.0; for (const auto & x : rp_done) { u += x.us; } return u / ni.est_lm_done; }() : 0.0);
                } else {
                    rp_split = m == LM_NEXT_SPLIT;
                    if (split_auto) { llama_lm_split_now_fork(rp_split ? 1 : 0); }
                    static int n_log = 0;
                    if (n_log++ < 400 && !rp_done.empty()) {
                        LLAMA_LOG_WARN("DECISION layer_major_replan: layer=%u mode=%s last_layer_ms=%.1f rate_lm=%.4g rate_split=%.4g\n", l, rp_split ? "split" : "layer",
                                rp_done.back().us / 1e3, lm_rate_of(rp_done, false), lm_rate_of(rp_done, true));
                    }
                }
            }
        }
        lm_ph = lm_g < lm_phase.size() ? lm_phase[lm_g] : 0; lm_last = lm_g + 1 == lm_n;   // the re-planning may have changed this group
        if (cut_stop()) { return 2; }   // --moe cut at a layer boundary
        if (lm_g > 0 && lm_ph != 2 && !mctx->replay_fork(0)) { GGML_ABORT("layer-major: the memory cannot replay the call's first pass"); }
        llama_lm_window_set_fork((int) lm_groups[lm_g].a, lm_last ? -1 : (int) lm_groups[lm_g].b);
        llama_lm_phase_set_fork(lm_ph);
        {   // the cache knows layers by their weights (blk.N): a one-visit group of a looped model names its physical layer
            const int a = (int) lm_groups[lm_g].a, b = (int) lm_groups[lm_g].b;
            int pa = a, pb = b;   // the physical layers the visits [a, b) run: their span (a head-only group [L, L) stays as it is)
            if (b > a) { pa = INT_MAX; pb = -1; for (int v = a; v < b; ++v) { const int p = model.lm_visit_phys_fork(v); pa = std::min(pa, p); pb = std::max(pb, p + 1); } }
            llama_moe_cache_lm_group_fork(pa, pb);
        }
        n_tokens_prev = 0;
    }
    if (lm_ph == 2) {   // the layer's FFN half over super-chunks of the call: no memory (no attention), the state rows in and out in place
        // the super-chunk: --moe lm-super, else the whole call; a graph the pool refuses (its MUL_MAT_ID rows grow with the tokens) halves it for the rest of the
        // call (shortcut: halving, not the FFN half's own lend line; compute S from that line once it is measured)
        static uint32_t lm_S_call = 0;
        static int64_t  lm_S_n    = -1, lm_sub_v = 2048;
        static lm_ffn_rows lm_rows;
        const uint32_t n_all = (uint32_t) n_tokens_all;
        if (lm_S_n != n_tokens_all || lm_g == 1) {
            lm_S_call = lm_ffn_super(model, n_all, lm_super_opt, lm_embd, &lm_rows);
            lm_sub_v  = g_lm_sub_call.load();
            lm_S_n = n_tokens_all;
            g_lm_hold = {};
        }
        uint32_t S = lm_S_call;
        g_lm_sub_call = lm_sub_v;   // a held layer before this one set its own
        // fork (--moe lm-hold-fit=1, default off): a layer the guard above streams again for every super-chunk (several ring entries, larger than the pool beside
        // the lend) is held instead when its size class keeps all its experts beside a smaller lend (llama_moe_cache_lm_hold_room_fork): one sub-chunk a
        // super-chunk sized from that room (lm_hold_super), the layer uploaded once a call. Kimi K3.1 on the two-card machine (6.7 GiB pools, 5.4 GiB layers): CUDA0's 6.15 MiB
        // layers hold with ~0.8 GiB of lend (super-chunks of ~540 tokens at 12.4k); CUDA1's 6.15 MiB class has 721 blocks for 896 experts (--moe lm-hold-class=1
        // sizes it for a layer) and the 7.55 / 6.85 MiB layers are larger than the stream area: those stay as before. The attention halves' lend (~4.4 GiB, kept
        // to the call's end otherwise) goes back before a held half. A held half streams its layer as one entry (cs_chunks), the layer's own blocks: in the call's
        // entries (4 on K3.1) entries 1-3 are stream shadows, freed at every graph, and k31hold (lmk31b) uploaded a held layer 0.25 + 0.75 x k times (16.75 x at
        // 22 super-chunks). Checked twice by the stream's own block count: after the lend came back (else not held) and after each graph's lend (else the hold
        // ends: llama_moe_cache_pp_short_fork). shortcut: the room is an estimate, nothing pins the blocks; the call's line "layer-major hold:" says the held
        // layers' uploads against their bytes (1.0 = once) and the entries their graphs were built with (1)
        // default off: k31hold (lmk31b) re-uploaded the held layers 0.25 + 0.75 x k times (chunks 1-3 are stream shadows, freed at every graph)
        const bool lm_hold_fit = llama_live_opt([]() -> bool { const char * x = llama_moe_get_opt("lm-hold-fit"); return x && atoi(x) != 0; });
        int64_t llama_moe_cache_up_bytes_fork();
        double llama_moe_cache_lm_hold_room_fork(int il, double * layer_b);
        const int il_f = (int) lm_groups[lm_g].a;
        double hold_lb = 0.0, hold_room = -1.0;
        uint32_t S_hold = 0;
        bool hold_short = false;
        // after a lend ended a hold the room's estimate is short for this call: the rest is not held (an ended half runs its super-chunks in the call's entries)
        if (lm_hold_fit && lm_rows.one_sub && lm_super_opt == 0 && g_lm_hold.ended == 0) {
            hold_room = llama_moe_cache_lm_hold_room_fork(il_f, &hold_lb);
            S_hold = hold_room > 0.0 ? lm_hold_super(n_all, hold_room, lm_rows.b_tok, lm_rows.b_full, 256) : 0;
            if (S_hold > 0) {
                size_t llama_moe_cache_lend_down_fork();
                bool   llama_moe_cache_lm_hold_ok_fork(int il);
                g_lm_hold.back += (int64_t) llama_moe_cache_lend_down_fork();   // the attention halves' lend back first (every card synchronized at the group's start)
                if (llama_moe_cache_lm_hold_ok_fork(il_f)) {   // the stream's own count: one entry of the whole layer fits (short, its plan would abort)
                    S = S_hold; g_lm_sub_call = S_hold;
                } else {
                    S_hold = 0; hold_short = true; g_lm_hold.no_blocks++;
                }
            }
        }
        g_lm_hold.ffn++;
        if (S_hold == 0 && hold_lb > 0.0 && !hold_short) { (hold_room >= 0.0 ? g_lm_hold.no_room : g_lm_hold.no_class)++; }
        const int64_t up_l0 = llama_moe_cache_up_bytes_fork();
        llama_moe_cache_lm_hold_fork(S_hold > 0 ? (int) il_f : -1);
        std::vector<llama_pos> b_pos(n_all, 0);
        std::vector<int32_t> b_nsid(n_all, 1), b_idx(LLAMA_MAX_SEQ, 0);
        llama_seq_id b_s0 = 0, b_unq[1] = { 0 };
        std::vector<llama_seq_id *> b_sid(n_all, &b_s0);
        std::vector<int8_t> b_out(n_all, 0);
        llama_moe_last_pass_fork(false);
        // the call's token ids beside the state rows, only for an arch whose FFN reads them (DeepSeek 4's hash-routed layers): with ids set, the heat
        // collector, the row read-ahead and the position layout take other paths, so the other archs keep their FFN halves without them
        std::vector<llama_token> b_tok;
        if (model.arch == LLM_ARCH_DEEPSEEK4 && batch_inp.tokens.size() == n_all) {
            b_tok.reserve(n_all);
            for (const auto & t : batch_inp.tokens) { if (t.id == LLAMA_TOKEN_NULL || t.has_embd) { b_tok.clear(); break; } b_tok.push_back(t.id); }
        }
        for (uint32_t s0 = 0; s0 < n_all; ) {
            const uint32_t ns = std::min(S, n_all - s0);
            llama_ubatch ub {};
            ub.b_equal_seqs = 1; ub.n_tokens = ns; ub.n_seq_tokens = ns; ub.n_seqs = 1; ub.n_seqs_unq = 1; ub.n_pos = 1;
            ub.embd_state = lm_state_p + (size_t) s0 * (size_t) lm_embd;
            ub.token = b_tok.empty() ? nullptr : b_tok.data() + s0;
            ub.pos = b_pos.data(); ub.n_seq_id = b_nsid.data(); ub.seq_id = b_sid.data(); ub.seq_id_unq = b_unq; ub.seq_idx = b_idx.data(); ub.output = b_out.data();
            n_outputs = 0;
            ggml_status st_b = GGML_STATUS_SUCCESS;
            llama_moe_cache_lm_chunk_fork(s0 + ns >= n_all);
            const auto * rb = process_ubatch(ub, ctx_type_to_graph_type(cparams.ctx_type), nullptr, st_b);
            if (!rb && st_b != GGML_STATUS_SUCCESS && st_b != GGML_STATUS_ABORTED && S > 256) {   // the pool refused it (its lend, or the KV zone behind it)
                S = std::max<uint32_t>(256, S / 2);
                if (S_hold == 0) { lm_S_call = S; }   // a held layer's own room: the layers after it keep theirs
                LLAMA_LOG_WARN("%s: layer-major: the FFN half of layer %u over %u tokens did not fit: super-chunks of %u from now on\n", __func__, lm_groups[lm_g].a, ns, S);
                continue;
            }
            if (!rb) { LLAMA_LOG_ERROR("%s: layer-major: the FFN half of layer %u over %u tokens failed (status %d)\n", __func__, lm_groups[lm_g].a, ns, (int) st_b); return -3; }
            ggml_tensor * t_st = rb->get_embd();
            GGML_ASSERT(t_st && t_st->ne[0] == lm_embd && t_st->ne[1] == (int64_t) ns && "layer-major: the FFN half gave no state rows");
            ggml_backend_t be_st = result_backend_fork(this, sched.get(), backend_cpu, t_st);
            GGML_ASSERT(be_st != nullptr);
            ggml_backend_tensor_get_async(be_st, t_st, ub.embd_state, 0, ggml_nbytes(t_st));
            ggml_backend_sched_synchronize(sched.get());   // its rows are the next layer's input; the next super-chunk's graph reuses the buffers
            s0 += ns;
        }
        int llama_moe_cache_cs_built_fork();
        const bool held_kept = llama_moe_cache_lm_hold_fork(-1);   // false: a graph's lend ended the hold (the rest of the half in the call's entries)
        const int  held_ent  = llama_moe_cache_cs_built_fork();    // a held half's last graph: 1 entry a layer
        const double up_l = (double) (llama_moe_cache_up_bytes_fork() - up_l0);
        if (S_hold > 0) {
            const uint32_t k = (n_all + S - 1) / S;
            g_lm_hold.held++;
            g_lm_hold.ended += !held_kept;
            g_lm_hold.ent_max = std::max(g_lm_hold.ent_max, held_ent);
            g_lm_hold.k_max = std::max(g_lm_hold.k_max, k);
            g_lm_hold.S_min = g_lm_hold.S_min == 0 ? S : std::min(g_lm_hold.S_min, S);
            g_lm_hold.up += up_l; g_lm_hold.layer += hold_lb;
            if (hold_lb > 0.0 && up_l / hold_lb > g_lm_hold.worst) { g_lm_hold.worst = up_l / hold_lb; g_lm_hold.worst_il = il_f; }
        } else {
            g_lm_hold.up_rest += up_l;
        }
        static int said_b = 0;
        if (said_b++ < 4) {
            LLAMA_LOG_WARN("%s: layer-major: FFN half of layer %u over super-chunks of %u tokens (%u a call)%s\n", __func__, lm_groups[lm_g].a, S, (n_all + S - 1) / S,
                    S_hold > 0 ? format(", held%s: one sub-chunk each, last graph %d entry a layer, room %.0f MiB, its experts %.2f GB, uploaded %.2f GB",
                                        held_kept ? "" : " until a lend ended it", held_ent, hold_room / 1048576.0, hold_lb / 1e9, up_l / 1e9).c_str()
                    : hold_short ? ", not held: too few blocks of its class for one entry after the lend came back"
                    : hold_lb > 0.0 ? (hold_room >= 0.0 ? ", not held: room under 256 tokens" : ", not held: its class has fewer blocks than experts in front of the tail area") : "");
        }
        continue;
    }
    int64_t save_at = 0;   // fork: the state is saved behind this many tokens of the call (llama_state_mark_fork)
    if (const auto it = g_state_mark.find(this); it != g_state_mark.end() && it->second.armed && n_tokens_all > 1) {
        if (as_planned && !lm_on) { save_at = llama_pipe_save_at(pipe_lens); }
        it->second.armed = save_at > 0;
    }
    int64_t joint_t_pass = ggml_time_us();   // fork: the pass in hand began (the planner's sample of a joint context)
    do {
        const auto & ubatch_m = mctx->get_ubatch();
        llama_ubatch lm_ub;   // a later group's pass: the same tokens, the residual stream rows as its input
        if (lm_on && lm_g > 0) {
            lm_ub = ubatch_m;
            float * st = lm_state_p + (size_t) n_tokens_prev * (size_t) lm_embd;
            if (lm_hc) { lm_ub.embd_state = st; }
            else       { lm_ub.token = nullptr; lm_ub.embd = st; }
        }
        const auto & ubatch = lm_on && lm_g > 0 ? lm_ub : ubatch_m;
        if (!nested) {   // the target's pass state: a nested draft call leaves it
        g_pass_on = pass_call && !lm_on; g_pass_prev = n_tokens_prev; g_pass_n = ubatch.n_tokens; g_pass_all = n_tokens_all; g_pass_L = (int64_t) model.hparams.n_layer();
        llama_moe_last_pass_fork(!g_split_sub && (!lm_on || lm_last) && (int64_t) n_tokens_prev + (int64_t) ubatch.n_tokens >= (int64_t) n_tokens_all);
        }

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        if (thrb.on) {
            // batch thread tuner: the time from the start of the previous prompt ubatch to the start of this one is the previous one's cost
            // (prompt-only batches are not synchronized one by one, so the compute time itself is not observable here)
            const int64_t now = ggml_time_us();
            if (thrb.last_tokens >= 64 && now - thrb.last_us < 20*1000*1000) {
                thread_tune_feed_batch(now - thrb.last_us, thrb.last_tokens);
            }
            thrb.last_us = now;
            thrb.last_tokens = ubatch.n_tokens > 1 ? ubatch.n_tokens : 0;
        }

        if (lm_on) { llama_moe_cache_lm_chunk_fork(lm_ph != 1 && (int64_t) n_tokens_prev + (int64_t) ubatch.n_tokens >= (int64_t) n_tokens_all); }   // an attention half: its layer's experts come after it
        if (lm_on) { g_lm_carry.t0 = (int64_t) n_tokens_prev; }   // the pass's rows of the carried tensors (lm-half-fork.h)
        // fork: the joint device's cards are timed in this pass (stamps in stream order, read at the pass's end)
        // shortcut: every stamped pass is synchronized at its end; today a call is one pass (synchronized anyway). With several passes a call: a sample of them
        const bool joint_stamp = pass_report && !lm_on && ubatch.n_tokens >= 32 && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR;
        if (joint_stamp) { ggml_backend_meta_stamp_next_fork(); }
        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

        // a call that is taken back and tried again is no measurement (see the out-of-memory path below)
        auto call_abandon = [&]() {
            llama_dsplit_pass_abandon_fork();
            ggml_backend_sched_synchronize(sched.get());
            n_queued_tokens    = 0;
            t_compute_start_us = 0;
            thrb.last_tokens   = 0;
        };

        // CUDA out-of-memory errors the backend caught (ggml_cuda_oom), also one it got past by itself (a CUDA graph that did not fit is run without
        // one): the next start leaves room for them
        static int oom_seen = 0;
        int oom_dev = -1; size_t oom_bytes = 0; double oom_fit = 0.0;
        const int  oom_n   = fork_cuda_last_oom(&oom_dev, &oom_bytes, &oom_fit);
        const bool oom_new = oom_n > oom_seen;
        if (oom_new) {
            oom_seen = oom_n;
            if (oom_dev >= 0) { llama_moe_cache_vram_oom_fork(oom_dev, oom_bytes); }
            // a CUDA graph that could not be instantiated and ran without one (the call went through): CUDA's room grows before the next graph runs (its
            // lend) and the graph is captured again then (ggml: off for good after its third failure)
            if (res && oom_dev >= 0 && oom_bytes == 0) { (void) llama_moe_cache_room_oom_fork(oom_dev); }
        }
        const double refused = g_draft_refused.exchange(0.0);   // the pool refused a draft pass: it runs again in smaller ones, as after an out-of-memory
        if (!res && refused > 0.0 && !oom_new) { oom_bytes = 1; oom_fit = refused; }
        if (!res && status == GGML_STATUS_ALLOC_FAILED && memory && (oom_new || refused > 0.0)) {   // a CUDA out-of-memory (not a graph the scheduler could not place)
            // the pool could not grow (oom_bytes > 0): the same call in passes of the share of the tokens x cells that fits (the pool's bytes and the card's free ones, at most
            // 0.9 of it as later temporaries may be bigger, at least a quarter; half where the share is not known); a CUDA graph could not be instantiated after part
            // of the graph ran: the same call as it was, the graph now runs without a CUDA graph
            const bool inst = oom_bytes == 0;
            // CUDA's own memory (a kernel loaded on first use, cuBLAS, a CUDA graph; ggml_cuda_oom fit < 0): its room at the pool's tail grows and the call runs
            // again; with the room at its most it would fail the same way
            const bool own  = inst && oom_fit < 0.0;
            const bool room = own && llama_moe_cache_room_oom_fork(oom_dev);
            // the room at its most (no tail kept beyond the need): the call in smaller passes instead, whose shapes
            // need less of CUDA's own memory, as for an allocation the pool could not make
            llama_pos cells = 0;
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) { cells = std::max(cells, ubatch.pos[i] + 1); }
            // the kernel-load guard (fit -2) stopped the call before any card ran a part of it: its cells go back as never computed, as a refused pass's. A DeepSeek V4
            // cache refuses a partial removal otherwise (b16041 gainers: DSpark's first 2-token step after a 38-token prompt failed with "Compute error")
            const bool guard    = oom_fit <= -2.0;   // the guard's trip: run again also with the room at its most (llama-oomretry-fork.h)
            const bool shrink   = oom_shrinks_pass_fork(own, room, guard, ubatch.n_tokens > k_pass_granule);
            const bool none_ran = guard && ggml_backend_sched_gpu_ran_fork() == 0;
            // taken back as never run, the recurrent state is not rolled back: a split that already wrote a cache or a state (a CPU split before the first GPU
            // split) would be run twice and leave the state advanced twice, so that case stops here, loudly.
            // A model without a recurrent state writes the same cells again: harmless
            if (none_ran && ggml_backend_sched_state_ran_fork() > 0 && (llm_arch_is_recurrent(model.arch) || llm_arch_is_hybrid(model.arch))) {
                GGML_ABORT("the kernel-load guard took back a %u-token call as never run, but %d split(s) before its first GPU split already wrote a cache or a "
                           "recurrent state: running it again would advance that state twice", ubatch.n_tokens, ggml_backend_sched_state_ran_fork());
            }
            bool back = oom_take_back_fork(inst, own, room, shrink, guard, ubatch.n_tokens > k_pass_granule);   // the smallest pass does not fit: an error (see g_oom_tc)
            if (none_ran) { llama_memory_recurrent_no_compute_fork(true); }
            for (size_t k = 0; back && k < call_pos_min.size(); ++k) { back = memory->seq_rm(call_pos_min[k].first, call_pos_min[k].second, -1); }
            if (none_ran) { llama_memory_recurrent_no_compute_fork(false); }
            if (back) {
                if (!inst || shrink) {
                    const double share = oom_fit > 0.0 ? std::min(0.9, std::max(0.25, oom_fit * 0.9)) : 0.5;
                    const uint64_t tc = (uint64_t) ((double) ubatch.n_tokens * (double) std::max<llama_pos>(cells, 1) * share), prev = oom_tc.load();
                    oom_tc = prev ? std::min(prev, tc) : tc;
                    if (shrink) { g_oom_lasts[own_graph] = true; }
                }
                g_oom_retry = 1;
                // the failed call is no measurement: the split factors and the balance would time the failure and the retry as one pass, the pass planner
                // and the prompt counters would count its tokens twice. What the other cards still run of the failed graph ends first; the retry is timed
                // from its own start (an earlier call not synchronized yet loses its sample: it cannot be told apart from the failure).
                call_abandon();
                if (shrink) {
                    LLAMA_LOG_WARN("%s: CUDA's own memory ran out on CUDA%d in a %u-token pass at %d cells with its room at the pool's tail at its most: the call is taken "
                            "back and runs again in smaller passes (at most %llu tokens x cells a pass)\n", __func__, oom_dev, ubatch.n_tokens, (int) cells,
                            (unsigned long long) oom_tc.load());
                } else if (own && !room) {
                    LLAMA_LOG_WARN("%s: the kernel-load guard stopped a %u-token pass on CUDA%d before it ran, with CUDA's room at the pool's tail at its most: the call "
                            "runs again (the guard lets the graph through after its fourth trip in a row)\n", __func__, ubatch.n_tokens, oom_dev);
                } else if (own) {
                    llama_moe_cache_room_apply_fork();   // every card synchronized above: the blocks leave the cache and their VRAM goes to CUDA now
                    LLAMA_LOG_WARN("%s: CUDA's own memory ran out on CUDA%d in a %u-token pass at %d cells: the call is taken back and runs again with a bigger room at the pool's tail\n",
                            __func__, oom_dev, ubatch.n_tokens, (int) cells);
                } else if (!oom_new) {
                    LLAMA_LOG_WARN("%s: the pool has room for %.0f %% of the draft's %u-token pass at %d cells: the call runs again with at most %llu tokens x cells a pass\n",
                            __func__, 100.0 * refused, ubatch.n_tokens, (int) cells, (unsigned long long) oom_tc.load());
                } else if (inst) {
                    LLAMA_LOG_WARN("%s: CUDA graph out of VRAM on CUDA%d in a %u-token pass at %d cells: the call is taken back and runs again without that CUDA graph\n",
                            __func__, oom_dev, ubatch.n_tokens, (int) cells);
                } else {
                    LLAMA_LOG_WARN("%s: CUDA out of memory on CUDA%d in a %u-token pass at %d cells: the call is taken back and runs again with at most %llu tokens x cells a pass\n",
                            __func__, oom_dev, ubatch.n_tokens, (int) cells, (unsigned long long) oom_tc.load());
                }
                return 1;
            }
        }
        if (!res && (status == GGML_STATUS_FAILED || status == GGML_STATUS_ALLOC_FAILED) && memory && cparams.moe_cache && ubatch.n_tokens <= KVZ_LEAST_PASS && n_tokens_prev == 0 &&
            llama_moe_cache_alias_err_fork()) {
            // fork: a small round does not fit behind the KV, and it has no smaller pass: the KV goes to the next format in place and the same round runs again. The format was
            // picked from the rounds measured before, a round the measure missed failed the request (Ternary-Bonsai with its draft on 8 GB, a 9-token copy at 13.8k cells:
            // HTTP 500). The graph never ran: its cells go back on a recurrent model too
            uint32_t cells = 0;
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) { cells = std::max(cells, (uint32_t) ubatch.pos[i] + 1); }
            llama_memory_recurrent_no_compute_fork(true);
            bool back = true;
            for (size_t k = 0; back && k < call_pos_min.size(); ++k) { back = memory->seq_rm(call_pos_min[k].first, call_pos_min[k].second, -1); }
            llama_memory_recurrent_no_compute_fork(false);
            if (back) {
                char note[512] = { 0 };
                int32_t r = kv_fit_select(std::max(cells, g_request_tokens_fork), -1, note, sizeof(note));   // one change for the whole request, if a format holds it
                if (!(r >= 0 && (r & 256)) && g_request_tokens_fork > cells) { r = kv_fit_select(cells, -1, note, sizeof(note)); }
                LLAMA_LOG_WARN("%s: a %u-token round does not fit behind the KV: %s%s\n", __func__, ubatch.n_tokens, note[0] ? note : "no other KV format holds it",
                               r >= 0 && (r & 256) ? "; the round runs again" : "");
                if (r >= 0 && (r & 256)) {
                    call_abandon();
                    g_oom_retry = 1;
                    return 1;
                }
            }
        }
        if (!res && (status == GGML_STATUS_FAILED || status == GGML_STATUS_ALLOC_FAILED) && memory && ubatch.n_tokens > KVZ_LEAST_PASS && llama_moe_cache_alias_err_fork()) {   // a pool refusal, or a graph that outgrew the lent blocks (process_ubatch)
            // fork: the pool refused this pass (its graph and the KV do not fit): a smaller pass, the passes before it stay. Its graph never ran, so its cells go back, on a recurrent
            // hybrid too, and the rest of the call runs as a call of its own under the smaller limit. The server would halve the whole call instead, and could not take back
            // what already ran (Qwen3.6, a pass refused at 22016 cells: "inconsistent sequence positions"). A call with logits on earlier tokens (llama-perplexity) is taken back whole.
            const auto & tk = batch_inp.tokens;
            bool prompt_only = true;
            for (size_t i = 0; prompt_only && i + 1 < tk.size(); ++i) { prompt_only = !tk[i].output; }
            {   // a call with logits on earlier tokens runs again whole (ppx_refused_rerun_from)
                const int64_t rerun_from = ppx_refused_rerun_from(prompt_only, n_tokens_prev);
                size_t need = 0, room = 0;
                (void) llama_moe_cache_refusal_fork(&need, &room);
                llama_memory_recurrent_no_compute_fork(true);
                bool back = true;
                if (rerun_from > 0) { back = memory->seq_rm(ubatch.seq_id[0][0], ubatch.pos[0], -1); }
                else { for (size_t k = 0; back && k < call_pos_min.size(); ++k) { back = memory->seq_rm(call_pos_min[k].first, call_pos_min[k].second, -1); } }   // the whole call
                llama_memory_recurrent_no_compute_fork(false);
                if (!back) { LLAMA_LOG_WARN("%s: a refused pass of %u tokens could not give its cells back (seq_rm from pos %d): the call fails\n", __func__, ubatch.n_tokens, (int) ubatch.pos[0]); }
                if (back) {
                    llama_pos cells = 0;
                    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) { cells = std::max(cells, ubatch.pos[i] + 1); }
                    // the smaller pass: the pool's own ratio when the refusal carries it; else the pass-fit estimate at these cells, and when that estimate
                    // still admits the refused size (it was wrong) a bisection; always at least one pass step smaller (earlier: 0.75 when the
                    // refusal carried no numbers and at most 0.9 of the pass, neither derived)
                    const uint32_t fit = room > 0 && room < need ? 0 : llama_moe_cache_pass_fit_fork((uint32_t) std::max<llama_pos>(cells, 1), ubatch.n_tokens);
                    uint32_t u2 = ppx_refused_pass(ubatch.n_tokens, need, room, fit, KVZ_LEAST_PASS, k_pass_granule);   // llama-passplan-fork.h
                    const double share = (double) u2 / (double) ubatch.n_tokens;
                    // equal passes over the rest of the call: every pass pays the whole expert upload whatever its token count (DeepSeek 64k: a
                    // refused 16384 ran as 12288 + 4096, the 4096 tail took 21 s at 192 tokens/s where two passes of 8192 cost about 30% less)
                    {
                        const uint32_t left = (uint32_t) (tk.size() - (size_t) rerun_from), passes = (left + u2 - 1) / u2;
                        if (passes > 1) { u2 = std::max<uint32_t>(KVZ_LEAST_PASS, ((left + passes - 1) / passes + k_pass_granule - 1) / k_pass_granule * k_pass_granule); }
                    }
                    {   // the ceiling in tokens x cells (g_oom_tc, as after a CUDA out-of-memory): later calls and requests never ask for the pass that did not fit
                        // (DeepSeek 64k: every request paid a refused 16384-token reserve at 57k cells before its 2 x 8192). A path another path can
                        // stand in for keeps it as its own and the call runs again at the same size (llama_moe_cache_pp_refused_fork; Kimi K3.1: layer
                        // parallel's refusal halved every later pass, 31-33 t/s against 57-63)
                        uint64_t tc = 0;
                        u2 = llama_moe_cache_pp_refused_fork(ubatch.n_tokens, (uint64_t) std::max<llama_pos>(cells, 1), share, u2, &tc);
                        const uint64_t prev = oom_tc.load();
                        if (tc > 0) { oom_tc = prev ? std::min(prev, tc) : tc; }
                    }
                    LLAMA_LOG_WARN("%s: the pool refused a pass of %u tokens: the %s of this call, %zu tokens, in passes of at most %u\n", __func__, ubatch.n_tokens, rerun_from > 0 ? "rest" : "whole call", tk.size() - (size_t) rerun_from, u2);
                    call_abandon();
                    const uint32_t cap_prev = g_pass_cap_fork;
                    g_pass_cap_fork = u2;
                    llama_batch_ext sub = llama_batch_part_fork(batch_inp, rerun_from, tk.size());
                    const int r = decode(sub);
                    g_pass_cap_fork = cap_prev;
                    if (r == 0 && rerun_from > 0 && tk.back().output) {   // the output of the last pass: its index in the call, not in the sub-call
                        const size_t cnt = tk.size() - (size_t) rerun_from;
                        std::vector<int32_t> head(output_ids.begin(), output_ids.begin() + cnt);
                        std::fill(output_ids.begin(), output_ids.end(), -1);
                        std::copy(head.begin(), head.end(), output_ids.begin() + rerun_from);
                    }
                    return r;
                }
            }
        }
        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                // fork: a graph the pool could not lend next to the KV (llama_moe_cache_alias_err_fork) is 'no room for this many tokens': 1 makes the caller try a smaller batch, as it
                // does when the KV has no slot. The caller starts the whole call again, so the passes of this call that already ran go too, as after an out-of-memory; with only this
                // ubatch's entries removed the retry's first position does not follow the cells left ("inconsistent sequence positions"). Not a compute error (the server answered
                // HTTP 500 "Compute error" for a 40k-token prompt on the 8 GB laptop).
                case GGML_STATUS_FAILED:
                    if (!llama_moe_cache_alias_err_fork()) { return -3; }
                    for (auto & pm : call_pos_min) { memory->seq_rm(pm.first, pm.second, -1); }
                    call_abandon();
                    return 1;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        if (lm_on && !lm_last) {   // a group before the last: its output rows go to the state, nothing else is extracted
            ggml_tensor * t_st = res->get_embd();
            GGML_ASSERT(t_st && t_st->ne[0] == lm_embd && t_st->ne[1] == (int64_t) ubatch.n_tokens && t_st->type == GGML_TYPE_F32 && "layer-major: the group's graph gave no state rows");
            ggml_backend_t be_st = result_backend_fork(this, sched.get(), backend_cpu, t_st);
            GGML_ASSERT(be_st != nullptr);
            ggml_backend_tensor_get_async(be_st, t_st, lm_state_p + (size_t) n_tokens_prev * (size_t) lm_embd, 0, ggml_nbytes(t_st));
            for (const auto & c : res->t_lm_carry_fork) {   // what a later group reads from this one, beside the state (the next group starts after a synchronize)
                void * p = g_lm_carry.rows(c.name, c.row_b, true);
                GGML_ASSERT(p && ggml_nbytes(c.t) <= (size_t) ubatch.n_tokens * c.row_b && "layer-major: carried rows out of the call");
                ggml_backend_t be_c = result_backend_fork(this, sched.get(), backend_cpu, c.t);
                GGML_ASSERT(be_c != nullptr);
                ggml_backend_tensor_get_async(be_c, c.t, p, 0, ggml_nbytes(c.t));
            }
            n_tokens_prev += ubatch.n_tokens;
            continue;
        }

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        // fork (--moe mtp-fold=1): the card's pick and the MTP layer's draft of each output row, by the row's position
        if (ggml_tensor * t_draft = ggml_graph_get_tensor(res->get_gf(), "mtp_fold_draft")) {
            ggml_tensor * t_pick = ggml_graph_get_tensor(res->get_gf(), "mtp_fold_pick");
            const int64_t no = t_draft->ne[0];
            std::vector<int32_t> pk((size_t) no), dr((size_t) no);
            ggml_backend_sched_synchronize(sched.get());
            ggml_backend_tensor_get(t_pick,  pk.data(), 0, (size_t) no * sizeof(int32_t));
            ggml_backend_tensor_get(t_draft, dr.data(), 0, (size_t) no * sizeof(int32_t));
            std::lock_guard<std::mutex> lk(g_mtp_fold_mtx);
            auto & rows = g_mtp_fold_rows[this];
            rows.clear();
            for (uint32_t i = 0, j = 0; i < ubatch.n_tokens && (int64_t) j < no; ++i) {
                if (ubatch.output[i]) { rows.push_back({ ubatch.pos[i], pk[j], dr[j] }); ++j; }
            }
        }

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        auto * t_embd_span = cparams.embeddings && ubatch.span ? res->get_embd_span() : nullptr;

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = result_backend_fork(this, sched.get(), backend_cpu, t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }

        // extract embeddings
        if (embd.data && t_embd_span) {
            output_embd_spans(ubatch, t_embd_span);
        } else if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = result_backend_fork(this, sched.get(), backend_cpu, t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        if (n_dfly > 0 && n_outputs > 0) {
            dfly_capture(ubatch, *res);
        }

        // fork: a pass without a row the draft reads leaves its layer inputs on the card (llama_layer_inp_pass_read_fork); its index rows are kept as before
        if (n_tokens_prev == 0 && cparams.embeddings_layer_inp_last > 0) {
            layer_inp_one_seq = true;
            for (const auto & t : batch_inp.tokens) {
                if (t.seq_ids.size() != 1 || *t.seq_ids.begin() != *batch_inp.tokens[0].seq_ids.begin()) { layer_inp_one_seq = false; break; }
            }
        }
        bool extract_all_idxs = llama_layer_inp_pass_read_fork(layer_inp_one_seq, n_tokens_prev, ubatch.n_tokens, n_tokens_all, cparams.embeddings_layer_inp_last)
            ? extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens) : !cparams.embeddings_layer_inp_dev;

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn) {
                ggml_backend_t backend_h = result_backend_fork(this, sched.get(), backend_cpu, t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_nextn();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        auto * t_mtp_sel  = res->get_mtp_dsa_sel();
        auto * t_mtp_mask = res->get_mtp_dsa_mask();
        if (t_mtp_sel != nullptr || t_mtp_mask != nullptr) {
            GGML_ASSERT(t_mtp_sel != nullptr && t_mtp_mask != nullptr);
            GGML_ASSERT(t_mtp_sel->type == GGML_TYPE_I32 && t_mtp_mask->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(t_mtp_sel) && ggml_is_contiguous(t_mtp_mask));
            GGML_ASSERT(t_mtp_sel->ne[0] == t_mtp_mask->ne[0] && t_mtp_sel->ne[1] == (int64_t) ubatch.n_tokens);
            GGML_ASSERT(ggml_nelements(t_mtp_sel) == ggml_nelements(t_mtp_mask));

            const size_t width = (size_t) t_mtp_sel->ne[0];
            if (mtp_dsa_sel_width == 0) {
                mtp_dsa_sel_width = width;
                mtp_dsa_sel_raw.resize(width*n_tokens_all);
                mtp_dsa_sel_mask.resize(width*n_tokens_all);
                mtp_dsa_sel_seq.resize(n_tokens_all, -1);
            }
            GGML_ASSERT(width == mtp_dsa_sel_width);
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                GGML_ASSERT(ubatch.n_seq_id[i] == 1);
                mtp_dsa_sel_seq[(size_t) n_tokens_prev + i] = ubatch.seq_id[i][0];
            }

            const size_t offset = width*(size_t) n_tokens_prev;
            ggml_backend_t backend_sel = result_backend_fork(this, sched.get(), backend_cpu, t_mtp_sel);
            ggml_backend_t backend_mask = result_backend_fork(this, sched.get(), backend_cpu, t_mtp_mask);
            GGML_ASSERT(backend_sel != nullptr && backend_mask != nullptr);
            ggml_backend_tensor_get_async(backend_sel, t_mtp_sel, mtp_dsa_sel_raw.data() + offset, 0, ggml_nbytes(t_mtp_sel));
            ggml_backend_tensor_get_async(backend_mask, t_mtp_mask, mtp_dsa_sel_mask.data() + offset, 0, ggml_nbytes(t_mtp_mask));
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            ggml_backend_t on_host = matrix_split_on_fork(this) ? backend_cpu : nullptr;
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get(), on_host);
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), on_host, &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), on_host, &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), on_host, &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
        if (save_at > 0 && (int64_t) n_tokens_prev == save_at) { state_mark_save_fork((int64_t) n_tokens_all - save_at); }
        if (layer_inp_dev && ev_layer_inp_written && !lm_on && layer_inp_per_pass_on_fork(this)) {
            // the pass's features are written (in queue order): the draft takes them now; the next pass waits on the device until it has read them
            if (layer_inp_graph_rows_fork(this)) {
                // the rows are this pass's graph outputs: layer_inp_dev names them (src[], ascending layer order) through leaf copies, which the draft's
                // graph reads
                ggml_tensor * ts[GGML_MAX_SRC] = {};
                int n_t = 0;
                for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
                    if (!cparams.embeddings_layer_inp[il]) {
                        continue;
                    }
                    ggml_tensor * t = res->get_layer_inp((int) il);
                    GGML_ASSERT(n_t < GGML_MAX_SRC && t != nullptr && t->buffer != nullptr && t->data != nullptr);
                    ts[n_t++] = t;
                }
                layer_inp_leaf_set_fork * set = nullptr;
                for (auto & s : g_layer_inp_leaf_sets_fork) {
                    bool same = s.n == n_t;
                    for (int k = 0; same && k < n_t; ++k) {
                        same = s.t[k]->type == ts[k]->type && ggml_are_same_shape(s.t[k], ts[k]) && ggml_are_same_stride(s.t[k], ts[k]);
                    }
                    if (same) { set = &s; break; }
                }
                if (!set) {
                    if (g_layer_inp_leaf_sets_fork.size() >= 64) {   // prompt remainders differ per request: free all, every draft graph builds again
                        for (auto & s : g_layer_inp_leaf_sets_fork) { ggml_free(s.ctx); }
                        g_layer_inp_leaf_sets_fork.clear();
                        g_layer_inp_leaf_epoch_fork++;
                    }
                    layer_inp_leaf_set_fork ns;
                    ggml_init_params ip = { ggml_tensor_overhead() * GGML_MAX_SRC, nullptr, true };
                    ns.ctx = ggml_init(ip);
                    ns.n   = n_t;
                    for (int k = 0; k < n_t; ++k) {
                        ggml_tensor * leaf = ggml_new_tensor(ns.ctx, ts[k]->type, GGML_MAX_DIMS, ts[k]->ne);
                        for (int d = 0; d < GGML_MAX_DIMS; ++d) { leaf->nb[d] = ts[k]->nb[d]; }
                        ggml_set_name(leaf, "layer_inp_pass_leaf");
                        ns.t[k] = leaf;
                    }
                    g_layer_inp_leaf_sets_fork.push_back(ns);
                    set = &g_layer_inp_leaf_sets_fork.back();
                }
                for (int k = 0; k < GGML_MAX_SRC; ++k) {
                    ggml_tensor * leaf = k < n_t ? set->t[k] : nullptr;
                    if (leaf) {
                        leaf->buffer = ts[k]->buffer;   // the pass's lent graph area: the data's place may move between passes
                        leaf->data   = ts[k]->data;
                    }
                    layer_inp_dev->src[k] = leaf;
                }
                layer_inp_dev->ne[1] = ubatch.n_tokens;
            } else {
                GGML_ASSERT(ubatch.n_tokens <= layer_inp_dev->ne[1]);
            }
            ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
            g_layer_inp_pass_fork.cb(g_layer_inp_pass_fork.user, ubatch.pos, ubatch.seq_id[0][0], (int32_t) ubatch.n_tokens);
            if (ev_layer_inp_read_recorded) {
                ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
            }
        }
        {   // fork: --moe kv-sum=1 (debug, #495): hashes of the KV rows written so far, per cache tensor and 32 cells, after every prompt pass and the first
            // decode steps; a hash that changed since the last look names the cells something else wrote (a cell's rows are written once)
            const bool kv_sum = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("kv-sum"); return e && atoi(e) != 0; });
            static int n_dec = 0;
            if (kv_sum && memory && (pass_call || n_dec++ < 1)) {
                synchronize();
                struct seen { ggml_type type; std::vector<uint64_t> h; };
                static std::map<std::string, seen> prev;
                const int64_t n_cells = (int64_t) kv_cells_held_fork(memory.get(), cparams);
                int n_t = 0; int64_t n_bad = 0; std::string bad;
                std::vector<uint8_t> buf;
                memory->visit_tensors_fork([&](ggml_tensor * t) {
                    // the recurrent memory (linear layers' conv window and state, the PLE history): whole tensors, to --moe kv-dump only
                    if (t && t->buffer && (strncmp(t->name, "cache_r_l", 9) == 0 || strncmp(t->name, "cache_s_l", 9) == 0 || strncmp(t->name, "cache_ple", 9) == 0 || strncmp(t->name, "cache_sp", 8) == 0)) {
                        static const char * rdump = llama_moe_get_opt("kv-dump");
                        static std::map<std::string, int> r_look;
                        const size_t nb = std::min<size_t>(ggml_nbytes(t), (size_t) 64 << 20);
                        if (rdump && nb > 0) {
                            std::vector<uint8_t> rb(nb);
                            ggml_backend_tensor_get(t, rb.data(), 0, nb);
                            if (FILE * f = fopen(format("%s.%s.%d", rdump, t->name, r_look[t->name]++).c_str(), "wb")) {
                                const int64_t hdr[6] = { (int64_t) t->type, (int64_t) nb, t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
                                fwrite(hdr, sizeof hdr, 1, f); fwrite(rb.data(), 1, nb, f); fclose(f);
                            }
                        }
                        return;
                    }
                    // token-major: the per-layer tensors are strided views of a record that holds every layer's rows of a cell side by side: read cell by cell
                    // (the record tensor itself carries no bound address)
                    if (!t || strncmp(t->name, "cache_", 6) != 0 || strstr(t->name, "kv_record") || strstr(t->name, "(view)") || !t->buffer || t->ne[1] < n_cells) { return; }
                    const size_t row = ggml_row_size(t->type, t->ne[0]);
                    const int64_t n_ch = n_cells / 32;
                    if (n_ch == 0) { return; }
                    buf.resize((size_t) n_ch * 32 * row);
                    if (t->nb[1] == row) { ggml_backend_tensor_get(t, buf.data(), 0, buf.size()); }
                    else { for (int64_t c = 0; c < n_ch * 32; ++c) { ggml_backend_tensor_get(t, buf.data() + (size_t) c * row, (size_t) c * t->nb[1], row); } }
                    seen & sp = prev[t->name];
                    if (sp.type != t->type) { sp.h.clear(); sp.type = t->type; }
                    std::vector<uint64_t> h((size_t) n_ch);
                    for (int64_t c = 0; c < n_ch; ++c) {
                        uint64_t x = 1469598103934665603ull;
                        const uint8_t * q = buf.data() + (size_t) c * 32 * row;
                        for (size_t i = 0; i < 32 * row; ++i) { x = (x ^ q[i]) * 1099511628211ull; }
                        h[(size_t) c] = x;
                        if ((size_t) c < sp.h.size() && sp.h[(size_t) c] != x) { if (n_bad++ < 12) { bad += format(" %s@%lld", t->name, (long long) c * 32); } }
                    }
                    sp.h.swap(h);
                    n_t++;
                    // --moe kv-dump=<file prefix>: the records' raw bytes, one file per record and look (two runs compared offline)
                    static const char * dump = llama_moe_get_opt("kv-dump");
                    static std::map<std::string, int> n_look;
                    if (dump) {
                        if (FILE * f = fopen(format("%s.%s.%d", dump, t->name, n_look[t->name]++).c_str(), "wb")) {
                            const int64_t hdr[3] = { (int64_t) t->type, (int64_t) row, n_ch * 32 };
                            fwrite(hdr, sizeof hdr, 1, f); fwrite(buf.data(), 1, buf.size(), f);
                            fclose(f);
                        }
                    }
                });
                LLAMA_LOG_WARN("kv-sum: %lld cells, %d tensors after a call of %u tokens (%u done): %lld chunks of 32 cells CHANGED%s\n", (long long) n_cells, n_t,
                        (unsigned) n_tokens_all, (unsigned) n_tokens_prev, (long long) n_bad, bad.c_str());
            }
        }
        // the call's last pass is timed after the cards finish it: unsynced, a one-pass call read its host time (OLMoE 549 tokens: 11 ms against 124 ms of prompt
        // eval), and the prompt paths' learned means and the trace took it as the pass's time. The caller waits for the logits right after anyway; earlier passes
        // stay unsynced (the next pass's graph build overlaps them, and the next pass's time absorbs their tail).
        // LLAMA_PASS_SYNC=0 (A/B of pass_time_synced): the last pass's time is read without waiting for the cards (the rule before)
        static const bool pass_sync = [] { const char * e = getenv("LLAMA_PASS_SYNC"); return !e || atoi(e) != 0; }();
        if (pass_sync && pass_call && !lm_on && last_pass_waits(pass_call, n_tokens_prev >= n_tokens_all, cparams.moe_cache)) { ggml_backend_sched_synchronize(sched.get()); }
        if (pass_report && !lm_on && ubatch.n_tokens >= 32) {   // fork: the pass's attention kinds and, on the joint device, each card's times: the end of its line
            std::string note = memory ? pass_att_note(model, (uint64_t) kv_cells_held_fork(memory.get(), cparams), cparams.n_ubatch) : std::string();
            if (joint_stamp) {
                ggml_backend_sched_synchronize(sched.get());
                std::vector<double> comp;
                double card_us = 0.0;
                const std::string cards = joint_cards_note(sched.get(), &comp, &card_us);
                if (!cards.empty()) { note += (note.empty() ? "" : "; ") + cards; }
                const int64_t now = ggml_time_us();
                const double wall = (double) (now - joint_t_pass);
                joint_t_pass = now;
                if (joint_plan && memory) {   // the planner's sample: this pass's time, the cells its tokens read, the host's part
                    std::lock_guard<std::mutex> lk(g_joint_plan_mu);
                    joint_plan_state & st = g_joint_plan[this];
                    const pass_att_elems e = pass_att_elems_of(model);
                    ppx_cut_pass smp;
                    smp.p = ubatch.n_tokens; smp.us = wall;
                    smp.elems = ppx_cut_elems(e.whole, e.win, (double) model.hparams.n_swa, (double) cparams.n_ubatch, (double) kv_cells_held_fork(memory.get(), cparams));
                    if (smp.p >= 256) { st.ran.push_back(smp); if (st.ran.size() > 64) { st.ran.erase(st.ran.begin()); } }
                    if (card_us > 0.0 && wall > card_us) { st.host_us = st.host_us > 0.0 ? 0.8 * st.host_us + 0.2 * (wall - card_us) : wall - card_us; }
                    if (!comp.empty()) {   // what each card would take alone for all of every matrix: the share rule's input (the parts' feedback)
                        const float * ts = model.tensor_split();
                        std::vector<joint_card_us> t(comp.size());
                        std::vector<double> part(comp.size(), 1.0 / (double) comp.size());
                        double sum = 0.0;
                        for (size_t j = 0; ts && j < comp.size(); ++j) { sum += ts[j]; }
                        for (size_t j = 0; j < comp.size(); ++j) { t[j].compute = comp[j]; if (sum > 0.0) { part[j] = ts[j] / sum; } }
                        st.alone = joint_alone_us(t, part);
                        if (ubatch.n_tokens >= 1024 && st.alone.size() == comp.size()) {
                            const std::vector<double> sh = dsb_matrix_shares(st.alone, {}, 0.0);
                            std::string a, b, c;
                            for (size_t j = 0; j < comp.size(); ++j) { a += format("%s%.3f", j ? "/" : "", part[j]); b += format("%s%.3f", j ? "/" : "", j < sh.size() ? sh[j] : 0.0); c += format("%s%.0f", j ? "/" : "", st.alone[j] / 1e3); }
                            LLAMA_LOG_WARN("DECISION matrix_parts: parts now %s; the cards' times of the last pass say %s (a card alone would take %s ms for it; cards within 3 %% count as equal); "
                                    "this pass: the planner's estimate %.0f ms, measured %.0f ms\n", a.c_str(), b.c_str(), c.c_str(), st.est_us / 1e3, wall / 1e3);
                        }
                    }
                }
            }
            llama_moe_prompt_pass_note_fork(note.c_str());
        }
        if (pass_report && !lm_on) { llama_moe_prompt_progress_fork((uint32_t) n_tokens_prev); }   // layer-major: no per-pass learning from group graphs
        if (pass_report && !lm_on) { llama_cut_mark_fork((int64_t) n_tokens_prev, (int64_t) n_tokens_all, 0.0); }
        if (pass_report && cut_stop()) { return 2; }
    } while (mctx->next());
    }   // layer-major groups

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    // apply throttled MoE expert-cache updates between graph executions; wait for
    // the GPU first so no queued read of a slot races the worker refilling it
    static const bool mc_sync = moe_opt("sync") && atoi(moe_opt("sync")) != 0;   // the step beside the graph's tail unless --moe sync=1
    // only the context that owns the cache steps it (not e.g. an MTP draft context)
    if (cparams.moe_cache) {
        static const bool step_time = getenv("LLAMA_STEP_TIME") != nullptr;   // dev only: where the host time between decode tokens goes
        const int64_t t_a = step_time ? ggml_time_us() : 0;
        if (mc_sync && llama_moe_cache_active_fork()) {
            ggml_backend_sched_synchronize(sched.get());
        }
        const int64_t t_b = step_time ? ggml_time_us() : 0;
        if (mc_sync || !llama_moe_cache_active_fork()) { llama_moe_cache_step_fork(); }
        else { extern void llama_moe_cache_step_overlap_fork(); llama_moe_cache_step_overlap_fork(); }   // --moe sync=0: the step beside the graph's tail, its writes wait for it
        if (step_time) {
            static int64_t s_sync = 0, s_step = 0, s_out = 0, n = 0, t_last = 0;
            const int64_t t_c = ggml_time_us();
            s_sync += t_b - t_a; s_step += t_c - t_b; s_out += t_last > 0 ? t_a - t_last : 0; t_last = t_c;
            if (g_st_ret > 0 && g_st_submit > 0 && g_st_one && g_st_one_prev) {
                g_st_s_gap += g_st_entry - g_st_ret; g_st_s_prep += g_st_submit - g_st_entry; g_st_s_sub += g_st_back - g_st_submit; g_st_n++; g_st_s_tail += t_a - g_st_back; g_st_s_gsync += g_st_gap_sync;
                int64_t prev = g_st_entry;
                for (int k = 0; k < 8; ++k) { if (g_st_m[k] >= prev) { g_st_ms[k] += g_st_m[k] - prev; prev = g_st_m[k]; } }
            }
            g_st_ret = t_c;
            if (g_st_n == 256) {
                LLAMA_LOG_WARN("decode host (1-token calls): between calls %.0f us (of it GPU wait in synchronize %.0f), entry to graph handed over %.0f us, scheduler launch call %.0f us, launch to cache step %.0f us (a call)\n",
                               g_st_s_gap / 256.0, g_st_s_gsync / 256.0, g_st_s_prep / 256.0, g_st_s_sub / 256.0, g_st_s_tail / 256.0);
                LLAMA_LOG_WARN("decode host sections (us a call): to process_ubatch %.0f, apply+kv tail %.0f, graph params+split %.0f, reuse/build %.0f, mirror fill %.0f, set_inputs %.0f, idx check %.0f, freeze+verify %.0f\n",
                               g_st_ms[0] / 256.0, g_st_ms[1] / 256.0, g_st_ms[2] / 256.0, g_st_ms[3] / 256.0, g_st_ms[4] / 256.0, g_st_ms[5] / 256.0, g_st_ms[6] / 256.0, g_st_ms[7] / 256.0);
                LLAMA_LOG_WARN("decode host pieces (us a call): %s %.0f, %s %.0f, %s %.0f, %s %.0f, %s %.0f, %s %.0f\n", g_st_pn[0], g_st_pu[0] / 256.0, g_st_pn[1], g_st_pu[1] / 256.0,
                               g_st_pn[2], g_st_pu[2] / 256.0, g_st_pn[3], g_st_pu[3] / 256.0, g_st_pn[4], g_st_pu[4] / 256.0, g_st_pn[5], g_st_pu[5] / 256.0);
                for (auto & v : g_st_pu) { v = 0; }
                for (auto & v : g_st_ms) { v = 0; }
                g_st_s_gap = g_st_s_prep = g_st_s_sub = g_st_n = g_st_s_tail = g_st_s_gsync = 0;
            }
            if (++n % 256 == 0) {
                LLAMA_LOG_WARN("step time: %lld calls, sync wait %.0f us, cache step %.0f us, decode() up to the wait %.0f us a call\n", (long long) n,
                               (double) s_sync / 256, (double) s_step / 256, (double) s_out / 256);
                s_sync = s_step = s_out = 0;
            }
        }
    }

    if (memory) { memory->ring_trim_fork(); }   // fork: the call is computed: a sliding-window ring clears what left the window

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out   = hparams.n_embd_out();
    const auto n_embd_nextn = hparams.n_embd_nextn();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_nextn*n_outputs_max : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_nextn * n_batch;
        // fork: the rows go to the device buffer (llama_set_embeddings_nextn_dev) and the host reads the ones it needs from there: no host rows.
        // They were 32768 x 10240 floats here (Qwen3.8 Flash Next with its MTP draft): 1.3 GiB pinned and cleared at the first prompt call (0.77 s),
        // and again whenever a call had more outputs than any before it, as the first verify call of an answer has (0.84 s)
        if (cparams.embeddings_nextn_dev && h_nextn_dev != nullptr) {
            embd_nextn.size = 0;
        }
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }
    // fork: only the last rows of a ubatch are written (embeddings_layer_inp_last): the layer inputs go to lazily paged memory, not into the pinned,
    // cleared output buffer (DeepSeek-V4.1 + DSpark at 16384 rows: 1 GB pinned and cleared for 129 rows per pass the draft reads)
    const bool   layer_inp_lazy   = cparams.embeddings_layer_inp_last > 0 && embd_layer_inp_float_count > 0;
    const size_t layer_inp_pinned = layer_inp_lazy ? 0 : embd_layer_inp_float_count;
    if (layer_inp_lazy && embd_layer_inp_lazy_n < embd_layer_inp_float_count) {
        layer_inp_slots_empty();   // the slots point into the buffer that goes
        // the RAM pool's account holds it (bug-log 63, one rule with the state rows: lm_host_ask_fork): the pool gives the touched rows' bytes first,
        // the lent mark keeps the whole mapping inside the account; untouched pages are never committed (Linux overcommit, Windows lazy commit)
        const size_t touched = llama_layer_inp_touched_floats_fork(embd_layer_inp_float_count, (uint32_t) n_batch, cparams.n_ubatch,
                                                                   cparams.embeddings_layer_inp_last);
        if (cparams.moe_cache) { lm_host_ask_fork(touched * sizeof(float), "layer inputs", sched.get()); } else { ggml_pheap_lent_fork(true); }
        embd_layer_inp_lazy.reset(new float[embd_layer_inp_float_count]);
        ggml_pheap_lent_fork(false);   // the mark covered this buffer only
        embd_layer_inp_lazy_n = embd_layer_inp_float_count;
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + layer_inp_pinned + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn && embd_nextn.size > 0 ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    size_t lazy_offset = 0;
    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev && layer_inp_lazy) {
            embd_layer_inp[il] = buffer_view<float>{embd_layer_inp_lazy.get() + lazy_offset, (size_t) n_embd * n_batch};
            lazy_offset += embd_layer_inp[il].size;
        } else if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {   // upstream: with the device buffer no host copy
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

void llama_context::layer_inp_slots_empty() {
    layer_inp_slots.empty_all([&](size_t i) { for (auto & e : layer_inp_slot_ev[i]) { ggml_backend_event_synchronize(e.second.get()); } });
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    // fork: the pipeline's passes overlap only if no copy waits for its pass (llama_layer_inp_slots_fork)
    float * slot = nullptr;
    size_t  slot_used = 0, slot_i = 0;
    if (cparams.pipeline_parallel && cparams.embeddings_layer_inp_last > 0) {
        size_t need = 0;
        bool   events = true;
        for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
            ggml_tensor * t = cparams.embeddings_layer_inp[il] ? res->get_layer_inp((int) il) : nullptr;
            if (t) {
                need += ggml_nbytes(t);
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(sched.get(), t)), &props);
                events = events && props.caps.events;
            }
        }
        const size_t n_slots = (size_t) std::max(2, ggml_backend_sched_get_n_copies(sched.get()));
        if (events && need > 0 && (layer_inp_slot_buf.size() != n_slots || ggml_backend_buffer_get_size(layer_inp_slot_buf[0].get()) < need)) {
            layer_inp_slots_empty();
            layer_inp_slot_buf.clear();
            layer_inp_slot_ev.clear();
            layer_inp_slots = {};
            // room for the pipeline's usual pass at once: the warm-up pass of a few rows makes the slots, not the first prompt
            const size_t bytes = std::max(need, need / n_tokens * std::min<size_t>(512, cparams.n_ubatch));
            ggml_backend_dev_t od = model.dev_output();
            ggml_backend_buffer_type_t hb = od ? ggml_backend_dev_host_buffer_type(od) : nullptr;
            for (size_t i = 0; hb && i < n_slots; ++i) {
                if (cparams.moe_cache) { lm_host_ask_fork(bytes, "layer input slots", sched.get()); } else { ggml_pheap_lent_fork(true); }
                ggml_backend_buffer_ptr b(ggml_backend_buft_alloc_buffer(hb, bytes));
                ggml_pheap_lent_fork(false);
                if (!b) { break; }
                layer_inp_slot_buf.push_back(std::move(b));
            }
            if (layer_inp_slot_buf.size() == n_slots) {
                layer_inp_slots.slot.resize(n_slots);
                layer_inp_slot_ev.resize(n_slots);
                LLAMA_LOG_WARN("%s: the draft's rows leave each pipeline pass through %zu pinned slots of %.1f MiB: no pass waits for the one before\n", __func__, n_slots, bytes / 1048576.0);
            } else {
                static bool said = false;
                if (!said) { said = true; LLAMA_LOG_WARN("%s: no pinned memory for the draft's rows (%zu slots of %.1f MiB): the pipeline's passes run one after the other\n", __func__, n_slots, bytes / 1048576.0); }
                layer_inp_slot_buf.clear();
            }
        }
        if (events && need > 0 && !layer_inp_slots.slot.empty()) {
            slot_i = layer_inp_slots.take([&](size_t i) { for (auto & e : layer_inp_slot_ev[i]) { ggml_backend_event_synchronize(e.second.get()); } });
            slot   = (float *) ggml_backend_buffer_get_base(layer_inp_slot_buf[slot_i].get());
        }
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);

        const size_t row_floats = model.hparams.n_embd;
        GGML_ASSERT(nfloats % row_floats == 0);
        const size_t rows = nfloats / row_floats;   // the ubatch's rows, or only its last ones (cparams.embeddings_layer_inp_last)
        GGML_ASSERT(rows > 0 && rows <= n_tokens);
        const size_t dst_offset = (token_offset + n_tokens - rows) * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        if (slot) {
            ggml_backend_tensor_get_async(backend, t, slot + slot_used, 0, nbytes);
            layer_inp_slots.slot[slot_i].push_back({ slot + slot_used, embd_layer_inp[il].data + dst_offset, nfloats });
            slot_used += nfloats;
            auto & ev = layer_inp_slot_ev[slot_i][backend];
            if (!ev) { ev.reset(ggml_backend_event_new(ggml_backend_get_device(backend))); }
        } else {
            ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        }
        extracted = true;
    }
    if (slot) { for (auto & e : layer_inp_slot_ev[slot_i]) { ggml_backend_event_record(e.second.get(), e.first); } }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();
    const uint64_t n_embd_nextn = model.hparams.n_embd_nextn();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_nextn; k++) {
                std::swap(embd_nextn.data[i0*n_embd_nextn + k], embd_nextn.data[i1*n_embd_nextn + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_nextn; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_nextn + k], embd_nextn.data[j*n_embd_nextn + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    // fork: the per-tensor budget does not grow with the pass size; n_tokens is the pass the planner sized (Kimi K3 / GLM-5 Next ran out at 40 nodes a token at ubatch 3840)
    const bool big = model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT;
    res = std::max<uint32_t>(res, n_tokens * (big ? 160u : model.arch == LLM_ARCH_HRM_TEXT ? 80u : 40u));
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // a quantized KV cache may rotate Q and K (K cache) and V and the attention output (V cache) of each layer,
    // 3 nodes per rotation plus the rotation matrices, which the per-tensor estimate above does not cover for
    // models with few tensors per layer (e.g. fused QKV)
    if (cparams.kv_quantized) {
        res += 16u*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    // MoE expert cache chain, per layer: slot lookup and CPU pinning, plus up/gate/
    // activation/down/concat per 4-token chunk of batches up to max_batch. The
    // scheduler is sized before the cache exists, so budget for it up front.
    if (cparams.moe_cache) {
        const uint32_t nt = n_tokens;   // the decode chain may take a prompt call as far as its calculated crossover (llama_moe_cache_pp_decide_fork), up to the pass limit: no smaller budget
        res += model.hparams.n_layer() * (16u + 12u * ((nt + 3) / 4));
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

// fork: the pass size of the graph being reserved (0 outside graph_reserve): the kpool reserve sizes its new-pool list for a pass of this size
// (llama-kv-cache-kpool.cpp, no header edit)
thread_local uint32_t g_reserve_tokens_fork = 0;
uint32_t llama_graph_reserve_tokens_fork() { return g_reserve_tokens_fork; }

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());
    struct reserve_tokens_scope { reserve_tokens_scope(uint32_t n) { g_reserve_tokens_fork = n; } ~reserve_tokens_scope() { g_reserve_tokens_fork = 0; } } rts(n_tokens);

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    draft_park_drop(this, false); tgt_park_drop(this, false, true);
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    llama_dsplit_reserve_fork(model);   // fork: reserve for the larger (split) graph when the dense split may be used
    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // let devices preprocess the graph (e.g. remote devices prefetch supports_op results)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto * graph_preprocess_fn = reg ? (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess") : nullptr;
        if (graph_preprocess_fn) {
            graph_preprocess_fn(dev, gf);
        }
    }

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        // a failed reserve can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.w_scales    =*/ &model.w_scales,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    GGML_EV_SCOPE(GGML_EV_DECODE, "graph_compute", ggml_graph_n_nodes(gf));
    { void llama_moe_cpu_pool_tick_fork(); llama_moe_cpu_pool_tick_fork(); }   // CPU only: the RAM pool's graph counter
    const bool on_parts = matrix_split_on_fork(this);   // fork: the cards run this graph's parts, the scheduler knows none of its nodes
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;
    {   // A draft context's step beside the expert cache runs its CPU nodes on one thread (--moe spec-threads=N: on N; 0: the team, as before). The MTP layer's
        // experts are host tensors there, its products (MUL_MAT_ID ffn_moe_gate-40, one token) woke the whole team every round, and the team then spun on beside
        // the bell pool (libomp: 200 ms). the two-card machine at the 8 GB laptop's limits, Qwen4 + MTP: 51% of the CPU time in the team's wait, a bell layer waited 2 ms for its
        // slowest worker (6 us on one thread), 9.8 o/s against 16.1
        const int spec_threads = llama_live_opt([]() -> int { const char * o = llama_moe_get_opt("spec-threads"); return o ? atoi(o) : 1; });
        extern bool llama_moe_cache_answer_step_fork();
        if (spec_threads > 0 && !cparams.moe_cache && llama_moe_cache_answer_step_fork()) { n_threads = std::min(n_threads, spec_threads); }
    }

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }
    if (!batched && cparams.moe_cache && !on_parts) {   // before the graph: its first bell sizes the bell pool (the expert cache's context rings the bells)
        static int team = -1;   // one expert cache context a process: -1 not read yet, 0 its decode graph gives the CPU team no work, 1 it does
        if (team < 0) {
            bool known = false;
            const ggml_tensor * t = decode_graph_team_node(sched.get(), backend_cpu, gf, &known);
            if (known) {
                team = t ? 1 : 0;
                if (t) { llama_moe_fallback_decode_cpu_fork(t->name); }   // the request's FALLBACKS line (llama-moecache-fork.cpp)
                {   // the decode graph's splits once (C = CPU, G = card; first node / inputs): where the scheduler waits for the CPU between the card's splits
                    char d[2048];
                    ggml_backend_sched_splits_desc_fork(sched.get(), d, sizeof d);
                    LLAMA_LOG_WARN("%s: decode graph splits (%d): %s\n", __func__, ggml_backend_sched_get_n_splits(sched.get()), d);
                }
                LLAMA_LOG_WARN("%s: the decode graph %s\n", __func__, t ? format("computes on the CPU every token (%s %s): its %d threads spin beside the bell pool",
                               ggml_op_desc(t), t->name, n_threads).c_str() : "has no CPU node for the thread team (it waits)");
            }
        }
        if (team > 0) { llama_moe_cache_decode_team_fork(n_threads); }
    }
    if ((batched || !cparams.moe_cache) && !on_parts) {   // the other graphs of an answer, once each: a verify call (several rows) and a draft context's step
        static std::atomic<int> said{0};
        const int key = (cparams.moe_cache ? 1 : 2) << (batched ? 2 : 0);
        if (!(said.load(std::memory_order_relaxed) & key) && ggml_graph_n_nodes(gf) < 4096) {
            bool known = false;
            const ggml_tensor * t = decode_graph_team_node(sched.get(), backend_cpu, gf, &known);
            if (known) {
                said.fetch_or(key, std::memory_order_relaxed);
                char d[2048];
                ggml_backend_sched_splits_desc_fork(sched.get(), d, sizeof d);
                LLAMA_LOG_WARN("%s: %s graph of %s (%d nodes, %d threads) %s; splits (%d): %s\n", __func__, batched ? "several-row" : "one-row",
                               cparams.moe_cache ? "the target" : "a draft context", ggml_graph_n_nodes(gf), n_threads,
                               t ? format("wakes the thread team (%s %s)", ggml_op_desc(t), t->name).c_str() : "has no CPU node for the thread team",
                               ggml_backend_sched_get_n_splits(sched.get()), d);
            }
        }
    }

    copy_experts.reset();

    static const bool st_on_g = getenv("LLAMA_STEP_TIME") != nullptr;
    if (st_on_g && g_st_submit == 0) { g_st_submit = ggml_time_us(); }
    auto status = on_parts ? matrix_split_run_fork(this, gf) : ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (!cparams.moe_cache) {   // fork: a context without the expert cache (a draft) whose graph reads its pool: the pool's writers wait for it
        extern void llama_moe_cache_other_graph_fork(ggml_backend_sched_t sched);
        llama_moe_cache_other_graph_fork(sched.get());
    }
    if (st_on_g) { g_st_back = ggml_time_us(); }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched.get()) > 1) {
        pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // with n_copies > 1, the scheduler shares one device copy across splits, so later passes would miss experts
    if (ggml_backend_sched_get_n_copies(lctx->sched.get()) > 1) {
        return false;
    }

    // fork: a looped layer's later run reads the device copy its first run made (this scheduler keeps one copy of a host weight per backend, not upstream's copy
    // per split, #33256), and picks other experts: the whole weight is copied. Upstream dropped this guard with #33256 and the merge took the drop alone: every
    // multi-token pass of Inkling 2 Loop on host experts read experts that were never copied (perplexity nan from 64-token passes on).
    // shortcut: a full copy per looped weight, port the per-split copies of #33256 into this scheduler to copy only the picked experts.
    if (lctx->model.arch == LLM_ARCH_INKLING2_LOOP || !lctx->model.layer_reuse.empty()) {   // the second: GLM-5.4
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        { const int64_t t_ids = ggml_time_us(); ggml_backend_synchronize(backend); ggml_backend_sched_sync_stat_add(3, ggml_time_us() - t_ids); }

        // let an expert cache see which experts offloaded batches use (the old sched loop did this; the move to user code dropped it)
        void * obs_ud = nullptr;
        ggml_moe_obs_cb_t obs_cb = ggml_get_moe_obs_callback(&obs_ud);
        if (obs_cb && strstr(src->name, "ffn_gate_exps")) {
            ggml_tensor ids_host = *ids;
            ids_host.data = st.ids_data.data();
            obs_cb(src->name, &ids_host, nullptr, obs_ud);
        }

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id < n_expert);
                if (id >= 0) { // negative: skipped expert (2-GPU prefill, MoE cache)
                    st.used[id] = true;
                }
            }
        }

        st.ids = ids;
    }

    // experts already resident on this device (the MoE expert cache) are copied device-to-device,
    // runs of the rest go over PCIe as before
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    auto bytes_view = [](ggml_backend_buffer_t buf, void * data, size_t n) {
        ggml_tensor t = {};
        t.type   = GGML_TYPE_I8;
        t.buffer = buf;
        t.data   = data;
        t.ne[0] = (int64_t) n; t.ne[1] = t.ne[2] = t.ne[3] = 1;
        t.nb[0] = 1; t.nb[1] = t.nb[2] = t.nb[3] = n;
        return t;
    };

    // --moe batch-reads (SSD streaming only): the file ranges below are collected and read as one queue per round (before the slice copies, as they were issued)
    const bool batch = ggml_backend_sched_batch_reads_fork();
    std::vector<size_t> b_off, b_len;
    auto upload = [&](size_t off, size_t n) {
        if (batch) { b_off.push_back(off); b_len.push_back(n); return; }
        ggml_backend_sched_upload_weight_fork(lctx->sched.get(), backend, src, dst, off, n);
    };

    // group consecutive experts and copy them together
    auto copy_run = [&](int64_t first, int64_t last) {
        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                upload(next*expert_size, (e - next)*expert_size);
                ggml_backend_sched_upload_add_fork(ggml_backend_get_device(backend), (uint64_t) (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;   // stock's fix: only what the cache did not copy (it was last - first + 1 experts from next: past last)
        // fork: from the RAM pool or O_DIRECT, never src->data where the experts stayed mapped (DeepSeek: map-guard caught this read)
        if (size > 0) {
            upload(offset, size);
            ggml_backend_sched_upload_add_fork(ggml_backend_get_device(backend), (uint64_t) (last + 1 - next)*expert_size);
        }
        if (last == n_expert - 1) {
            ggml_backend_tensor_zero_tail_fork(backend, dst);   // fork: the last expert has no neighbour: zeros in the tensor's own row padding (see ggml-backend.cpp)
        }
    };

    // Slice copies inside the device (cache -> staged tensor, staged tensor -> cache) are collected and issued as ONE kernel launch when the backend has one
    // (CUDA: ggml_backend_cuda_copy_slices_fork), instead of one driver call per expert and tensor.
    typedef bool (*copy_slices_t)(ggml_backend_t, const void * const *, void * const *, size_t, size_t);
    static std::map<ggml_backend_dev_t, copy_slices_t> slices_fn;
    copy_slices_t copy_slices = nullptr;
    {
        auto it = slices_fn.find(dev);
        if (it == slices_fn.end()) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            it = slices_fn.emplace(dev, reg ? (copy_slices_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fork_copy_slices_fork") : nullptr).first;
        }
        copy_slices = it->second;
    }
    struct slice_pair { const void * s; void * d; ggml_backend_buffer_t sb; ggml_backend_buffer_t db; };
    std::vector<slice_pair> pairs;
    auto flush_slices = [&]() {
        if (pairs.empty()) { return; }
        std::vector<const void *> srcs; std::vector<void *> dsts;
        for (const auto & p : pairs) { srcs.push_back(p.s); dsts.push_back(p.d); }
        if (!(copy_slices && copy_slices(backend, srcs.data(), dsts.data(), pairs.size(), expert_size))) {
            for (const auto & p : pairs) {
                ggml_tensor s = bytes_view(p.sb, (void *) p.s, expert_size);
                ggml_tensor d = bytes_view(p.db, p.d, expert_size);
                ggml_backend_tensor_copy_async(backend, backend, &s, &d);
            }
        }
        pairs.clear();
    };

    int64_t first = -1;
    int64_t last  = -1;
    for (int64_t id = 0; id < n_expert; ++id) {
        if (!st.used[id]) {
            continue;
        }

        const void *          dev_data = nullptr;
        ggml_backend_buffer_t dev_buf  = nullptr;
        if (ggml_backend_moe_src(src, (int32_t) id, dev, &dev_data, &dev_buf)) {
            pairs.push_back({ dev_data, (uint8_t *) dst->data + (size_t) id*expert_size, dev_buf, dst->buffer });   // cache block -> slot in the staged tensor
            if (id == n_expert - 1) {
                ggml_backend_tensor_zero_tail_fork(backend, dst);   // the last expert, taken from the cache: the row padding behind it is the tensor's own
            }
            // keep the MMQ padding rule: the unused neighbour must not hold NaNs
            if (id < n_expert - 1 && !st.used[id + 1]) {
                const size_t off = (size_t) (id + 1)*expert_size;
                upload(off, std::min<size_t>(expert_size, 512));
            }
            continue;
        }

        if (first >= 0 && id == last + 1) {
            last = id;
            continue;
        }
        if (first >= 0) {
            copy_run(first, last);
        }
        first = id;
        last  = id;
    }
    if (first >= 0) {
        copy_run(first, last);
    }

    if (!b_off.empty()) { ggml_backend_sched_upload_runs_fork(lctx->sched.get(), backend, src, dst, (int) b_off.size(), b_off.data(), b_len.data()); }
    flush_slices();   // the resident experts, in one launch (they are read by the matmul after the uploads of the runs above, on the same stream)

    // the used experts are on the device now: let the expert cache keep some of them
    // (device-to-device, queued after the copies above on the same stream, one launch for all of them)
    for (int64_t id = 0; id < n_expert; ++id) {
        if (!st.used[id]) {
            continue;
        }
        void *                dst_data = nullptr;
        ggml_backend_buffer_t dst_buf  = nullptr;
        if (ggml_backend_moe_fill(src, (int32_t) id, dev, &dst_data, &dst_buf)) {
            pairs.push_back({ (uint8_t *) dst->data + (size_t) id*expert_size, dst_data, dst->buffer, dst_buf });
        }
    }
    flush_slices();

    if (lctx->moe_cache) {
        lctx->moe_cache->flush_uploads(backend);
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // --moe expert-owner=1 (research, prompt batches only): the expert matmuls of a layer run on the card that owns the layer, and so do their uploads from host memory,
        // instead of all on the offload card (the scheduler sends any expert weight in host memory to the first backend that offloads). With the layers shared out by
        // upload bandwidth (--moe split=bw) every link then works on its own layers at the same time, and activations cross cards where a card's block of layers
        // begins and ends, not twice per layer of the slow card.
        const bool owner_on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("expert-owner"); return e && atoi(e) != 0; });
        if (owner_on && il >= 0 && ubatch.n_tokens >= 32 && (strcmp(name, "ffn_moe_up") == 0 || strcmp(name, "ffn_moe_gate") == 0 || strcmp(name, "ffn_moe_down") == 0 ||
                                                            strcmp(name, "ffn_moe_gate_up") == 0)) {
            const auto dev = model.dev_layer(il);
            for (const auto & backend : backends) {
                if (ggml_backend_get_device(backend.get()) == dev && ggml_backend_dev_is_gpu(dev) && ggml_backend_supports_op(backend.get(), cur)) {
                    ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                }
            }
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > llama_model_n_layer_offload(&model);
        if ((ubatch.n_tokens < 32 || full_offload) && !matrix_split_on_fork(this)) {   // fork: on the parts no layer has a card of its own
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

#if defined(__linux__)
#include <sys/resource.h>
#endif

// fork: page faults of the calling thread so far (a state copy into fresh 4 KiB host pages faults on every page; THP is off on the two-card machine), 0 where not counted
static long state_thread_faults() {
#if defined(__linux__)
    rusage ru {};
    return getrusage(RUSAGE_THREAD, &ru) == 0 ? ru.ru_minflt + ru.ru_majflt : 0;
#else
    return 0;
#endif
}

// fork: one line per state copy (the server's prompt cache save and load): the walk over the cells that
// lists the parts, then the backend's copies, each with its page faults
static void state_copy_log(const char * what, size_t n_parts, size_t bytes, int64_t t_create, long f_create, int64_t t0, long f0) {
    const int64_t t1 = ggml_time_us();
    const long    f1 = state_thread_faults();
    LLAMA_LOG_WARN("%s: %zu parts, %.1f MiB of tensors: walk %.1f ms (%ld page faults), copies %.1f ms (%.2f GB/s, %ld page faults)\n", what, n_parts, bytes / 1048576.0,
                   (t0 - t_create) / 1e3, f0 - f_create, (t1 - t0) / 1e3, (double) bytes / (double) std::max<int64_t>(1, t1 - t0) / 1e3, f1 - f0);
}

class llama_io_write_layout : public llama_io_write_i {
public:
    bool layout_only() const override { return true; }

    void write(const void * src, size_t size) override {
        const auto * bytes = static_cast<const uint8_t *>(src);
        for (size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;
        }
        size_written += size;
    }

    void write_tensor(ggml_tensor *, size_t, size_t) override {}

    size_t n_bytes() override { return size_written; }

    uint64_t hash = 14695981039346656037ULL; // FNV-1a
    size_t size_written = 0;
};

uint64_t llama_state_seq_compat_id(const llama_context * ctx) {
    const auto & model   = ctx->get_model();
    const auto & cparams = ctx->get_cparams();

    llama_io_write_layout io;
    const auto add = [&io](const auto & value) {
        io.write(&value, sizeof(value));
    };

    add((uint32_t) LLAMA_STATE_SEQ_VERSION);
    add(model.arch);
    add(cparams.ctx_type);
    add(cparams.n_rs_seq);
    add(cparams.causal_attn);
    add(cparams.rope_freq_base);
    add(cparams.rope_freq_scale);

    for (uint32_t il = 0; il < model.layers.size(); ++il) {
        if (!model.hparams.has_rope(il)) {
            continue;
        }
        const auto rp = model.get_rope_params(cparams, il);
        add(il);
        add(rp.n_rot);
        add(rp.n_offs);
        add(rp.type);
        add(rp.n_ctx_orig);
        add(rp.freq_base);
        add(rp.freq_scale);
        add(rp.ext_factor);
        add(rp.attn_factor);
        add(rp.beta_fast);
        add(rp.beta_slow);
        io.write_string(rp.factors ? ggml_get_name(rp.factors) : "");
    }

    if (const auto * memory = ctx->get_memory()) {
        memory->state_write(io, 0);
    }
    return io.hash;
}

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        const long    f0 = state_thread_faults();
        const bool touch = llama_live_opt([]() -> bool { const char * e = moe_opt("state-touch"); return !e || atoi(e) != 0; });   // --moe state-touch=0: the copy faults its pages in itself
        if (touch) { llama_touch_pages_fork(base_ptr, (size_t) (ptr - base_ptr), winfos); }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
        state_copy_log("state get", winfos.size(), tensor_bytes, t_create, f_create, t0, f0);
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});
        tensor_bytes += size;

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;
    size_t        tensor_bytes = 0;
    const int64_t t_create     = ggml_time_us();
    const long    f_create     = state_thread_faults();

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        const long    f0 = state_thread_faults();

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
        state_copy_log("state set", rinfos.size(), tensor_bytes, t_create, f_create, t0, f0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});
        tensor_bytes += size;

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
        tensor_bytes = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;
    size_t        tensor_bytes = 0;
    const int64_t t_create     = ggml_time_us();
    const long    f_create     = state_thread_faults();

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

// fork: the file writer and reader collect the tensor parts as llama_io_write_host / read_host do and move them with ggml_backend_tensor_get_n / set_n, at the
// latest every 4 MiB and at n_bytes(), which every state function returns last (before its caller reads file.tell()). One ggml_backend_tensor_get / set per
// part made the token-major KV's state (one part per cell, layer and K/V) a blocking transfer per cell: a 4096-cell OLMoE state took 2.0 s to save on CUDA and
// 3.9 s on Vulkan where the same state in memory took 0.23 and 0.14 s (tests/test-state-file-fork.cpp). 4 MiB stays in the CPU's cache: batches
// of 64 MiB sent every byte through RAM once more, and Vulkan's load (host-visible memory, a set is a memcpy) took 250 ms where one set per part took 158.
static constexpr size_t llama_io_file_batch = (size_t) 4 << 20;

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        buf.insert(buf.end(), (const uint8_t *) src, (const uint8_t *) src + size);
        size_written += size;
        if (buf.size() >= llama_io_file_batch) { flush(); }
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        tensors.push_back(tensor);
        offsets.push_back(offset);
        sizes.push_back(size);
        data_offsets.push_back(buf.size());
        buf.resize(buf.size() + size);
        size_written += size;
        if (buf.size() >= llama_io_file_batch) { flush(); }
    }

    size_t n_bytes() override {
        flush();
        return size_written;
    }

private:
    void flush() {
        if (!tensors.empty()) {
            ggml_backend_tensor_get_n(tensors.data(), buf.data(), offsets.data(), sizes.data(), data_offsets.data(), tensors.size());
        }
        file->write_raw(buf.data(), buf.size());
        buf.clear();
        tensors.clear();
        offsets.clear();
        sizes.clear();
        data_offsets.clear();
    }

    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> buf;   // the bytes since the last flush, the tensor parts' places held until get_n fills them
    std::vector<const ggml_tensor *> tensors;
    std::vector<size_t> offsets, sizes, data_offsets;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const size_t at = buf.size();
        buf.resize(at + size);
        read(buf.data() + at, size);
        tensors.push_back(tensor);
        offsets.push_back(offset);
        sizes.push_back(size);
        data_offsets.push_back(at);
        if (buf.size() >= llama_io_file_batch) { flush(); }
    }

    void discard() override {   // a failed load: the parts not yet set are dropped, as llama_io_read_host drops its own
        buf.clear();
        tensors.clear();
        offsets.clear();
        sizes.clear();
        data_offsets.clear();
    }

    size_t n_bytes() override {
        flush();
        return size_read;
    }

private:
    void flush() {
        if (!tensors.empty()) {
            ggml_backend_tensor_set_n(tensors.data(), buf.data(), offsets.data(), sizes.data(), data_offsets.data(), tensors.size());
        }
        discard();
    }

    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> buf;   // the tensor parts read since the last flush
    std::vector<ggml_tensor *> tensors;
    std::vector<size_t> offsets, sizes, data_offsets;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}


size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io = std::make_unique<llama_io_read_host>(src, size);

    try {
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    if (split_by_pass_on()) { MATRIX_SPLIT_CTX(ms); matrix_merge_fork(ms, false); }   // fork: the KV is read and written on its whole place; the parts hold it while they run
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    if (split_by_pass_on()) { MATRIX_SPLIT_CTX(ms); matrix_merge_fork(ms, false); }   // fork: the KV is read and written on its whole place; the parts hold it while they run
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (split_by_pass_on()) { MATRIX_SPLIT_CTX(ms); matrix_merge_fork(ms, false); }   // fork: the KV is read and written on its whole place; the parts hold it while they run
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (split_by_pass_on()) { MATRIX_SPLIT_CTX(ms); matrix_merge_fork(ms, false); }   // fork: the KV is read and written on its whole place; the parts hold it while they run
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    ggml_backend_sched_t sched_cards = sched.get();
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched_cards, backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else if (!sched_child) {
        // the compute buffers shared with the parent context are counted by the parent
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched_cards, backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched_cards, backend);
        }
    }
    return ret;
}

llama_test_moe_cache_borrow_info llama_context::moe_cache_borrow_info(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_info(dev) : llama_test_moe_cache_borrow_info{};
}

size_t llama_context::moe_cache_borrow_size(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_size(dev) : 0;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            draft_park_drop(this, false); tgt_park_drop(this, false);
            gf_res_prev_active = nullptr;
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.n_moe_cache_slots           =*/ 0,
        /*.n_moe_cache_inserts         =*/ 2,
        /*.n_moe_cache_window          =*/ 64,
        /*.n_moe_predict               =*/ 0,
        /*.n_moe_predict_train         =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.kv_offload_dir              =*/ nullptr,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.prefetch_experts_slots      =*/ -1,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    // fork: a quantized KV type (-ctk/-ctv q8_0, or the pool switching tier) needs flash attention; where it cannot work (no flash attention, head size not a multiple of the block) the cache falls back to f16
    if (ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v)) {
        // ERNIE 5.5's MLA layers read their K rows unquantized (build_mla_out asserts it): its cache stays f16 rather than aborting in the graph
        bool fits = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch != LLM_ARCH_ERNIE5_5;
        for (uint32_t il = 0; fits && il < model->hparams.n_layer(); ++il) {
            if ((ggml_is_quantized(params.type_k) && model->hparams.n_embd_head_k(il) % ggml_blck_size(params.type_k) != 0) ||
                (ggml_is_quantized(params.type_v) && model->hparams.n_embd_head_v(il) % ggml_blck_size(params.type_v) != 0)) {
                fits = false;
            }
        }
        if (!fits) {
            LLAMA_LOG_WARN("%s: quantized KV cache (K %s, V %s) needs flash attention and head sizes that fit its blocks: using f16\n",
                __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
            params.type_k = GGML_TYPE_F16;
            params.type_v = GGML_TYPE_F16;
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41 || model->arch == LLM_ARCH_ERNIE5_5) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    {   // fork: an explicit -ctk/-ctv pair the CUDA build compiled no flash-attention kernel for runs attention on the CPU: say so once
        const std::string & fa = llama_fork_fa_quants();
        const std::string pair = std::string(ggml_type_name(params.type_k)) + "-" + ggml_type_name(params.type_v);
        if (!fa.empty() && fa != "all" && pair != "f16-f16" && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED &&
            ("," + fa + ",").find("," + pair + ",") == std::string::npos) {
            LLAMA_LOG_ERROR("CPU FALLBACK: %s: KV cache %s: this build has no CUDA flash-attention kernel for that pair (GGML_CUDA_FA_QUANTS=%s): attention runs on the CPU\n", __func__, pair.c_str(), fa.c_str());
        }
    }
    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM_LOOP ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }
            // fork: Qwen4exp's QSA attention reads the cache directly (no shared scale helpers): unscaled e4m3 only
            if (model->arch == LLM_ARCH_QWEN4EXP && (model->layers[il].k_cache_s || model->layers[il].v_cache_s)) {
                LLAMA_LOG_ERROR("%s: FP8 cache with stored cache scales is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
                return nullptr;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        llama_moe_cache_context_live_fork(ctx, model, true);   // fork: the expert pool keys its stored VRAM need by the other live contexts (a draft)
        { std::lock_guard<std::mutex> lk(g_live_ctx_mtx); g_live_ctx.insert(ctx); }
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    llama_moe_cache_context_live_fork(ctx, nullptr, false);
    { std::lock_guard<std::mutex> lk(g_live_ctx_mtx); g_live_ctx.erase(ctx); }
    llama_moe_cache_graph_forget_fork(ctx);
    { std::lock_guard<std::mutex> lk(g_draft_need_mtx); g_draft_decode_need.erase(ctx); if (g_pool_front_owner == ctx) { g_pool_front.clear(); g_pool_weights.clear(); g_draft_w.clear(); g_pool_front_owner = nullptr; } }   // a new context may get the same address
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

bool llama_uses_kv_rows(const llama_context * ctx) {
    return ctx->uses_kv_rows();
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_thread_autotune(llama_context * ctx, bool on) {
    ctx->set_thread_autotune(on);
}

// fork: the decode thread count measured before the first request, on tokens the caller decodes one at a time (common_threads_at_start_fork). begin: true when
// this context runs it (no card computes, the count was not given by hand); cores: the true cores; read1, bw: GB/s one thread and all of them read from RAM (common/cpu-topo-fork.h); left: 1 while it wants another token, 0 once the count is decided; end: the caller's
// decode failed. --moe thr-at-start=0: the search inside the answers, as.
// shortcut: after end() the search inside the answers goes on with the comparison the start left open, and the CPU backend's kernel picks are never timed (the
// dots); upgrade to a fresh walk and a pick on the count in use if a start ever fails mid-way.
LLAMA_API bool llama_thread_start_begin_fork(llama_context * ctx, int cores, double read1, double bw);
LLAMA_API int  llama_thread_start_left_fork(void);
LLAMA_API void llama_thread_start_end_fork(void);
bool llama_thread_start_begin_fork(llama_context * ctx, int cores, double read1, double bw) {
    if (!thread_start_due(ctx)) { return false; }
    double llama_cpu_row_gbs_fork(const llama_model &, std::string &);
    std::string type;
    const double kernel = llama_cpu_row_gbs_fork(*llama_get_model(ctx), type);
    g_thr_start.cores = cores; g_thr_start.need = thread_need(bw, read1, kernel);
    LLAMA_LOG_WARN("%s: RAM %.1f GB/s, %.1f by one thread, the %s kernel computes %.1f GB/s a thread: %d threads fill the memory (%d cores), the search starts at %d\n", __func__,
                   bw, read1, type.c_str(), kernel, g_thr_start.need, cores, thread_start_counts(g_thr_start.need, cores, llama_cpu_allowed_count_fork())[0]);
    g_thr_start.on = g_thr_start.fresh = true;
    g_thr_start.tokens = 0;
    return true;
}
int llama_thread_start_left_fork(void) { return g_thr_start.on ? 1 : 0; }
void llama_thread_start_end_fork(void) { g_thr_start.on = false; }

void llama_set_batch_thread_autotune(llama_context * ctx, bool on, int32_t n_max) {
    ctx->set_batch_thread_autotune(on, n_max);
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_moe_cache_defer_fork(llama_context * ctx, bool defer) {
    ctx->moe_cache_defer = defer;
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

uint32_t llama_n_spans_max(const llama_context * ctx) {
    return llm_graph_n_spans_max(ctx->get_cparams());
}

float * llama_get_embeddings_pool_span(llama_context * ctx, int32_t span) {
    ctx->synchronize();

    return ctx->get_embeddings_span(span);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

bool llama_set_embeddings_layer_inp_attn(llama_context * ctx, bool value) {
    return ctx->set_embeddings_layer_inp_attn(value);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_embeddings_layer_inp_last(llama_context * ctx, uint32_t n) {
    ctx->set_embeddings_layer_inp_last(n);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

bool llama_set_mtp_dsa_index_share(llama_context * ctx, bool enabled) {
    return ctx != nullptr && ctx->set_mtp_dsa_index_share(enabled);
}

bool llama_set_mtp_dsa_selection(llama_context * ctx, const int32_t * data, size_t size) {
    return ctx != nullptr && ctx->set_mtp_dsa_selection(data, size);
}

const int32_t * llama_get_mtp_dsa_selection(llama_context * ctx, size_t * size) {
    if (ctx == nullptr) {
        if (size != nullptr) {
            *size = 0;
        }
        return nullptr;
    }
    ctx->synchronize();
    return ctx->get_mtp_dsa_selection(size);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

// fork: a host allocation that fails inside a call (std::bad_alloc: on Windows the commit limit, RAM + page file) ends this call with an error, not the process
// ("uncaught exception: bad allocation" at the warmup decode, Inkling 2 Mini on the 8 GB laptop with the page file unable to grow); the commit numbers say why
template <typename B> static int decode_guarded(llama_context * ctx, const B & batch) {
    struct depth_guard {
        explicit depth_guard(const llama_context * c) { if (g_decode_depth < 8) { g_decode_ctx[g_decode_depth] = c; } ++g_decode_depth; }
        ~depth_guard() { --g_decode_depth; if (g_decode_depth < 8) { g_decode_ctx[g_decode_depth] = nullptr; } }
    } dg(ctx);
    try {
        return ctx->decode(batch);
    } catch (const std::bad_alloc &) {
#if defined(_WIN32)
        size_t phys = 0, commit = 0;
        host_room_fork(&phys, &commit);
        LLAMA_LOG_ERROR("%s: a host allocation failed: %.2f GiB of commit left, %.2f GiB of RAM free, %.2f GiB under the job's limit (-1: none): the call fails, the server goes on\n",
                __func__, commit / 1073741824.0, phys / 1073741824.0, host_job_room_fork() == SIZE_MAX ? -1.0 : host_job_room_fork() / 1073741824.0);
#else
        LLAMA_LOG_ERROR("%s: a host allocation failed: the call fails, the server goes on\n", __func__);
#endif
        return -3;
    }
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int64_t t_us = ggml_time_us();
    const bool nested = g_decode_depth > 0;   // a draft's call inside the target's: the call reports belong to the target's call
    int ret = decode_guarded(ctx, batch);
    for (int t = 0; ret == 1 && t < 8 && g_oom_retry.exchange(0); ++t) { ret = decode_guarded(ctx, batch); }   // fork: taken back after a CUDA out-of-memory (g_oom_tc)
    if (ret == 0 && !nested) {
        const double ms = (ggml_time_us() - t_us) / 1000.0;
        if (batch.n_tokens == 1) { llama_moe_token_time_fork(ms); } else { llama_moe_prompt_done_fork((uint32_t) batch.n_tokens, ms); }
        llama_moe_cache_vram_watch_fork(batch.n_tokens > 1);
    }
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

static void llama_log_tuning(const char * fn, const llama_context * ctx);

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);
    llama_moe_cache_kv_tail_report_fork("end of run");   // --moe kv-tail=1: KV cells and the expert cache per card (-lv 3)

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    {   // the host hazard map (bug-log 29 class): host reads and writes that waited for an async copy still in flight over their bytes
        int64_t ht[2]; ggml_backend_host_touch_stats_fork(ht, 0);
        LLAMA_LOG_INFO("%s: host touches that waited for a copy in flight = %lld (%.2f ms), at most %lld copies in the map\n", __func__, (long long) ht[0], ht[1] / 1e3,
                (long long) ggml_backend_host_map_peak_fork());
    }
    llama_log_tuning(__func__, ctx);
}

bool llama_context::kv_grow(uint32_t n_ctx_seq, bool host) {
    const char * kt = llama_moe_get_opt("kv-tail");
    if (!memory || cparams.moe_cache || (kt && atoi(kt) != 0)) { return false; }   // the pool or the arena grows the KV itself
    const uint32_t n_old = cparams.n_ctx, s_old = cparams.n_ctx_seq;
    const bool     kqv_old = cparams.offload_kqv;
    const uint32_t streams = std::max<uint32_t>(1, n_old / s_old);   // 1 with a unified KV
    auto build = [&](uint32_t n_ctx, uint32_t n_seq, bool kqv) {
        synchronize();
        gf_res_prev_active = nullptr;   // graphs over the old KV
        for (auto & res : gf_res_prev) { if (res) { res->reset(); } }
        gf_res_reserve->reset();
        memory.reset();   // first: the card may not hold both
        cparams.n_ctx = n_ctx; cparams.n_ctx_seq = n_seq; cparams.offload_kqv = kqv;
        params_mem.mem_other = llama_get_memory(cparams.ctx_other);
        memory.reset(model.create_memory(params_mem, cparams));
        sched_need_reserve = true;
        sched_reserve();
    };
    if (split_by_pass_on()) { MATRIX_SPLIT_CTX(ms); matrix_split_drop_kv_fork(ms); }   // the KV is made again: its parts too
    const int64_t t0 = ggml_time_us();
    // the text in the KV moves along (a chat's history, an answer that is running): saved to host memory, read back into the new KV
    synchronize();
    std::vector<std::vector<uint8_t>> kept(cparams.n_seq_max);
    size_t kept_b = 0;
    for (size_t s = 0; s < kept.size(); ++s) {
        kept[s].resize(state_seq_get_size((llama_seq_id) s, 0));
        if (state_seq_get_data((llama_seq_id) s, kept[s].data(), kept[s].size(), 0) != kept[s].size()) {
            LLAMA_LOG_WARN("%s: the KV of sequence %zu could not be saved: the context stays at %u tokens\n", __func__, s, s_old);
            return false;
        }
        kept_b += kept[s].size();
    }
    auto put_back = [&]() {
        for (size_t s = 0; s < kept.size(); ++s) {
            if (state_seq_set_data((llama_seq_id) s, kept[s].data(), kept[s].size(), 0) == 0) { return false; }
        }
        return true;
    };
    try {
        build(n_ctx_seq * streams, n_ctx_seq, kqv_old && !host);
        if (!put_back()) { throw std::runtime_error("the saved KV did not load"); }
        for (const llama_device & ld : model.devices) {   // Windows grants more than the card has and pages it to RAM: a card left (almost) full counts as no room
            ggml_backend_dev_t d = ld.dev;
            size_t f = 0, t = 0;
            ggml_backend_dev_memory(d, &f, &t);
            if (!host && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && f < (128u << 20)) { throw std::runtime_error(format("%.0f MiB left on %s", f / 1048576.0, ggml_backend_dev_name(d))); }
        }
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: no room for a context of %u tokens with the KV %s (%s): back to %u\n", __func__, n_ctx_seq, host ? "in RAM" : "on the cards", e.what(), s_old);
        build(n_old, s_old, kqv_old);
        GGML_ASSERT(put_back() && "the KV saved before a context growth does not load into the old size");
        return false;
    }
    LLAMA_LOG_WARN("%s: DECISION ctx_grow: context %u -> %u tokens per sequence, KV of the card's layers %s, %.1f MiB of text kept, %.1f ms\n", __func__, s_old, n_ctx_seq,
            cparams.offload_kqv ? "on the card" : "in RAM (slower: the attention runs on the CPU)", kept_b / 1048576.0, (ggml_time_us() - t0) / 1e3);
    return true;
}

bool llama_kv_grow(struct llama_context * ctx, uint32_t n_ctx_seq, bool host) {
    return ctx->kv_grow(n_ctx_seq, host);
}

int32_t llama_kv_fit_select(struct llama_context * ctx, uint32_t n_tokens, int32_t min_tier, char * note, size_t note_size) {
    return ctx->kv_fit_select(n_tokens, min_tier, note, note_size);
}

void llama_get_tuning_info(const llama_context * ctx, llama_tuning_info * info) {
    *info = {};
    info->margin = info->gate = info->wait = info->big = info->predict = info->self_tune = -1;
    info->moe_slots_min = info->moe_slots_max = info->moe_layers = -1;
    info->moe_active = llama_moe_cache_get_info_fork(info);
    info->kvt_ctx_train = ctx->get_model().hparams.n_ctx_train;
    info->n_threads       = (int32_t) ctx->get_cparams().n_threads;
    info->n_threads_batch = (int32_t) ctx->get_cparams().n_threads_batch;
    info->n_batch         = (int32_t) ctx->n_batch();
    info->n_ubatch        = (int32_t) ctx->n_ubatch();
}

static void llama_log_tuning(const char * fn, const llama_context * ctx) {
    llama_tuning_info t;
    llama_get_tuning_info(ctx, &t);
    if (t.moe_active) {
        const uint64_t n = t.moe_hits + t.moe_misses;
        LLAMA_LOG_INFO("%s:    moe cache = on, hit %.1f%% (%llu/%llu experts), %d layers, %d..%d slots/layer, %llu uploads\n", fn,
                n ? 100.0*t.moe_hits/n : 0.0, (unsigned long long) t.moe_hits, (unsigned long long) n, t.moe_layers, t.moe_slots_min,
                t.moe_slots_max, (unsigned long long) t.moe_uploads);
        LLAMA_LOG_INFO("%s:    tuned     = margin %d, gate %d, wait %d, big %d, predict %d, self-tune %s\n", fn, t.margin, t.gate, t.wait, t.big,
                t.predict, t.self_tune ? "on" : "off");
    } else {
        LLAMA_LOG_INFO("%s:    moe cache = off\n", fn);
    }
    LLAMA_LOG_INFO("%s:    threads   = %d decode / %d batch, batch %d, ubatch %d\n", fn, t.n_threads, t.n_threads_batch, t.n_batch, t.n_ubatch);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: {
            // the server's decode path: per-token and per-prompt-call times for GET /moe/stats
            const int64_t t_us = ggml_time_us();
            // debug (bug 153, draft crash): LLAMA_PROC_DBG=1 log each call, 2 + sync the draft context after it, 3 + sync the target
            // context around it, 4 + sync before it too. Staged so the level that hides the crash names the racing step.
            static const int dbg = getenv("LLAMA_PROC_DBG") ? atoi(getenv("LLAMA_PROC_DBG")) : 0;
            llama_context * other = ctx->get_cparams().ctx_other;
            if (dbg >= 4) { llama_synchronize(ctx); }
            if (dbg >= 3 && other) { llama_synchronize(other); }
            if (dbg >= 1) { LLAMA_LOG_WARN("procdbg: %s decode begin\n", other ? "draft" : "target"); }
            const bool nested = g_decode_depth > 0;   // a draft's call inside the target's: the call reports belong to the target's call
            int ret = decode_guarded(ctx, *batch);
            if (dbg >= 2 && other) { llama_synchronize(ctx); }
            if (dbg >= 3 && other) { llama_synchronize(other); }
            if (dbg >= 1) { LLAMA_LOG_WARN("procdbg: %s decode end ret %d n %d\n", other ? "draft" : "target", ret, (int) g_decode_n_tokens); }
            for (int t = 0; ret == 1 && t < 8 && g_oom_retry.exchange(0); ++t) { ret = decode_guarded(ctx, *batch); }   // fork: taken back after a CUDA out-of-memory (g_oom_tc)
            if (ret == 0 && !nested) {
                const int32_t n = (int32_t) g_decode_n_tokens;
                const double ms = (ggml_time_us() - t_us) / 1000.0;
                if (g_decode_pass) { llama_moe_prompt_done_fork((uint32_t) n, ms); } else if (n == 1) { llama_moe_token_time_fork(ms); }   // a decode call of a few tokens is neither
                llama_moe_cache_vram_watch_fork(g_decode_pass);
            }
            return ret;
        }
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_info(dev);
}

size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_size(dev);
}

bool llama_get_compute_shareable(const struct llama_context * ctx) {
    return ctx->sched_shareable();
}

bool llama_dfly_draft(llama_context * ctx, std::vector<llama_dfly_request> & requests, int32_t n_draft) {
    return ctx && ctx->dfly_draft(requests, n_draft);
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

// fork: true when the context's KV is its ctx_other's (Gemma4Assistant reuses the target's cache layers, llama_model::create_memory). ctx_other also
// lends a draft the target's token embeddings and head (qwen4exp and glm5-next MTP files without them); such a draft keeps a KV of its own
LLAMA_API bool llama_kv_shared_fork(const llama_context * ctx) {
    return ctx->get_cparams().ctx_other != nullptr && ctx->get_model().arch == LLM_ARCH_GEMMA4_ASSISTANT;
}

// fork: the h_nextn device rows keep the last n_rows of each call (an MTP draft that keeps that many prompt rows); 0: every row (n_batch). Allocated again
// at the new size when the rows are on; returns the first row the caller owns (row base + s for seq s), or -1 when the rows are not on the device.
int64_t llama_set_embeddings_nextn_tail_fork(llama_context * ctx, int32_t n_rows) {
    h_nextn_tail_state_fork().R = std::max<int32_t>(0, n_rows);
    if (!ctx->set_embeddings_nextn_dev(true)) { return -1; }
    return h_nextn_tail_base((int64_t) llama_n_batch(ctx), h_nextn_tail_state_fork().R);
}
