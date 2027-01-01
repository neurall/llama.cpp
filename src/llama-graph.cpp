#include "llama-liveopt-fork.h"
#include "ggml-fork-api.h"   // fork: GGML_FORK_API
#include "llama-graph.h"
#include "llama-fork.h"   // fork API
#include "ggml-fork.h"   // fork API

#include <atomic>
// fork: token pieces (build_moe_ffn) only when they cut the pass count: llama_context::sched_reserve's micro-batch probe turns them off when the largest pass
// fits without them (Qwen3.6, 24 GB: the 13.7k prompt is one pass either way, and its pieces cost 13% of the prompt, 7313/7715 against 8972 i/s)
std::atomic<bool> g_cs_pieces_rt_fork{true};
void llama_graph_cs_pieces_set_fork(bool on) { g_cs_pieces_rt_fork.store(on); }
// layer-major prompt (fork/docs/layer-major-prompt.md): the layers [lo, hi) the next graph builds (hi < 0: to the last); a model builder that supports a window
// reads it (OLMoE), the decode loop sets it per group. The key tells process_ubatch a graph of another window is no reuse.
static std::atomic<int> g_lm_win_lo_fork{0}, g_lm_win_hi_fork{-1};
void llama_lm_window_set_fork(int lo, int hi) { g_lm_win_lo_fork.store(lo); g_lm_win_hi_fork.store(hi); }
void llama_lm_window_fork(int n_layer, int & lo, int & hi) {
    lo = std::max(0, std::min(g_lm_win_lo_fork.load(), n_layer));
    const int h = g_lm_win_hi_fork.load();
    hi = h < 0 ? n_layer : std::max(lo, std::min(h, n_layer));
}
// the half of a layer-major window's layer the next graph builds (--moe lm-experts=1): 0 the whole layers, 1 the attention half (to the attention's hc
// combine), 2 the FFN half (the FFN's hc mix, the experts over a super-chunk of the call's tokens, the combine); a builder without it builds whole layers
static std::atomic<int> g_lm_phase_fork{0};
void llama_lm_phase_set_fork(int ph) { g_lm_phase_fork.store(ph); }
int llama_lm_phase_fork() { return g_lm_phase_fork.load(); }
// --moe lm-split=1 (research): a layer-major FFN half splits its tokens over the cards (the model's builder decides whether it can, ds_plan)
// --moe lm-split: 0 off (default until measured), 1 every layer, auto: the walk picks per layer by measured layer times (lm_next_pick, llama-context.cpp)
static std::atomic<int> g_lm_split_now{-1};   // the walk's pick for the layer whose FFN half is built now; -1: none (the option decides)
int llama_lm_split_opt_fork() {   // 0 off, 1 forced, 2 auto
    const char * e = llama_moe_get_opt("lm-split");   // per call: /moe-opts may switch it between requests
    return !e ? 0 : strcmp(e, "auto") == 0 ? 2 : atoi(e) != 0 ? 1 : 0;
}
void llama_lm_split_now_fork(int on) { g_lm_split_now = on; }
bool llama_lm_split_fork() {
    const int o = llama_lm_split_opt_fork();
    if (o == 2) { return g_lm_split_now.load() == 1; }
    return o == 1;
}
int llama_lm_window_key_fork() { return g_lm_win_lo_fork.load() * 65536 + (g_lm_win_hi_fork.load() & 0xffff) + (g_lm_phase_fork.load() << 24); }
#include "llama-router-fork.h"   // llm_router_weights_fork: the router behind a selection the model computed itself
#include "llama-nextnrows-fork.h"
#include "llama-draftexp-fork.h"
#include "llama-passplan-fork.h"
#include "llama-kvpad-fork.h"      // llama_kv_block_cells_fork: the cells a block of queries reads
#include "llama-opoffload-fork.h"  // attn_on_kv_card_fork: where a layer's attention runs
#include "llama-splitplan-fork.h"

#include <typeinfo>

#include "llama-moecache-fork.h"
#include "llama-nextlayer-pred-fork.h"
#include "llama-dsplit-fork.h"

#include "llama-impl.h"
#include "llama-moestate-fork.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "../ggml/src/ggml-op-slots-fork.h"   // the op_params slots the fork gives a meaning of its own
#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-sampler.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"

#include <cassert>
#include <algorithm>
#include <cmath>
#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>

int  llama_moe_cache_pp_chain_fork(const llama_moe_cache_layer_fork * pub, int64_t n_tokens, int64_t n_used, int il);   // src/llama-moecache-fork.cpp: the prompt chain
const llama_moe_cache_layer_fork * llama_moe_cache_cs_shadow_fork(const llama_moe_cache_layer_fork * pub, ggml_backend_dev_t dev, int64_t n, int chunk, int il);   // il: the graph's slot
int llama_moe_cache_cs_chunks_fork();                                             // --moe cs-chunks: a layer's experts in that many parts per card
int llama_moe_cache_cs_shadow_ix_fork(const llama_moe_cache_layer_fork * part);   // a part's shadow index, -1: the layer itself   // the same: --moe staging=0 expert split
void llama_moe_cache_cs_range_fork(const llama_moe_cache_layer_fork * part, int32_t lo, int32_t hi);
bool llama_moe_cache_lm_split_hold_fork();   // fork: layer-major walk holds one entry per card under an expert split (llama-moecache-fork.cpp)
bool llama_moe_cache_cs_mix_call_fork();                                                    // --moe staging=0: the planner gave this call the prompt mix
ggml_backend_dev_t llama_moe_cache_cs_mix_dev_fork(const llama_moe_cache_layer_fork * pub);   // the mix's fastest link card for a layer behind a slower one, else null
void llama_moe_cache_cs_mix_fork(const llama_moe_cache_layer_fork * part, int role);        // 1: the mix's home part, 2: its shadow on the fastest link's card
ggml_backend_dev_t llama_moe_cache_cs_expert_dev_fork(const llama_moe_cache_layer_fork * pub, ggml_backend_dev_t expert);   // staging=0: the card that computes a pass's experts as staged did, null = the layer's own
void llama_moe_cache_cs_drop_fork(const llama_moe_cache_layer_fork * pub);                 // the layer's own ring entry leaves the order (its experts run on another card)
void llama_moe_cache_pp_upload_fork(const llama_moe_cache_layer_fork * pub, const ggml_tensor * ids, int il);   // il: the graph's slot (a looped layer's later run is not pub->il)
bool llama_moe_cache_cs_pred_fork();   // the stream into the blocks takes the k arm this call: the graph carries the rankings (cs_sel, cs_layer)
void llama_moe_cache_pp_pred_fork(const llama_moe_cache_layer_fork * pub, const ggml_tensor * ids, const ggml_tensor * pred);
void llama_moe_cache_link_backends_fork(ggml_backend_sched_t sched);
ggml_backend_dev_t llama_moe_cache_pp_mix_fork(const llama_moe_cache_layer_fork * pub);
extern "C" { GGML_API double ggml_backend_pred_get_fork(); }   // ggml-backend.cpp: predicted staging of this pass   // the prompt mix: the card whose ring takes this layer's misses, null = no mix
#include <string>
#include <unordered_set>
#include <map>
#include <mutex>
#include <tuple>
bool llama_gate_up_split_fork(const ggml_tensor * gu, ggml_tensor ** g, ggml_tensor ** u);   // fork, src/llama-moecache-fork.cpp (no header edit): the halves of a split fused gate_up
#include "llama-moe-scale-fork.h"

int32_t llama_dsplit_sparse_min_pass_fork(int64_t n_kv, int64_t n_q);   // llama-dsplit-fork.cpp: the same for one prompt pass, priced at the cells its queries see
int32_t llama_dsplit_sparse_min_fork();   // llama-dsplit-fork.cpp: the measured K/V length from which the sparse attention gather runs (0: backend rule)
int64_t llama_dsplit_att_block_layer_fork(const llama_model & model, int il);   // the same for a layer: 0 in RAM
int64_t llama_dsplit_att_block_fork();    // llama-dsplit-fork.cpp: queries per block of a sliding-window layer that attends in blocks (0: none)

// fork (llama-dsplit-fork.cpp): the cards of a dense split pass and their shares, declared here so that no shared header changes
void   llama_dsplit_cards_fork(std::vector<ggml_backend_dev_t> & out);   // the cards that take a range, the expert card last (empty: no split)
std::vector<size_t> llama_dsplit_attn_order_fork(const std::vector<ggml_backend_dev_t> & range_devs, const ggml_tensor * cache);   // ranges' attention order: the cache's card last

// fork: the index in ds_r of the expert card's range (the card that computes the experts: the last of llama_dsplit_cards_fork). Where it sits in token order
// is ds_plan's choice (first), so the builders ask here instead of assuming a position. The expert card always has a range.
size_t llama_ds_xr_fork(const std::vector<llm_graph_context::ds_range_fork> & r) {
    std::vector<ggml_backend_dev_t> cards;
    llama_dsplit_cards_fork(cards);
    for (size_t i = 0; i < r.size() && !cards.empty(); ++i) {
        if (r[i].dev == cards.back()) { return i; }
    }
    return r.empty() ? 0 : r.size() - 1;
}
std::vector<double> llama_dsplit_bal_shares_fork(int64_t n_tokens, const std::vector<ggml_backend_dev_t> & dev);   // their token shares (the live balance)
uint32_t llama_dsplit_card_lim_fork();   // the card limit of the decode call in progress: the most tokens one card's range takes (0: not known)
void   llama_dsplit_note_ranges_fork(const std::vector<ggml_backend_dev_t> & dev, const std::vector<int64_t> & tok);   // the ranges a graph was built with
double llama_dsplit_card_f_fork(int il, int64_t n_tokens, ggml_backend_dev_t dev);   // a card's share of a layer's experts (-1: the controller decides)
int    llama_dsplit_hop_mode_range_fork();   // the dense split's hand-off precision (llama-dsplit-fork.cpp)
int    llama_dsplit_hop_mode_fork();

// ---- fork: share controller of the multi-GPU prompt split ---------------------------------------------------------------------------------------------------
// The routed experts of a layer are split over the cards in contiguous id ranges (see build_moe_ffn). How many experts each card holds decides who waits for
// whom: the layer's owner (the card with the dense weights) adds the partial sums, so it waits when a helper's sum arrives after its own chain has ended, and
// the helper idles when it arrives before. No formula gets this right for every model, card and link: the balance depends on each card's compute, the bytes
// of the layer's expert tensors (they differ between layers: mixed quantisations), the hop of the hidden state over the helper's link, the power caps.
// So it is measured and tuned, per layer, as the user specified:
//   start   a card that is not on the fastest link starts with its upload-balanced share (its upload rate over the sum of all rates: every link finishes
//           the layer's uploads together), the cards on the fastest link share the rest. No fitted constants: the best share depends on the prompt
//           length AND on the model (expert bytes per layer, quantisation, dense-to-expert ratio) and the cards; the bisection below finds it per layer and
//           per pass size, and a size never seen starts from the nearest tuned size.
//   tune    after every prompt pass the scheduler reports, per layer and card, when the card's expert chain started and ended and when a helper's partial
//           sum had left it (time stamps in stream order, ggml_sched_chain_stat). delta = t_out(helper) - t_end(owner): positive, the owner waited, the
//           helper gets fewer experts; negative, the helper waited and gets more. One expert moved changes the gap by tau = the owner's time per expert
//           + the helper's time per expert, so the move that closes the gap is delta / tau experts: 75% of it is taken (--moe split-gain; the times per
//           expert include waits that do not scale with the count), at most `step` experts, never less than one. One pass's gap is good to about a
//           millisecond, which is several experts, so what is acted on is the mean of the last three estimates of the balance point (count - delta /
//           tau, --moe split-window), and nothing moves while that smoothed gap is inside half of tau or 1% of the layer time. `step` starts at 25% of the experts (--moe split-step) and is halved every time the wait changes sides, so a wrong
//           estimate still closes like a bisection. The move is taken from the count the measurement was made with: a measurement that arrives a pass
//           late cannot add up twice. (The first version moved a fixed 5% per pass whatever the gap: four passes to switch a helper off, each of them
//           with the wrong shares.)
//   apply   a pass asks for new counts before its graph is reused (llama_split_ctl_poll_fork, from llama_context::process_ubatch): the graph is rebuilt
//           only when a count changed, a pass with unchanged counts reuses the graph of the pass before. (Read while a graph was being built, as before,
//           new counts reached a pass only when something else forced a rebuild, and the same measurement was applied again on every reuse.)
//   settle  a pass size is settled when its measured layer time stays within 1.5% (--moe split-settle) for two measurements in a row, or after 8
//           measurements (--moe split-passes) whatever they say: the counts of the fastest measurement are taken and kept for the rest of the run (the
//           prompt length is what it is, the answer has been found). (Judged by the counts instead, a size never settled: timing jitter of a
//           millisecond moves a few experts in most layers on every pass, while the layer time has long stopped changing.)
//   cost    Qwen3.8-Flash-Next, 5.5k tokens, ten passes of the same prompt, prompt tokens/s: 1219, 1264, 1257, 1264, 1300, 1303, 1300 ... with the
//           tuning, 1222, 1260, 1264, 1284, 1280, 1279 ... with the start shares, 906 on one card. A rebuild costs 7 ms of a 4.2 s pass and no pass was
//           slower than with the start shares: the tuning is free, so nothing is stored between runs (a stored answer would have to be keyed by the
//           model, the cards and their slots, and would go stale with any of them). Every run measures and stops when it has settled.
//           --moe split-auto=0: no tuning, the start shares for the whole run.
//   skip    a helper whose count falls under one expert, or whose experts save the owner less time than the owner spends on the two copies with it, holds
//           nothing in that layer: no chain, no hop, no upload there (the go / no-go, per layer, measured). It is tried again 32 measured passes later.
//   length  the counts are kept per pass size (one bucket per power of two of the tokens in the pass): hops and compute grow with the tokens, the expert bytes
//           do not, so the balance moves with the prompt length. A size never seen starts from the nearest tuned size of the same layer and card.
//   link    a helper cannot hold more experts than its link uploads in one layer: (layer period - its hops) x upload rate / bytes per expert, with 15%
//           spare. The period is measured (the owner's chain start of two consecutive layers, minus what the owner waited). Short passes are bound by
//           this, not by compute: GLM-5.3-Flash at 2k tokens has a 108 ms layer and 8.3 MB per expert, a x4 link moves 23% of the experts in that time;
//           seeded with 35% the owner waited 70 ms per layer for the helper's uploads (316 prompt tokens per second against 406 on one card).
// Any number of cards; nothing refers to a slot width or to "two cards". Without the stamps (a backend that has no host function in stream order) the start
// values stay. --moe split-slow-share=F fixes the shares by hand (tests).
extern "C" {
    struct ggml_sched_chain_stat {      // must match ggml-backend.cpp
        int            layer;
        ggml_backend_t backend;
        int            lo, hi;
        int64_t        t_start, t_end, t_out;
        int64_t        n_tokens;
    };
    GGML_API int ggml_backend_sched_chain_stats(struct ggml_sched_chain_stat * out, int cap, long * gen);
}
namespace {

struct llama_split_ctl {
    std::mutex mu;
    long gen_seen  = 0;
    long n_updates = 0;
    typedef std::tuple<int, int, ggml_backend_dev_t> key_t;   // pass-size bucket, layer, helper card
    std::map<key_t, double> held;     // experts the helper holds (a fraction is kept, the graph rounds)
    std::map<key_t, double> step;     // the next step of this layer and card, in experts
    std::map<key_t, int>    dir;      // direction of the last step: the step is halved when the direction turns
    std::map<key_t, long>   off_at;   // skipped since this update
    std::map<int, double>   bytes_expert;   // per layer: bytes of one expert over the three expert tensors
    std::map<int, double>   ms_tok;         // per pass-size bucket: measured layer period per token (us), to cap a start value by the link
    std::map<int, int>      calm;           // per pass-size bucket: measurements in a row whose layer time stayed within the tolerance
    std::map<int, int>      n_meas;         // per pass-size bucket: measurements read
    std::map<int, double>   period;         // per pass-size bucket: the layer time of the last measurement (us)
    std::map<int, double>   best_period;    // per pass-size bucket: the shortest layer time measured so far
    std::map<key_t, double> used;           // the counts the last graph was built with (what a measurement belongs to)
    std::map<key_t, double> best;           // the counts of the measurement with the shortest layer time
    std::map<key_t, std::vector<double>> est;   // the last few estimates of the balance point (count - gap / time per expert)
    std::map<int, bool>     frozen;         // per pass-size bucket: settled, the counts stay for the rest of the run
    long                    n_rebuilds = 0; // measurements that changed a count (each one rebuilds the graph of the next pass)
};
llama_split_ctl g_split_ctl;

int split_bucket(int64_t n_tokens) {
    int b = 0;
    while (((int64_t) 64 << b) < n_tokens && b < 16) { ++b; }
    return b;
}

double split_opt(const char * key, double def) {
    const char * e = llama_moe_get_opt(key);
    return e ? atof(e) : def;
}

// a finished measurement is read once and every layer's helper counts are moved; true when a count changed (the next graph of that size is rebuilt)
bool split_ctl_update(int64_t n_expert, int64_t n_embd) {
    llama_split_ctl & c = g_split_ctl;
    long gen = 0;
    ggml_backend_sched_chain_stats(nullptr, 0, &gen);
    if (gen == c.gen_seen) { return false; }
    static std::vector<ggml_sched_chain_stat> st(2048);
    const int n = ggml_backend_sched_chain_stats(st.data(), (int) st.size(), &gen);
    c.gen_seen = gen;
    if (n <= 0) { return false; }
    c.n_updates++;
    static const double step0 = split_opt("split-step", 0.25);
    static const double gain  = split_opt("split-gain", 0.75);
    std::map<int, int> big_moves, seen;   // per pass-size bucket of this measurement: layers moved by more than one expert, layers measured
    std::map<int, std::vector<const ggml_sched_chain_stat *>> by_layer;
    for (int i = 0; i < n; ++i) { by_layer[st[i].layer].push_back(&st[i]); }
    double sum_wait = 0, sum_early = 0, sum_share = 0, sum_period = 0;
    int n_h = 0, n_moved = 0, n_off = 0, n_capped = 0, n_period = 0;
    int64_t tokens = 0;
    // the reference chain's start per layer (the owner's: the chain without a hand-off; in range mode the card holding the most experts): two
    // consecutive layers give the layer period
    std::map<int, int64_t> o_start;
    for (const auto & kv : by_layer) {
        const ggml_sched_chain_stat * ref = nullptr;
        for (const auto * e : kv.second) { if (e->t_out == 0) { ref = e; } }
        if (!ref) { for (const auto * e : kv.second) { if (!ref || (e->hi - e->lo) > (ref->hi - ref->lo)) { ref = e; } } }
        if (ref && ref->t_start != 0) { o_start[kv.first] = ref->t_start; }
    }
    for (const auto & kv : by_layer) {
        const ggml_sched_chain_stat * o = nullptr;
        int n_owner = 0;
        for (const auto * e : kv.second) { if (e->t_out == 0) { o = e; ++n_owner; } }
        // dense split (range mode): every card hands its partial results on (no chain without t_out); the reference is the card holding the most experts
        // and the balance is between the chain ENDS: both cards' partial results are needed by both ranges
        const bool range_mode = n_owner == 0;
        if (range_mode) {
            for (const auto * e : kv.second) { if (!o || (e->hi - e->lo) > (o->hi - o->lo)) { o = e; } }
            n_owner = o ? 1 : 0;
        }
        if (n_owner != 1 || o->t_start == 0 || o->t_end <= o->t_start || o->hi <= o->lo) {
            static int dbg = 0;
            if (dbg++ < 8 && getenv("LLAMA_SPLIT_CTL_DEBUG")) {
                LLAMA_LOG_WARN("prefill split: layer %d not measured: %zu chains, owners %d, t_start %lld, t_end %lld, range %d-%d\n", kv.first, kv.second.size(), n_owner,
                        o ? (long long) o->t_start : -1LL, o ? (long long) o->t_end : -1LL, o ? o->lo : -1, o ? o->hi : -1);
            }
            continue;
        }
        tokens = o->n_tokens;
        double period = 0.0;   // us
        {
            auto nx = o_start.find(kv.first + 1), pv = o_start.find(kv.first - 1);
            if (nx != o_start.end() && nx->second > o->t_start)      { period = (double) (nx->second - o->t_start); }
            else if (pv != o_start.end() && o->t_start > pv->second) { period = (double) (o->t_start - pv->second); }
        }
        const double per_o = (double) (o->t_end - o->t_start) / (double) (o->hi - o->lo);
        const double gbs_o = llama_moe_cache_link_gbs_fork(ggml_backend_get_device(o->backend));
        const double hop_o = gbs_o > 0 ? 2.0 * (double) o->n_tokens * (double) n_embd * 4.0 / (gbs_o * 1e3) : 0.0;   // us: the owner's halves of the two copies
        for (const auto * h : kv.second) {
            if (h == o || h->t_start == 0 || h->t_end <= h->t_start || h->hi <= h->lo) { continue; }
            const int bk_h = split_bucket(h->n_tokens);
            if (c.frozen[bk_h]) { continue; }   // settled: nothing moves for this pass size
            // dense split with a plan: the planner's counts stay. Equal expert-chain durations are not the shortest layer there: on Qwen3.8-Flash-Next the
            // experts are 17 of 41 ms, and the balance of the chains left 21% of them on the x4 card, link-bound (48.7 ms per layer against 42 with none).
            if (range_mode && llama_dsplit_card_f_fork(kv.first, h->n_tokens, ggml_backend_get_device(h->backend)) >= 0.0) { continue; }
            const llama_split_ctl::key_t key(bk_h, kv.first, ggml_backend_get_device(h->backend));
            auto it = c.held.find(key);
            if (it == c.held.end()) {
                static int dbg2 = 0;
                if (dbg2++ < 8 && getenv("LLAMA_SPLIT_CTL_DEBUG")) {
                    LLAMA_LOG_WARN("prefill split: layer %d helper %s has no count for bucket %d (tokens %lld)\n", kv.first, ggml_backend_name(h->backend),
                            split_bucket(h->n_tokens), (long long) h->n_tokens);
                }
                continue;
            }
            const double n_meas = (double) (h->hi - h->lo);
            const double per_h  = (double) (h->t_end - h->t_start) / n_meas;
            const double tau    = per_o + per_h;
            // range mode: the chains start at different times (each waits for the other card's ranges), so their DURATIONS are compared: a card whose
            // chain takes longer (its upload or its compute) holds too many experts. (Compared by their ends, the x4 card looked early because the x16's
            // chain waited for the x4's tokens, and its share ran away to more than half.)
            const double delta  = range_mode ? (double) ((h->t_end - h->t_start) - (o->t_end - o->t_start)) : (double) (h->t_out - o->t_end);
            // Every measurement, at whatever count it was made, says where the balance lies: count - delta / tau. The mean of the last few of these
            // estimates (--moe split-window, 3) takes the timing jitter out before anything moves: one pass's gap is good to a millisecond or so, which
            // is several experts.
            double move = 0.0;
            {
                static const size_t window = (size_t) std::max(1.0, split_opt("split-window", 3));
                auto & est = c.est[key];
                est.push_back(std::max(0.0, std::min((double) n_expert - 1.0, n_meas - delta / std::max(1e-9, tau))));
                if (est.size() > window) { est.erase(est.begin()); }
                const double target = std::accumulate(est.begin(), est.end(), 0.0) / (double) est.size();
                const double gap    = (n_meas - target) * tau;   // the smoothed gap, us: positive, the helper holds too many
                if (std::fabs(gap) >= std::max(0.5 * tau, 0.01 * period)) {   // period 0 (not measured): half of tau alone
                    auto sit = c.step.find(key);
                    if (sit == c.step.end()) { sit = c.step.emplace(key, step0 * (double) n_expert).first; }
                    const int d = gap > 0 ? 1 : -1;
                    int & last = c.dir[key];
                    if (last != 0 && last != d) { sit->second *= 0.5; }   // the gap changed sides: the target lies inside the last step
                    last = d;
                    move = d * std::max(1.0, std::min(sit->second, gain * std::fabs(n_meas - target)));   // towards the smoothed balance, at most the step
                }
            }
            double v = std::max(0.0, std::min((double) n_expert - 1.0, n_meas - move));
            // the link cap: what this card's link uploads in one layer period (without what the owner waited), less its two hops, 15% spare
            const double gbs_h = llama_moe_cache_link_gbs_fork(ggml_backend_get_device(h->backend));
            auto be = c.bytes_expert.find(kv.first);
            if (period > 0 && gbs_h > 0 && be != c.bytes_expert.end() && be->second > 0) {
                const double p_eff = std::max(0.0, period - std::max(0.0, delta));
                const double hop_h = 2.0 * (double) h->n_tokens * (double) n_embd * 2.0 / (gbs_h * 1e3);   // us, f16 both ways
                const double cap_n = 0.85 * std::max(0.0, p_eff - hop_h) * gbs_h * 1e3 / be->second;
                if (v > cap_n) { v = cap_n; ++n_capped; }
                sum_period += p_eff; ++n_period;
            }
            if (v < 1.0 || v * per_o < hop_o) { v = 0.0; c.off_at[key] = c.n_updates; ++n_off; }
            if (llround(v) != llround(n_meas)) { ++n_moved; }
            if (std::llabs(llround(v) - llround(n_meas)) > 1) { big_moves[bk_h]++; }
            seen[bk_h]++;
            it->second = v;
            (delta > 0 ? sum_wait : sum_early) += std::fabs(delta);
            sum_share += v / (double) n_expert;
            ++n_h;
        }
    }
    if (n_period > 0 && tokens > 0) { c.ms_tok[split_bucket(tokens)] = sum_period / n_period / (double) tokens; }
    if (n_h > 0 && (c.n_updates <= 12 || c.n_updates % 16 == 0)) {
        LLAMA_LOG_WARN("prefill split: pass %ld of %lld tokens measured over %d layer chains: layer %.1f ms, the owner waited %.2f ms per layer, a helper %.2f ms; helper share now %.1f%% on average, %d layers moved, %d capped by the link, %d skipped\n",
                c.n_updates, (long long) tokens, n_h, n_period ? sum_period / n_period / 1e3 : 0.0, sum_wait / n_h / 1e3, sum_early / n_h / 1e3, 100.0 * sum_share / n_h, n_moved, n_capped, n_off);
    }
    // settle (see the top of this file): by the layer time of the pass size most layers of this measurement ran at
    bool restored = false;
    {
        int bk_main = -1, n_main = 0;
        for (const auto & sb : seen) { if (sb.second > n_main) { n_main = sb.second; bk_main = sb.first; } }
        if (bk_main >= 0 && n_main >= 4 && n_period > 0) {
            static const double tol   = split_opt("split-settle", 0.015);
            static const int    limit = (int) split_opt("split-passes", 8);
            const double p = sum_period / n_period;
            double & last = c.period[bk_main];
            int & calm    = c.calm[bk_main];
            int & meas    = c.n_meas[bk_main];
            ++meas;
            calm = (last > 0.0 && std::fabs(p - last) <= tol * last) ? calm + 1 : 0;
            last = p;
            auto bp = c.best_period.find(bk_main);
            if (bp == c.best_period.end() || p < bp->second) {
                c.best_period[bk_main] = p;
                for (const auto & u : c.used) { if (seen.count(std::get<0>(u.first))) { c.best[u.first] = u.second; } }   // the counts this measurement ran with
            }
            if (calm >= 2 || meas >= limit) {
                for (const auto & sb : seen) { c.frozen[sb.first] = true; }
                for (const auto & bst : c.best) {
                    if (!seen.count(std::get<0>(bst.first))) { continue; }
                    auto h = c.held.find(bst.first);
                    if (h != c.held.end() && llround(h->second) != llround(bst.second)) { h->second = bst.second; restored = true; }
                }
                LLAMA_LOG_WARN("prefill split: passes of up to %lld tokens are settled after %d measurements (layer time %.1f ms, the best %.1f ms): the expert counts of the best one are kept for the rest of the run\n",
                        (long long) ((int64_t) 64 << bk_main), meas, p / 1e3, c.best_period[bk_main] / 1e3);
            }
        }
    }
    if (n_moved > 0 || restored) { c.n_rebuilds++; }
    return n_moved > 0 || restored;
}

// experts each card holds in layer il for a pass of n_tokens (cards: device and upload rate; the owner keeps what the helpers do not hold)
std::vector<int64_t> split_ctl_counts(int il, int64_t n_tokens, const std::vector<std::pair<ggml_backend_dev_t, double>> & cards, size_t owner, int64_t n_expert, int64_t n_embd, double bytes_layer, bool range_mode) {
    llama_split_ctl & c = g_split_ctl;
    std::lock_guard<std::mutex> lk(c.mu);
    if (bytes_layer > 0 && n_expert > 0) { c.bytes_expert[il] = bytes_layer / (double) n_expert; }

    // Start share: the upload-balanced share (replaces the fixed 1.4 x link ratio of the first version and a factor fitted to GLM-5.3-Flash: measured
    // there, the best x4 share was 15% at 1.8k tokens and 25% at 5.5k against 19.7% upload-balanced, but that curve belongs to that model and those
    // cards; the bisection tunes each layer and pass size from here).
    const double len_f = 1.0;
    static const long   retry = (long) split_opt("split-retry", 32);
    const int bk = split_bucket(n_tokens);
    std::vector<double> v(cards.size(), 0.0);
    // Whether the card owns the layer or helps does not matter (GLM-5.3-Flash on x16 + x4: the x4 card owns five layers; seeded as "the helper gets a
    // multiple of its rate over the owner's", the x16 helper was cut to an equal split there and the x4 uploaded 1.2 GB per layer over its link); the cards
    // on the fastest link share the rest equally.
    double u_max = 0.0, u_sum = 0.0, slow_sum = 0.0;
    int    n_fast = 0;
    for (const auto & cd : cards) { u_max = std::max(u_max, cd.second); u_sum += cd.second; }
    const auto slow_start = [&](size_t i) { return std::min(1.0, len_f * cards[i].second / std::max(1e-9, u_sum)); };
    for (size_t i = 0; i < cards.size(); ++i) { if (cards[i].second < 0.999 * u_max) { slow_sum += slow_start(i); } else { ++n_fast; } }
    const double slow_scale = slow_sum > 0.9 ? 0.9 / slow_sum : 1.0;
    const auto start_share = [&](size_t i) {
        return cards[i].second < 0.999 * u_max ? slow_scale * slow_start(i) : (1.0 - slow_scale * slow_sum) / std::max(1, n_fast);
    };
    const auto seed = [&](size_t i) {
        // dense split (token ranges): the split planner's share of this layer's experts for the helper, when it has a plan for this pass size (it counts the
        // uploads net of what each card holds and the hops on the helper's link; Qwen3.8-Flash-Next on x16 + x4: none on the x4)
        if (range_mode) {
            const double fp = llama_dsplit_card_f_fork(il, n_tokens, cards[i].first);
            if (fp >= 0.0) { return fp * (double) n_expert; }
        }
        double v0 = start_share(i) * (double) n_expert;
        // The link cap for a pass size not measured yet: the layer period per token of the nearest measured size, scaled to this size (the period grows
        // about with the tokens). No size measured at all: the start share stands, and the first measured pass corrects it.
        if (cards[i].second < 0.999 * u_max && bytes_layer > 0) {
            for (int d = 0; d <= 6; ++d) {
                auto mt = c.ms_tok.find(bk - d);
                if (mt == c.ms_tok.end()) { mt = c.ms_tok.find(bk + d); }
                if (mt != c.ms_tok.end()) {
                    const double period = mt->second * (double) n_tokens;                                               // us
                    const double hop    = 2.0 * (double) n_tokens * (double) n_embd * 2.0 / (cards[i].second * 1e3);    // us
                    v0 = std::min(v0, 0.85 * std::max(0.0, period - hop) * cards[i].second * 1e3 / (bytes_layer / (double) n_expert));
                    break;
                }
            }
        }
        return v0;
    };
    double sum_h = 0.0;
    bool   fresh = false;
    for (size_t i = 0; i < cards.size(); ++i) {
        if (i == owner) { continue; }
        const llama_split_ctl::key_t key(bk, il, cards[i].first);
        // dense split with a plan: the planner's share for this layer, scaled by the split tuner (llama-dsplit-fork.cpp), read on every graph build
        if (range_mode) {
            const double fp = llama_dsplit_card_f_fork(il, n_tokens, cards[i].first);
            if (fp >= 0.0) {
                v[i] = fp * (double) n_expert;
                sum_h += v[i];
                continue;
            }
        }
        auto it = c.held.find(key);
        if (it == c.held.end()) {
            it = c.held.emplace(key, seed(i)).first;
            fresh = true;
        } else if (it->second <= 0.0 && !c.frozen[bk]) {   // a settled size keeps its switched-off helpers
            auto ot = c.off_at.find(key);
            if (ot == c.off_at.end() || c.n_updates - ot->second >= retry) { it->second = seed(i); c.off_at.erase(key); fresh = true; }
        }
        v[i] = it->second;
        sum_h += v[i];
    }
    // the owner always keeps one expert
    (void) fresh;
    const double max_h = (double) n_expert - 1.0;
    if (sum_h > max_h && sum_h > 0.0) {
        for (size_t i = 0; i < cards.size(); ++i) {
            if (i != owner) { v[i] *= max_h / sum_h; }
        }
    }
    std::vector<int64_t> out(cards.size(), 0);
    int64_t used = 0;
    for (size_t i = 0; i < cards.size(); ++i) {
        if (i == owner) { continue; }
        out[i] = std::max<int64_t>(0, std::min<int64_t>(n_expert - 1 - used, llround(v[i])));
        used += out[i];
        c.used[llama_split_ctl::key_t(bk, il, cards[i].first)] = (double) out[i];
    }
    out[owner] = n_expert - used;
    return out;
}

}  // namespace

// layers of split passes whose experts the plan shares over the cards: computed on several, and on one all the same (tests/test-llama-archs.cpp --token-ranges)
static std::atomic<int64_t> g_ds_x_shared { 0 }, g_ds_x_lost { 0 };
void llama_ds_experts_fork(int64_t out[2]) { out[0] = g_ds_x_shared.load(); out[1] = g_ds_x_lost.load(); }

// fork: asked before a prompt pass reuses the graph of the pass before (llama_context::process_ubatch): reads a finished measurement of the expert chains and
// moves the cards' expert counts (see "apply" at the top of this file). true: a count changed, the graph has to be rebuilt.
bool llama_split_ctl_poll_fork(int64_t n_expert, int64_t n_embd) {
    static const bool tune = split_opt("split-auto", 1) != 0;
    if (!tune || n_expert <= 0) { return false; }
    std::lock_guard<std::mutex> lk(g_split_ctl.mu);
    return split_ctl_update(n_expert, n_embd);
}

// dedup helpers

static ggml_tensor * build_attn_inp_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        bool force_f16 = false) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    // flash attention and the lightning indexer require an f16 mask
    const auto type = (cparams.flash_attn || force_f16) ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // fork: only the cells this ubatch can differ on (llama_kv_cache::kq_mask_k0)
    const auto k0 = cparams.flash_attn ? mctx->get_kq_mask_k0() : 0;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv - k0, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");
    ggml_fork_mask_set_n_kv(res, (int32_t) n_kv);   // the mask's width no longer tells the graph's cells, and a graph can be reused only for the cells its K/V views cover (can_reuse_kq_mask)

    return res;
}

static bool can_reuse_kq_mask(
        ggml_tensor * kq_mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    bool res = true;

    res &= (kq_mask->ne[0] == n_kv - (cparams.flash_attn ? mctx->get_kq_mask_k0() : 0));   // fork: the same first cell too (a reused mask must cover this ubatch's cells)
    res &= (ggml_fork_mask_n_kv(kq_mask) == (int32_t) n_kv);   // fork: and the same cells: two passes can have equal widths at different cells, and the old graph read too few of them (PPL 1.18 vs 1.09)
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

static bool can_reuse_attn_mask(
        const llm_attn_mask & attn_mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const uint32_t n_kv_rows = cparams.fused_kv_rows && cparams.kv_unified ? mctx->get_n_kv_rows() : 0;
    const uint32_t n_slices  = llama_kv_cache::get_n_kv_slices(ubatch);
    const auto     n_tokens  = ubatch.n_tokens;

    // the current ubatch uses rows only when rows are enabled and it can split into streams
    const bool use_rows = n_kv_rows > 0 && n_slices > 0;

    // the previous mask and the current ubatch must agree on the layout
    if (use_rows != (attn_mask.rows != nullptr)) {
        return false;
    }

    if (!use_rows) {
        return can_reuse_kq_mask(attn_mask.raw, mctx, ubatch, cparams);
    }

    bool res = true;
    res &= attn_mask.n_kv == mctx->get_n_kv();
    res &= attn_mask.rows->ne[0] == n_kv_rows;
    res &= attn_mask.rows->ne[1] == n_slices;
    res &= attn_mask.raw->ne[0] == n_kv_rows;
    res &= attn_mask.raw->ne[1] == n_tokens/n_slices;
    res &= attn_mask.raw->ne[3] == n_slices;

    return res;
}

// KQ mask over the cell lists of kv_rows, or over the whole cache if kv_rows is not used
static llm_attn_mask build_attn_inp_attn_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    llm_attn_mask attn_mask;

    attn_mask.n_kv = mctx->get_n_kv();

    const uint32_t n_kv_rows = cparams.fused_kv_rows && cparams.kv_unified ? mctx->get_n_kv_rows() : 0;

    if (n_kv_rows == 0) {
        attn_mask.rows = nullptr;
        attn_mask.raw = build_attn_inp_kq_mask(ctx, mctx, ubatch, cparams);
    } else {
        const uint32_t n_slices = llama_kv_cache::get_n_kv_slices(ubatch);

        attn_mask.rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_rows, n_slices);
        ggml_set_input(attn_mask.rows);
        ggml_set_name(attn_mask.rows, "attn_inp_kv_rows");

        attn_mask.raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_rows, ubatch.n_tokens/n_slices, 1, n_slices);
        ggml_set_input(attn_mask.raw);
        ggml_set_name(attn_mask.raw, "attn_inp_kq_mask");
    }

    return attn_mask;
}

// impl

void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {
    if (ubatch->token) {
        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    }

    if (ubatch->embd_row && embd_rows) {
        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(embd_rows, ubatch->embd_row, 0, n_tokens*ggml_element_size(embd_rows));
    }

    if (ubatch->has_embd() && embd && !ubatch->is_mixed()) {
        GGML_ASSERT(n_embd == embd->ne[0]);
        ubatch->set_input_embd(embd);
    }

    if (ubatch->is_mixed() && embd) {
        GGML_ASSERT(mixed_tokens && mixed_slots && mixed_embd && "mixed token/embd ubatch is not supported here");

        std::vector<int32_t> ids;
        std::vector<int64_t> slots;
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            if (!ubatch->type[i]) {
                ids.push_back(ubatch->token[i]);
                slots.push_back(i);
            }
        }
        GGML_ASSERT((int64_t) ids.size() == mixed_tokens->ne[0]);
        GGML_ASSERT(n_embd == mixed_embd->ne[0]);

        ggml_backend_tensor_set(mixed_tokens, ids.data(),    0, ggml_nbytes(mixed_tokens));
        ggml_backend_tensor_set(mixed_slots,  slots.data(),  0, ggml_nbytes(mixed_slots));
        ubatch->set_input_embd(mixed_embd);
    }

    if (scale_rows) {
        const int64_t n_tokens = ubatch->n_tokens;

        std::vector<float> data(n_tokens);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[i]);
            data[i] = is_embd ? 1.0f : scale_tok;
        }
        ggml_backend_tensor_set(scale_rows, data.data(), 0, ggml_nbytes(scale_rows));
    }
}

// number of token rows of the mixed path, a non-mixed ubatch is sized for the worst case
static int64_t llm_graph_n_tok_rows(const llama_ubatch & ubatch) {
    if (!ubatch.is_mixed()) {
        return ubatch.n_tokens;
    }
    int64_t n = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        n += !ubatch.type[i];
    }
    return n;
}

bool llm_graph_input_embd::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token) || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.has_embd()) || (embd && embd->ne[1] == params.ubatch.n_tokens);
    res &= (!mixed_tokens) || mixed_tokens->ne[0] == llm_graph_n_tok_rows(params.ubatch);
    res &= (!mixed_embd)   || mixed_embd->ne[1]   == params.ubatch.n_tokens;
    res &= (!scale_rows) || scale_rows->ne[1] == params.ubatch.n_tokens;
    res &= (!params.ubatch.embd_row) || (embd_rows && embd_rows->ne[0] == params.ubatch.n_tokens);

    return res;
}

void llm_graph_input_embd_h::set_input(const llama_ubatch * ubatch) {
    ASSERT_EMBD_OR_TOKEN(*ubatch);

    const int64_t n_tokens = ubatch->n_tokens;

    if (ubatch->token) {
        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    } else {
        // note: mtmd embedding input goes through here
        GGML_ASSERT(ubatch->has_embd());
        GGML_ASSERT(n_embd == embd->ne[0]);

        ubatch->set_input_embd(embd);
    }

    if (h_rows) {
        GGML_ASSERT(ubatch->data && ubatch->data->embd_state_row.size() == (size_t) n_tokens);
        ggml_backend_tensor_set(h_rows, ubatch->data->embd_state_row.data(), 0, n_tokens*ggml_element_size(h_rows));
        return;
    }

    GGML_ASSERT(ubatch->embd_state && "this graph requires a state embedding, see llama_batch_ext_set_embd_state()");
    GGML_ASSERT(n_embd_state == h->ne[0]);

    if (h->buffer == nullptr) {   // fork: the graph never reads the state, so it got no memory: a DSpark rnn head whose output rows hold no draft row
        return;                   // (the server's 2-token probe decode, 1 output: the head's draft loop runs 0 times; Inkling 2 + DSpark aborted at load)
    }
    ggml_backend_tensor_set(h, ubatch->embd_state, 0, n_tokens*n_embd_state*ggml_element_size(h));
}

bool llm_graph_input_embd_h::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token)      || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.has_embd()) || (embd   && embd->ne[1]   == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd_state) || (h      && h->ne[1]      == params.ubatch.n_tokens);

    const bool has_rows = params.ubatch.data && !params.ubatch.data->embd_state_row.empty();
    res &= has_rows == (h_rows != nullptr);
    res &= !has_rows || h_rows->ne[0] == params.ubatch.n_tokens;

    return res;
}

void llm_graph_input_batch_idxs::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ubatch->data && ubatch->data->batch_idxs.size() == (size_t) n_tokens);
    GGML_ASSERT(ggml_backend_buffer_is_host(idxs->buffer));

    int64_t * data = (int64_t *) idxs->data;
    // fork: the h_nextn rows keep the tail of the call (llama-nextnrows-fork.h); other batch-index inputs (the DSpark layer rows) keep the batch index
    const bool tail = strcmp(ggml_get_name(idxs), "h_nextn_idxs") == 0;
    const bool pass = strcmp(ggml_get_name(idxs), "layer_inp_idxs_pass") == 0;   // the draft's features of one pass (llama_layer_inp_per_pass_fork)
    const h_nextn_tail_fork & ts = h_nextn_tail_state_fork();
    for (int64_t i = 0; i < n_tokens; ++i) {
        data[i] = tail ? h_nextn_tail_row(ubatch->data->batch_idxs[i], ts.n_call, ts.R) : pass ? i : ubatch->data->batch_idxs[i];
    }
}

bool llm_graph_input_batch_idxs::can_reuse(const llm_graph_params & params) {
    return idxs->ne[0] == params.ubatch.n_tokens;
}

extern std::pair<llama_pos, llama_pos> g_kv_hidden_turned; // llama-kv-cache.cpp: padding behind a prompt turns as if it all stood at one place

void llm_graph_input_pos::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && pos) {
        const int64_t n_tokens = ubatch->n_tokens;

        const bool has_embd = ubatch->is_mixed() || ubatch->token == nullptr;
        if (g_kv_hidden_turned.second >= 0 && !has_embd) {
            std::vector<llama_pos> places(ubatch->pos, ubatch->pos + n_tokens*n_pos_per_embd);
            for (int64_t i = 0; i < n_tokens; ++i) {
                for (int64_t s = 0; ubatch->pos[i] >= g_kv_hidden_turned.first && s < std::min<int64_t>(n_pos_per_embd, 3); ++s) { // the 4th is 0 for text
                    places[s*n_tokens + i] = g_kv_hidden_turned.second;
                }
            }
            ggml_backend_tensor_set(pos, places.data(), 0, places.size()*ggml_element_size(pos));
            return;
        }
        if (rope_section_order == LLAMA_ROPE_SECTION_ORDER_TYXZ || !has_embd) {
            ggml_backend_tensor_set(pos, ubatch->pos, 0, n_tokens*n_pos_per_embd*ggml_element_size(pos));
            return;
        }

        // input is always [t, y, x, z]
        // token entries are expanded by the batch to [p, p, p, 0]
        GGML_ASSERT(n_pos_per_embd == 4);

        // slot index per section, slots are t = 0, y = 1, x = 2, z = 3
        std::array<int64_t, 4> slot_of_section = { 0, 1, 2, 3 };
        switch (rope_section_order) {
            case LLAMA_ROPE_SECTION_ORDER_TYXZ: break;
            case LLAMA_ROPE_SECTION_ORDER_ZYXT: slot_of_section = { 3, 1, 2, 0 }; break;
            default: GGML_ABORT("unsupported rope section order");
        }

        std::vector<llama_pos> pos_data(n_tokens*n_pos_per_embd);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool is_embd = ubatch->is_mixed() ? ubatch->type[i] != 0 : true;
            for (int64_t s = 0; s < 4; ++s) {
                const int64_t slot = is_embd ? slot_of_section[s] : s;
                pos_data[s*n_tokens + i] = ubatch->pos[slot*n_tokens + i];
            }
        }
        ggml_backend_tensor_set(pos, pos_data.data(), 0, pos_data.size()*ggml_element_size(pos));
    }
}

bool llm_graph_input_pos::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= pos->ne[0] == params.ubatch.n_tokens*n_pos_per_embd;

    return res;
}

void llm_graph_input_attn_temp::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && attn_scale) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(f_attn_temp_scale != 0.0f);
        GGML_ASSERT(n_attn_temp_floor_scale != 0);

        std::vector<float> attn_scale_data(n_tokens, 0.0f);
        if (attn_temp_pow) {
            // (1 + (pos + offset) / length) ^ power
            for (int i = 0; i < n_tokens; ++i) {
                const double pos = ubatch->pos[i];
                attn_scale_data[i] = (float) std::exp((double) f_attn_temp_scale *
                    std::log1p((pos + f_attn_temp_offset) / (double) n_attn_temp_floor_scale));
            }
        } else {
            for (int i = 0; i < n_tokens; ++i) {
                const float pos = ubatch->pos[i];
                attn_scale_data[i] = std::log(
                    std::floor((pos + f_attn_temp_offset) / n_attn_temp_floor_scale) + 1.0
                ) * f_attn_temp_scale + 1.0;
            }
        }

        ggml_backend_tensor_set(attn_scale, attn_scale_data.data(), 0, n_tokens*ggml_element_size(attn_scale));
    }
}

bool llm_graph_input_attn_temp::can_reuse(const llm_graph_params & params) {
    // only the power form opts in; the log form keeps no reuse
    return attn_temp_pow && attn_scale != nullptr && attn_scale->ne[2] == params.ubatch.n_tokens;
}

void llm_graph_input_pos_bucket::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(ggml_backend_buffer_is_host(pos_bucket->buffer));
        GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

        int32_t * data = (int32_t *) pos_bucket->data;

        for (int j = 0; j < n_tokens; ++j) {
            for (int i = 0; i < n_tokens; ++i) {
                data[j*n_tokens + i] = llama_relative_position_bucket(ubatch->pos[i], ubatch->pos[j], hparams.n_rel_attn_bkts, true);
            }
        }
    }
}

void llm_graph_input_pos_bucket_kv::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        mctx->set_input_pos_bucket(pos_bucket, ubatch);
    }
}

void llm_graph_input_out_ids::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(out_ids);

    const int64_t n_tokens = ubatch->n_tokens;

    if (!out_ids->buffer) {   // fork: say what this input is when the scheduler did not allocate it (qwen3.6 4.7 GiB squeeze repro)
        LLAMA_LOG_ERROR("%s: out_ids has no buffer: name '%s' tensor %p ne0 %lld flags 0x%x data %p view_src %p ubatch n_tokens %u n_outputs %d (this=%p)\n", __func__, out_ids->name, (void *) out_ids,
                (long long) out_ids->ne[0], (unsigned) out_ids->flags, out_ids->data, (void *) out_ids->view_src, ubatch->n_tokens, (int) n_outputs, (void *) this);
    }
    GGML_ASSERT(ggml_backend_buffer_is_host(out_ids->buffer));
    int32_t * data = (int32_t *) out_ids->data;

    if (n_outputs == n_tokens) {
        for (int i = 0; i < n_tokens; ++i) {
            data[i] = i;
        }

        return;
    }

    GGML_ASSERT(ubatch->output);

    int n_outputs = 0;

    for (int i = 0; i < n_tokens; ++i) {
        if (ubatch->output[i]) {
            data[n_outputs++] = i;
        }
    }
}

bool llm_graph_input_out_ids::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= n_outputs == params.n_outputs;

    return res;
}

void llm_graph_input_moe_ids::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(ggml_backend_buffer_is_host(ids->buffer));

    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];

    // seed from the position: new ids for each step, also when the graph is rebuilt
    std::mt19937 rng(ubatch->pos ? (uint32_t) ubatch->pos[0] : 0);

    std::vector<int32_t> perm(n_expert);
    std::iota(perm.begin(), perm.end(), 0);

    int32_t * data = (int32_t *) ids->data;

    // partial Fisher-Yates: n_used distinct experts per token
    for (int64_t i = 0; i < n_tokens; ++i) {
        for (int64_t j = 0; j < n_used; ++j) {
            std::swap(perm[j], perm[j + rng() % (n_expert - j)]);
            data[i*n_used + j] = perm[j];
        }
    }
}

bool llm_graph_input_moe_ids::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= ids->ne[1] == params.ubatch.n_tokens;

    return res;
}

bool llm_graph_pools_spans(const llama_cparams & cparams) {
    return cparams.embeddings && (
        cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_CLS  ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_LAST);
}

uint32_t llm_graph_n_spans_max(const llama_cparams & cparams) {
    // without pooling, only decision heads read spans
    return llm_graph_pools_spans(cparams) ? LLAMA_MAX_POOL_SPANS : LLAMA_MAX_DECISION_SPANS;
}

uint32_t llm_graph_n_spans(const llama_cparams & cparams, uint32_t n_tokens) {
    return std::min(n_tokens, llm_graph_n_spans_max(cparams));
}

int64_t llm_graph_n_pooled(const llama_cparams & cparams, const llama_ubatch & ubatch) {
    return llm_graph_pools_spans(cparams) ? std::max<int64_t>(llm_graph_n_spans_max(cparams), cparams.n_seq_max) : ubatch.n_seqs_unq;
}

std::vector<llama_ubatch_span> llm_graph_pooling_spans(const llama_cparams & cparams, const llama_ubatch & ubatch) {
    return llm_graph_pools_spans(cparams) ? llama_ubatch_get_spans(ubatch) : std::vector<llama_ubatch_span>();
}

void llm_graph_input_mean::set_input(const llama_ubatch * ubatch) {
    if (cparams.embeddings   &&
       (cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK )) {

        const int64_t n_tokens     = ubatch->n_tokens;
        const int64_t n_seq_tokens = ubatch->n_seq_tokens;
        const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

        GGML_ASSERT(mean);
        GGML_ASSERT(ggml_backend_buffer_is_host(mean->buffer));

        float * data = (float *) mean->data;

        memset(mean->data, 0, ggml_nbytes(mean));

        const auto spans = llm_graph_pooling_spans(cparams, *ubatch);
        if (!spans.empty()) {
            GGML_ASSERT((int64_t) spans.size() <= mean->ne[1]);
            for (size_t s = 0; s < spans.size(); ++s) {
                for (int32_t i = spans[s].start; i < spans[s].end; ++i) {
                    data[s*n_tokens + i] = 1.0f/float(spans[s].end - spans[s].start);
                }
            }
            return;
        }

        std::vector<uint64_t> sums(n_seqs_unq, 0);
        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                sums[seq_idx] += ubatch->n_seq_tokens;
            }
        }

        std::vector<float> div(n_seqs_unq, 0.0f);
        for (int s = 0; s < n_seqs_unq; ++s) {
            const uint64_t sum = sums[s];
            if (sum > 0) {
                div[s] = 1.0f/float(sum);
            }
        }

        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                for (int j = 0; j < n_seq_tokens; ++j) {
                    data[seq_idx*n_tokens + i + j] = div[seq_idx];
                }
            }
        }
    }
}

void llm_graph_input_cls::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens     = ubatch->n_tokens;
    const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

    if (cparams.embeddings && (
        cparams.pooling_type == LLAMA_POOLING_TYPE_CLS  ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_LAST
    )) {
        GGML_ASSERT(cls);
        GGML_ASSERT(ggml_backend_buffer_is_host(cls->buffer));

        uint32_t * data = (uint32_t *) cls->data;

        const bool last = (
             cparams.pooling_type == LLAMA_POOLING_TYPE_LAST ||
            (cparams.pooling_type == LLAMA_POOLING_TYPE_RANK && cparams.causal_attn)
        );

        memset(cls->data, 0, ggml_nbytes(cls));

        const auto spans = llm_graph_pooling_spans(cparams, *ubatch);
        if (!spans.empty()) {
            GGML_ASSERT((int64_t) spans.size() <= cls->ne[0]);
            for (size_t s = 0; s < spans.size(); ++s) {
                data[s] = last ? spans[s].end - 1 : spans[s].start;
            }
            return;
        }

        std::vector<int> target_pos(n_seqs_unq, -1);
        std::vector<int> target_row(n_seqs_unq, -1);

        for (int i = 0; i < n_tokens; ++i) {
            const llama_pos pos = ubatch->pos[i];

            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                if (
                    (target_pos[seq_idx] == -1) ||
                    ( last && pos >= target_pos[seq_idx]) ||
                    (!last && pos <  target_pos[seq_idx])
                ) {
                    target_pos[seq_idx] = pos;
                    target_row[seq_idx] = i;
                }
            }
        }

        for (int s = 0; s < n_seqs_unq; ++s) {
            if (target_row[s] >= 0) {
                data[s] = target_row[s];
            }
        }
    }
}

void llm_graph_input_rs::set_input(const llama_ubatch * ubatch) {
    const int64_t n_rs = mctx->get_n_rs();

    if (s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(s_copy->buffer));
        int32_t * data = (int32_t *) s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->s_copy(i);
        }
    }

    set_input_rep(mctx, ubatch);
}

void llm_graph_input_rs::set_input_rep(const llama_memory_recurrent_context * mctx, const llama_ubatch * ubatch) {
    // a plain pass reads neither input; in token ranges it reads the columns only
    const bool put_n = has_rep && (!rs_plain || rep_n->buffer), put_c = has_rep && (!rs_plain || rep_cols->buffer);
    if (!put_n && !put_c) {
        return;
    }

    const int64_t n_seqs = ubatch->n_seqs;

    int32_t * reps = (int32_t *) rep_n->data;
    int32_t * cols = (int32_t *) rep_cols->data;

    GGML_ASSERT(!put_n || ggml_backend_buffer_is_host(rep_n->buffer));
    GGML_ASSERT(!put_c || ggml_backend_buffer_is_host(rep_cols->buffer));

    for (int64_t s = 0; s < n_seqs; ++s) {
        const int64_t n_rep = mctx->get_rs_rep(s);
        GGML_ASSERT(n_rep <= n_pend);

        if (put_n) { reps[s] = n_rep*n_rep_stride; }

        // the conv history is [window | pending]: the window after the kept tokens
        for (int64_t c = 0; put_c && c < n_conv; ++c) {
            cols[s*n_conv + c] = n_rep + c;
        }
    }
}

bool llama_rs_inplace_fork(const llama_memory_recurrent_context * mctx, const llama_ubatch & ub, uint32_t n_rs_seq);   // fork, below

bool llm_graph_input_rs::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_recurrent_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= s_copy->ne[0] == mctx->get_n_rs();

    res &= s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= head == mctx->get_head();
    res &= rs_z == mctx->get_rs_z();
    res &= rs_in_place == mctx->get_rs_in_place();
    res &= rs_plain == mctx->get_rs_plain();

    if (strcmp(s_copy->name, "rs_s_copy_ip") == 0) {   // fork: built reading the states in place (llama_rs_inplace_fork)
        res &= llama_rs_inplace_fork(mctx, params.ubatch, params.cparams.n_rs_seq);
    }

    return res;
}

void llm_graph_input_cross_embd::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (cross_embd && !cross->v_embd.empty()) {
        assert(cross_embd->type == GGML_TYPE_F32);

        ggml_backend_tensor_set(cross_embd, cross->v_embd.data(), 0, ggml_nbytes(cross_embd));
    }
}

template <typename T>
static void print_mask(const T * data, int64_t n_tokens, int64_t n_kv, int64_t n_swa, llama_swa_type swa_type) {
    LLAMA_LOG_DEBUG("%s: === Attention mask ===\n", __func__);
    const char * swa_type_str = "unknown";

    switch (swa_type) {
        case LLAMA_SWA_TYPE_NONE:      swa_type_str = "LLAMA_SWA_TYPE_NONE"; break;
        case LLAMA_SWA_TYPE_STANDARD:  swa_type_str = "LLAMA_SWA_TYPE_STANDARD"; break;
        case LLAMA_SWA_TYPE_CHUNKED:   swa_type_str = "LLAMA_SWA_TYPE_CHUNKED"; break;
        case LLAMA_SWA_TYPE_SYMMETRIC: swa_type_str = "LLAMA_SWA_TYPE_SYMMETRIC"; break;
    };

    LLAMA_LOG_DEBUG("%s: n_swa : %d, n_kv: %d, swa_type: %s\n", __func__, (int)n_swa, (int)n_kv, swa_type_str);
    LLAMA_LOG_DEBUG("%s: '0' = can attend, '∞' = masked\n", __func__);
    LLAMA_LOG_DEBUG("%s: Rows = query tokens, Columns = key/value tokens\n\n", __func__);

    LLAMA_LOG_DEBUG("    ");
    for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
        LLAMA_LOG_DEBUG("%2d", j);
    }
    LLAMA_LOG_DEBUG("\n");

    for (int i = 0; i < std::min((int64_t)20, n_tokens); ++i) {
        LLAMA_LOG_DEBUG(" %2d ", i);
        for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
            float val = llama_cast<float>(data[i * n_kv + j]);
            if (val == -INFINITY) {
                LLAMA_LOG_DEBUG(" ∞");
            } else {
                LLAMA_LOG_DEBUG(" 0");
            }
        }
        LLAMA_LOG_DEBUG("\n");
    }
}

void llm_graph_input_attn_no_cache::set_input(const llama_ubatch * ubatch) {
    const int64_t n_kv     = self_attn_mask.raw->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    const auto fill_mask = [&](auto * data, int64_t ne, int n_swa, llama_swa_type swa_type, bool causal, const int32_t * scope) {
        using T = std::remove_reference_t<decltype(*data)>;
        std::fill(data, data + ne, llama_cast<T>(-INFINITY));

        for (int i1 = 0; i1 < n_tokens; ++i1) {
            const llama_seq_id s1 = ubatch->seq_id[i1][0];
            const llama_pos    p1 = ubatch->pos[i1];
            const int32_t      g1 = scope ? scope[i1] : 0;

            const uint64_t idst = i1*n_kv;

            for (int i0 = 0; i0 < n_tokens; ++i0) {
                const llama_seq_id s0 = ubatch->seq_id[i0][0];
                const llama_pos p0    = ubatch->pos[i0];
                const int32_t   g0    = scope ? scope[i0] : 0;

                // mask different sequences
                if (s0 != s1) {
                    continue;
                }

                // mask other scopes, see llama_batch_ext_set_attn_scope()
                if (g0 != 0 && g1 != 0 && g0 != g1) {
                    continue;
                }

                // mask future tokens
                if (causal && p0 > p1) {
                    continue;
                }

                // apply SWA if any
                if (llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                    continue;
                }

                data[idst + i0] = llama_cast<T>(hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f);
            }
        }

        if (debug) {
            print_mask(data, n_tokens, n_kv, n_swa, swa_type);
        }
    };

    // see llama_non_causal_type
    const bool causal     = cparams.causal_attn;
    const bool causal_swa = cparams.causal_attn || hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY;

    GGML_ASSERT(self_attn_mask.raw);
    GGML_ASSERT(ggml_backend_buffer_is_host(self_attn_mask.raw->buffer));
    if (self_attn_mask.raw->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) self_attn_mask.raw->data, ggml_nelements(self_attn_mask.raw), 0, LLAMA_SWA_TYPE_NONE, causal, ubatch->attn_scope);
    } else {
        fill_mask((float       *) self_attn_mask.raw->data, ggml_nelements(self_attn_mask.raw), 0, LLAMA_SWA_TYPE_NONE, causal, ubatch->attn_scope);
    }

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        GGML_ASSERT(self_attn_mask_swa.raw);
        GGML_ASSERT(ggml_backend_buffer_is_host(self_attn_mask_swa.raw->buffer));
        if (self_attn_mask_swa.raw->type == GGML_TYPE_F16) {
            fill_mask((ggml_fp16_t *) self_attn_mask_swa.raw->data, ggml_nelements(self_attn_mask_swa.raw), hparams.n_swa, hparams.swa_type, causal_swa, nullptr);
        } else {
            fill_mask((float       *) self_attn_mask_swa.raw->data, ggml_nelements(self_attn_mask_swa.raw), hparams.n_swa, hparams.swa_type, causal_swa, nullptr);
        }
    }
}

void llm_graph_input_attn_kv::set_input(const llama_ubatch * ubatch) {
    // the idxs are left unallocated when the KV cache is bypassed during training
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->set_input_k_idxs(self_k_idxs, ubatch);
    }
    if (self_v_idxs && self_v_idxs->buffer) {
        mctx->set_input_v_idxs(self_v_idxs, ubatch);
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    // (e.g. DFlash's KV-injection pass)
    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
    }
}

bool llm_graph_input_attn_kv::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= can_reuse_attn_mask(self_attn_mask, mctx, params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k::set_input(const llama_ubatch * ubatch) {
    mctx->set_input_k_idxs(self_k_idxs, ubatch);

    mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_attn_mask(self_attn_mask, mctx, params.ubatch, params.cparams);

    return res;
}

llm_graph_input_attn_kv_msa::llm_graph_input_attn_kv_msa(
        const llama_hparams & hparams,
        const llama_cparams & cparams,
        const llama_kv_cache_msa_context * mctx) :
    llm_graph_input_attn_kv(hparams, cparams, mctx->get_base()),
    mctx_msa(mctx) {
}

void llm_graph_input_attn_kv_msa::set_input(const llama_ubatch * ubatch) {
    llm_graph_input_attn_kv::set_input(ubatch);

    if (self_k_idxs_idx) {
        mctx_msa->get_idx()->set_input_k_idxs(self_k_idxs_idx, ubatch);
    }
}

bool llm_graph_input_attn_kv_msa::can_reuse(const llm_graph_params & params) {
    mctx_msa = static_cast<const llama_kv_cache_msa_context *>(params.mctx);

    // the parent class operates on the base cache context
    this->mctx = mctx_msa->get_base();

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    if (self_k_idxs_idx) {
        res &= self_k_idxs_idx->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_attn_mask(self_attn_mask, this->mctx, params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k_dsa::set_input(const llama_ubatch * ubatch) {
    mctx->get_mla()->set_input_k_idxs(self_k_idxs_mla, ubatch);

    // leave unallocated when the top-k layers use the indexer mask
    if (self_attn_mask_mla.raw->buffer) {
        mctx->get_mla()->set_input_attn_mask(self_attn_mask_mla, ubatch, cparams.causal_attn);
    }

    mctx->get_lid()->set_input_k_idxs(self_k_idxs_lid, ubatch);

    mctx->get_lid()->set_input_attn_mask(self_attn_mask_lid, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k_dsa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k_dsa::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs_mla->ne[0] == params.ubatch.n_tokens;
    res &= self_k_idxs_lid->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_attn_mask(self_attn_mask_mla, mctx->get_mla(), params.ubatch, params.cparams);
    res &= can_reuse_attn_mask(self_attn_mask_lid, mctx->get_lid(), params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k_dsa_iswa::set_input(const llama_ubatch * ubatch) {
    inp_dsa->set_input(ubatch);
    inp_swa->set_input(ubatch);
}

bool llm_graph_input_attn_k_dsa_iswa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx);

    inp_dsa->mctx = mctx->get_dsa();
    inp_swa->mctx = mctx->get_swa();

    bool res = true;

    res &= inp_dsa->can_reuse_impl(params);
    res &= inp_swa->can_reuse_impl(params);

    return res;
}

void llm_graph_input_attn_kv_iswa::set_input(const llama_ubatch * ubatch) {
    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
        if (self_v_idxs) {
            mctx->get_base()->set_input_v_idxs(self_v_idxs, ubatch);
        }
    }

    // the kq mask guards on its own buffer: shared cells leave idxs unbacked while the mask stays live
    mctx->get_base()->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
        if (self_v_idxs_swa) {
            mctx->get_swa()->set_input_v_idxs(self_v_idxs_swa, ubatch);
        }
    }

    mctx->get_swa()->set_input_attn_mask(self_attn_mask_swa, ubatch, cparams.causal_attn);
}

// fork: where the ubatch's tokens sit when the query blocks of build_attn (relative bias, sliding-window layers) may cut their K/V range on it (h = -1: they read all cells): flash attention
// (V cells in dim 2), causal, one stream, and a mask over all of K's cells (a mask narrower than K is a trimmed start to the kernels, kq_mask_k0)
template <typename KV>   // llama_kv_cache_context, llama_kv_cache_dsv4_raw_context
static llama_kv_run_fork rel_run_fork(const KV * kv, const ggml_tensor * raw, const llama_ubatch & ubatch, const llama_cparams & cparams) {
    llama_kv_run_fork run;
    if (raw && cparams.flash_attn && cparams.causal_attn && raw->ne[3] == 1 && raw->ne[0] == (int64_t) kv->get_n_kv()) {
        kv->get_ubatch_run_fork(ubatch, run);
    }
    return run;
}
// the same for a model whose own code cuts its window layers into blocks (models/hy-v4-flash.cpp)
llama_kv_run_fork llama_kv_window_run_fork(const llama_kv_cache_context * kv, const ggml_tensor * raw, const llama_ubatch & ubatch, const llama_cparams & cparams) {
    return rel_run_fork(kv, raw, ubatch, cparams);
}

bool llm_graph_input_attn_kv_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask, mctx->get_base(), params.ubatch, params.cparams);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    if (self_attn_mask_swa.raw && self_attn_mask_swa.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask_swa, mctx->get_swa(), params.ubatch, params.cparams);
    }

    if (blk_used_swa) {   // fork: the window layers' blocks cut their K/V ranges for these cells
        res &= rel_run_fork(mctx->get_swa(), self_attn_mask_swa.raw, params.ubatch, params.cparams) == blk_run_swa;
    }

    return res;
}

void llm_graph_input_attn_k_iswa::set_input(const llama_ubatch * ubatch) {
    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
    }

    // the kq mask guards on its own buffer: shared cells leave idxs unbacked while the mask stays live
    mctx->get_base()->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
    }

    mctx->get_swa()->set_input_attn_mask(self_attn_mask_swa, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask, mctx->get_base(), params.ubatch, params.cparams);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
    }

    if (self_attn_mask_swa.raw && self_attn_mask_swa.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask_swa, mctx->get_swa(), params.ubatch, params.cparams);
    }

    return res;
}

static void dsv4_set_i64(ggml_tensor * dst, const std::vector<int64_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static void dsv4_set_i32(ggml_tensor * dst, const std::vector<int32_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static void dsv4_set_kq_mask(
        ggml_tensor * dst,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);
    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(n_tokens%n_stream == 0);
    GGML_ASSERT(dst->ne[0] == plan.n_kv);
    GGML_ASSERT(dst->ne[1] == (int64_t) n_tokens/n_stream);
    GGML_ASSERT(dst->ne[2] == 1);
    GGML_ASSERT(dst->ne[3] == n_stream);
    GGML_ASSERT((int64_t) plan.n_visible.size() == (int64_t) n_tokens);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    if (dst->type == GGML_TYPE_F32) {
        float * data = (float *) dst->data;

        for (int64_t i = 0; i < (int64_t) n_tokens; ++i) {
            const int32_t n_visible = plan.n_visible[i];

            for (int64_t j = 0; j < dst->ne[0]; ++j) {
                data[i*dst->ne[0] + j] = j < n_visible ? 0.0f : -INFINITY;
            }
        }
    } else if (dst->type == GGML_TYPE_F16) {
        ggml_fp16_t * data = (ggml_fp16_t *) dst->data;
        const ggml_fp16_t fp16_ninf = llama_cast<ggml_fp16_t>(-INFINITY);
        const ggml_fp16_t fp16_zero = llama_cast<ggml_fp16_t>(0.0f);

        for (int64_t i = 0; i < (int64_t) n_tokens; ++i) {
            const int32_t n_visible = plan.n_visible[i];

            for (int64_t j = 0; j < dst->ne[0]; ++j) {
                data[i*dst->ne[0] + j] = j < n_visible ? fp16_zero : fp16_ninf;
            }
        }
    }
}

static ggml_tensor * dsv4_build_raw_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(n_tokens%n_stream == 0);

    const auto type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

static bool dsv4_can_reuse_raw_kq_mask(
        ggml_tensor * kq_mask,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);

    bool res = true;

    res &= (kq_mask->ne[0] == n_kv);
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

static std::string dsv4_plan_positions(const std::vector<int32_t> & values) {
    std::ostringstream ss;
    ss << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            ss << ", ";
        }
        ss << values[i];
    }
    ss << "]";
    return ss.str();
}

static bool dsv4_compress_debug() {
    static const bool debug = []() {
        const char * env = getenv("LLAMA_DSV4_COMPRESS_DEBUG");
        return env && atoi(env) > 0;
    }();

    return debug;
}

static void dsv4_set_comp_inputs(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        bool debug,
        uint32_t n_tokens,
        int64_t n_stream) {
    dsv4_set_i32(inp.state_pos, plan.state_pos);
    dsv4_set_i32(inp.state_persist_src_idxs, plan.state_persist_src_idxs);
    dsv4_set_i32(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs);
    dsv4_set_i32(inp.state_restore_src_idxs, plan.state_restore_src_idxs);
    dsv4_set_i32(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs);
    dsv4_set_i32(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs);
    dsv4_set_i32(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs);
    dsv4_set_i32(inp.state_read_idxs, plan.state_read_idxs);
    dsv4_set_i64(inp.state_write_idxs, plan.state_write_idxs);
    dsv4_set_i32(inp.state_write_pos, plan.state_write_pos);
    dsv4_set_kq_mask(inp.kq_mask, plan, n_tokens, n_stream);

    if (debug || dsv4_compress_debug()) {
        LLAMA_LOG_INFO("%s: %s n_tokens=%u, n_stream=%d, state_persist_dst=%s, state_write_pos=%s\n",
                __func__, name, n_tokens, (int) n_stream,
                dsv4_plan_positions(plan.state_persist_dst_idxs).c_str(),
                dsv4_plan_positions(plan.state_write_pos).c_str());
    }
}

static bool dsv4_can_reuse_tensor_1d(ggml_tensor * t, int64_t ne0) {
    return (t == nullptr && ne0 == 0) || (t != nullptr && t->ne[0] == ne0);
}

static bool dsv4_can_reuse_kq_mask(
        ggml_tensor * t,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    if (plan.n_kv == 0) {
        return t == nullptr;
    }

    GGML_ASSERT(n_stream > 0);

    return t != nullptr &&
           t->ne[0] == plan.n_kv &&
           t->ne[1] == (int64_t) n_tokens/n_stream &&
           t->ne[2] == 1 &&
           t->ne[3] == n_stream;
}

static bool dsv4_can_reuse_comp_input(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    bool res = true;
    res &= dsv4_can_reuse_tensor_1d(inp.state_pos, plan.state_pos.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_src_idxs, plan.state_persist_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_src_idxs, plan.state_restore_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_read_idxs, plan.state_read_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_idxs, plan.state_write_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_pos, plan.state_write_pos.size());
    res &= dsv4_can_reuse_kq_mask(inp.kq_mask, plan, n_tokens, n_stream);

    return res;
}

static ggml_tensor * dsv4_build_input_1d(
        ggml_context * ctx,
        ggml_type type,
        int64_t ne0,
        const std::string & name) {
    if (ne0 == 0) {
        return nullptr;
    }

    ggml_tensor * res = ggml_new_tensor_1d(ctx, type, ne0);
    ggml_set_input(res);
    ggml_set_name(res, name.c_str());

    return res;
}

static void dsv4_build_comp_inputs(
        ggml_context * ctx,
        llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        const llama_cparams & cparams,
        int64_t n_stream) {
    inp.state_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_pos.size(), std::string("dsv4_") + name + "_state_pos");
    inp.state_persist_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_src_idxs.size(), std::string("dsv4_") + name + "_state_persist_src_idxs");
    inp.state_persist_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_dst_idxs.size(), std::string("dsv4_") + name + "_state_persist_dst_idxs");
    inp.state_restore_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_src_idxs.size(), std::string("dsv4_") + name + "_state_restore_src_idxs");
    inp.state_restore_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_dst_idxs.size(), std::string("dsv4_") + name + "_state_restore_dst_idxs");
    inp.state_snapshot_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_src_idxs.size(), std::string("dsv4_") + name + "_state_snapshot_src_idxs");
    inp.state_snapshot_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_dst_idxs.size(), std::string("dsv4_") + name + "_state_snapshot_dst_idxs");
    inp.state_read_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_read_idxs.size(), std::string("dsv4_") + name + "_state_read_idxs");
    inp.state_write_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I64, plan.state_write_idxs.size(), std::string("dsv4_") + name + "_state_write_idxs");
    inp.state_write_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_write_pos.size(), std::string("dsv4_") + name + "_state_write_pos");

    if (plan.n_kv > 0) {
        const int64_t n_tokens = (int64_t) plan.n_visible.size();

        GGML_ASSERT(n_stream > 0);
        GGML_ASSERT(n_tokens%n_stream == 0);

        inp.kq_mask = ggml_new_tensor_4d(ctx, (strcmp(name, "lid") == 0 || cparams.flash_attn) ? GGML_TYPE_F16 : GGML_TYPE_F32, plan.n_kv, n_tokens/n_stream, 1, n_stream);
        ggml_set_input(inp.kq_mask);
        ggml_set_name(inp.kq_mask, (std::string("dsv4_") + name + "_kq_mask").c_str());
    }
}

void llm_graph_input_dsv4_raw::set_input(const llama_ubatch * ubatch) {
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->set_input_k_idxs(self_k_idxs);
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
    }

    if (self_k_idxs_full && self_k_idxs_full->buffer) {
        mctx->set_input_k_idxs_full(self_k_idxs_full, ubatch);
    }

    if (self_attn_mask_full.raw && self_attn_mask_full.raw->buffer) {
        mctx->set_input_attn_mask_full(self_attn_mask_full, ubatch, cparams.causal_attn);
    }

    if (self_attn_mask_idx.raw && self_attn_mask_idx.raw->buffer) {
        mctx->set_input_attn_mask_idx(self_attn_mask_idx.raw, ubatch, idx_n_window);
    }
}

void llm_graph_input_dsv4::set_input(const llama_ubatch * ubatch) {
    const auto & plan_csa = mctx->get_csa_plan(*ubatch);
    const auto & plan_hca = mctx->get_hca_plan(*ubatch);
    const auto & plan_lid = mctx->get_lid_plan(*ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    inp_raw->mctx = mctx->get_raw();
    inp_raw->set_input(ubatch);

    dsv4_set_comp_inputs(inp_csa, plan_csa, "csa", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_hca, plan_hca, "hca", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_lid, plan_lid, "lid", debug > 0, ubatch->n_tokens, n_stream);
}

bool llm_graph_input_dsv4::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx);

    this->mctx = mctx;
    inp_raw->mctx = mctx->get_raw();

    bool res = true;

    const auto & plan_csa = mctx->get_csa_plan(params.ubatch);
    const auto & plan_hca = mctx->get_hca_plan(params.ubatch);
    const auto & plan_lid = mctx->get_lid_plan(params.ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    const auto * raw_ctx = mctx->get_raw();
    inp_raw->mctx = raw_ctx;

    if (inp_raw->self_k_idxs && inp_raw->self_k_idxs->buffer) {
        res &= inp_raw->self_k_idxs->ne[0] == raw_ctx->get_n_write();
    }
    if (inp_raw->self_attn_mask.raw && inp_raw->self_attn_mask.raw->buffer) {
        res &= dsv4_can_reuse_raw_kq_mask(inp_raw->self_attn_mask.raw, raw_ctx, params.ubatch, n_stream);
    }
    if (inp_raw->blk_used) {   // fork: the window layers' blocks cut their K ranges for these cells
        res &= rel_run_fork(raw_ctx, inp_raw->self_attn_mask.raw, params.ubatch, params.cparams) == inp_raw->blk_run;
    }
    if (inp_raw->self_k_idxs_full && inp_raw->self_k_idxs_full->buffer) {
        res &= inp_raw->self_k_idxs_full->ne[0] == params.ubatch.n_tokens;
    }
    if (inp_raw->self_attn_mask_full.raw && inp_raw->self_attn_mask_full.raw->buffer) {
        const ggml_tensor * kq_mask = inp_raw->self_attn_mask_full.raw;
        res &= kq_mask->ne[0] == raw_ctx->get_n_kv_full();
        res &= kq_mask->ne[1] == params.ubatch.n_tokens/n_stream;
        res &= kq_mask->ne[3] == n_stream;
    }

    res &= dsv4_can_reuse_comp_input(inp_csa, plan_csa, params.ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_hca, plan_hca, params.ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_lid, plan_lid, params.ubatch.n_tokens, n_stream);

    return res;
}

void llm_graph_input_attn_cross::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(cross_attn_mask.raw);

    const int64_t n_enc    = cross_attn_mask.raw->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(cross_attn_mask.raw->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    const auto fill_mask = [&](auto * data) {
        using T = std::remove_reference_t<decltype(*data)>;
        for (int i = 0; i < n_tokens; ++i) {
            GGML_ASSERT(!cross->seq_ids_enc.empty() && "llama_encode must be called first");
            for (int j = 0; j < n_enc; ++j) {
                float f = -INFINITY;

                for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                    const llama_seq_id seq_id = ubatch->seq_id[i][s];

                    if (cross->seq_ids_enc[j].find(seq_id) != cross->seq_ids_enc[j].end()) {
                        f = 0.0f;
                    }
                }

                data[i*n_enc + j] = llama_cast<T>(f);
            }
        }
    };

    if (cross_attn_mask.raw->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) cross_attn_mask.raw->data);
    } else {
        fill_mask((float *) cross_attn_mask.raw->data);
    }
}

void llm_graph_input_mem_hybrid::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
    mctx->get_attn()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);

    // kv_rows and the mask stay unallocated if all attention layers have their own (e.g. qwen4exp QSA)
    mctx->get_attn()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask, mctx->get_attn(), params.ubatch, params.cparams);

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->rs_in_place == mctx->get_recr()->get_rs_in_place();
    res &= inp_rs->rs_plain == mctx->get_recr()->get_rs_plain();

    return res;
}

// TODO: Hybrid input classes are a bit redundant.
// Instead of creating a hybrid input, the graph can simply create 2 separate inputs.
// Refactoring is required in the future.
void llm_graph_input_mem_hybrid_k::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);

    // leave the mask unallocated if all attention layers have their own (e.g. glm5-next DSA)
    if (inp_attn->self_attn_mask.raw->buffer) {
        mctx->get_attn()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_k::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_kq_mask(inp_attn->self_attn_mask.raw, mctx->get_attn(), params.ubatch, params.cparams);

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->rs_in_place == mctx->get_recr()->get_rs_in_place();
    res &= inp_rs->rs_plain == mctx->get_recr()->get_rs_plain();

    return res;
}

void llm_graph_input_mem_hybrid_iswa::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);
    }

    if (inp_attn->self_attn_mask.raw && inp_attn->self_attn_mask.raw->buffer) {
        attn_ctx->get_base()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);
    }

    if (inp_attn->self_attn_mask_swa.raw && inp_attn->self_attn_mask_swa.raw->buffer) {
        attn_ctx->get_swa()->set_input_attn_mask(inp_attn->self_attn_mask_swa, ubatch, cparams.causal_attn);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask, attn_ctx->get_base(), params.ubatch, params.cparams);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        res &= inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask_swa, attn_ctx->get_swa(), params.ubatch, params.cparams);

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->rs_in_place == mctx->get_recr()->get_rs_in_place();
    res &= inp_rs->rs_plain == mctx->get_recr()->get_rs_plain();

    return res;
}

void llm_graph_input_mem_hybrid_iswa_rel::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);
    }

    if (inp_attn->self_attn_mask.raw && inp_attn->self_attn_mask.raw->buffer) {
        attn_ctx->get_base()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    }

    if (self_rel_pos && self_rel_pos->buffer) {
        attn_ctx->get_base()->set_input_relative_pos(self_rel_pos, ubatch, extent);
    }
    if (self_kv_pos && self_kv_pos->buffer) {
        attn_ctx->get_base()->set_input_kv_pos(self_kv_pos, ubatch);
    }
    if (self_tok_pos && self_tok_pos->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(self_tok_pos->buffer));
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) { ((int32_t *) self_tok_pos->data)[i] = ubatch->pos[i]; }
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);
    }

    if (inp_attn->self_attn_mask_swa.raw && inp_attn->self_attn_mask_swa.raw->buffer) {
        attn_ctx->get_swa()->set_input_attn_mask(inp_attn->self_attn_mask_swa, ubatch, cparams.causal_attn);
    }

    if (self_rel_pos_swa && self_rel_pos_swa->buffer) {
        attn_ctx->get_swa()->set_input_relative_pos(self_rel_pos_swa, ubatch, extent_swa);
    }
    if (self_kv_pos_swa && self_kv_pos_swa->buffer) {
        attn_ctx->get_swa()->set_input_kv_pos(self_kv_pos_swa, ubatch);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_iswa_rel::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    const auto * attn_ctx = mctx->get_attn();

    // the masks are always dense, see build_inp_mem_hybrid_iswa_rel()

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_kq_mask(inp_attn->self_attn_mask.raw, attn_ctx->get_base(), params.ubatch, params.cparams);

    if (run_used) {   // fork: the blocks' K/V ranges were cut for these cells
        res &= rel_run_fork(attn_ctx->get_base(), inp_attn->self_attn_mask.raw, params.ubatch, params.cparams) == run;
    }

    if (self_rel_pos) {
        res &= self_rel_pos->ne[0] == attn_ctx->get_base()->get_n_kv();
        res &= self_rel_pos->ne[1] == params.ubatch.n_tokens;
    } else {
        res &= self_kv_pos->ne[0] == attn_ctx->get_base()->get_n_kv() && self_tok_pos->ne[0] == params.ubatch.n_tokens;
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        res &= inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_kq_mask(inp_attn->self_attn_mask_swa.raw, attn_ctx->get_swa(), params.ubatch, params.cparams);

    if (run_used_swa) {   // fork: the blocks' K/V ranges were cut for these cells
        res &= rel_run_fork(attn_ctx->get_swa(), inp_attn->self_attn_mask_swa.raw, params.ubatch, params.cparams) == run_swa;
    }
    if (inp_attn->blk_used_swa) {   // the window blocks of the indexed-bias path
        res &= rel_run_fork(attn_ctx->get_swa(), inp_attn->self_attn_mask_swa.raw, params.ubatch, params.cparams) == inp_attn->blk_run_swa;
    }

    if (self_rel_pos_swa) {
        res &= self_rel_pos_swa->ne[0] == attn_ctx->get_swa()->get_n_kv();
        res &= self_rel_pos_swa->ne[1] == params.ubatch.n_tokens;
    } else {
        res &= self_kv_pos_swa->ne[0] == attn_ctx->get_swa()->get_n_kv();
    }

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->rs_in_place == mctx->get_recr()->get_rs_in_place();
    res &= inp_rs->rs_plain == mctx->get_recr()->get_rs_plain();

    return res;
}

void llama_sampler_inputs_fork(struct llama_sampler * smpl, std::vector<std::vector<ggml_tensor *>> & st, size_t & at, bool save);   // llama-sampler.cpp (no header edit)
namespace {
struct input_sampling_kept : llm_graph_input_sampling {   // fork: with the samplers' input tensors of this graph
    using llm_graph_input_sampling::llm_graph_input_sampling;
    std::map<llama_seq_id, std::vector<std::vector<ggml_tensor *>>> inps;
    void set_input(const llama_ubatch * ubatch) override {
        for (auto & [id, st] : inps) { size_t at = 0; llama_sampler_inputs_fork(samplers.at(id), st, at, false); }
        llm_graph_input_sampling::set_input(ubatch);
    }
};
}
void llm_graph_input_sampling::set_input(const llama_ubatch * ubatch) {
    // set the inputs only for the active samplers in the current ubatch
    std::unordered_set<llama_seq_id> active_samplers;
    for (uint32_t i = 0; i < ubatch->n_tokens; i++) {
        if (ubatch->output[i]) {
            llama_seq_id seq_id = ubatch->seq_id[i][0];
            active_samplers.insert(seq_id);
        }
    }

    for (auto seq_id : active_samplers) {
        if (samplers.find(seq_id) == samplers.end()) {
            continue;
        }

        auto & sampler = samplers[seq_id];

        if (sampler->iface->backend_set_input) {
            sampler->iface->backend_set_input(sampler);
        }
    }
}

bool llm_graph_input_sampling::can_reuse(const llm_graph_params & params) {
    if (samplers.size() != params.samplers.size()) {
        return false;
    }

    for (const auto & [seq_id, sampler] : params.samplers) {
        if (samplers[seq_id] != sampler) {
            return false;
        }
    }

    return true;
}

//
// llm_graph_result
//

llm_graph_result::llm_graph_result(int64_t max_nodes) : max_nodes(max_nodes) {
    reset();

    const char * LLAMA_GRAPH_RESULT_DEBUG = getenv("LLAMA_GRAPH_RESULT_DEBUG");
    debug = LLAMA_GRAPH_RESULT_DEBUG ? atoi(LLAMA_GRAPH_RESULT_DEBUG) : 0;
}

int64_t llm_graph_result::get_max_nodes() const {
    return max_nodes;
}

void llm_graph_result::set_max_nodes(int64_t max_nodes) {
    this->max_nodes = max_nodes;
}

GGML_FORK_API void * ggml_lazy_alloc_fork(size_t n);   // ggml-backend.cpp
GGML_FORK_API void   ggml_lazy_free_fork(void * p);
void llm_graph_result::lazy_del_fork::operator()(uint8_t * p) const { ggml_lazy_free_fork(p); }

void llm_graph_result::reset() {
    t_inp_tokens  = nullptr;
    t_inp_embd    = nullptr;
    t_logits      = nullptr;
    t_embd        = nullptr;
    t_embd_pooled = nullptr;
    t_embd_span   = nullptr;
    t_h_nextn     = nullptr;
    t_mtp_dsa_sel  = nullptr;
    t_mtp_dsa_mask = nullptr;

    t_dfly_cells.clear();
    t_dfly_tokens = nullptr;
    t_dfly_conf   = nullptr;

    t_layer_inp.resize(LLAMA_MAX_LAYERS + 1);
    std::fill(t_layer_inp.begin(), t_layer_inp.end(), nullptr);

    t_sampled.clear();
    t_sampled_probs.clear();
    t_sampled_logits.clear();
    t_candidates.clear();
    t_sampling_all.clear();
    t_moe_ids.clear();
    t_lm_carry_fork.clear();

    params = {};

    inputs.clear();
    fused_nodes.clear();
    hdmd_inputs.clear();

    const size_t meta_size = ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    if (meta_size != buf_compute_meta_size) {
        // not make_unique: it would zero the whole reserve and make its pages resident
        buf_compute_meta.reset((uint8_t *) ggml_lazy_alloc_fork(meta_size));   // fork: committed when touched (Windows: the commit is the RAM without a page file)
        GGML_ASSERT(buf_compute_meta && "graph meta buffer");
        buf_compute_meta_size = meta_size;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ buf_compute_meta_size,
        /*.mem_buffer =*/ buf_compute_meta.get(),
        /*.no_alloc   =*/ true,
    };

    ctx_compute.reset(ggml_init(params));

    gf = ggml_new_graph_custom(ctx_compute.get(), max_nodes, false);
}

void llm_graph_result::set_inputs(const llama_ubatch * ubatch) {
    static const bool dbg = getenv("LLAMA_SPLIT_CTL_DEBUG") != nullptr;   // fork: which input a big pass's start waits for
    static const bool st = getenv("LLAMA_STEP_TIME") != nullptr;           // dev: per input type, us a one-token call
    static std::map<std::string, int64_t> st_us; static int64_t st_n = 0;
    for (auto & input : inputs) {
        const int64_t t0 = (dbg || st) ? ggml_time_us() : 0;
        input->set_input(ubatch);
        if (st && ubatch->n_tokens <= 8) { st_us[std::to_string(ubatch->n_tokens) + "t " + typeid(*input).name()] += ggml_time_us() - t0; }
        if (dbg && ubatch->n_tokens >= 1024 && ggml_time_us() - t0 >= 2000) {
            LLAMA_LOG_WARN("prefill split: input %s of %u tokens took %.1f ms\n", typeid(*input).name(), ubatch->n_tokens, (ggml_time_us() - t0) / 1e3);
        }
    }
    if (st && ubatch->n_tokens <= 8 && ++st_n == 256) {   // the calls of 1 to 8 tokens (draft steps, catch-ups, verify calls), per token count
        std::string line;
        for (auto & [k, v] : st_us) { if (v >= 256) { line += " " + k + " " + std::to_string(v / 256) + ","; } }
        LLAMA_LOG_WARN("set_inputs (us over 256 calls of 1 to 8 tokens, by token count):%s\n", line.c_str());
        st_us.clear(); st_n = 0;
    }
}

void llm_graph_result::set_outputs(const llm_graph_params & params) {
    if (t_logits != nullptr) {
        ggml_set_output(t_logits);
    }
    if (t_embd != nullptr) {
        ggml_set_output(t_embd);
    }
    if (t_embd_pooled != nullptr) {
        ggml_set_output(t_embd_pooled);
    }
    if (t_embd_span != nullptr) {
        ggml_set_output(t_embd_span);
    }
    if (t_h_nextn != nullptr) {
        ggml_set_output(t_h_nextn);
    }
    if (t_mtp_dsa_sel != nullptr) {
        ggml_set_output(t_mtp_dsa_sel);
    }
    if (t_mtp_dsa_mask != nullptr) {
        ggml_set_output(t_mtp_dsa_mask);
    }
    {
        const auto & embeddings_layer_inp = params.cparams.embeddings_layer_inp;
        for (size_t il = 0; il < embeddings_layer_inp.size() && !params.cparams.embeddings_layer_inp_dev; ++il) {
            if (embeddings_layer_inp[il]) {
                bool llama_layer_inp_probing_fork();   // llama-context.cpp (no header edit)
                if (t_layer_inp[il] == nullptr && llama_layer_inp_probing_fork()) {
                    continue;   // the graph of llama_layer_inp_recorded_fork is only looked at: the draft that asked is refused, no pass runs with this layer wanted
                }
                GGML_ASSERT(t_layer_inp[il] != nullptr && "layer input tensor is null");
                // fork: a ubatch longer than embeddings_layer_inp_last keeps only its last rows as the output, as a copy, so only those are copied
                // out. The copy runs at the end of the graph, so the whole tensor still lives to the end: a model whose layer inputs are big takes
                // only the last rows itself (deepseek4.cpp: DeepSeek-V4.1 + DSpark, 3 layers x 320 MiB at a 16384-row pass)
                const int64_t last = params.cparams.embeddings_layer_inp_last;
                ggml_tensor * t = t_layer_inp[il];
                if (last > 0 && t->ne[1] > last && ggml_n_dims(t) <= 2 && ggml_is_contiguous(t)) {
                    ggml_context * ctx = ctx_compute.get();
                    t = ggml_cont(ctx, ggml_view_2d(ctx, t, t->ne[0], last, t->nb[1], (size_t) (t->ne[1] - last) * t->nb[1]));
                    ggml_build_forward_expand(gf, t);
                    t_layer_inp[il] = t;
                }
                ggml_set_output(t);
            }
        }
    }
    // the chains are read on the host after compute, so keep every one alive
    for (auto * tensor : t_sampling_all) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
}

bool llm_graph_result::can_reuse(const llm_graph_params & params) {
    if (!this->params.allow_reuse(params)) {
        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: cannot reuse graph due to incompatible graph parameters\n", __func__);
        }

        return false;
    }

    if (debug > 1) {
        LLAMA_LOG_DEBUG("%s: checking compatibility of %d inputs:\n", __func__, (int) inputs.size());
    }

    bool res = true;

    for (auto & input : inputs) {
        const bool cur = input->can_reuse(params);

        static const bool why_on = getenv("LLAMA_GRAPH_WHY") != nullptr;   // fork: which input no longer fits (llama-context.cpp logs the rebuild and its cost)
        if (why_on && !cur) { LLAMA_LOG_WARN("graph-why: %u tokens: refused by %s\n", params.ubatch.n_tokens, typeid(*input).name()); }

        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: can_reuse = %d\n", "placeholder", cur);
        }

        res = res && cur;
    }

    if (debug > 0) {
        LLAMA_LOG_DEBUG("%s: can reuse graph = %d\n", __func__, res);
    }

    return res;
}

llm_graph_input_i * llm_graph_result::add_input(llm_graph_input_ptr input) {
    inputs.emplace_back(std::move(input));
    return inputs.back().get();
}

void llm_graph_result::add_fused_node(llm_graph_fused_node result) {
    fused_nodes.push_back(result);
}

ggml_tensor * llm_graph_result::get_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot) const {
    const auto it = hdmd_inputs.find({ cur, rot });
    return it == hdmd_inputs.end() ? nullptr : it->second;
}

void llm_graph_result::set_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot, ggml_tensor * res) {
    hdmd_inputs[{ cur, rot }] = res;
}

void llm_graph_result::set_params(const llm_graph_params & params) {
    this->params = params;
}

//
// llm_graph_context
//

// fork: one number per graph build. A builder at the same address as the one before (the next graph of a context) is a new graph: state kept per graph
// (the early router's inputs, hist in build_moe_ffn) must not survive into it, its tensors are gone and their memory holds the new graph's
static std::atomic<uint64_t> g_graph_gen_fork { 0 };

llm_graph_context::llm_graph_context(const llm_graph_params & params) :
    model            (*params.model),
    hparams          (model.hparams),
    cparams          (params.cparams),
    ubatch           (params.ubatch),
    prec_policy      (model.prec_policy),
    n_embd           (hparams.n_embd),
    n_layer          (hparams.n_layer()),
    n_layer_nextn    (hparams.n_layer_nextn),
    n_rot            (hparams.n_rot()),
    n_ctx            (cparams.n_ctx),
    n_head           (hparams.n_head()),
    n_head_kv        (hparams.n_head_kv()),
    n_embd_head_k    (hparams.n_embd_head_k()),
    n_embd_k_gqa     (hparams.n_embd_k_gqa()),
    n_embd_head_v    (hparams.n_embd_head_v()),
    n_embd_v_gqa     (hparams.n_embd_v_gqa()),
    n_expert         (hparams.n_expert),
    n_expert_used    (hparams.n_expert_used()),
    freq_base        (cparams.rope_freq_base),
    freq_scale       (cparams.rope_freq_scale),
    ext_factor       (cparams.yarn_ext_factor),
    attn_factor      (cparams.yarn_attn_factor),
    beta_fast        (cparams.yarn_beta_fast),
    beta_slow        (cparams.yarn_beta_slow),
    norm_eps         (hparams.f_norm_eps),
    norm_rms_eps     (hparams.f_norm_rms_eps),
    n_tokens         (ubatch.n_tokens),
    n_outputs        (params.n_outputs),
    n_ctx_orig       (cparams.n_ctx_orig_yarn),
    pooling_type     (cparams.pooling_type),
    rope_type        (hparams.rope_type),
    sched            (params.sched),
    backend_cpu      (params.backend_cpu),
    cvec             (params.cvec),
    loras            (params.loras),
    mctx             (params.mctx),
    cross            (params.cross),
    moe_cache        (params.moe_cache),
    hdmd             (model.hdmd.rot.empty() ? nullptr : &model.hdmd),
    layer_inp_dev    (params.layer_inp_dev),
    layer_inp_src    (params.layer_inp_src),
    h_nextn_dev      (params.h_nextn_dev),
    h_nextn_src      (params.h_nextn_src),
    w_scales         (params.w_scales),
    samplers         (params.samplers),
    cb_func          (params.cb),
    res              (params.res),
    ctx0             (res->get_ctx()),
    gf               (res->get_gf()) {
        res->set_params(params);
        g_graph_gen_fork.fetch_add(1, std::memory_order_relaxed);

        // the MoE cache banks in the compute buffer must be the first tensors of the graph
        if (moe_cache) {
            moe_cache->build_borrow(*this, params.gtype != LLM_GRAPH_TYPE_ENCODER);
        }
    }

void llm_graph_context::cb(ggml_tensor * cur, const char * name, int il) const {
    if (cb_func) {
        cb_func(ubatch, cur, name, il);
    }
}



ggml_tensor * llm_graph_context::build_cvec(
         ggml_tensor * cur,
                 int   il) const {
    return cvec->apply_to(ctx0, cur, il);
}

ggml_tensor * llm_graph_context::build_hadamard_input(
          ggml_tensor * w,
          ggml_tensor * cur) const {
    if (!hdmd) {
        return cur;
    }
    const auto it = hdmd->rot.find(w);
    if (it == hdmd->rot.end()) {
        return cur;
    }
    const auto & t = it->second;
    if (ggml_tensor * x = res->get_hdmd_input(cur, t.rot)) {
        return x;
    }
    ggml_tensor * x = cur;
    if (t.perm_rep > 1) {
        // tiled [hd, nk, rep] -> grouped [hd, rep, nk] feature order
        x = ggml_is_contiguous(x) ? x : ggml_cont(ctx0, x);
        const int64_t ne1 = x->ne[1], ne2 = x->ne[2], ne3 = x->ne[3];
        x = ggml_reshape_4d(ctx0, x, t.perm_hd, t.perm_nk, t.perm_rep, ne1*ne2*ne3);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3));
        x = ggml_reshape_4d(ctx0, x, t.perm_hd*t.perm_nk*t.perm_rep, ne1, ne2, ne3);
    }
    if (t.signs) {
        x = ggml_mul(ctx0, x, t.signs);
    }
    x = llama_mul_mat_hadamard(ctx0, x, t.rot);
    res->set_hdmd_input(cur, t.rot, x);
    return x;
}

static ggml_tensor * build_rope_impl(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * pos, const llama_hparams & hparams, const llama_rope_params & rp) {
    if (rp.n_rot == 0) {
        return cur;
    }

    if (rp.type & GGML_ROPE_TYPE_MROPE) {
        int sections[GGML_MROPE_SECTIONS];
        std::copy(hparams.rope_sections.begin(), hparams.rope_sections.end(), sections);

        return ggml_rope_multi(ctx, cur, pos, rp.factors,
                rp.n_rot, sections, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    return ggml_rope_ext(ctx, cur, pos, rp.factors,
            rp.n_rot, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
}

ggml_tensor * llm_graph_context::build_rope(ggml_tensor * cur, ggml_tensor * pos, int il) const {
    return build_rope_impl(ctx0, cur, pos, hparams, model.get_rope_params(cparams, il));
}

ggml_tensor * llm_graph_context::build_rope_indexer(ggml_tensor * cur, ggml_tensor * pos, int il) const {
    const llama_rope_params rp = model.get_rope_params_indexer(cparams, il);

    ggml_tensor * res = build_rope_impl(ctx0, cur, pos, hparams, rp);

    return rp.n_rot > 0 && rp.n_offs > 0 ? ggml_rope_set_offset(res, rp.n_offs) : res;
}

ggml_tensor * llm_graph_context::get_weight_scale(const ggml_tensor * w) const {
    ggml_tensor * s = w_scales ? w_scales->get(w) : nullptr;
    // weights shared from the target model
    if (s == nullptr && cparams.ctx_other) {
        s = llama_get_model(cparams.ctx_other)->w_scales.get(w);
    }
    return s;
}

ggml_tensor * llm_graph_context::get_input_scale(const ggml_tensor * w) const {
    ggml_tensor * s = w_scales ? w_scales->get_input(w) : nullptr;
    // weights shared from the target model
    if (s == nullptr && cparams.ctx_other) {
        s = llama_get_model(cparams.ctx_other)->w_scales.get_input(w);
    }
    return s;
}

ggml_tensor * llm_graph_context::build_lora_mm(
          ggml_tensor * w,
          ggml_tensor * cur) const {
    // a Hadamard-folded weight reads the transformed input; a LoRA delta lives in the primal basis and reads `cur`
    ggml_tensor * cur_mm = build_hadamard_input(w, cur);
    ggml_tensor * res = ggml_mul_mat_ext(ctx0, w, cur_mm, get_weight_scale(w), get_input_scale(w));

    if (w->type == GGML_TYPE_NVFP4) {
        ggml_prec_set_acc(res, GGML_PREC_BF16);
    }

    prec_policy.apply(res, w);

    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        const float adapter_scale = lora.second;
        const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

        ggml_tensor * ab_cur = ggml_mul_mat(
                ctx0, lw->b,
                ggml_mul_mat(ctx0, lw->a, cur)
                );

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }

    return res;
}

// fork: in a multi-GPU prompt split each card computes its share of a layer's experts (mm_id_backend set): its ids hold -1 in the slots whose expert
// another card computes. The matmul skips them (op_params[1]: their rows come out zero), but a gather BY those ids (per-expert weight scales, expert
// biases) reads row -1, i.e. the bytes in front of the gathered tensor in the graph buffer: whatever another tensor left there. 0 x NaN is NaN:
// Qwen3.8-Flash-Next (per-expert scales, GSQ-RCO) answered '!!!!' after long prompts whenever the planner gave the helper card a few experts in some
// layers, and never with no helper experts or with one card; which runs failed depended on what happened to lie in front of the scale tensor.
// The gathers take the ids clamped to a real expert: the rows they scale or shift are the zero rows of skipped slots, any expert is right.
// fork: set while the expert cache's host chain is built (build_moe_ffn, mc_bell): its ids are the picks the card lacks, -1 for the others, so a per-expert
// scale gathered by them takes the clamp below (moe_ids_for_gather) as a card's share does
static thread_local bool g_mm_id_neg_fork = false;
static ggml_tensor * moe_ids_for_gather(ggml_context * ctx, ggml_tensor * ids, int64_t n_expert, ggml_backend_sched_t sched, ggml_backend_t b) {
    ggml_tensor * f = ggml_cast(ctx, ids, GGML_TYPE_F32);
    ggml_tensor * c = ggml_clamp(ctx, f, 0.0f, (float) (n_expert - 1));
    ggml_tensor * i = ggml_cast(ctx, c, GGML_TYPE_I32);
    if (sched && b) {
        for (ggml_tensor * t : { f, c, i }) { ggml_backend_sched_set_tensor_backend(sched, t, b); }
    }
    return i;
}

llm_graph_amax_src1 llm_graph_context::build_amax_src1_f16(
          ggml_tensor * cur) const {
    llm_graph_amax_src1 result = {
        /*.res     =*/ cur,
        /*.scale_s =*/ nullptr,
    };

    const int64_t n_embd = cur->ne[0];

    // amax = max|cur| along the rows for each [expert, token] -> [1, n_expert, n_tokens]
    ggml_tensor * ab = ggml_abs(ctx0, cur);
    ggml_tensor * amax = ggml_pool_1d(ctx0, ab, GGML_OP_POOL_MAX, n_embd, n_embd, 0);

    // ref: https://github.com/ggml-org/llama.cpp/pull/26223
    constexpr float k_log2_e = 1.4426950408889634f; // 1 / ln(2)
    constexpr float k_ln_2   = 0.6931471805599453f;

    ggml_tensor * e;
    // note: this can technically be:
    // e = ggml_scale(ctx0, amax, 1.0f/32768.0f);
    // but we leave x32 headroom for the F16 sums of 32 values in Q8 activation blocks
    e = ggml_scale(ctx0, amax, 1.0f/1024.0f);
    e = ggml_log  (ctx0, e);
    e = ggml_scale(ctx0, e, k_log2_e);
    e = ggml_ceil (ctx0, e);
    e = ggml_clamp(ctx0, e, 0.0f, 127.0f);
    e = ggml_scale(ctx0, e, k_ln_2);
    e = ggml_exp  (ctx0, e);

    result = {
        /*.res     =*/ ggml_div(ctx0, cur, e),
        /*.scale_s =*/ e,
    };

    return result;
}

void llm_graph_context::set_prec_mm_id(ggml_tensor * res, const ggml_tensor * w) const {
    if (w->type == GGML_TYPE_NVFP4) {
        ggml_prec_set_acc(res, GGML_PREC_BF16);
    }

    // after the NVFP4 default, so that the policy can request a higher precision
    prec_policy.apply(res, w);
}

ggml_tensor * llm_graph_context::build_lora_mm_id(
          ggml_tensor * w,   // ggml_tensor * as
          ggml_tensor * cur, // ggml_tensor * b
          ggml_tensor * ids,
          ggml_tensor * slots,
                 bool   cached,
                  int   il) const {
    ggml_tensor * w_s = get_weight_scale(w);
    ggml_tensor * x_s = get_input_scale(w);
    // as in build_lora_mm: the folded weight reads the transformed input, the LoRA delta reads `cur`
    ggml_tensor * cur_mm = build_hadamard_input(w, cur);
    // the experts in the MoE cache are selected by their slots
    ggml_tensor * res = slots == nullptr ?
        moe_mul_mat_id_fork(ctx0, w, cur_mm, ids) :
        moe_mul_mat_id_fork(ctx0, cached ? moe_cache->get_experts(w, il) : w, cur_mm, slots);
    if (mm_id_backend) {
        ggml_fork_mmid_set_neg_ids(res); // ids may be -1: zero the output first
        if (mm_id_hi > mm_id_lo) { ggml_fork_mmid_set_range(res, mm_id_lo, mm_id_hi); }
        ggml_backend_sched_set_tensor_backend(sched, res, mm_id_backend);
    }

    set_prec_mm_id(res, w);

    if (slots != nullptr && cached) {
        moe_cache->set_matmul_backend(*this, res, w, il);
    }

    // fork: the weight scale multiplies the product here, gathered by expert id (the cache's slots are no expert ids, so no in-op scale as ggml_mul_mat_id_ext).
    // The input scale x_s only sets the range a kernel quantizes x to (x / x_s, the product times x_s); these kernels quantize x per block: not read.
    GGML_UNUSED(x_s);
    if (w_s) {   // [1], [n_expert] or [n_out, n_expert]: moe_expert_scale_fork; -1 ids: see moe_ids_for_gather
        const int64_t n_expert = w_s->ne[1] > 1 ? w_s->ne[1] : w_s->ne[0];
        res = moe_expert_scale_fork(ctx0, res, w_s, mm_id_backend || g_mm_id_neg_fork ? moe_ids_for_gather(ctx0, ids, n_expert, sched, mm_id_backend) : ids,
                                    [](ggml_tensor * t) { return t; });
    }
    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        const float alpha = lora.first->alpha;
        const float rank  = (float) lw->b->ne[0];
        const float scale = alpha ? lora.second * alpha / rank : lora.second;

        ggml_tensor * ab_cur = ggml_mul_mat_id(
                ctx0, lw->b,
                ggml_mul_mat_id(ctx0, lw->a, cur, ids),
                ids
                );

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }

    return res;
}

ggml_tensor * llm_graph_context::build_norm(
         ggml_tensor * cur,
         ggml_tensor * mw,
         ggml_tensor * mb,
       llm_norm_type   type,
                 int   il) const {
    switch (type) {
        case LLM_NORM:       cur = ggml_norm    (ctx0, cur, hparams.f_norm_eps);     break;
        case LLM_NORM_RMS:   cur = ggml_rms_norm(ctx0, cur, hparams.f_norm_rms_eps); break;
        case LLM_NORM_GROUP:
            {
                cur = ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, cur->ne[1]);
                cur = ggml_group_norm(ctx0, cur, hparams.n_norm_groups, hparams.f_norm_group_eps);
                cur = ggml_reshape_2d(ctx0, cur, cur->ne[0],    cur->ne[2]);
            } break;
    }

    if (mw || mb) {
        cb(cur, "norm", il);
    }

    if (mw) {
        cur = ggml_mul(ctx0, cur, mw);
        if (mb) {
            cb(cur, "norm_w", il);
        }
    }

    if (mb) {
        cur = ggml_add(ctx0, cur, mb);
    }

    return cur;
}


llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
                  int64_t   n_head,
                  int64_t   n_head_kv,
                      int   il) const {
    return build_qkv(layer, cur,
            n_embd_head, n_head,
            n_embd_head, n_head_kv,
            n_embd_head, n_head_kv,
            il);
}

llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head_q,
                  int64_t   n_head_q,
                  int64_t   n_embd_head_k,
                  int64_t   n_head_k,
                  int64_t   n_embd_head_v,
                  int64_t   n_head_v,
                      int   il,
                     bool   reshape) const {
    const int64_t n_embd_q = n_embd_head_q * n_head_q;
    const int64_t n_tokens = cur->ne[1];   // fork: the rows given (a dense split range has fewer than the graph: views by the graph's count overran it, Ergo)
    const int64_t n_embd_k = n_embd_head_k * n_head_k;

    ggml_tensor * Qcur, * Kcur, * Vcur;

    if (layer.wqkv) {
        // fused QKV path
        ggml_tensor * qkv = build_lora_mm(layer.wqkv, cur);
        cb(qkv, "wqkv", il);
        if (layer.wqkv_b) {
            qkv = ggml_add(ctx0, qkv, layer.wqkv_b);
            cb(qkv, "wqkv_b", il);
        } else if (layer.wq_b && layer.wk_b && layer.wv_b) {
            // Fused weights may coexist with separate Q/K/V biases in legacy or custom GGUFs.
            ggml_tensor * qkv_b = ggml_concat(ctx0, ggml_concat(ctx0, layer.wq_b, layer.wk_b, 0), layer.wv_b, 0);
            qkv = ggml_add(ctx0, qkv, qkv_b);
            cb(qkv, "wqkv_b", il);
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            qkv = ggml_clamp(ctx0, qkv, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(qkv, "wqkv_clamped", il);
        }
        if (reshape) {
            Qcur = ggml_view_3d(ctx0, qkv, n_embd_head_q, n_head_q, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_q), qkv->nb[1], 0);
            Kcur = ggml_view_3d(ctx0, qkv, n_embd_head_k, n_head_k, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_k), qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q));
            Vcur = ggml_view_3d(ctx0, qkv, n_embd_head_v, n_head_v, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_v), qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q + n_embd_k));
        } else {
            Qcur = ggml_view_2d(ctx0, qkv, n_embd_q, n_tokens, qkv->nb[1], 0);
            Kcur = ggml_view_2d(ctx0, qkv, n_embd_k, n_tokens, qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q));
            Vcur = ggml_view_2d(ctx0, qkv, n_embd_head_v * n_head_v, n_tokens, qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q + n_embd_k));
        }
        if (!reshape) {
            Qcur = ggml_cont(ctx0, Qcur);
            Kcur = ggml_cont(ctx0, Kcur);
            Vcur = ggml_cont(ctx0, Vcur);
        }
    } else {
        // separate Q/K/V path
        Qcur = build_lora_mm(layer.wq, cur);
        if (reshape) {
            cb(Qcur, "Qcur", il);
        }
        if (layer.wq_b) {
            Qcur = ggml_add(ctx0, Qcur, layer.wq_b);
            if (reshape) {
                cb(Qcur, "Qcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Qcur = ggml_clamp(ctx0, Qcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Qcur, "Qcur_clamped", il);
        }
        Kcur = build_lora_mm(layer.wk, cur);
        if (reshape) {
            cb(Kcur, "Kcur", il);
        }
        if (layer.wk_b) {
            Kcur = ggml_add(ctx0, Kcur, layer.wk_b);
            if (reshape) {
                cb(Kcur, "Kcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Kcur = ggml_clamp(ctx0, Kcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Kcur, "Kcur_clamped", il);
        }
        Vcur = build_lora_mm(layer.wv, cur);
        if (reshape) {
            cb(Vcur, "Vcur", il);
        }
        if (layer.wv_b) {
            Vcur = ggml_add(ctx0, Vcur, layer.wv_b);
            if (reshape) {
                cb(Vcur, "Vcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Vcur = ggml_clamp(ctx0, Vcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Vcur, "Vcur_clamped", il);
        }
        if (reshape) {
            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head_q, n_head_q, n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_k, n_head_k, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head_v, n_head_v, n_tokens);
        }
    }

    if (reshape) {
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
    }

    return { Qcur, Kcur, Vcur };
}


static ggml_tensor * build_relu_clamp(ggml_context * ctx, ggml_tensor * x, float limit) {
    if (limit > 0) {
        x = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, x, 1.0f/limit)), limit);
    }
    return ggml_relu(ctx, x);
}

ggml_tensor * llm_graph_context::build_ffn(
         ggml_tensor * cur,
         ggml_tensor * up,
         ggml_tensor * up_b,
         ggml_tensor * gate,
         ggml_tensor * gate_b,
         ggml_tensor * down,
         ggml_tensor * down_b,
         ggml_tensor * act_scales,
     llm_ffn_op_type   type_op,
   llm_ffn_gate_type   type_gate,
                 int   il) const {
    const llm_arch arch = model.arch;

    ggml_tensor * tmp = up ? build_lora_mm(up, cur) : cur;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        tmp = ggml_add(ctx0, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }

    if (gate) {
        switch (type_gate) {
            case LLM_FFN_SEQ:
                {
                    cur = build_lora_mm(gate, tmp);
                    cb(cur, "ffn_gate", il);
                } break;
            case LLM_FFN_PAR:
                {
                    cur = build_lora_mm(gate, cur);
                    cb(cur, "ffn_gate", il);
                } break;
        }

        if (gate_b) {
            cur = ggml_add(ctx0, cur, gate_b);
            cb(cur, "ffn_gate_b", il);
        }

    } else {
        cur = tmp;
    }

    switch (type_op) {
        case LLM_FFN_SILU:
            if (gate && type_gate == LLM_FFN_PAR) {
                if (il >= 0) {
                    const float limit = hparams.swiglu_clamp_shexp[il];
                    constexpr float eps = 1e-6f;
                    if (limit > eps) {
                        if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_GLM5_NEXT || (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0)) {
                            cur = ggml_swiglu_clamp(ctx0, cur, tmp, limit);
                        } else {
                            tmp = ggml_clamp(ctx0, tmp, -limit, limit);
                            cb(tmp, "ffn_up_clamped", il);
                            ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                            cb(gate_act, "ffn_silu", il);
                            gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                            cb(gate_act, "ffn_silu_clamped", il);
                            cur = ggml_mul(ctx0, gate_act, tmp);
                        }
                        cb(cur, "ffn_swiglu_limited", il);
                        type_gate = LLM_FFN_SEQ;
                        break;
                    }
                }

                cur = ggml_swiglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_swiglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_silu", il);
            } break;
        case LLM_FFN_GELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_geglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_gelu(ctx0, cur);
                cb(cur, "ffn_gelu", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx0, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_GELU_ERF:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_geglu_erf_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu_erf", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_gelu_erf(ctx0, cur);
                cb(cur, "ffn_gelu_erf", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx0, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_RELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_reglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_reglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_relu", il);
            } break;
        case LLM_FFN_RELU_SQR:
            {
                cur = build_relu_clamp(ctx0, cur, hparams.relu_clamp);
                cb(cur, "ffn_relu", il);

                cur = ggml_sqr(ctx0, cur);
                cb(cur, "ffn_sqr(relu)", il);
            } break;
        case LLM_FFN_SWIGLU:
            {
                cur = ggml_swiglu(ctx0, cur);
                cb(cur, "ffn_swiglu", il);
            } break;
        case LLM_FFN_SWIGLU_OAI_MOE:
            if (gate && type_gate == LLM_FFN_PAR) {
                // same alpha/limit constants as gpt-oss
                const float alpha = 1.702f;
                const float limit = 7.0f;
                cur = ggml_swiglu_oai(ctx0, cur, tmp, alpha, limit);
                cb(cur, "ffn_swiglu_oai", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                GGML_ABORT("LLM_FFN_SWIGLU_OAI_MOE requires a parallel gate");
            } break;
        case LLM_FFN_GEGLU:
            {
                cur = ggml_geglu(ctx0, cur);
                cb(cur, "ffn_geglu", il);
            } break;
        case LLM_FFN_GEGLU_ERF:
            {
                cur = ggml_geglu_erf(ctx0, cur);
                cb(cur, "ffn_geglu_erf", il);
            } break;
        case LLM_FFN_REGLU:
            {
                cur = ggml_reglu(ctx0, cur);
                cb(cur, "ffn_reglu", il);
            } break;
        case LLM_FFN_SITU:
            {
                // situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)
                GGML_ASSERT(gate && type_gate == LLM_FFN_PAR);
                const float beta = hparams.situ_beta;
                const float lb   = hparams.situ_linear_beta;

                ggml_tensor * act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/beta)), beta);
                cur = ggml_mul(ctx0, act, ggml_sigmoid(ctx0, cur));
                if (lb > 0.0f) {
                    tmp = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, tmp, 1.0f/lb)), lb);
                }
                cb(cur, "ffn_situ", il);
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    if (gate && type_gate == LLM_FFN_PAR) {
        cur = ggml_mul(ctx0, cur, tmp);
        cb(cur, "ffn_gate_par", il);
    }

    if (down) {
        cur = build_lora_mm(down, cur);
    }

    if (down_b) {
        cb(cur, "ffn_down", il);
    }

    if (down_b) {
        cur = ggml_add(ctx0, cur, down_b);
    }

    return cur;
}

// the architectures whose routed experts use the clamped swiglu (the stock path, the expert cache and its JIT pool must agree)
static bool moe_uses_swiglu_clamp(llm_arch arch, const llama_hparams & hparams) {
    return arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_GLM5_NEXT ||
           (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0) || arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_HY_V4_FLASH;
}

// fork: one tensor a model's layer builds beside its routed experts (the shared expert) and wants run inside the bell's window (build_moe_ffn below).
// Set before build_moe_ffn, taken there; one graph is built at a time per thread
static thread_local ggml_tensor * g_moe_side_fork = nullptr;
void llama_moe_side_set_fork(ggml_tensor * t) { g_moe_side_fork = t; }
ggml_tensor * llama_moe_side_take_fork() { ggml_tensor * t = g_moe_side_fork; g_moe_side_fork = nullptr; return t; }

// --moe split-order=0: a pass in token ranges orders its layers as earlier (casts behind the receive, a card's projections behind the other's K / V rows);
// 2: also ds_attn_cache's in_turn, for measuring only
static int split_order_fork() { return llama_live_opt([]() -> int { const char * e = llama_moe_get_opt("split-order"); return e ? atoi(e) : 1; }); }
ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * up_exps,
         ggml_tensor * gate_exps,
         ggml_tensor * down_exps,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
         llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * selected_experts_in,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps) const {
    return build_moe_ffn(
        cur,
        gate_inp,  /* gate_inp_b  */ nullptr,
        up_exps,   /* up_exps_b   */ nullptr,
        gate_exps, /* gate_exps_b */ nullptr,
        down_exps, /* down_exps_b */ nullptr,
        exp_probs_b,
        n_expert,
        n_expert_used,
        type_op,
        norm_w,
        w_scale,
        gating_op,
        il,
        probs_in,
        gate_up_exps,
        /* gate_up_exps_b */ nullptr,
        selected_experts_in,
        post_exp_norm,
        post_exp_norm_eps
    );
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * gate_inp_b,
         ggml_tensor * up_exps,
         ggml_tensor * up_exps_b,
         ggml_tensor * gate_exps,
         ggml_tensor * gate_exps_b,
         ggml_tensor * down_exps,
         ggml_tensor * down_exps_b,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
        llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * gate_up_exps_b,
         ggml_tensor * selected_experts_in,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps) const {
    // fork: a fused gate_up tensor the expert cache split (its rows de-interleaved in RAM, llama_moe_cache_init_fork) runs as its two halves: the fused
    // layout is gone, and the halves are what the cache holds
    if (gate_up_exps && !gate_up_exps_b && !up_exps && !gate_exps) {
        ggml_tensor * g = nullptr, * u = nullptr;
        if (llama_gate_up_split_fork(gate_up_exps, &g, &u)) { gate_exps = g; up_exps = u; gate_up_exps = nullptr; }
    }
    // per-expert scales come from the model (llama_weight_scales via get_weight_scale, applied by build_lora_mm_id); the fork's path checks below read them
    ggml_tensor * up_exps_s   = get_weight_scale(up_exps ? up_exps : gate_up_exps);
    ggml_tensor * gate_exps_s = gate_exps ? get_weight_scale(gate_exps) : nullptr;
    ggml_tensor * down_exps_s = get_weight_scale(down_exps);
    const llm_arch arch = model.arch;
    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    {
        const bool trace_on = llama_live_opt([]() -> bool { const char * e = moe_opt("tokheat-trace"); return e && atoi(e) != 0; });
        if (trace_on) { cb(cur, "moe_in", il); ggml_set_output(cur); }   // --moe tokheat-trace=1: the expert input stays readable (llama-context.cpp)
    }
    const bool weight_before_ffn = arch == LLM_ARCH_LLAMA4; // for llama4, we apply the sigmoid-ed weights before the FFN

    // fork: dense split: the rows a card hands to the other cards leave right behind its own dense part. Behind the selection, which needs every card's logits, the card that
    // was done first sent only after the slower one, which then waited for the crossing on top (GLM-5.3-Flash 12k: 4.4 ms of a 127 ms layer). --moe split-send-first=0: as before
    std::vector<ggml_tensor *> r16(moe_ranges.size(), nullptr);   // each range's rows as f16, on its card
    const bool send_first = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("split-send-first"); return !e || atoi(e) != 0; });
    if (moe_ranges.size() > 1 && sched && send_first && split_order_fork() != 0 && llama_dsplit_hop_mode_range_fork() != 0) {
        const size_t xr = llama_ds_xr_fork(ds_r);
        double fh = 0.0;   // the other cards' share of the experts: with none the expert card's rows stay where they are
        for (size_t r = 0; r < ds_r.size(); ++r) { if (r != xr) { fh += std::max(0.0, llama_dsplit_card_f_fork(il, n_tokens, ggml_backend_get_device(ds_r[r].b))); } }
        for (size_t r = 0; r < moe_ranges.size(); ++r) {
            if (moe_ranges[r].cur->type != GGML_TYPE_F32 || (moe_ranges[r].b == ds_r[xr].b && fh <= 0.0)) { continue; }
            r16[r] = ggml_cast(ctx0, moe_ranges[r].cur, GGML_TYPE_F16);
            ggml_backend_sched_set_tensor_backend(sched, r16[r], moe_ranges[r].b);
            ggml_build_forward_expand(gf, r16[r]);
        }
    }

    // fork (GGML_PRED_K, prompt passes without the cache chain): the early router. This layer's router is applied to the expert input GGML_PRED_LAG MoE layers back
    // (default 1), and the ranking of all experts (best first, per token) becomes a graph output named moe_pred_ids-<this layer>. The scheduler reads it while the
    // earlier layer is still computing and stages only the experts it ranks high (ggml_backend_sched_compute_splits, fire_prefetch). The attention's k/v writes have
    // expanded the previous layer's experts into the graph by now, so a plain expand here would put the node behind them, with no lead: it moves to right behind its input.
    {
        static const int pred_k   = getenv("GGML_PRED_K") ? atoi(getenv("GGML_PRED_K")) : 0;
        static const int pred_lag = std::max(1, getenv("GGML_PRED_LAG") ? atoi(getenv("GGML_PRED_LAG")) : 1);
        static const int pred_depth = std::max(1, std::min(3, getenv("GGML_PRED_DEPTH") ? atoi(getenv("GGML_PRED_DEPTH")) : 1));   // rankings from lag, lag+1, lag+2 layers back
        static struct { const void * g; uint64_t gen; ggml_tensor * cur[256]; int il; } hist = { nullptr, 0, {}, -2 };
        // the k arm on the stream into the cache's blocks (--moe staging=0) reads the same rankings: the cache, not the scheduler (llama-moecache-fork.cpp cs_sel)
        const bool cs_pred = cparams.moe_cache && llama_moe_cache_cs_pred_fork();
        // the router's weight and input: a model that computes its router itself passes the logits (Kimi K3.1's latent MoE: the router reads the full-width input,
        // the experts the latent one, gate_inp is null); without this K3 prompts built no ranking and the k arm uploaded every expert late
        ggml_tensor * rw = gate_inp, * rin = cur;
        if (!rw && probs_in && probs_in->op == GGML_OP_MUL_MAT) { rw = probs_in->src[0]; rin = probs_in->src[1]; }
        if ((pred_k > 0 || ggml_backend_pred_get_fork() > 0.0 || cs_pred) && il >= 0 && il < 256) {
            // a new graph clears it: keyed by the builder's address alone, a layer-major group (its first MoE layer is not 0) read the router input of the
            // graph before, whose memory the new graph's tensors reuse: the visit marked a later node as seen ("GGML_ASSERT(cgraph->nodes[n - 1] == tensor)"
            // at the FFN half's state copy, the two-card machine Qwen3.8 sim-vram 8192 call 2, the 8 GB laptop once), and the graph computed whatever sat there
            const uint64_t gen = g_graph_gen_fork.load(std::memory_order_relaxed);
            if (hist.g != this || hist.gen != gen || il == 0) { hist.g = this; hist.gen = gen; std::fill(std::begin(hist.cur), std::end(hist.cur), nullptr); }
            for (int d = 0; d < pred_depth; ++d) {
                const int from = d == 0 ? std::max(il - pred_lag, 0) : il - (pred_lag + d);
                ggml_tensor * src = il > 0 && from >= 0 ? hist.cur[from] : nullptr;
                if (src && rw && src->ne[0] == rw->ne[0] && n_tokens > 1 && selected_experts_in == nullptr &&
                        (cs_pred || !(cparams.moe_cache && n_tokens <= llama_moe_cache_max_batch_fork()))) {   // a pass on the cache chain computes with the cache, no staging
                    const int n0 = ggml_graph_n_nodes(gf);
                    ggml_tensor * pl = ggml_mul_mat(ctx0, rw, src);   // [n_expert, n_tokens]
                    if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID) { pl = ggml_sigmoid(ctx0, pl); }
                    if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) { pl = ggml_sqrt(ctx0, ggml_softplus(ctx0, pl)); }   // the bias adds to these, as in the real selection below
                    if (exp_probs_b) { pl = ggml_add(ctx0, pl, exp_probs_b); }
                    ggml_tensor * pid = ggml_argsort(ctx0, pl, GGML_SORT_ORDER_DESC);
                    cb(pid, d == 0 ? "moe_pred_ids" : d == 1 ? "moe_pred2_ids" : "moe_pred3_ids", il);   // the scheduler reads the lag from the name
                    ggml_set_output(pid);   // its rows are read by the scheduler after the split: the allocator keeps them
                    ggml_build_forward_expand(gf, pid);
                    ggml_tensor ** nodes = ggml_graph_nodes(gf);
                    const int n1 = ggml_graph_n_nodes(gf);
                    int at = -1;
                    for (int i = n0 - 1; i >= 0; --i) { if (nodes[i] == src) { at = i; break; } }
                    if (at >= 0 && !getenv("GGML_PRED_STAY")) { std::rotate(nodes + at + 1, nodes + n0, nodes + n1); }   // the new nodes read only src and weights
                }
            }
            hist.cur[il] = rin;
        }
    }

    // LLAMA_MOE_DEFER: the previous MoE layer's deferred host experts go into the graph here, after this layer's
    // attention and before its router, so the host computes them while the GPU runs the attention
    ggml_tensor * defer_prev = moe_defer_pending;
    moe_defer_pending = nullptr;
    if (defer_prev) {
        ggml_build_forward_expand(gf, cur);
        ggml_build_forward_expand(gf, defer_prev);
    }

    ggml_tensor * logits = nullptr;

    if (probs_in == nullptr) {
        logits = build_lora_mm(gate_inp, cur); // [n_expert, n_tokens]
        cb(logits, "ffn_moe_logits", il);

        llama_nextlayer_pred_train_fork(*this, logits, il);   // fork: train the predictors that targeted this layer (llama-nextlayer-pred-fork.cpp)
    } else {
        logits = probs_in;
    }

    if (gate_inp_b) {
        logits = ggml_add(ctx0, logits, gate_inp_b);
        cb(logits, "ffn_moe_logits_biased", il);
    }

    ggml_tensor * probs = nullptr;
    switch (gating_op) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:
            {
                probs = ggml_soft_max(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:
            {
                probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT:
            {
                probs = logits; // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS:
            {
                probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, logits)); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_NONE:
            {
                // the caller passes finished routing probabilities
                GGML_ASSERT(probs_in != nullptr);
                probs = logits; // [n_expert, n_tokens]
            } break;
        default:
            GGML_ABORT("fatal error");
    }
    cb(probs, "ffn_moe_probs", il);

    // add experts selection bias - introduced in DeepSeek V3
    // leave probs unbiased as it's later used to get expert weights
    ggml_tensor * selection_probs = probs;
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, hparams.router_bias_on_logits ? logits : probs, exp_probs_b);
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // llama4 doesn't have exp_probs_b, and sigmoid is only used after top_k
    // see: https://github.com/meta-llama/llama-models/blob/699a02993512fb36936b1b0741e13c06790bcf98/models/llama4/moe.py#L183-L198
    if (arch == LLM_ARCH_LLAMA4) {
        selection_probs = logits;
    }

    if (arch == LLM_ARCH_GROVEMOE) {
        selection_probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // select top n_group_used expert groups
    // https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/modeling_deepseek.py#L440-L457
    if (hparams.n_expert_groups > 1 && n_tokens > 0) {
        const int64_t n_exp_per_group = n_expert / hparams.n_expert_groups;

        // organize experts into n_expert_groups
        ggml_tensor * selection_groups = ggml_reshape_3d(ctx0, selection_probs, n_exp_per_group, hparams.n_expert_groups, n_tokens); // [n_exp_per_group, n_expert_groups, n_tokens]

        ggml_tensor * group_scores = ggml_argsort_top_k(ctx0, selection_groups, 2); // [2, n_expert_groups, n_tokens]
        group_scores = ggml_get_rows(ctx0, ggml_reshape_4d(ctx0, selection_groups, 1, selection_groups->ne[0], selection_groups->ne[1], selection_groups->ne[2]), group_scores); // [1, 2, n_expert_groups, n_tokens]

        // get top n_group_used expert groups
        group_scores = ggml_sum_rows(ctx0, ggml_reshape_3d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2], group_scores->ne[3])); // [1, n_expert_groups, n_tokens]
        group_scores = ggml_reshape_2d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2]); // [n_expert_groups, n_tokens]

        ggml_tensor * expert_groups = ggml_argsort_top_k(ctx0, group_scores, hparams.n_group_used); // [n_group_used, n_tokens]
        cb(expert_groups, "ffn_moe_group_topk", il);

        // mask out the other groups
        selection_probs = ggml_get_rows(ctx0, selection_groups, expert_groups); // [n_exp_per_group, n_group_used, n_tokens]
        selection_probs = ggml_set_rows(ctx0, ggml_fill(ctx0, selection_groups, -INFINITY), selection_probs, expert_groups); // [n_exp_per_group, n_expert_groups, n_tokens]
        selection_probs = ggml_reshape_2d(ctx0, selection_probs, n_expert, n_tokens); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_masked", il);
    }

    // select experts
    ggml_tensor * selected_experts = selected_experts_in;
    if (selected_experts == nullptr) {
        selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
        cb(selected_experts->src[0], "ffn_moe_argsort", il);
    }
    cb(selected_experts, "ffn_moe_topk", il);
    // fork: a draft whose card holds only part of its experts (llama-draftexp-fork.h)
    const llama_draft_exps_fork * dx = cparams.ctx_other && sched && up_exps && down_exps && !gate_up_exps && moe_ranges.empty() && loras->empty() ? llama_draft_exps_lookup_fork(up_exps) : nullptr;
    if (dx || (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && moe_opt("draft-check") && atoi(moe_opt("draft-check")))) {   // read after the graph (draft_use_count)
        ggml_set_output(selected_experts);
        if (selected_experts->view_src) { ggml_set_output(selected_experts->view_src); }
    }
    const bool tokheat_on = llama_live_opt([]() -> bool { const char * e = moe_opt("tokheat"); return e && *e; });
    const bool tree_on = llama_live_opt([]() -> bool { const char * e = moe_opt("dynhot"); return e && strcmp(e, "tree") == 0; });
    // --moe tokheat=DIR, dynhot=tree: the picks stay readable after the graph ran (llama-context.cpp). The tree reads prompt passes only, and an output
    // node is never fused (ggml_can_fuse): flagged in a decode step it unfuses the top-k MoE routing of every layer, -6% decode t/s on Qwen3.6
    if (tokheat_on || (tree_on && n_tokens > 1)) { ggml_set_output(selected_experts); }

    if (arch == LLM_ARCH_GROVEMOE && n_expert != hparams.n_expert) {
        probs = ggml_reshape_3d(ctx0, probs, 1, hparams.n_expert, n_tokens);
    } else {
        probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);
    }

    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected_experts); // [1, n_expert_used, n_tokens]
    cb(weights, "ffn_moe_weights", il);

    if (arch == LLM_ARCH_GROVEMOE && n_expert != hparams.n_expert) {
        // the weights are indexed by the experts, the ids below select the adjugate experts
        // TODO: Use scalar div instead when/if implemented
        ggml_tensor * f_sel = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);
        selected_experts = ggml_cast(ctx0, ggml_scale(ctx0, f_sel, 1.0f / float(hparams.n_group_experts)), GGML_TYPE_I32);
    }

    if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        weights = ggml_soft_max(ctx0, weights); // [n_expert_used, n_tokens]
        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
        cb(weights, "ffn_moe_weights_softmax", il);
    }

    if (norm_w) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);

        ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights); // [1, n_tokens]
        cb(weights_sum, "ffn_moe_weights_sum", il);

        if (arch == LLM_ARCH_DEEPSEEK41) {
            // model.py Gate.forward: weights / (sum + 1e-20); the sum can fall below the F16 clamp below
            weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, 1e-20f);
        } else if (hparams.expert_weights_norm_eps > 0.0f) {
            weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, hparams.expert_weights_norm_eps);
        } else {
            // Avoid division by zero, clamp to smallest number representable by F16
            weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);
        }
        cb(weights_sum, "ffn_moe_weights_sum_clamped", il);

        weights = ggml_div(ctx0, weights, weights_sum); // [n_expert_used, n_tokens]
        cb(weights, "ffn_moe_weights_norm", il);

        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
    }
    if (w_scale != 0.0f && w_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, w_scale);
        cb(weights, "ffn_moe_weights_scaled", il);
    }

    //call early so that topk-moe can be used
    ggml_build_forward_expand(gf, weights);

    // MoE expert cache (see llama-moecache-fork.h): during decode and small batches
    // (short prefills, speculative verify) on a layer whose experts live in host
    // memory, run a parallel mul_mat_id chain over a device-resident cache of hot
    // experts. Cached ids are skipped by the CPU chain (the table slot) and served
    // by the cache chain; uncached ids map to the cache's zero slot. The two
    // outputs sum to the exact result. Larger batches keep the stock path, where
    // the scheduler streams the used experts to the GPU instead.
    const llama_moe_cache_layer_fork * mcache = nullptr;
    bool mc_ppk = false;                // the prompt upload with misses kept on the host (--moe pp-off)
    bool mc_pp = false;                 // the prompt chain: this pass's experts run on the GPU alone, see llama_moe_cache_pp_upload_fork
    bool mc_cstream = false;            // --moe pp-path=cstream: the stream into the cache's blocks, every expert in its block before the pass (llama_moe_cache_pp_freeze_fork)
    const bool no_staging = moe_no_staging();   // --moe staging=0, the default (llama-moestate-fork.cpp: one reader for the graph, the cache and the dense split)
    ggml_tensor * mc_ids_all = nullptr; // LLAMA_MOE_DEFER: full ids (router observation) and the deferred ids
    ggml_tensor * mc_ids_def = nullptr;
    ggml_tensor * mc_w_host  = nullptr;
    intptr_t      mc_defer_pk = 0;      // protected (immediate) experts per token
    ggml_tensor * mc_defer_tbl = nullptr;
    ggml_tensor * mc_defer_mask = nullptr;
    ggml_tensor * mc_slot_ids = nullptr;
    ggml_backend_t mc_cpu_backend = nullptr;
    void *        mc_bell     = nullptr;   // --moe bell=1: this layer's bell (decode)
    bool          mc_resident = false;     // every expert of the layer in its slots (decode): the card's chain is the whole layer, no host chain
    ggml_backend_t mc_bell_b  = nullptr;   // the card that holds the layer's cache: the bell's two ops run there
    ggml_tensor * mc_bell_ids = nullptr;   // the picks as the bell op read them
    ggml_tensor *  mc_cpu_ids     = nullptr;   // --moe pp-off: the CPU's misses (the device's are -1)
    ggml_tensor *  mc_miss_ids    = nullptr;   // --moe miss-dev: the misses' ids (the rest -1), computed on the device holding up_m
    ggml_tensor *  mc_pred        = nullptr;
    // Kimi K3's prompts take the cache path too (the stream into the blocks, the chains, the predictions). Since the stream reads layers ahead (fbfb7a7979) it beats
    // the scheduler's staged copies: K3.1 1k, 2 x 3090: 73.3 / 72.2 s against 88.7 / 82.6, and the pass graph loses the two whole expert tensors
    // the copies held on CUDA0 (6336 tokens: 6188 MiB against 7252; 3168: 3094 against 5457). --moe situ-pp=0: the staged copies, as before.
    const bool situ_pp = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("situ-pp"); return !e || atoi(e) != 0; });
    // fork: per-expert scales (NVFP4's second scale, Inkling 2) are taken: the cache's products apply them by expert id (mc_sc below), the host chain by its clamped ids
    // fork: a layer without a gate (Ergo: up, relu^2, down) takes the cache too: the cache stores slices, mc_act applies the layer's own ungated activation
    const bool mc_type_ok = gate_exps ? (type_op == LLM_FFN_SILU || (type_op == LLM_FFN_SITU && (n_tokens == 1 || situ_pp)))
                                      : (type_op == LLM_FFN_SILU || type_op == LLM_FFN_GELU || type_op == LLM_FFN_RELU || type_op == LLM_FFN_RELU_SQR);
    if (cparams.moe_cache && n_tokens > 0 && n_tokens <= llama_moe_cache_max_batch_fork() && !gate_up_exps && up_exps && down_exps &&
        !up_exps_b && !gate_exps_b && !down_exps_b &&
        // (SITU: Kimi K3, see mc_act; without it K3 ran the scheduler's staged copies only. Its prompts took them earlier: the stream into the blocks read
        // one expert at a time then, 486 GB at 1.8 GB/s, 270 s against 77 staged; see situ_pp above)
        mc_type_ok && !weight_before_ffn && loras->empty()) {
        mcache = llama_moe_cache_lookup_fork(up_exps);
        if (mcache && sched) { llama_moe_cache_link_backends_fork(sched); }
        // a prompt call: the prompt chain, or the prompt path for a layer whose blocks cannot hold the pass (a dense split keeps its own path, which stages,
        // unless --moe staging=0: there the layer's cache computes every token's experts and each range takes its rows, see range_cache)
        const int pp = mcache && (moe_ranges.empty() || no_staging) ? llama_moe_cache_pp_chain_fork(mcache, n_tokens, n_expert_used, il) : 0;
        mc_pp  = pp > 0;
        mc_cstream = pp == 2;
        // a dense split call that stages (--moe staging=1) keeps its own path, as said above: no card chain beside it. Built, the chain sat in the graph with no reader
        // and was never freed (2 GiB a layer at 16384 tokens), and the parts' expert chains took the cache's host table
        mcache = pp < 0 || (!moe_ranges.empty() && !no_staging) ? nullptr : mcache;
        // --moe pp-off=F: the prompt upload leaves the least-used misses (F of the pass's expert-token pairs) on the host: they run on the miss device and the CPU
        // (pp-off-dev), next to the card's chain, which then has the decode chain's shape
        const float pp_off = llama_live_opt([]() -> float { const char * e = moe_opt("pp-off"); return e ? (float) atof(e) : 0.0f; });
        if (mc_pp && pp_off > 0.0f) { mc_pp = false; mc_ppk = true; }
    }
    // fork: a draft context's step on the MTP layer (no expert cache of its own): while the answer runs the cache holds every expert of that layer on the card
    // (mtp_hold), so the step takes the layer's card chain, slots read from the cache's table, no bell and no host chain. Before, its products ran on the CPU
    // from the host tensors every round (MUL_MAT_ID ffn_moe_gate-40) beside experts that sat on the card unused. Off by default (--moe draft-card=1 on): it
    // needs every expert of the layer in a slot, and Qwen4's layer 40 has a class of 129 blocks for 256 experts
    bool mc_draft = false;
    {
        const bool draft_card = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("draft-card"); return e && atoi(e) != 0; });   // off by default (llama-moecache-fork.cpp mtp_hold)
        bool llama_moe_cache_draft_layer_fork(const llama_moe_cache_layer_fork * pub);   // llama-moecache-fork.cpp (no header edit)
        if (draft_card && !mcache && !cparams.moe_cache && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && sched && n_tokens > 0 && n_tokens <= llama_moe_cache_max_batch_fork() &&
                !gate_up_exps && up_exps && down_exps && !up_exps_b && !gate_exps_b && !down_exps_b && mc_type_ok && !weight_before_ffn && loras->empty()) {
            const llama_moe_cache_layer_fork * m = llama_moe_cache_lookup_fork(up_exps);
            if (m && llama_moe_cache_draft_layer_fork(m)) { mcache = m; mc_draft = true; }
        }
    }
    // The prompt mix, a stream pass on a layer whose cache sits behind a slower link: what the home card holds is computed there from its blocks, nothing crosses a link for it;
    // the rest is streamed to the fastest link's card by its ring and computed there, the two partial sums meet on the home card. Without this the stream pass sends every
    // expert of such a layer over the fastest link, whatever the home card holds (Qwen3.6, 2 x 3090: 19 of 40 layers, 2.9 GB of 8.8 GB per pass held and not used).
    ggml_backend_t mc_mix_b = nullptr;
    if (!mcache && cparams.moe_cache && n_tokens >= 2 && sched && moe_ranges.empty() && !gate_up_exps && gate_exps && down_exps && !up_exps_b && !gate_exps_b && !down_exps_b &&
            !up_exps_s && !gate_exps_s && !down_exps_s && type_op == LLM_FFN_SILU && !weight_before_ffn && loras->empty()) {
        const llama_moe_cache_layer_fork * m = llama_moe_cache_lookup_fork(up_exps);
        // fork: a later run of a looped layer (il is not its cache layer's slot) left to the plain path stays there: the mix's home chain reads the layer's blocks
        const ggml_backend_dev_t fd = m && m->il == il ? llama_moe_cache_pp_mix_fork(m) : nullptr;
        for (int i = 0; fd && i < ggml_backend_sched_get_n_backends(sched); ++i) {
            ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
            if (ggml_backend_get_device(b) == fd) { mc_mix_b = b; mcache = m; }
        }
    }

    // the experts of host-resident layers may be read from the MoE cache
    ggml_tensor * slots = build_moe_cache_slots(selected_experts, up_exps, gate_exps, down_exps, gate_up_exps, il);

    cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
    ggml_tensor * mc_inp = cur;

    // Expert cache: overlap the GPU cache chain with the CPU chain for the
    // uncached experts. Copy the CPU chain's inputs to CPU in their own split
    // first (that copy syncs the GPU while only the router is queued), then
    // queue the GPU chain, then run the CPU chain on the copies only, so the
    // scheduler has no reason to wait for the GPU before computing on CPU.
    // the router's weights: gate_inp, or the matmul behind probs_in (Kimi K3 scores the full-width input outside, the experts take the latent one); the layer's home card is where they live
    ggml_tensor * router_w = gate_inp ? gate_inp : probs_in && probs_in->op == GGML_OP_MUL_MAT ? probs_in->src[0] : nullptr;
    // kimi-k3: situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb), one helper for the expert chain below and the cache chains
    auto situ = [&](ggml_tensor * g, ggml_tensor * u) -> ggml_tensor * {
        const float beta = hparams.situ_beta;
        const float lb   = hparams.situ_linear_beta;
        ggml_tensor * act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, g, 1.0f/beta)), beta);
        act = ggml_mul(ctx0, act, ggml_sigmoid(ctx0, g));
        if (lb > 0.0f) {
            u = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, u, 1.0f/lb)), lb);
        }
        return ggml_mul(ctx0, act, u);
    };
    // the cache chains' activation, the same op as the expert chain's for type_op LLM_FFN_SILU and LLM_FFN_SITU (the ones the cache path takes)
    auto mc_act = [&](ggml_tensor * gate_t, ggml_tensor * up_t) -> ggml_tensor * {
        if (!gate_t) {   // no gate: the ungated ops of the expert chain below (mc_type_ok)
            switch (type_op) {
                case LLM_FFN_GELU:     return ggml_gelu(ctx0, up_t);
                case LLM_FFN_RELU:     return ggml_relu(ctx0, up_t);
                case LLM_FFN_RELU_SQR: return ggml_sqr(ctx0, ggml_relu(ctx0, up_t));
                default:               return ggml_silu(ctx0, up_t);
            }
        }
        if (type_op == LLM_FFN_SITU) { return situ(gate_t, up_t); }
        const float limit = il >= 0 ? hparams.swiglu_clamp_exp[il] : 0.0f;
        constexpr float eps = 1e-6f;
        if (limit > eps) {
            if (moe_uses_swiglu_clamp(arch, hparams)) {
                // exactly the op the CPU chain uses for these archs
                return ggml_swiglu_clamp(ctx0, gate_t, up_t, limit);
            }
            up_t = ggml_clamp(ctx0, up_t, -limit, limit);
            ggml_tensor * ga = ggml_silu(ctx0, gate_t);
            ga = ggml_clamp(ctx0, ga, -INFINITY, limit);
            return ggml_mul(ctx0, ga, up_t);
        }
        return ggml_swiglu_split(ctx0, gate_t, up_t);
    };
    ggml_tensor * down_g = nullptr;
    if (mcache) {
        ggml_backend_t cpu_backend = nullptr;
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
            ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
            if (ggml_backend_dev_type(ggml_backend_get_device(b)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                cpu_backend = b;
            }
        }
        if (mc_cstream) { cpu_backend = nullptr; }   // the experts are in their blocks before the pass: no CPU split, no host sync per layer
        // fork: every expert of the layer has a slot (decode): the card's chain alone, no bell, no host chain. The graph is rebuilt when that changes
        // (llama_moe_cache_resident_fork). Qwen3.6 all in the pool, 2 cards: the bell's 3 kernels a layer and the host's per-layer wait cost ~3% decode against static.
        // Its picks still reach the cache's counts (the pool evicts the coldest experts when the KV grows): a count-only bell looks the slots up in place of the
        // get_rows and leaves the picks in the bell's mapped memory, the host counts them after the token (bell_split_cb).
        void *        mc_res_bell = nullptr;
        ggml_backend_t mc_res_b   = nullptr;
        {
            bool llama_moe_cache_resident_fork(const llama_moe_cache_layer_fork * pub);   // llama-moecache-fork.cpp (no header edit)
            if (cpu_backend && !mc_pp && !mc_ppk && !mc_mix_b && !mc_cstream && !(mcache->pred_on && (mcache->pred_all || mcache->pred_w)) && llama_moe_cache_resident_fork(mcache)) {
                cpu_backend = nullptr;
                mc_resident = true;
                const ggml_backend_dev_t cache_dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(mcache->dev_table->buffer));
                for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                    if (ggml_backend_get_device(ggml_backend_sched_get_backend(sched, i)) == cache_dev) { mc_res_b = ggml_backend_sched_get_backend(sched, i); }
                }
                mc_res_bell = !mc_draft && mc_res_b && ggml_is_contiguous(mc_inp) ? llama_moe_cache_bell_fork(mcache, n_expert_used, n_embd, n_tokens) : nullptr;   // a draft's picks are not the answer's: not counted
            }
        }
        GGML_ASSERT((!mc_draft || mc_resident) && "moe-cache: a draft context's layer must run its card chain alone");
        mc_cpu_backend = mc_mix_b ? nullptr : cpu_backend;   // the mix runs on the GPUs alone
        // --moe bell=1 (decode): the layer meets the host through its bell, not through two host steps of the scheduler: the card looks its picks up and publishes
        // them, takes the rows of the picks it does not hold when the host has them, and its layers stay one graph (ggml-bell-fork.h). Not for the layouts with a
        // host step of their own (deferred experts, the predictor's copy, a pool on another card, the prompt paths).
        const int bell_defer = llama_live_opt([]() -> int { const char * e = moe_opt("defer"); return e ? atoi(e) : 0; });
        // fork: a call of a few tokens (an MTP verify call) rings too, once a layer with every token's picks; a 2-token call ran the scheduler's host
        // steps every layer (5.3 stream waits a token). llama_moe_cache_bell_fork says how many tokens the bell takes (nullptr: more).
        // fork: a layer whose model picks the experts itself rings too (ERNIE 5.5: a top-k over the sum of two sigmoids, handed in as the selection).
        // It was left to the scheduler's host steps: 172 splits a decode token on two cards (86 graph launches, 113 stream waits, 87 read-backs; -ev kern,
        // list ernie55 cell ernie-tetris), where a model with the bell runs one graph a card. Its router's weights are the ones behind the selection.
        // A selection beside a router handed in as gate_inp (DeepSeek 4's hash layers: ids looked up by token) keeps the host steps, as before.
        ggml_tensor * bell_router_w = router_w ? router_w : llm_router_weights_fork(selected_experts_in);
        const bool    bell_sel_ok   = !selected_experts_in || (!router_w && bell_router_w);
        if (n_tokens >= 1 && cpu_backend && !mc_pp && !mc_ppk && !mc_mix_b && !mc_cstream && bell_defer <= 0 && bell_sel_ok &&
                !(mcache->pred_on && (mcache->pred_all || mcache->pred_w)) && ggml_is_contiguous(mc_inp)) {
            // only a layer whose router runs on the card that holds its cache: the bell is mapped for that card, and a bell op placed on the other card wrote
            // out of its range (OLMoE, 2 cards: Xid 13 at the one layer whose dense part and cache are on different cards)
            const ggml_backend_dev_t cache_dev  = mcache->dev_table && mcache->dev_table->buffer ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(mcache->dev_table->buffer)) : nullptr;
            const ggml_backend_dev_t router_dev = bell_router_w && bell_router_w->buffer ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(bell_router_w->buffer)) : nullptr;
            if (cache_dev && cache_dev == router_dev) {
                for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                    if (ggml_backend_get_device(ggml_backend_sched_get_backend(sched, i)) == cache_dev) { mc_bell_b = ggml_backend_sched_get_backend(sched, i); }
                }
                mc_bell = mc_bell_b ? llama_moe_cache_bell_fork(mcache, n_expert_used, n_embd, n_tokens) : nullptr;
            }
        }
        mc_pred = llama_nextlayer_pred_build_fork(*this, mcache, mc_inp, probs_in, cpu_backend, mc_pp, mc_mix_b != nullptr, n_tokens, n_embd, il);   // fork: the next layers' router logits (llama-nextlayer-pred-fork.cpp)
        ggml_tensor * sel_dev = selected_experts;
        if (cpu_backend && !mc_mix_b && !mc_bell) {
            selected_experts = ggml_cont(ctx0, selected_experts);
            ggml_backend_sched_set_tensor_backend(sched, selected_experts, cpu_backend);
            if (!mc_pp) {   // the prompt chain's CPU split holds the ids alone
                cur = ggml_cont(ctx0, cur);
                ggml_backend_sched_set_tensor_backend(sched, cur, cpu_backend);
                cb(cur, "ffn_moe_cpu_inp", il);
                ggml_build_forward_expand(gf, cur);
            }
            ggml_build_forward_expand(gf, selected_experts);
            // LLAMA_MOE_DEFER=n (decode, not the last layer): the host misses among the n lowest-scored of the
            // n_expert_used selected experts (argsort order: best first) are computed while the next layer's attention
            // runs, and their output joins the next MoE layer's output (ktransformers' expert deferral)
            const int defer_n = llama_live_opt([]() -> int { const char * e = moe_opt("defer"); return e ? atoi(e) : 0; });
            if (defer_n > 0 && defer_n < n_expert_used && n_tokens == 1 && il < (int) n_layer - 1 && !selected_experts_in &&
                    !up_exps_b && !gate_exps_b && !down_exps_b && !gate_up_exps && !weight_before_ffn) {
                mc_ids_all = selected_experts;
                mc_defer_pk = 1; // deferral on for this layer
                // router weights on the host with this split's inputs: the deferred chain then has no GPU input, so it
                // doesn't wait (sync) for the GPU work queued after this layer (the next layer's attention)
                mc_w_host = ggml_cont(ctx0, weights);
                ggml_backend_sched_set_tensor_backend(sched, mc_w_host, cpu_backend);
                cb(mc_w_host, "ffn_moe_defer_w", il);
                ggml_build_forward_expand(gf, mc_w_host);
                // deferral mask, decided once, before the JIT and from the same table the GPU chain uses: host misses in
                // ascending router weight while the count stays <= LLAMA_MOE_DEFER and their summed weight stays <=
                // LLAMA_MOE_DEFER_MASS of the layer's total (default 1: count only). Cheap-in-quality misses first.
                mc_defer_mask = ggml_map_custom2(ctx0, selected_experts, mc_w_host,
                        [](ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * w, int ith, int, void * ud) {
                            if (ith != 0) { return; }
                            const llama_moe_cache_layer_fork * mc = (const llama_moe_cache_layer_fork *) ud;
                            static const int   dn   = [] { const char * e = moe_opt("defer"); return e ? atoi(e) : 0; }();
                            const float mass = llama_live_opt([]() -> float { const char * e = moe_opt("defer-mass"); return e ? (float) atof(e) : 1.0f; });
                            const int32_t * tbl = (const int32_t *) mc->host_table->data;
                            for (int64_t t = 0; t < a->ne[1]; ++t) {
                                std::vector<std::pair<float, int64_t>> miss; // (weight, slot i)
                                float total = 0.0f;
                                for (int64_t i = 0; i < a->ne[0]; ++i) {
                                    const int32_t v = *(const int32_t *) ((const char *) a->data + t*a->nb[1] + i*a->nb[0]);
                                    const float   x = *(const float *) ((const char *) w->data + i*w->nb[1] + t*w->nb[2]);
                                    total += x;
                                    *(int32_t *) ((char *) dst->data + t*dst->nb[1] + i*dst->nb[0]) = 0;
                                    if (v >= 0 && tbl[v] == mc->n_slots) { miss.emplace_back(x, i); }
                                }
                                std::sort(miss.begin(), miss.end());
                                float cum = 0.0f;
                                int   cnt = 0;
                                for (const auto & m : miss) {
                                    if (cnt >= dn || cum + m.first > mass*total) { break; }
                                    cum += m.first;
                                    cnt++;
                                    *(int32_t *) ((char *) dst->data + t*dst->nb[1] + m.second*dst->nb[0]) = 1;
                                }
                            }
                        }, 1, (void *) mcache);
                ggml_backend_sched_set_tensor_backend(sched, mc_defer_mask, cpu_backend);
                cb(mc_defer_mask, "ffn_moe_defer_mask", il);
                ggml_build_forward_expand(gf, mc_defer_mask);
                // immediate ids: the layer's selection without the deferred experts
                selected_experts = ggml_map_custom2(ctx0, selected_experts, mc_defer_mask,
                        [](ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * m, int ith, int, void *) {
                            if (ith != 0) { return; }
                            for (int64_t t = 0; t < a->ne[1]; ++t) {
                                for (int64_t i = 0; i < a->ne[0]; ++i) {
                                    const int32_t v = *(const int32_t *) ((const char *) a->data + t*a->nb[1] + i*a->nb[0]);
                                    const int32_t d = *(const int32_t *) ((const char *) m->data + t*m->nb[1] + i*m->nb[0]);
                                    *(int32_t *) ((char *) dst->data + t*dst->nb[1] + i*dst->nb[0]) = d ? -1 : v;
                                }
                            }
                        }, 1, nullptr);
                ggml_backend_sched_set_tensor_backend(sched, selected_experts, cpu_backend);
                cb(selected_experts, "ffn_moe_imm_ids", il);
                ggml_build_forward_expand(gf, selected_experts);
            }
            // JIT miss offload: with the ids on the host (this CPU split), the cache may upload some of this layer's
            // misses on the chain's stream before the chain below is launched (llama_moe_cache_jit_fork)
            ggml_custom1_op_t jit_op = [](ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * ud) {
                GGML_UNUSED(nth);
                if (ith == 0) {
                    llama_moe_cache_jit_fork((const llama_moe_cache_layer_fork *) ud, a);
                    memcpy(dst->data, a->data, ggml_nbytes(a));
                }
            };
            ggml_custom1_op_t pp_op = [](ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * ud) {
                GGML_UNUSED(nth);
                if (ith == 0) {
                    const char * d = strrchr(dst->name, '-');   // "ffn_moe_cache_jit-<il>" (cb below): the slot of this run
                    llama_moe_cache_pp_upload_fork((const llama_moe_cache_layer_fork *) ud, a, d ? atoi(d + 1) : -1);
                    memcpy(dst->data, a->data, ggml_nbytes(a));
                }
            };
            // the prompt chain with the next layers' logits: the cache lists what those layers will pick and starts fetching it before this layer's own uploads
            ggml_custom2_op_t pp_pred_op = [](ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, int ith, int nth, void * ud) {
                GGML_UNUSED(nth);
                if (ith == 0) {
                    llama_moe_cache_pp_pred_fork((const llama_moe_cache_layer_fork *) ud, a, b);
                    const char * d = strrchr(dst->name, '-');
                    llama_moe_cache_pp_upload_fork((const llama_moe_cache_layer_fork *) ud, a, d ? atoi(d + 1) : -1);
                    memcpy(dst->data, a->data, ggml_nbytes(a));
                }
            };
            ggml_tensor * jit = mc_pp && mc_pred ? ggml_map_custom2(ctx0, selected_experts, mc_pred, pp_pred_op, 1, (void *) mcache)
                                                 : ggml_map_custom1(ctx0, selected_experts, mc_pp || mc_ppk ? pp_op : jit_op, 1, (void *) mcache);
            if (mc_pp) { mc_pred = nullptr; }   // the chain's gate op runs on the GPU: it must not take the host's copy as a source
            ggml_backend_sched_set_tensor_backend(sched, jit, cpu_backend);
            cb(jit, "ffn_moe_cache_jit", il);
            ggml_build_forward_expand(gf, jit);
            if (mcache->m[0] && mc_ppk) {   // the prompt upload chose the device's share (miss_on_dev); the CPU takes the other misses
                mc_miss_ids = ggml_map_custom1(ctx0, jit, [](ggml_tensor * dst, const ggml_tensor * a, int ith, int, void * ud) {
                    if (ith != 0) { return; }
                    const llama_moe_cache_layer_fork * mc = (const llama_moe_cache_layer_fork *) ud;
                    const int32_t * tbl = (const int32_t *) mc->host_table->data;
                    for (int64_t i = 0; i < ggml_nelements(a); ++i) {
                        const int32_t v = ((const int32_t *) a->data)[i];
                        ((int32_t *) dst->data)[i] = v >= 0 && tbl[v] == mc->n_slots && mc->miss_on_dev[v] ? v : -1;
                    }
                }, 1, (void *) mcache);
                mc_cpu_ids = ggml_map_custom1(ctx0, jit, [](ggml_tensor * dst, const ggml_tensor * a, int ith, int, void * ud) {
                    if (ith != 0) { return; }
                    const llama_moe_cache_layer_fork * mc = (const llama_moe_cache_layer_fork *) ud;
                    for (int64_t i = 0; i < ggml_nelements(a); ++i) {
                        const int32_t v = ((const int32_t *) a->data)[i];
                        ((int32_t *) dst->data)[i] = v >= 0 && !mc->miss_on_dev[v] ? v : -1;   // cached ids are skipped by the table as before
                    }
                }, 1, (void *) mcache);
                ggml_backend_sched_set_tensor_backend(sched, mc_miss_ids, cpu_backend);
                ggml_backend_sched_set_tensor_backend(sched, mc_cpu_ids, cpu_backend);
                cb(mc_miss_ids, "ffn_moe_miss_ids", il);
                ggml_build_forward_expand(gf, mc_miss_ids);
                ggml_build_forward_expand(gf, mc_cpu_ids);
            } else if (mcache->m[0] && !mc_pp && !mc_ids_all && [] { const char * e = moe_opt("miss-decode"); return !e || atoi(e) != 0; }()) {   // --moe miss-decode=0: decode misses stay on the CPU   // decode and prompt passes on the decode chain (pp-chain=0); a -1 id is a zero row on the device (Vulkan: count_experts zeroes it)
                mc_miss_ids = ggml_map_custom1(ctx0, jit, [](ggml_tensor * dst, const ggml_tensor * a, int ith, int, void * ud) {
                    if (ith != 0) { return; }
                    const llama_moe_cache_layer_fork * mc = (const llama_moe_cache_layer_fork *) ud;
                    const int32_t * tbl = (const int32_t *) mc->host_table->data;
                    for (int64_t i = 0; i < ggml_nelements(a); ++i) {
                        const int32_t v = ((const int32_t *) a->data)[i];
                        ((int32_t *) dst->data)[i] = v >= 0 && tbl[v] == mc->n_slots ? v : -1;
                    }
                }, 1, (void *) mcache);
                ggml_backend_sched_set_tensor_backend(sched, mc_miss_ids, cpu_backend);
                cb(mc_miss_ids, "ffn_moe_miss_ids", il);
                ggml_build_forward_expand(gf, mc_miss_ids);
            }
        }

        // slot ids from the device table, after the CPU split above so they see the JIT's table updates;
        // get_rows batches over ids->ne[1] only when the table has matching ne[2]: flatten
        // fork: decode read-ahead (Kimi K3.1): the next layer's router on this layer's router input, its top picks published on a bell of their
        // own ahead of this layer's; the host reads the ones the card has no block for into the RAM pool while this layer is served (llama_moe_cache_bell_pred_fork)
        if (mc_bell && n_tokens == 1 && !selected_experts_in && il + 1 < (int) model.layers.size()) {   // one token's router: the read-ahead is for decode tokens; a model's own selection is no plain router on this input
            void * llama_moe_cache_bell_pred_fork(const llama_moe_cache_layer_fork * next, int64_t k);   // llama-moecache-fork.cpp (no header edit)
            const llama_layer & nl = model.layers[il + 1];
            ggml_tensor * rin = probs_in && probs_in->op == GGML_OP_MUL_MAT ? probs_in->src[1] : mc_inp;
            const llama_moe_cache_layer_fork * nc = nl.ffn_up_exps && nl.ffn_gate_inp ? llama_moe_cache_lookup_fork(nl.ffn_up_exps) : nullptr;
            const auto dev_of = [](const ggml_tensor * t) { return t && t->buffer ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer)) : nullptr; };
            const ggml_backend_dev_t bdev = ggml_backend_get_device(mc_bell_b);
            // --moe bell-pred-k=N: picks read ahead per layer (0: as many as the router takes; at most 32, the bell's room). K3 at 16: 85% of the
            // slices read ahead were asked for, but they covered 36% of the experts still read from the SSD (cold picks rank low in the prediction)
            const int pred_k = llama_live_opt([]() -> int { const char * e = moe_opt("bell-pred-k"); return e ? atoi(e) : 0; });
            const int64_t kp = std::min<int64_t>(32, pred_k > 0 ? pred_k : n_expert_used);
            void * pb = nc && dev_of(nc->dev_table) == bdev && dev_of(nl.ffn_gate_inp) == bdev && nl.ffn_gate_inp->ne[0] == rin->ne[0] && ggml_is_contiguous(rin)
                      ? llama_moe_cache_bell_pred_fork(nc, kp) : nullptr;
            if (pb) {
                ggml_tensor * pl = ggml_mul_mat(ctx0, nl.ffn_gate_inp, ggml_reshape_2d(ctx0, rin, rin->ne[0], 1));   // [n_expert, 1]
                if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID) { pl = ggml_sigmoid(ctx0, pl); }
                if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) { pl = ggml_sqrt(ctx0, ggml_softplus(ctx0, pl)); }
                if (nl.ffn_exp_probs_b) { pl = ggml_add(ctx0, pl, nl.ffn_exp_probs_b); }   // the bias ranks, as in the real selection
                ggml_tensor * pid = ggml_cont(ctx0, ggml_argsort_top_k(ctx0, pl, kp));   // [kp, 1]
                // no input rides along: 4 floats of the router input stand in (the kernel copies x only for a missing pick, the host never reads it)
                ggml_tensor * pr = ggml_moe_bell(ctx0, pid, nc->dev_table, ggml_view_1d(ctx0, rin, 4, 0), pb);
                ggml_backend_sched_set_tensor_backend(sched, pr, mc_bell_b);
                cb(pr, "ffn_moe_bell_pred", il);
                ggml_build_forward_expand(gf, pr);
            }
        }
        if (mc_bell) {
            mc_bell_ids = ggml_reshape_2d(ctx0, ggml_cont(ctx0, sel_dev), n_expert_used * n_tokens, 1);   // every token's picks, token by token
            mc_slot_ids = ggml_moe_bell(ctx0, mc_bell_ids, mcache->dev_table, mc_inp, mc_bell);   // [n_expert_used * n_tokens, 1]: each pick's block, published to the host
            ggml_backend_sched_set_tensor_backend(sched, mc_slot_ids, mc_bell_b);
            cb(mc_slot_ids, "ffn_moe_bell", il);
            // fork: work the model hands in (llama_moe_side_set_fork, e.g. the shared expert) runs on the card right after the bell published this
            // layer's picks, while the host computes the missing experts: the card's window before it waits for their rows grows by it
            if (ggml_tensor * side = llama_moe_side_take_fork()) {
                ggml_build_forward_expand(gf, mc_slot_ids);
                ggml_build_forward_expand(gf, side);
            }
            mc_slot_ids = ggml_reshape_2d(ctx0, mc_slot_ids, n_expert_used, n_tokens);   // the card's products take them per token
        } else {
            ggml_tensor * ids_flat = ggml_reshape_1d(ctx0, ggml_cont(ctx0, sel_dev), n_expert_used*n_tokens);
            if (mc_res_bell) {   // count-only bell: the slots, and the picks left for the host's counts
                mc_slot_ids = ggml_moe_bell(ctx0, ggml_reshape_2d(ctx0, ids_flat, n_expert_used*n_tokens, 1), mcache->dev_table, mc_inp, mc_res_bell);
                mc_slot_ids->op_params[GGML_FORK_SLOT_BELL_COUNT_ONLY] = 1;
                ggml_backend_sched_set_tensor_backend(sched, mc_slot_ids, mc_res_b);
            } else {
            mc_slot_ids = ggml_get_rows(ctx0, mcache->dev_table, ids_flat); // [1, n_expert_used*n_tokens]
            }
            // cstream: this read of the table starts the layer's split (cs_split_cb waits there for its uploads). The name is on the get_rows itself: the scheduler's split loop skips views
            if (mc_cstream) { ggml_format_name(mc_slot_ids, "ffn_moe_cs_slots-%d", il); }
            mc_slot_ids = ggml_reshape_2d(ctx0, mc_slot_ids, n_expert_used, n_tokens);
            cb(mc_slot_ids, "ffn_moe_cache_slots", il);
        }
        // JIT pool (layer cached on a slower-link GPU): the pool's slot ids, on the fastest-link GPU
        ggml_tensor * mc_pool_ids = nullptr;
        if (mcache->jit_n > 0) {
            ggml_tensor * ids_flat = ggml_reshape_1d(ctx0, ggml_cont(ctx0, sel_dev), n_expert_used*n_tokens);
            mc_pool_ids = ggml_get_rows(ctx0, mcache->jit_table, ids_flat);
            mc_pool_ids = ggml_reshape_2d(ctx0, mc_pool_ids, n_expert_used, n_tokens);
            cb(mc_pool_ids, "ffn_moe_jit_slots", il);
        }

        // device-side chain over the cached experts, mirroring the LLM_FFN_SILU
        // activation above (the only type_op the cache path is enabled for). One matmul per tensor over the whole pass: the backend picks the kernel by the
        // token count, as for the other experts. An uncached expert has id -1 (flush_tables, every kernel skips it): MMQ and the sorted path leave its rows
        // alone, so a pass of several tokens has its outputs zeroed first (op_params[1]); the prompt chain has no such ids, its misses were uploaded right behind the router.
        const bool mc_zero = !mc_pp && n_tokens > 1;
        // A pass of several tokens also gives the backend the expert ids and the table it took the blocks from (GGML_FORK_MMID_SRC_TABLE, _AUX): MMQ's grid then runs over the experts, not over
        // every block of the pool (ggml_cuda_mul_mat_q).
        auto mc_mm = [&](ggml_tensor * w, ggml_tensor * x, ggml_tensor * ids, ggml_tensor * table) {
            ggml_tensor * m = moe_mul_mat_id_fork(ctx0, w, x, ids);
            if (mc_zero) { ggml_fork_mmid_set_neg_ids(m); }
            if (n_tokens > 1) { ggml_fork_mmid_set_src(m, GGML_FORK_MMID_SRC_TABLE, sel_dev); ggml_fork_mmid_set_src(m, GGML_FORK_MMID_SRC_AUX, table); }
            return m;
        };
        // fork: a per-expert scale (NVFP4's second scale) multiplies each product as in build_lora_mm_id, gathered by expert id: the slots only say where a block is
        ggml_tensor * mc_sc_ids = nullptr;
        auto mc_sc = [&](ggml_tensor * m, ggml_tensor * w_s) {
            if (!w_s) { return m; }
            ggml_tensor * llama_moe_cache_dev_scale_fork(const ggml_tensor * host_scale);   // llama-moecache-fork.cpp (no header edit)
            if (ggml_tensor * d = llama_moe_cache_dev_scale_fork(w_s)) { w_s = d; }   // the card's copy: no host weight in the card's chain
            if (!mc_sc_ids) { mc_sc_ids = ggml_reshape_2d(ctx0, ggml_cont(ctx0, sel_dev), n_expert_used, n_tokens); }
            return moe_expert_scale_fork(ctx0, m, w_s, mc_sc_ids, [](ggml_tensor * t) { return t; });
        };
        {
            ggml_tensor * up_g   = mc_sc(mc_mm(mcache->view_of(mcache->c, up_exps),   mc_inp, mc_slot_ids, mcache->dev_table), up_exps_s);
            ggml_tensor * gate_g = gate_exps ? mc_sc(mc_mm(mcache->view_of(mcache->c, gate_exps), mc_inp, mc_slot_ids, mcache->dev_table), gate_exps_s) : nullptr;
            cb(up_g,   "ffn_moe_cache_up",   il);
            if (gate_g) { cb(gate_g, "ffn_moe_cache_gate", il); }
            down_g = mc_sc(mc_mm(mcache->view_of(mcache->c, down_exps), mc_act(gate_g, up_g), mc_slot_ids, mcache->dev_table), down_exps_s); // [n_embd, n_expert_used, n_tokens]
            cb(down_g, "ffn_moe_cache_down", il);
            if (mc_pool_ids) {
                ggml_tensor * up_p   = mc_sc(mc_mm(mcache->view_of(mcache->jit_c, up_exps),   mc_inp, mc_pool_ids, mcache->jit_table), up_exps_s);
                ggml_tensor * gate_p = gate_exps ? mc_sc(mc_mm(mcache->view_of(mcache->jit_c, gate_exps), mc_inp, mc_pool_ids, mcache->jit_table), gate_exps_s) : nullptr;
                ggml_tensor * down_p = mc_sc(mc_mm(mcache->view_of(mcache->jit_c, down_exps), mc_act(gate_p, up_p), mc_pool_ids, mcache->jit_table), down_exps_s);
                cb(down_p, "ffn_moe_jit_down", il);
                down_g = ggml_add(ctx0, down_g, down_p);
            }
        }

        if (mc_miss_ids) {   // the misses on the device that imported them, behind the card's chain so the two overlap; the card's output and theirs sum to the whole
            ggml_backend_t mb = nullptr;
            const ggml_backend_dev_t md = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(mcache->m[0]->buffer));
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                if (ggml_backend_get_device(ggml_backend_sched_get_backend(sched, i)) == md) { mb = ggml_backend_sched_get_backend(sched, i); }
            }
            if (mb) {
                auto on_m = [&](ggml_tensor * t) { ggml_backend_sched_set_tensor_backend(sched, t, mb); return t; };
                ggml_tensor * up_m   = on_m(mc_sc(on_m(moe_mul_mat_id_fork(ctx0, mcache->view_of(mcache->m, up_exps),   cur, mc_miss_ids)), up_exps_s));   // cur: the host copy made before the card's chain was queued, reading mc_inp here would wait for that chain
                ggml_tensor * gate_m = gate_exps ? on_m(mc_sc(on_m(moe_mul_mat_id_fork(ctx0, mcache->view_of(mcache->m, gate_exps), cur, mc_miss_ids)), gate_exps_s)) : nullptr;
                ggml_tensor * down_m = on_m(mc_sc(on_m(moe_mul_mat_id_fork(ctx0, mcache->view_of(mcache->m, down_exps), on_m(mc_act(gate_m, up_m)), mc_miss_ids)), down_exps_s));
                cb(down_m, "ffn_moe_miss_down", il);
                down_g = ggml_add(ctx0, down_g, down_m);
            } else {
                mc_miss_ids = nullptr;   // the device is not in this context: the CPU chain computes them
                mc_cpu_ids  = nullptr;
            }
        }

        // cstream: the chain joins the graph through its use (one card) or not at all (the expert split's parts replace it): expanded here it also ran over every
        // expert beside the parts and its unread output was never freed (Qwen3.8 staging=0: an 8657 MiB graph at 3168 tokens, 324 MiB per layer)
        // --moe chain-merge=1 (experiment, decode): the card's chain is not queued ahead of the CPU chain, it joins the graph through the merge with it (the CPU
        // chain is that add's first source): a layer is then one CPU split and one GPU split instead of two of each. Lost: the CPU chain no longer runs beside the
        // card's chain, a layer with misses holds the card for them. Gained: one launch and one gap with no kernel a layer (nsys, Qwen3.8 IQ3_S decode: about 96
        // gaps of 20-100 us a token, two a layer).
        if (mc_bell) {
            // in place on the chain's rows, all tokens' picks as one list of rows
            ggml_tensor * rows = ggml_moe_rows(ctx0, ggml_reshape_3d(ctx0, down_g, down_g->ne[0], down_g->ne[1] * down_g->ne[2], 1), mc_bell_ids, mc_slot_ids, mc_bell);
            ggml_backend_sched_set_tensor_backend(sched, rows, mc_bell_b);
            cb(rows, "ffn_moe_bell_rows", il);
            down_g = ggml_reshape_3d(ctx0, rows, down_g->ne[0], down_g->ne[1], down_g->ne[2]);
        }
        const bool chain_merge = llama_live_opt([]() -> bool { const char * e = moe_opt("chain-merge"); return e && atoi(e) != 0; });
        const bool mc_late = chain_merge && n_tokens == 1 && mc_cpu_backend && !mc_pp && !mc_ppk && !mc_ids_all && !mc_miss_ids && !mc_mix_b && !mc_cstream;
        if (!mc_mix_b && !mc_cstream && !mc_late) {   // the mix queues the home card's chain behind the id mask and hidden state the other card reads (rule 2 below)
            ggml_build_forward_expand(gf, down_g);
        }
    }

    if (weight_before_ffn) {
        // repeat cur to [n_embd, n_expert_used, n_tokens]
        ggml_tensor * repeated = ggml_repeat_4d(ctx0, cur, n_embd, n_expert_used, n_tokens, 1);
        cur = ggml_mul(ctx0, repeated, weights);
        cb(cur, "ffn_moe_weighted", il);
    }

    // the routed experts' chain (up/gate, activation, down) for expert ids ids_x
    auto expert_chain = [&](ggml_tensor * cur_in, ggml_tensor * ids_x) -> ggml_tensor * {
        ggml_tensor * cur = cur_in;
        // the expert biases are gathered by id: a card's share of the experts has -1 ids (see moe_ids_for_gather)
        ggml_tensor * ids_b = nullptr;
        auto bias_ids = [&]() { if (!ids_b) { ids_b = mm_id_backend ? moe_ids_for_gather(ctx0, ids_x, n_expert, sched, mm_id_backend) : ids_x; } return ids_b; };
        ggml_tensor * up = nullptr;
        ggml_tensor * experts = nullptr;

        if (gate_up_exps) {
            // merged gate_up path: one mul_mat_id, then split into gate and up views
            ggml_tensor * gate_up = build_lora_mm_id(gate_up_exps, cur, ids_x, slots, true, il); // [n_ff*2, n_expert_used, n_tokens]
            cb(gate_up, "ffn_moe_gate_up", il);

            if (up_exps_s) {
                cb(gate_up, "ffn_moe_gate_up_scaled", il);
            }

            if (gate_up_exps_b) {
                gate_up = ggml_add_id(ctx0, gate_up, gate_up_exps_b, bias_ids());
                cb(gate_up, "ffn_moe_gate_up_biased", il);
            }

            const int64_t n_ff = gate_up->ne[0] / 2;
            cur = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], 0);
            cb(cur, "ffn_moe_gate", il);
            up  = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
            cb(up, "ffn_moe_up", il);
        } else {
            // separate gate and up path
            up = build_lora_mm_id(up_exps, cur, ids_x, slots, true, il); // [n_ff, n_expert_used, n_tokens]
            cb(up, "ffn_moe_up", il);
            if (!gate_exps) { moe_scaled_product_fork(up)->flags |= GGML_TENSOR_FLAG_FORK_OBS; }   // no gate product: the router picks are observed on this one

            if (mcache && !mc_mix_b) {
                ggml_tensor * up_p = moe_scaled_product_fork(up);   // the product, under a per-expert scale
                ggml_fork_mmid_set_src(up_p, GGML_FORK_MMID_SRC_TABLE, mcache->host_table);
                ggml_fork_mmid_set_cache_absent(up_p, mc_miss_ids && !mc_cpu_ids ? INT32_MIN : mcache->n_slots);   // no id equals INT32_MIN: nothing on the host, the router observation stays
                if (mc_cpu_backend) {
                    // must run where the skip table is honored (CPU), never op-offloaded
                    ggml_backend_sched_set_tensor_backend(sched, up_p, mc_cpu_backend);
                    ggml_backend_sched_set_tensor_backend(sched, up, mc_cpu_backend);
                }
            }

            if (up_exps_s) {
                cb(up, "ffn_moe_up_scaled", il);
            }

            if (up_exps_b) {
                up = ggml_add_id(ctx0, up, up_exps_b, bias_ids());
                cb(up, "ffn_moe_up_biased", il);
            }

            if (gate_exps) {
                cur = build_lora_mm_id(gate_exps, cur, ids_x, slots, true, il); // [n_ff, n_expert_used, n_tokens]
                cb(cur, "ffn_moe_gate", il);

                if (mcache && !mc_mix_b) {
                    ggml_tensor * gate_p = moe_scaled_product_fork(cur);   // the product, under a per-expert scale
                    if (mc_pred) {
                        ggml_fork_mmid_set_src(gate_p, GGML_FORK_MMID_SRC_AUX, mc_pred);
                    }
                    if (probs && llama_moe_cache_wants_probs_fork()) {
                        ggml_fork_mmid_set_src(gate_p, GGML_FORK_MMID_SRC_PROBS, probs);   // policy r: the router's probability of every expert for these tokens, the relevance the cache scores by
                    }
                    ggml_fork_mmid_set_src(gate_p, GGML_FORK_MMID_SRC_TABLE, mcache->host_table);
                    ggml_fork_mmid_set_cache_absent(gate_p, mc_miss_ids && !mc_cpu_ids ? INT32_MIN : mcache->n_slots);
                    if (mc_ppk) { ggml_format_name(gate_p, "ffn_moe_defer_ppk-%d", il); }   // the prompt upload observed the pass's ids already: the CPU's op must not count them again
                    if (mc_cpu_backend) {
                        ggml_backend_sched_set_tensor_backend(sched, gate_p, mc_cpu_backend);
                        ggml_backend_sched_set_tensor_backend(sched, cur, mc_cpu_backend);
                    }
                }
            } else {
                cur = up;
            }

            if (gate_exps_s) {
                cb(cur, "ffn_moe_gate_scaled", il);
            }

            if (gate_exps_b) {
                cur = ggml_add_id(ctx0, cur, gate_exps_b, bias_ids());
                cb(cur, "ffn_moe_gate_biased", il);
            }
        }

        const bool has_gate = gate_exps || gate_up_exps;

        switch (type_op) {
            case LLM_FFN_SILU:
                if (gate_exps) {
                    if (il >= 0) {
                        const float limit = hparams.swiglu_clamp_exp[il];
                        constexpr float eps = 1e-6f;
                        if (limit > eps) {
                            if (moe_uses_swiglu_clamp(arch, hparams)) {
                                cur = ggml_swiglu_clamp(ctx0, cur, up, limit);
                            } else {
                                up = ggml_clamp(ctx0, up, -limit, limit);
                                cb(up, "ffn_moe_up_clamped", il);
                                ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                                cb(gate_act, "ffn_moe_silu", il);
                                gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                                cb(gate_act, "ffn_moe_silu_clamped", il);
                                cur = ggml_mul(ctx0, gate_act, up);
                            }
                            cb(cur, "ffn_moe_swiglu_limited", il);
                            break;
                        }
                    }
                }

                if (has_gate) {
                    cur = ggml_swiglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_swiglu", il);
                } else {
                    cur = ggml_silu(ctx0, cur);
                    cb(cur, "ffn_moe_silu", il);
                } break;
            case LLM_FFN_SITU:
                {
                    GGML_ASSERT(has_gate);
                    cur = situ(cur, up);
                    cb(cur, "ffn_moe_situ", il);
                } break;
            case LLM_FFN_GELU:
                if (has_gate) {
                    cur = ggml_geglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_geglu", il);
                } else {
                    cur = ggml_gelu(ctx0, cur);
                    cb(cur, "ffn_moe_gelu", il);
                } break;
            case LLM_FFN_SWIGLU_OAI_MOE:
                {
                    // TODO: move to hparams?
                    constexpr float alpha = 1.702f;
                    constexpr float limit = 7.0f;
                    cur = ggml_swiglu_oai(ctx0, cur, up, alpha, limit);
                    cb(cur, "ffn_moe_swiglu_oai", il);
                } break;
            case LLM_FFN_RELU:
                if (has_gate) {
                    cur = ggml_reglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_reglu", il);
                } else {
                    cur = ggml_relu(ctx0, cur);
                    cb(cur, "ffn_moe_relu", il);
                } break;
            case LLM_FFN_RELU_SQR:
                if (has_gate) {
                    // TODO: add support for gated squared relu
                    GGML_ABORT("fatal error: gated squared relu not implemented");
                } else {
                    cur = build_relu_clamp(ctx0, cur, hparams.relu_clamp);
                    cur = ggml_sqr(ctx0, cur);
                    cb(cur, "ffn_moe_relu_sqr", il);
                } break;
            default:
                GGML_ABORT("fatal error");
        }

        // upstream (#30656): src1 of the down projection can exceed the F16 range on these architectures, so it is rescaled by a power of two and the product scaled back
        // (the amax op cannot be split across devices, so these architectures are denied -sm tensor [TAG_MOE_AMAX_SCALE])
        const bool use_amax = llm_arch_mmid_down_bf16(arch) && prec_policy.get_src1(down_exps) != GGML_PREC_BF16;
        llm_graph_amax_src1 amax_src1 = { nullptr, nullptr };
        if (use_amax) {
            amax_src1 = build_amax_src1_f16(cur);
            cur = amax_src1.res;
        }
        experts = build_lora_mm_id(down_exps, cur, ids_x, slots, true, il); // [n_embd, n_expert_used, n_tokens]
        cb(experts, "ffn_moe_down", il);
        if (amax_src1.scale_s) {
            experts = ggml_mul(ctx0, experts, amax_src1.scale_s);
        }
        return experts;
    };

    // multi-GPU prefill (big batches, no MoE cache chain): the routed experts are split over the GPUs in contiguous id
    // ranges, each GPU streams its own range over its own PCIe link and computes it; ids outside a GPU's range are -1
    // (skipped, zero rows); each GPU weights and sums its experts and the partial outputs are added. Shares:
    // (1 - alpha) * [fastest link] + alpha * (link GB/s / sum), alpha measured by the MoE cache's prefill tuner
    // (1 = all GPUs by bandwidth, 0 = fastest only) or fixed by LLAMA_PREFILL_SPLIT
    // pc: --moe staging=0 (cstream): the cache layer whose blocks on the part's card hold its experts (the layer on its home card, a shadow of it on another card)
    struct split_part { ggml_backend_t b; double gbs; int64_t lo, hi; const llama_moe_cache_layer_fork * pc = nullptr; int chunk = 0; };
    std::vector<split_part> parts;
    if ((!mcache || mc_cstream) && n_tokens >= 32 && sched && !up_exps_b && !gate_exps_b && !down_exps_b && !gate_up_exps_b && loras->empty()) {
        const float alpha = llama_moe_cache_prefill_alpha_fork();
        // fork: a dense split pass (moe_ranges) shares the experts over the cards of its ranges by the live balance's per-card shares (all on the expert card
        // while the helpers hold none), whatever the expert-only split's alpha says. alpha is 0 by default now (MiMo fix), and this block then
        // never ran in a dense split: every expert stayed on the expert card and the balance's expert trial changed nothing but its log line.
        const bool range_mode = !moe_ranges.empty();
        {   // why a forced expert split does not run (K3.1 k31ep2: card 1 got no bytes): logged for the first expert layers of the first graphs
            static int n_said = 0;
            if (alpha > 0.0f && !range_mode && llama_dsplit_cur_fork() == 0 && n_said++ < 4) {
                LLAMA_LOG_WARN("%s: expert split off for layer %d (%lld tokens): the dense split's planner chose one card for this pass\n", __func__, il, (long long) n_tokens);
            }
        }
        if ((alpha > 0.0f || range_mode) && llama_dsplit_cur_fork() != 0) {   // fork: --moe dense-split=auto chose one card for this pass: no expert split either
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
                ggml_backend_dev_t d = ggml_backend_get_device(b);
                if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    bool in_ranges = !range_mode;   // range mode: only the cards that hold a range of this pass
                    // (all ranges of the pass, ds_r, not only this call's: a builder may call once per range, see llama_model_qwen4exp::graph)
                    for (const auto & rg : ds_r) { in_ranges = in_ranges || rg.b == b; }
                    const double g = llama_moe_cache_link_gbs_fork(d);
                    if (g > 0 && in_ranges) { parts.push_back({ b, g, 0, 0 }); }
                }
            }
            if (parts.size() >= 2) {
                double sum = 0; size_t fast = 0;
                for (size_t i = 0; i < parts.size(); ++i) { sum += parts[i].gbs; if (parts[i].gbs > parts[fast].gbs) { fast = i; } }
                // slowest first: their chains are issued first, so they stream while the faster GPUs work
                const ggml_backend_t fast_b = parts[fast].b;
                // --moe split-order=fast issues the fastest link's chain first. With the staging slots in place the slow link has nothing left to "stream while the others
                // work", and a chain issued first holds the others back: nsys, GLM 8k, split 0.5: the x4's chain (30 ms) ran alone, then the x16's (111 ms), per layer.
                const bool fast_first = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("split-order"); return e && strcmp(e, "fast") == 0; });
                std::sort(parts.begin(), parts.end(), [&](const split_part & x, const split_part & y) { return fast_first ? x.gbs > y.gbs : x.gbs < y.gbs; });
                // --moe split-slow-share=F: the cards that are not on the fastest link hold F of the experts together (e.g. 0.25: a quarter of the experts is uploaded to and
                // computed on the x4 card, the rest on the x16 card), split among themselves by link rate. Without it the share is alpha x the link share, which for
                // x16 25.8 + x4 6.5 GB/s is at most 20% (alpha 1) and 10% at alpha 0.5: measured by nsys, GLM 8k, the x4 card then received 11% of the uploaded bytes.
                const double slow_share = llama_live_opt([]() -> double { const char * e = llama_moe_get_opt("split-slow-share"); return e ? atof(e) : -1.0; });
                double slow_sum = 0.0, top = 0.0;
                for (const auto & pt : parts) { top = std::max(top, pt.gbs); }
                for (const auto & pt : parts) { if (pt.gbs < top) { slow_sum += pt.gbs; } }
                // The counts come from the share controller (see llama_split_ctl above) when the layer has an owner among the cards and nothing fixes the shares by
                // hand; otherwise from the upload rates as before.
                static const bool ctl_on = split_opt("split-chunks", 1) <= 1;   // --moe split-auto=0 stops the tuning (llama_split_ctl_poll_fork), not the table
                std::vector<int64_t> n_of;
                if (ctl_on && slow_share < 0.0 && (!moe_ranges.empty() || (router_w && router_w->buffer))) {
                    // the ranges name the reference card themselves: a model that hands in its router logits has no router matrix here, and a card's copy of it has
                    // no buffer while its blocks are lent out. Both fell to the upload shares below, alpha 0: every expert on one card whatever the plan said
                    // range mode (dense split): every card hands its partial results on, the router runs on the expert card's range: that card is the reference
                    const ggml_backend_dev_t od = !moe_ranges.empty() ? ggml_backend_get_device(ds_r[llama_ds_xr_fork(ds_r)].b)
                                                                      : ggml_backend_buft_get_device(ggml_backend_buffer_get_type(router_w->buffer));
                    std::vector<std::pair<ggml_backend_dev_t, double>> cards;
                    size_t owner_i = parts.size();
                    for (size_t i = 0; i < parts.size(); ++i) {
                        cards.push_back({ ggml_backend_get_device(parts[i].b), parts[i].gbs });
                        if (od && cards.back().first == od) { owner_i = i; }
                    }
                    const double bytes_layer = (double) ((up_exps ? ggml_nbytes(up_exps) : 0) + (gate_exps ? ggml_nbytes(gate_exps) : 0) + (down_exps ? ggml_nbytes(down_exps) : 0));
                    if (owner_i < parts.size()) { n_of = split_ctl_counts(il, n_tokens, cards, owner_i, n_expert, n_embd, bytes_layer, !moe_ranges.empty()); }
                    // --moe split-pattern=a:b:c (tests): the experts every helper holds, per layer, cycled over the layers (0 = helper off, the owner keeps the
                    // rest and at least one). The controller's results depend on timing; this gives every shape it can produce on demand: a layer with one
                    // card only next to split layers, a card with a single expert, a card with all but one. Each must give the same perplexity as one card.
                    static const std::vector<int64_t> pattern = [] {
                        std::vector<int64_t> p;
                        const char * e = llama_moe_get_opt("split-pattern");
                        for (const char * s = e; s && *s; ) { p.push_back(atoll(s)); s = strchr(s, ':'); if (s) { ++s; } }
                        return p;
                    }();
                    // --moe split-pattern-after=N: the pattern applies once the controller has read N measurements (the start shares before that). A change
                    // of shape from one graph to the next is what the controller does after its first measurement; this makes that change repeatable.
                    const long pattern_after = llama_live_opt([]() -> long { const char * e = llama_moe_get_opt("split-pattern-after"); return e ? atol(e) : 0L; });
                    if (!pattern.empty() && owner_i < parts.size() && g_split_ctl.n_updates >= pattern_after) {
                        n_of.assign(parts.size(), 0);
                        int64_t used = 0;
                        for (size_t i = 0; i < parts.size(); ++i) {
                            if (i == owner_i) { continue; }
                            n_of[i] = std::max<int64_t>(0, std::min<int64_t>(n_expert - 1 - used, pattern[(size_t) il % pattern.size()]));
                            used += n_of[i];
                        }
                        n_of[owner_i] = n_expert - used;
                    }
                    if (!n_of.empty() && getenv("LLAMA_SPLIT_CTL_DEBUG") && atoi(getenv("LLAMA_SPLIT_CTL_DEBUG")) >= 2) {
                        std::string txt;
                        for (size_t i = 0; i < parts.size(); ++i) {
                            txt += std::string(" ") + ggml_backend_name(parts[i].b) + (i == owner_i ? "(owner) " : " ") + std::to_string(n_of[i]);
                        }
                        LLAMA_LOG_WARN("prefill split: layer %d, %lld tokens:%s\n", il, (long long) n_tokens, txt.c_str());
                    }
                }
                // layer-major with an expert split: each card's ring holds an equal share of the layer as one entry for the whole call (cs_shadow_drop keeps
                // it), so the shares stay equal and fixed while the walk holds (the share controller's moves would outgrow an entry or re-upload a part)
                if (llama_moe_cache_lm_split_hold_fork()) {
                    n_of.assign(parts.size(), 0);
                    for (size_t i = 0; i < parts.size(); ++i) { n_of[i] = (int64_t) ((i + 1) * (size_t) n_expert / parts.size() - i * (size_t) n_expert / parts.size()); }
                }
                int64_t lo = 0;
                std::vector<split_part> kept;
                for (size_t i = 0; i < parts.size(); ++i) {
                    double share = (1.0 - alpha) * (parts[i].b == fast_b) + alpha * parts[i].gbs / sum;
                    if (slow_share >= 0.0 && slow_sum > 0.0) {
                        share = parts[i].gbs < top ? slow_share * parts[i].gbs / slow_sum : (1.0 - slow_share) * parts[i].gbs / (sum - slow_sum);
                    }
                    int64_t hi = i + 1 == parts.size() ? n_expert : std::min<int64_t>(n_expert, lo + llround(share * n_expert));
                    if (!n_of.empty()) { hi = std::min<int64_t>(n_expert, lo + n_of[i]); }
                    if (hi > lo) { kept.push_back({ parts[i].b, parts[i].gbs, lo, hi }); }
                    lo = hi;
                }
                parts = kept;
                {
                    static int n_said = 0;
                    if (n_said++ < 4) {
                        std::string txt;
                        for (const auto & pt : parts) { txt += std::string(" ") + ggml_backend_name(pt.b) + " [" + std::to_string(pt.lo) + "," + std::to_string(pt.hi) + ")"; }
                        LLAMA_LOG_WARN("%s: expert split, layer %d (%lld tokens, alpha %.2f, hold %d):%s\n", __func__, il, (long long) n_tokens, alpha, (int) llama_moe_cache_lm_split_hold_fork(), txt.c_str());
                    }
                }
                // --moe split-chunks=N: every card's expert range is cut into N blocks (more parts on the same card). A block is staged and uploaded on its own and its
                // matmul starts when ITS experts have arrived, while the next block uploads: the card computes in step with its transfer inside the layer, instead of
                // waiting for the whole range (nsys, GLM 8k: the x16 card did no compute while a layer's tensor of 1.8 GB arrived, about 70 ms per tensor). The blocks of a
                // card keep their order after the other card's blocks of the same layer; each is one more mask, one more MUL_MAT_ID per tensor and one more sum.
                const int chunks = llama_live_opt([]() -> int { const char * e = llama_moe_get_opt("split-chunks"); return e ? std::max(1, atoi(e)) : 1; });
                if (chunks > 1 && !mc_cstream) {   // a card's table holds one range (cstream)
                    std::vector<split_part> cut;
                    for (const auto & pt : parts) {
                        for (int ci = 0; ci < chunks; ++ci) {
                            const int64_t clo = pt.lo + (pt.hi - pt.lo) * ci / chunks, chi = pt.lo + (pt.hi - pt.lo) * (ci + 1) / chunks;
                            if (chi > clo) { cut.push_back({ pt.b, pt.gbs, clo, chi }); }
                        }
                    }
                    parts = cut;
                }
                // One card may be left here (the share controller switched the other cards off for this layer, or a share rounded to no expert): the layer
                // stays in the split path with that one card holding every expert. It used to drop to the generic chain, whose matmuls are not pinned: the
                // scheduler then gave them to the first backend that takes host weights, whichever card the controller had meant, in the middle of a graph
                // whose other layers are pinned. Measured on Qwen3.8-Flash-Next with the x4-linked card listed first: 17 of 48 layers switched off after the
                // first pass, their experts all went to the x4 card, and the second perplexity chunk came out NaN (one card: 1.1086). A graph is now split
                // in every expert layer or in none. --moe split-single=generic restores the old behaviour (to reproduce that fault).
                const bool single_generic = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("split-single"); return e && strcmp(e, "generic") == 0; });
                if (single_generic && parts.size() < 2) { parts.clear(); }
            } else {
                parts.clear();   // one GPU: nothing to split
            }
        }
    }
    // fork: dense split (moe_ranges, set by the model builder): the split path is taken in any case; without an expert split, the expert card (the fastest
    // link, see llama_model_glm5_next::graph; its range by llama_ds_xr_fork) holds all experts, also when this call carries only another card's range
    // --moe staging=0: a dense split pass takes the layer's cache like any prompt pass (the prompt chain, or the decode chain where its blocks cannot hold the
    // pass), for every token of the call on the cache's card; the end of this function hands each range its rows. The part below would stage the experts.
    const bool range_cache = !moe_ranges.empty() && mcache && no_staging;
    if (!moe_ranges.empty() && no_staging && !mcache) {
        static int n_log = 0;
        if (n_log++ < 3) { LLAMA_LOG_WARN("%s: --moe staging=0: a dense split pass of %lld tokens has no cache path at layer %d: its experts stage\n", __func__, (long long) n_tokens, il); }
    }
    if (!moe_ranges.empty() && parts.empty() && sched && !range_cache) {
        parts.push_back({ ds_r[llama_ds_xr_fork(ds_r)].b, llama_moe_cache_link_gbs_fork(ggml_backend_get_device(ds_r[llama_ds_xr_fork(ds_r)].b)), 0, n_expert });
    }
    // --moe staging=0: every card computes its range from its own blocks: the layer's on its home card, a shadow of the layer on another card, each with a table that
    // holds only that range (llama_moe_cache_cs_shadow_fork, cs_copy). A card that cannot hold its range: the layer's own chain over every expert (mc_pp below).
    // --moe cs-chunks=N: each card's range of the layer in N chunks, each a part with its own table and split, so the cache's ring holds chunks and not whole layers
    // (the graph gets the bytes: bigger passes). A layer no split shares out: its chunks all on its home card.
    // Two tries: the cards' ranges as the split shared them out; a card that cannot hold its range (no class of the layer's shape there) leaves the layer on its home
    // card, in chunks all the same (Qwen3.8 expert split, 4 chunks: layer 2 has no class on the other card, ran whole and found 174 ring blocks for 512 experts: abort).
    const int nch = mc_cstream && sched ? llama_moe_cache_cs_chunks_fork() : 1;
    const auto home_part = [&]() {   // every expert of the layer on its home card (the card whose blocks hold it)
        const ggml_backend_dev_t home = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(mcache->dev_table->buffer));
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched) && parts.empty(); ++i) {
            ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
            if (ggml_backend_get_device(b) == home) { parts.push_back({ b, llama_moe_cache_link_gbs_fork(home), 0, n_expert }); }
        }
    };
    // A layer with every expert on one card: that card is the layer's home (in a dense split pass not the split's expert card), and the layer runs there as a part.
    // Its blocks are freed behind its last matmul (reduce's rel), so the card's next uploads start beside the sum and the next layer's attention; the layer's own
    // chain freed them at the card's next entry, behind that attention. In a dense split pass each range's rows cross to it and back as the staged split sends
    // them (f16 by default, llama_dsplit_hop_mode_range_fork): the own chain took the whole call as f32 by way of the expert card (GLM 3.0 12k, a layer homed on
    // the other card: 33 ms of hand-offs against 10 staged); in chunks the expert card computed every layer from shadows, and the home entries stayed in the
    // ring's order unused (GLM 3.5, 2 chunks: the ring ran out of blocks, abort).
    const bool cs_home = mc_cstream && sched;
    // fork: a later run of a looped layer (llama-moe-loop-fork.h): every part a shadow entry of its own (llama_moe_cache_cs_shadow_fork with the slot), no mix
    // (its home part computes from the layer's blocks), never the layer's own entry or chain (the stream gave its blocks to the layers after its first run)
    const bool loop_run = mc_cstream && mcache && mcache->il != il;
    if (cs_home && parts.size() <= 1) { parts.clear(); }
    // --moe staging=0, the prompt mix (llama_moe_cache_cs_mix_dev_fork): a layer behind a slower link computes on its home card what its blocks hold (an entry that
    // copies nothing) and on the fastest link's card every other expert, from its shadow there, which the stream fills ahead like any entry; the two sums meet on the
    // home card (the owner). A layer on the fastest link runs whole on it in a mix call: an expert split would upload to the home cards, whose blocks the mix keeps.
    const ggml_backend_dev_t mix_dev = cs_home && moe_ranges.empty() && !loop_run ? llama_moe_cache_cs_mix_dev_fork(mcache) : nullptr;
    if (cs_home && moe_ranges.empty() && llama_moe_cache_cs_mix_call_fork()) {
        parts.clear();
        if (mix_dev) {
            home_part();
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched) && parts.size() == 1; ++i) {
                ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
                if (ggml_backend_get_device(b) == mix_dev && b != parts[0].b) { parts.push_back({ b, llama_moe_cache_link_gbs_fork(mix_dev), 0, n_expert }); }
            }
            if (parts.size() < 2) { parts.clear(); }
        }
    }
    // staging=0 computes a pass that is no split and no mix where staged did (staging removal changes where the copies land, nothing else): every layer's
    // experts on the expert card (a dense split pass: the split's expert card), from a shadow there for a layer of another card; --moe moe-split=home: on the layer's own card
    const ggml_backend_dev_t exp_dev = cs_home && parts.empty() && (!moe_ranges.empty() || !llama_moe_cache_cs_mix_call_fork()) ?
            llama_moe_cache_cs_expert_dev_fork(mcache, moe_ranges.empty() ? nullptr : ggml_backend_get_device(ds_r[llama_ds_xr_fork(ds_r)].b)) : nullptr;
    for (int attempt = 0; mc_cstream && attempt < 2; ++attempt) {
        if (parts.empty() && cs_home && attempt == 0 && exp_dev) {
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched) && parts.empty(); ++i) {
                ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
                if (ggml_backend_get_device(b) == exp_dev) { parts.push_back({ b, llama_moe_cache_link_gbs_fork(exp_dev), 0, n_expert }); }
            }
        }
        if (parts.empty() && cs_home) { home_part(); }
        if (nch > 1) {
            // a part is cut only as far as the ring's entry asks (a layer's experts / chunks): an expert split's half layer at 2 chunks is one entry as it is, with
            // the ring half the size. Every further entry costs a pass over all tokens (zeroed outputs, quantized inputs, a sum): Qwen3.8, 6.9k tokens, 6.5 ms each.
            const int64_t unit = (n_expert + nch - 1) / nch;
            std::vector<split_part> cut;
            for (const auto & pt : parts) {
                // the mix's home part copies nothing and computes what the layer's own blocks hold: one entry, the layer itself (its shadow's chunks mask by those)
                const int64_t n = attempt == 0 && mix_dev && ggml_backend_get_device(pt.b) != mix_dev ? 1 : (pt.hi - pt.lo + unit - 1) / unit;
                for (int64_t ci = 0; ci < n; ++ci) {
                    const int64_t clo = pt.lo + (pt.hi - pt.lo) * ci / n, chi = pt.lo + (pt.hi - pt.lo) * (ci + 1) / n;
                    if (chi > clo) { cut.push_back({ pt.b, pt.gbs, clo, chi, nullptr, (int) ci }); }
                }
            }
            parts = cut;
        }
        if (parts.empty()) { break; }
        bool ok = true;
        for (auto & pt : parts) { pt.pc = ok ? llama_moe_cache_cs_shadow_fork(mcache, ggml_backend_get_device(pt.b), pt.hi - pt.lo, pt.chunk, il) : nullptr; ok = ok && pt.pc; }
        if (ok) { break; }
        {
            static int n_said = 0;
            if (n_said++ < 4) { LLAMA_LOG_WARN("%s: expert split dropped for layer %d (%lld tokens, attempt %d): a card has no shadow blocks for its part (%zu parts)\n", __func__, il, (long long) n_tokens, attempt, parts.size()); }
        }
        parts.clear();   // a part without its blocks: once more with the layer on its home card alone, then the layer's own chain over every expert (mc_pp below)
    }
    // The plan's word against what is built, whatever path the layer took above: a split pass whose plan shares this layer's experts over the cards must compute them on
    // more than one. The shares were lost here without a word (no router matrix, no blocks for a part) and one card stood still while the log showed its share
    if (!moe_ranges.empty() && n_tokens >= 32) {
        const size_t xr = llama_ds_xr_fork(ds_r);
        double fh = 0.0;
        for (size_t r = 0; r < ds_r.size(); ++r) { if (r != xr) { fh += std::max(0.0, llama_dsplit_card_f_fork(il, n_tokens, ggml_backend_get_device(ds_r[r].b))); } }
        const int64_t nh = llround(fh * (double) n_expert);
        if (nh > 0 && nh < n_expert) {   // all on one card is a plan too (whole layers)
            const bool shared = std::any_of(parts.begin(), parts.end(), [&](const split_part & pt) { return pt.b != parts[0].b; });
            (shared ? g_ds_x_shared : g_ds_x_lost)++;
            static std::atomic<int> n_said { 0 };
            if (!shared && n_said++ < 8) {
                LLAMA_LOG_WARN("%s: expert shares lost, layer %d, %lld tokens: planned %lld of %lld experts on the other cards, built on one\n", __func__, il, (long long) n_tokens, (long long) nh, (long long) n_expert);
            }
        }
    }
    if (loop_run && parts.empty()) {   // a later run with no shadow entry: the plain path (the layer's own chain would read its first run's entry)
        static int n_said = 0;
        if (n_said++ < 4) { LLAMA_LOG_WARN("%s: moe-cache: loop: slot %d (layer %d) found no shadow entry for its stream: the plain path\n", __func__, il, mcache->il); }
        mcache = nullptr; mc_pp = false; mc_cstream = false;
    }
    for (const auto & pt : parts) { if (pt.pc) { llama_moe_cache_cs_range_fork(pt.pc, (int32_t) pt.lo, (int32_t) pt.hi); } }
    if (exp_dev && !loop_run && !parts.empty() && std::none_of(parts.begin(), parts.end(), [&](const split_part & pt) { return pt.pc == mcache; })) { llama_moe_cache_cs_drop_fork(mcache); }
    bool mix_on = false;   // the mix's two parts are in place: each one's table masks the other's experts (-1 ids over the full range)
    if (mix_dev) {   // the mix's roles, when both cards kept their parts (else the layer runs whole on its home card, the second try above)
        bool on_fast = false, on_home = false;
        for (const auto & pt : parts) { (ggml_backend_get_device(pt.b) == mix_dev ? on_fast : on_home) = true; }
        mix_on = on_fast && on_home;
        for (const auto & pt : parts) { if (pt.pc && mix_on) { llama_moe_cache_cs_mix_fork(pt.pc, ggml_backend_get_device(pt.b) == mix_dev ? 2 : 1); } }
    }
    if (mc_mix_b) {   // the fastest link's card: every expert id the home card does not hold
        parts.push_back({ mc_mix_b, llama_moe_cache_link_gbs_fork(ggml_backend_get_device(mc_mix_b)), 0, n_expert });
    }
    ggml_tensor * experts = nullptr;
    if (!parts.empty()) {
        // The OWNER of the layer is the card that holds its dense weights (attention, norms, router): the router weight says which. Nothing below assumes two cards or
        // a particular link: any number of cards, each with its own expert range, and the owner may be any of them (or none: a layer whose dense part is on the CPU).
        // Three rules keep the owner's compute stream free of the other cards (nsys, OLMoE 3.4k tokens, x16 owner + x4 helper, the owner idle 27 ms of a 77 ms layer):
        //  1. The id helpers f and f1 are put in the graph here, right behind the router, so they are computed by the owner. Left to the first id mask that reads
        //     them, f1 landed among the FIRST chain's pinned nodes, i.e. on the helper card, and the owner's own id mask then waited for a copy back from the helper.
        //  2. The owner's id mask is built first (it joins the owner's dense split), the owner's expert chain last: the helpers' input copies are issued before the
        //     owner's matmuls are queued, so they leave the owner right after the dense part.
        //  3. The partial sums are added on the owner AFTER its own chain: sum = owner's part, then + each helper's part. The scheduler starts a new split at an add
        //     that reads another card's tensor (see pass 5 in ggml_backend_sched_split_graph), so the owner's own matmuls never wait for a helper's result.
        ggml_backend_t owner_b = nullptr;
        if (router_w && router_w->buffer) {
            const ggml_backend_dev_t owner_dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(router_w->buffer));
            for (const auto & pt : parts) { if (owner_dev && ggml_backend_get_device(pt.b) == owner_dev) { owner_b = pt.b; } }
        }
        if (!moe_ranges.empty()) {
            // range mode: the expert card (llama_ds_xr_fork) plays the owner for the id helpers
            owner_b = nullptr;
            for (const auto & pt : parts) { if (pt.b == ds_r[llama_ds_xr_fork(ds_r)].b) { owner_b = pt.b; } }
        }
        if (mc_mix_b) {   // the mix: the owner holds no part, its cache chain is its part
            const ggml_backend_dev_t home = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(mcache->dev_table->buffer));
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                if (ggml_backend_get_device(ggml_backend_sched_get_backend(sched, i)) == home) { owner_b = ggml_backend_sched_get_backend(sched, i); }
            }
        }
        if (owner_b) {
            std::stable_partition(parts.begin(), parts.end(), [&](const split_part & pt) { return pt.b != owner_b; });   // helpers first, the owner's chain(s) last
        }
        // id in [lo, hi) -> kept, else -1 (on the integer-valued floats: clamp(id - lo + 1, 0, 1) * clamp(hi - id, 0, 1))
        ggml_tensor * f  = mc_cstream ? nullptr : ggml_cast(ctx0, ggml_cont(ctx0, selected_experts), GGML_TYPE_F32);   // cstream parts: their tables mask the ids
        ggml_tensor * f1 = f ? ggml_scale_bias(ctx0, f, 1.0f, 1.0f) : nullptr;
        if (f1) { ggml_build_forward_expand(gf, f1); }   // rule 1
        ggml_tensor * cs_ids = nullptr;   // cstream: every token's ids, flat, on the owner right behind the router (rule 1): each part's table read takes them
        if (mc_cstream) {
            ggml_tensor * c = ggml_cont(ctx0, selected_experts);
            ggml_format_name(c, "ffn_moe_cs_ids-%d", il);   // the k arm's late fix reads it back behind its split (cs_pio_hook)
            if (owner_b) { ggml_backend_sched_set_tensor_backend(sched, c, owner_b); }
            ggml_build_forward_expand(gf, c);
            cs_ids = ggml_reshape_1d(ctx0, c, n_expert_used*n_tokens);
        }
        std::vector<ggml_tensor *> ids(parts.size());
        // Rule 4: a helper takes its own copy of the router weights together with its id mask, at the very start of its chain. Read straight from the owner by the
        // mul behind the helper's `down` matmul, the 110 KB copy was issued behind that matmul and stood on the helper's link behind the helper's own expert upload
        // of the next layer (nsys, same run: 3.5 ms, which the owner then waited for the partial sum). Early, it travels with the id helpers while the link is free.
        std::vector<ggml_tensor *> w_part(parts.size(), nullptr);
        // Rule 5: what crosses the cards crosses as f16. The hidden state goes to a helper and its partial sum comes back, both [n_embd, n_tokens] f32, over
        // the helper's link in both directions: GLM-5.3-Flash at 8k tokens 131 MB each way, 20 ms + 21 ms of a x4 link per layer, which is what bounds the
        // share the helper can finish in time (and 5 ms + 5 ms of the owner's stream). Half the bytes as f16: the owner casts once for all helpers, a helper
        // casts back in its mask split (so the hidden state arrives with the id helpers, at the very start of its chain), and returns its sum as f16.
        // The expert matmuls quantise their input to 8 bits anyway; the partial sum loses bits 12 and below. --moe split-f16=0 keeps f32, split-f16=in
        // sends the hidden state as f16 and takes the sum back as f32 (llama_dsplit_hop_mode_fork: what each choice costs in perplexity and speed).
        // the dense split (token ranges) has its own default, f16 both ways (llama_dsplit_hop_mode_range_fork); the expert-only split keeps f32 unless asked
        const int  hop_mode    = moe_ranges.empty() ? llama_dsplit_hop_mode_fork() : llama_dsplit_hop_mode_range_fork();
        const bool hop_f16     = hop_mode != 0;   // the hidden state, to the card that computes experts on it
        const bool hop_f16_out = hop_mode == 1;   // the experts' sum, back to the card that holds the tokens
        ggml_tensor * cur16 = nullptr;
        std::vector<ggml_tensor *> cur_part(parts.size(), nullptr);
        if (owner_b && hop_f16 && cur->type == GGML_TYPE_F32 && moe_ranges.empty()) {
            for (const auto & pt : parts) { if (pt.b != owner_b) { cur16 = cur16 ? cur16 : ggml_cast(ctx0, cur, GGML_TYPE_F16); } }
            if (cur16) {
                ggml_backend_sched_set_tensor_backend(sched, cur16, owner_b);
                ggml_build_forward_expand(gf, cur16);
            }
        }
        std::vector<size_t> mask_order;      // rule 2: the owner's masks first
        for (size_t i = 0; i < parts.size(); ++i) { if (parts[i].b == owner_b) { mask_order.push_back(i); } }
        for (size_t i = 0; i < parts.size(); ++i) { if (parts[i].b != owner_b) { mask_order.push_back(i); } }
        for (size_t i : mask_order) {
            // Every operation of a card's id mask is pinned to that card. Left free, the scheduler put them next to the first chain, so the second chain took
            // its ids from the first chain's split and had to wait for it (nsys, GLM 8k: the x16's chain started when the x4's ended).
            auto pin = [&](ggml_tensor * t) { ggml_backend_sched_set_tensor_backend(sched, t, parts[i].b); return t; };
            if (!parts[i].pc) {
            ggml_tensor * lo_m = pin(ggml_clamp(ctx0, pin(ggml_scale_bias(ctx0, f,  1.0f, (float) (1 - parts[i].lo))), 0.0f, 1.0f));
            ggml_tensor * hi_m = pin(ggml_clamp(ctx0, pin(ggml_scale_bias(ctx0, f, -1.0f, (float) parts[i].hi)),       0.0f, 1.0f));
            ggml_tensor * m = pin(ggml_mul(ctx0, lo_m, hi_m));
            if (mc_mix_b) {   // kept: no block on the home card (slot id -1)
                ggml_tensor * held = pin(ggml_clamp(ctx0, pin(ggml_scale_bias(ctx0, pin(ggml_cast(ctx0, mc_slot_ids, GGML_TYPE_F32)), 1.0f, 1.0f)), 0.0f, 1.0f));
                m = pin(ggml_scale_bias(ctx0, held, -1.0f, 1.0f));
            }
            ids[i] = pin(ggml_cast(ctx0, pin(ggml_scale_bias(ctx0, pin(ggml_mul(ctx0, m, f1)), 1.0f, -1.0f)), GGML_TYPE_I32));
            cb(ids[i], "ffn_moe_ids_part", il);
            // all id sets before any chain: the scheduler copies only the used experts of a host weight when the
            // MUL_MAT_ID is the first node of its split (the ids must exist before the split starts)
            ggml_build_forward_expand(gf, ids[i]);
            }
            if (owner_b && parts[i].b != owner_b && !weight_before_ffn) {   // rule 4
                w_part[i] = pin(ggml_cont(ctx0, weights));
                ggml_build_forward_expand(gf, w_part[i]);
            }
            if (cur16 && parts[i].b != owner_b) {                           // rule 5
                cur_part[i] = pin(ggml_cast(ctx0, cur16, GGML_TYPE_F32));
                ggml_build_forward_expand(gf, cur_part[i]);
            }
        }
        // each GPU weights and sums its experts ([n_embd, n_tokens] crosses between the GPUs, not [n_embd, n_expert_used, n_tokens])
        // rel: a cstream part: the first node behind its expert matmuls starts a split whose hook frees the part's blocks (cs_release)
        auto reduce = [&](ggml_tensor * e, ggml_backend_t b, ggml_tensor * w, bool rel = false) {
            ggml_tensor * first = nullptr;
            if (post_exp_norm && arch == LLM_ARCH_ERGO) {   // Ergo: a norm weight per expert [n_embd, n_expert], after the norm, as the layer's own chain (below);
                // a part's zeroed rows stay zero (rms_norm of 0 is 0). It took the shared-weight form here and aborted on two cards: ggml_can_repeat
                GGML_ASSERT(post_exp_norm->ne[1] == n_expert && e->ne[1] == n_expert_used);
                ggml_tensor * ids = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts);
                ids = ggml_reshape_1d(ctx0, ids, n_expert_used * n_tokens);
                ggml_tensor * nw = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, post_exp_norm, ids), e->ne[0], n_expert_used, n_tokens);
                e = ggml_rms_norm(ctx0, e, post_exp_norm_eps);
                ggml_backend_sched_set_tensor_backend(sched, e, b);
                first = e;
                e = ggml_mul(ctx0, e, nw);
                ggml_backend_sched_set_tensor_backend(sched, e, b);
            } else if (post_exp_norm) {   // as the layer's own chain applies it (below), per expert row: a part's zeroed rows stay zero. The parts left it out (muse-spark)
                e = ggml_mul(ctx0, e, post_exp_norm);
                ggml_backend_sched_set_tensor_backend(sched, e, b);
                first = e;
                e = ggml_rms_norm(ctx0, e, post_exp_norm_eps);
                ggml_backend_sched_set_tensor_backend(sched, e, b);
            }
            if (!weight_before_ffn) {
                // in place: the expert outputs have no other reader, and a 15.5k pass held both (2 x 1.5 GB, the graph's peak on Qwen3.8; the lend evicted them from the cache)
                // Not in place by default since: the product of an in-place MUL is a view of the experts, so its views point at the experts and CUDA's fused weighted
                // sum (ggml_cuda_match_moe_weighted_reduction) never matched; the MUL and each ADD ran on their own (Qwen3.6 one card, every expert on the card: 44 ms
                // of k_bin_bcast against 9 ms without the cache, prompt 4846 against 5084 i/s). The product still takes the experts' buffer: the allocator
                // reuses a parent with one reader, and the fusion keeps the product alive, not the experts (ggml-cuda.cu). LLAMA_MOE_WEIGHT_INPLACE=1: in place.
                static const bool inpl = [] { const char * x = getenv("LLAMA_MOE_WEIGHT_INPLACE"); return x && atoi(x) != 0; }();
                e = inpl ? ggml_mul_inplace(ctx0, e, w ? w : weights) : ggml_mul(ctx0, e, w ? w : weights);
                ggml_backend_sched_set_tensor_backend(sched, e, b);
                first = first ? first : e;
            }
            ggml_tensor * sum = ggml_view_2d(ctx0, e, n_embd, n_tokens, e->nb[2], 0);
            for (int64_t i = 1; i < (int64_t) hparams.n_expert_used(il); ++i) {
                sum = ggml_add(ctx0, sum, ggml_view_2d(ctx0, e, n_embd, n_tokens, e->nb[2], i*e->nb[1]));
                ggml_backend_sched_set_tensor_backend(sched, sum, b);
                first = first ? first : sum;
            }
            if (hparams.n_expert_used(il) == 1) {
                sum = ggml_cont(ctx0, sum);
                ggml_backend_sched_set_tensor_backend(sched, sum, b);
                first = first ? first : sum;
            }
            if (rel && first) { ggml_format_name(first, "ffn_moe_cs_rel-%d", il); }
            return sum;
        };
        // fork: dense split. Every card's expert chain reads the hidden state of ALL tokens: the ranges on its own card as they are, the other cards' ranges
        // copied over as f16 (cast once on the range's card, back to f32 on the reading card), concatenated in token order on the reading card.
        std::map<ggml_backend_t, ggml_tensor *> rin_cache;
        auto range_in = [&](ggml_backend_t b) -> ggml_tensor * {
            auto it = rin_cache.find(b);
            if (it != rin_cache.end()) { return it->second; }
            ggml_tensor * acc = nullptr;
            for (size_t r = 0; r < moe_ranges.size(); ++r) {
                ggml_tensor * x = moe_ranges[r].cur;   // [n_embd, tokens of the range] on the range's card
                if (moe_ranges[r].b != b) {
                    if (hop_f16 && x->type == GGML_TYPE_F32) {
                        if (!r16[r]) {
                            r16[r] = ggml_cast(ctx0, x, GGML_TYPE_F16);
                            ggml_backend_sched_set_tensor_backend(sched, r16[r], moe_ranges[r].b);
                            ggml_build_forward_expand(gf, r16[r]);
                        }
                        x = ggml_cast(ctx0, r16[r], GGML_TYPE_F32);
                    } else {
                        x = ggml_cont(ctx0, x);
                    }
                    ggml_backend_sched_set_tensor_backend(sched, x, b);
                }
                if (acc) {
                    acc = ggml_concat(ctx0, acc, x, 1);
                    ggml_backend_sched_set_tensor_backend(sched, acc, b);
                } else {
                    acc = x;
                }
            }
            acc = ggml_reshape_3d(ctx0, acc, n_embd, 1, n_tokens);   // the chain's input layout (cur is [n_embd, 1, n_tokens] here)
            rin_cache[b] = acc;
            return acc;
        };
        // fork: what crosses the cards behind a layer's experts crosses under kernels. In one piece both cards stood still for each other's sums behind every layer's experts (MiMo V2.6,
        // 12450 tokens: 4.7 ms of a 97 ms layer). --moe split-sums-first=3: up, gate and activation of all tokens, then the down matmul of the other cards' tokens, whose sums
        // leave at once and cross while the card's own tokens take theirs (MiMo: no faster than one piece, 2530 against 2552 i/s). =2: all three matmuls in three token pieces, half of the own tokens first; the small pieces cost more than they
        // hid (MiMo: experts 2.0 to 2.5 s of a pass, 2505 to 2334 i/s). =1: in two pieces, the other cards' tokens first. =0: one piece (default)
        const int  sums_first = llama_live_opt([]() -> int { const char * e = moe_opt("split-sums-first"); return e ? atoi(e) : 0; });
        const bool rg_pieces  = sums_first != 0 && moe_ranges.size() > 1 && parts.size() > 1 && hop_f16 && hop_f16_out && !post_exp_norm && !weight_before_ffn && !mc_mix_b &&
                !up_exps_s && !gate_exps_s && !down_exps_s && n_expert_used > 1 && (int64_t) hparams.n_expert_used(il) == n_expert_used &&
                std::all_of(parts.begin(), parts.end(), [&](const split_part & p) {
                    return p.pc && std::count_if(parts.begin(), parts.end(), [&](const split_part & o) { return o.b == p.b; }) == 1 &&
                           std::any_of(moe_ranges.begin(), moe_ranges.end(), [&](const moe_range_fork & g) { return g.b == p.b; }); });
        if (!moe_ranges.empty()) {
            // Every card's input is put in the graph BEFORE any expert chain, so the copies of the other cards' ranges are issued right behind their dense part.
            // Built next to its chain, the copy of the x4 card's range for the x16's chain was queued on the x4's stream behind the x4's whole chain (the read
            // half of a copy runs on the source card's stream, in order): the two chains ran one after the other (nsys, GLM-5.3-Flash 5.5k, dense split: the x16
            // waited 36 ms, then the x4 49 ms, per layer).
            // What each card sends is cast before any card receives (with the scheduler's early send): cast behind the receive, the two directions crossed in turn, 8.6 ms of a
            // 107 ms layer on MiMo V2.6, 12032 tokens. --moe split-order=0: as before
            for (size_t r = 0; r < moe_ranges.size() && hop_f16 && split_order_fork() != 0; ++r) {
                const bool sent = std::any_of(parts.begin(), parts.end(), [&](const split_part & p) { return p.b != moe_ranges[r].b; });
                if (!sent || r16[r] || moe_ranges[r].cur->type != GGML_TYPE_F32) { continue; }
                r16[r] = ggml_cast(ctx0, moe_ranges[r].cur, GGML_TYPE_F16);
                ggml_backend_sched_set_tensor_backend(sched, r16[r], moe_ranges[r].b);
                ggml_build_forward_expand(gf, r16[r]);
            }
            for (size_t i = 0; i < parts.size() && (!rg_pieces || sums_first == 3); ++i) { ggml_build_forward_expand(gf, range_in(parts[i].b)); }
        }
        // cstream part: the card's chain over its blocks. Its table holds only its range (-1 elsewhere: those rows are zeroed and skipped), so it reads every token's ids;
        // the table read starts the part's split, where cs_split_cb waits for the card's uploads ("-s": a shadow of the layer on that card)
        auto cs_slots = [&](const split_part & pt) {   // the part's table read over every token's ids: it starts the part's split (cs_split_cb)
            ggml_tensor * sl = ggml_get_rows(ctx0, pt.pc->dev_table, cs_ids);
            ggml_backend_sched_set_tensor_backend(sched, sl, pt.b);
            if (const int six = llama_moe_cache_cs_shadow_ix_fork(pt.pc); six < 0) { ggml_format_name(sl, "ffn_moe_cs_slots-%d", il); }
            else { ggml_format_name(sl, "ffn_moe_cs_slots-%d-s%d", il, six); }   // cs_split_cb finds the ring entry by the shadow's index
            return ggml_reshape_2d(ctx0, sl, n_expert_used, n_tokens);
        };
        // sel_own: the picks as the part's card holds them. act_only: up to the activation; act: that activation of all tokens, only the down matmul of [t0, t0 + nt) is left
        // sl_all, nt > 0: the chain of the tokens [t0, t0 + nt) only, over the part's table read sl_all (a token piece, below); no per-expert scales there
        auto cs_chain = [&](const split_part & pt, ggml_tensor * x, ggml_tensor * sl_all = nullptr, int64_t t0 = 0, int64_t nt = 0,
                ggml_tensor * sel_own = nullptr, ggml_tensor * act = nullptr, bool act_only = false) {
            // every op on the part's card (the expert chain pins through mm_id_backend): left free, a shadow's matmul ran beside its input and the scheduler
            // copied the whole class view there as an input (Qwen3.8 staging=0: an 8657 MiB graph at 3168 tokens against 3904 lent, passes cut to 384)
            auto pin = [&](ggml_tensor * t) { ggml_backend_sched_set_tensor_backend(sched, t, pt.b); return t; };
            ggml_tensor * sl = sl_all ? sl_all : cs_slots(pt);
            ggml_tensor * sel = sel_own ? sel_own : selected_experts;
            if (nt > 0) {
                if (act) { act = ggml_view_3d(ctx0, act, act->ne[0], act->ne[1], nt, act->nb[1], act->nb[2], t0 * act->nb[2]); }
                x   = !x || x->ne[2] == nt ? x : ggml_view_3d(ctx0, x, x->ne[0], x->ne[1], nt, x->nb[1], x->nb[2], t0 * x->nb[2]);   // the piece's rows themselves, or all rows
                sl  = ggml_view_2d(ctx0, sl, sl->ne[0], nt, sl->nb[1], t0 * sl->nb[1]);
                sel = ggml_view_2d(ctx0, sel, sel->ne[0], nt, sel->nb[1], t0 * sel->nb[1]);
            }
            auto mm = [&](ggml_tensor * w, ggml_tensor * in) {
                ggml_tensor * m = moe_mul_mat_id_fork(ctx0, w, in, sl);
                // zero first: the ids of the other parts' ranges are -1 (a part with every expert has none, unless the mix's table masks the other card's: NaN on
                // Qwen3.6, mix_on_stream: the home part's down matmul left 148 output values unwritten, the weighted sum made NaN logits of them)
                if (pt.lo > 0 || pt.hi < n_expert || mix_on) { ggml_fork_mmid_set_neg_ids(m); }
                ggml_fork_mmid_set_src(m, GGML_FORK_MMID_SRC_TABLE, sel);
                ggml_fork_mmid_set_src(m, GGML_FORK_MMID_SRC_AUX, pt.pc->dev_table);
                return pin(m);
            };
            // per-expert scales (NVFP4's second scale) as the other chains apply them, gathered by the picks' expert ids, not by their blocks (sl).
            // Left out, every stream pass ran Inkling 2's experts about 1e4 too large (llama-moe-scale-fork.h)
            ggml_tensor * sc_ids = nullptr;
            auto sc = [&](ggml_tensor * m, ggml_tensor * w_s) {
                if (w_s && !sc_ids) { sc_ids = ggml_reshape_2d(ctx0, cs_ids, n_expert_used, n_tokens); }
                return moe_expert_scale_fork(ctx0, m, w_s, sc_ids, pin);
            };
            if (act) { return sc(mm(pt.pc->view_of(pt.pc->c, down_exps), act), down_exps_s); }
            ggml_tensor * up_t   = sc(mm(pt.pc->view_of(pt.pc->c, up_exps),   x), up_exps_s);
            ggml_tensor * gate_t = gate_exps ? sc(mm(pt.pc->view_of(pt.pc->c, gate_exps), x), gate_exps_s) : nullptr;
            if (act_only) { return pin(mc_act(gate_t, up_t)); }
            return sc(mm(pt.pc->view_of(pt.pc->c, down_exps), pin(mc_act(gate_t, up_t))), down_exps_s);
        };
        std::vector<ggml_tensor *> partial(parts.size());
        // fork: token pieces (--moe cs-pieces=0: off, the A/B). A one-card stream part's whole chain (up, gate, activation, down, weighting, sum) runs in token
        // pieces, each piece's [n_ff | n_embd, n_expert_used, t] outputs freed before the next, and with every part on one card the parts' sums add up as each
        // part ends, not at the layer's end. A pass then lends its hidden state and one piece's chain, not every part's chain over every token: Qwen3.8 on an
        // 8 GB 4060 lent 0.32 MiB a token (one part's chain over all tokens ~0.12, the 8 parts' kept sums ~0.08, the hyper-connection state ~0.09), passes of
        // 3520 tokens, 4 expert streams for a 13.8k prompt, where a layer-major prompt streams twice. The pieces' down outputs are no larger
        // than twice the layer's output (n_expert_used / 2 pieces); each piece reads the part's blocks again (VRAM reads, no uploads). The part's blocks are
        // freed behind the last piece's matmuls (its cs_rel). Replaces --moe down-chunk=1 (the down matmul alone, a one-part layer only).
        const bool cs_pieces_opt = llama_live_opt([]() -> bool { const char * e = moe_opt("cs-pieces"); return !e || atoi(e) != 0; });
        const bool cs_pieces = cs_pieces_opt && g_cs_pieces_rt_fork.load(std::memory_order_relaxed);   // off when the largest pass fits without them (fit_ub)
        const bool cs_prog = cs_pieces && moe_ranges.empty() && !mc_mix_b && !mix_on && parts.size() > 1 &&
                std::all_of(parts.begin(), parts.end(), [&](const split_part & p) { return p.pc && p.b == parts[0].b; }) &&
                std::none_of(cur_part.begin(), cur_part.end(), [](const ggml_tensor * t) { return t != nullptr; }) &&
                std::none_of(w_part.begin(), w_part.end(), [](const ggml_tensor * t) { return t != nullptr; });
        ggml_tensor * prog_sum = nullptr;   // cs_prog: the sum of the parts so far
        if (rg_pieces) {
            const size_t NR = moe_ranges.size(), NP = parts.size();
            std::vector<ggml_tensor *> sl(NP, nullptr), sel(NP, nullptr), act(NP, nullptr);
            std::vector<std::vector<ggml_tensor *>> sum_of(NP, std::vector<ggml_tensor *>(NR, nullptr));   // part i's sum for the range r: f32 on its own card, f16 for another
            // the tokens [t0, t0 + nt) of the range r through the part i
            auto piece = [&](size_t i, size_t r, int64_t t0, int64_t nt, bool last) {
                const auto & rg = moe_ranges[r];
                auto pin = [&](ggml_tensor * t) { ggml_backend_sched_set_tensor_backend(sched, t, parts[i].b); return t; };
                mm_id_backend = parts[i].b;
                mm_id_lo = (int32_t) parts[i].lo;
                mm_id_hi = (int32_t) parts[i].hi;
                ggml_tensor * x = rg.cur;
                if (act[i]) {
                    x = nullptr;
                } else if (rg.b != parts[i].b) {
                    x = pin(r16[r] ? ggml_cast(ctx0, r16[r], GGML_TYPE_F32) : ggml_cont(ctx0, x));
                }
                if (x) { x = ggml_view_3d(ctx0, x, n_embd, 1, nt, x->nb[1], x->nb[1], (t0 - rg.t0) * x->nb[1]); }
                ggml_tensor * d = cs_chain(parts[i], x, sl[i], t0, nt, sel[i], act[i]);
                ggml_tensor * w = w_part[i] ? w_part[i] : weights;
                w = ggml_view_3d(ctx0, w, 1, n_expert_used, nt, w->nb[1], w->nb[2], t0 * w->nb[2]);
                ggml_tensor * e = pin(ggml_mul(ctx0, d, w));   // not in place: see reduce
                if (last) { ggml_format_name(e, "ffn_moe_cs_rel-%d", il); }   // the part's blocks are freed behind its last matmuls
                ggml_tensor * sum = ggml_view_2d(ctx0, e, n_embd, nt, e->nb[2], 0);
                for (int64_t k = 1; k < n_expert_used; ++k) { sum = pin(ggml_add(ctx0, sum, ggml_view_2d(ctx0, e, n_embd, nt, e->nb[2], k * e->nb[1]))); }
                if (rg.b != parts[i].b) { sum = pin(ggml_cast(ctx0, sum, GGML_TYPE_F16)); }
                sum_of[i][r] = sum_of[i][r] ? pin(ggml_concat(ctx0, sum_of[i][r], sum, 1)) : sum;
                ggml_build_forward_expand(gf, sum_of[i][r]);
                mm_id_backend = nullptr;
                mm_id_lo = mm_id_hi = 0;
            };
            // the picks once on each card, before its first piece: read by every piece from the router's card, each read stood behind that card's kernels (5 ms a layer)
            for (size_t i = 0; i < NP; ++i) {
                sel[i] = ggml_cont(ctx0, selected_experts);
                ggml_backend_sched_set_tensor_backend(sched, sel[i], parts[i].b);
                ggml_build_forward_expand(gf, sel[i]);
            }
            for (size_t i = 0; i < NP; ++i) {
                mm_id_backend = parts[i].b;
                mm_id_lo = (int32_t) parts[i].lo;
                mm_id_hi = (int32_t) parts[i].hi;
                sl[i] = cs_slots(parts[i]);
                if (sums_first == 3) {
                    act[i] = cs_chain(parts[i], range_in(parts[i].b), sl[i], 0, 0, sel[i], nullptr, true);
                    ggml_build_forward_expand(gf, act[i]);
                }
                mm_id_backend = nullptr;
                mm_id_lo = mm_id_hi = 0;
            }
            for (int step = 0; step < 3; ++step) {   // a step of every card before the next step: each piece ends its card's split, and what it sends leaves there
                for (size_t i = 0; i < NP; ++i) {
                    for (size_t r = 0; r < NR; ++r) {
                        const auto & rg = moe_ranges[r];
                        const int64_t nr = rg.t1 - rg.t0, n0 = sums_first == 2 && nr > 1 ? nr / 2 : 0;
                        if ((rg.b == parts[i].b) != (step != 1)) { continue; }
                        if      (step == 1)           { piece(i, r, rg.t0, nr, false); }
                        else if (step == 0 && n0 > 0) { piece(i, r, rg.t0, n0, false); }
                        else if (step == 2)           { piece(i, r, rg.t0 + n0, nr - n0, true); }
                    }
                }
            }
            for (size_t r = 0; r < NR; ++r) {   // each range's sum on its card: its own part first
                auto & rg = moe_ranges[r];
                ggml_tensor * acc = nullptr;
                for (int own = 1; own >= 0; --own) {
                    for (size_t i = 0; i < NP; ++i) {
                        if ((parts[i].b == rg.b) != (own == 1)) { continue; }
                        ggml_tensor * v = sum_of[i][r];
                        if (!own) {
                            v = ggml_cast(ctx0, v, GGML_TYPE_F32);
                            ggml_backend_sched_set_tensor_backend(sched, v, rg.b);
                        }
                        acc = acc ? ggml_add(ctx0, acc, v) : v;
                        ggml_backend_sched_set_tensor_backend(sched, acc, rg.b);
                    }
                }
                cb(acc, "ffn_moe_out", il);
                rg.out = acc;
            }
            { static int said = 0; if (said++ < 1) { LLAMA_LOG_WARN("%s: split pieces: the experts' sums for another card leave before the own tokens are done (split-sums-first=%d, layer %d, %lld tokens)\n",
                    __func__, sums_first, il, (long long) n_tokens); } }
            return moe_ranges.back().out;
        }
        // a card's parts add up on that card, one sum crosses: every part's own sum crossed instead (Ergo, 4096 tokens, experts on one card for a layer of the other: 128 MiB a part and
        // layer, 12 s a pass with 1 part, 29 s with 8)
        std::vector<int> part_card(parts.size(), -1);
        for (size_t i = 0; i < parts.size(); ++i) { for (size_t j = 0; j <= i && part_card[i] < 0; ++j) { if (parts[j].b == parts[i].b) { part_card[i] = (int) j; } } }
        int part_owner = -1;
        for (size_t i = 0; i < parts.size(); ++i) { if (owner_b && parts[i].b == owner_b) { part_owner = part_card[i]; } }
        const std::vector<char> join = cs_prog ? std::vector<char>(parts.size(), 0) : part_sums_join(part_card, part_owner, moe_ranges.size() > 1);
        ggml_tensor * card_sum = nullptr;
        for (size_t i = 0; i < parts.size(); ++i) {
            mm_id_backend = parts[i].b;
            mm_id_lo = (int32_t) parts[i].lo;
            mm_id_hi = (int32_t) parts[i].hi;
            ggml_tensor * chain_in = !moe_ranges.empty() ? range_in(parts[i].b) : (cur_part[i] ? cur_part[i] : cur);
            const int64_t n_used_c = (int64_t) hparams.n_expert_used(il);
            const int64_t n_piece  = std::min<int64_t>((n_used_c + 1) / 2, n_tokens / 512);
            if (cs_pieces && parts[i].pc && moe_ranges.empty() && n_piece > 1 && n_used_c == n_expert_used && !post_exp_norm && !weight_before_ffn &&
                    !w_part[i] && !cur_part[i] && !mc_mix_b && !up_exps_s && !gate_exps_s && !down_exps_s &&
                    chain_in->ne[1] == 1 && chain_in->ne[2] == n_tokens) {
                auto pin = [&](ggml_tensor * t) { ggml_backend_sched_set_tensor_backend(sched, t, parts[i].b); return t; };
                ggml_tensor * sl  = cs_slots(parts[i]);
                ggml_tensor * out = nullptr;
                { static int said = 0; if (said++ < 2) { LLAMA_LOG_WARN("%s: cs-pieces: layer %d, %lld tokens in %lld pieces a part, %zu part(s)%s\n", __func__, il,
                        (long long) n_tokens, (long long) n_piece, parts.size(), cs_prog ? ", the parts' sums added as each ends" : ""); } }
                for (int64_t c = 0; c < n_piece; ++c) {
                    const int64_t t0 = n_tokens * c / n_piece, nt = n_tokens * (c + 1) / n_piece - t0;
                    ggml_tensor * d   = cs_chain(parts[i], chain_in, sl, t0, nt);
                    ggml_tensor * w_c = ggml_view_3d(ctx0, weights, 1, n_used_c, nt, weights->nb[1], weights->nb[2], t0 * weights->nb[2]);
                    ggml_tensor * e   = pin(ggml_mul(ctx0, d, w_c));   // not in place: see reduce (the allocator still reuses d's buffer)
                    if (c + 1 == n_piece) { ggml_format_name(e, "ffn_moe_cs_rel-%d", il); }   // the part's blocks are freed behind its last matmuls
                    ggml_tensor * sum = ggml_view_2d(ctx0, e, n_embd, nt, e->nb[2], 0);
                    for (int64_t k = 1; k < n_used_c; ++k) { sum = pin(ggml_add(ctx0, sum, ggml_view_2d(ctx0, e, n_embd, nt, e->nb[2], k * e->nb[1]))); }
                    out = out ? pin(ggml_concat(ctx0, out, sum, 1)) : sum;
                    ggml_build_forward_expand(gf, out);
                }
                partial[i] = out;
            } else
            partial[i] = reduce(parts[i].pc ? cs_chain(parts[i], chain_in) : expert_chain(chain_in, ids[i]), parts[i].b, w_part[i], parts[i].pc != nullptr);
            mm_id_backend = nullptr;
            mm_id_lo = mm_id_hi = 0;
            if (join[i] || (i > 0 && join[i - 1])) {
                card_sum = i > 0 && join[i - 1] ? ggml_add(ctx0, card_sum, partial[i]) : partial[i];
                ggml_backend_sched_set_tensor_backend(sched, card_sum, parts[i].b);
                ggml_build_forward_expand(gf, card_sum);
                partial[i] = join[i] ? nullptr : card_sum;
                if (join[i]) { continue; }
            }
            if (cur_part[i] && hop_f16_out) {   // rule 5: the partial sum leaves the helper as f16 and becomes f32 again on the owner
                ggml_tensor * p16 = ggml_cast(ctx0, partial[i], GGML_TYPE_F16);
                ggml_backend_sched_set_tensor_backend(sched, p16, parts[i].b);
                ggml_build_forward_expand(gf, p16);
                partial[i] = ggml_cast(ctx0, p16, GGML_TYPE_F32);
                ggml_backend_sched_set_tensor_backend(sched, partial[i], owner_b);
                continue;
            }
            if (cs_prog) {   // one card: the part's sum joins the sum so far, so no part's sum waits for the layer's end
                prog_sum = prog_sum ? ggml_add(ctx0, prog_sum, partial[i]) : partial[i];
                ggml_backend_sched_set_tensor_backend(sched, prog_sum, parts[i].b);
                ggml_build_forward_expand(gf, prog_sum);
                partial[i] = i + 1 == parts.size() ? prog_sum : nullptr;
                continue;
            }
            ggml_build_forward_expand(gf, partial[i]); // in this order: the helpers' chains issued first (slowest link first), the owner's last
        }
        if (!moe_ranges.empty()) {
            // fork: dense split. Each range gets the sum of all cards' partial results for its tokens, on the range's card: its own card's part first, the other
            // cards' parts of it cross as f16 (cast on the card that computed them, back to f32 on the range's card).
            for (auto & rg : moe_ranges) {
                const int64_t nr = rg.t1 - rg.t0;
                ggml_tensor * acc = nullptr;
                for (int pass = 0; pass < 2; ++pass) {
                    for (size_t i = 0; i < parts.size(); ++i) {
                        if ((parts[i].b == rg.b) != (pass == 0) || !partial[i]) { continue; }   // none: its sum is in the card's last part
                        ggml_tensor * v = ggml_view_2d(ctx0, partial[i], n_embd, nr, partial[i]->nb[1], rg.t0 * partial[i]->nb[1]);
                        if (parts[i].b != rg.b) {
                            v = hop_f16_out ? ggml_cast(ctx0, v, GGML_TYPE_F16) : ggml_cont(ctx0, v);
                            ggml_backend_sched_set_tensor_backend(sched, v, parts[i].b);
                            ggml_build_forward_expand(gf, v);
                            if (hop_f16_out) {
                                v = ggml_cast(ctx0, v, GGML_TYPE_F32);
                                ggml_backend_sched_set_tensor_backend(sched, v, rg.b);
                            }
                        }
                        if (acc) {
                            acc = ggml_add(ctx0, acc, v);
                            ggml_backend_sched_set_tensor_backend(sched, acc, rg.b);
                        } else {
                            acc = v;
                        }
                    }
                }
                if (acc && acc->op == GGML_OP_VIEW) {   // one card holds all experts and it is this range's card: a contiguous copy of the rows
                    acc = ggml_cont(ctx0, acc);
                    ggml_backend_sched_set_tensor_backend(sched, acc, rg.b);
                }
                cb(acc, "ffn_moe_out", il);
                rg.out = acc;
            }
            return moe_ranges.back().out;
        }
        // rule 3: every partial sum goes straight to the owner and is added there, the owner's own part first. (Added as the chains were built, the sum of two
        // helpers was computed on the second helper: one card's result crossed to another helper and only then to the owner.)
        ggml_tensor * moe_out = mc_mix_b ? reduce(down_g, owner_b, nullptr) : nullptr;
        auto add_part = [&](size_t i) {
            if (!partial[i]) { return; }   // cs_prog, join: added into the last part's sum already
            if (!moe_out) { moe_out = partial[i]; return; }
            moe_out = ggml_add(ctx0, moe_out, partial[i]);
            if (owner_b) { ggml_backend_sched_set_tensor_backend(sched, moe_out, owner_b); }
        };
        for (size_t i = 0; i < parts.size(); ++i) { if (parts[i].b == owner_b) { add_part(i); } }
        for (size_t i = 0; i < parts.size(); ++i) { if (parts[i].b != owner_b) { add_part(i); } }
        cb(moe_out, "ffn_moe_out", il);
        return moe_out;
    } else if (mc_pp) {
        experts = down_g;   // the prompt chain computed every expert of the pass
        cb(experts, "ffn_moe_cache_merged", il);
    } else if (mc_resident) {
        experts = down_g;   // every pick has a slot: no host chain (built, it ran on the card from the host weights: 32 splits a token, Inkling 87 -> 54 o/s)
        cb(experts, "ffn_moe_cache_merged", il);
    } else if (mc_bell) {
        // the host chain of the picks the card does not hold: the same chain, on inputs the bell fills (the layer input, the missing picks), computed when the
        // layer rings (llama_moe_cache_bell_chain_fork). Its table says no expert is on a card: it computes every pick it is given. The gate op is shown all picks.
        // The chain is not expanded into this graph: the cache gives it memory of its own (llama_moe_cache_bell_expand_fork).
        ggml_tensor * x_h   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_tokens);   // each token's input (a call of n_tokens rings once)
        ggml_tensor * ids_h = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_expert_used, n_tokens);
        ggml_tensor * all_h = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_expert_used, n_tokens);
        ggml_set_input(x_h); ggml_set_input(ids_h); ggml_set_input(all_h);
        ggml_format_name(x_h, "ffn_moe_bell_x-%d", il); ggml_format_name(ids_h, "ffn_moe_bell_miss-%d", il); ggml_format_name(all_h, "ffn_moe_bell_ids-%d", il);
        g_mm_id_neg_fork = true;   // ids_h holds -1 for the picks the card holds: a per-expert scale gathers by clamped ids
        ggml_tensor * chain = expert_chain(x_h, ids_h);
        g_mm_id_neg_fork = false;
        ggml_tensor * first_mm = nullptr, * up_mm = nullptr;   // the gate product shows the cache every pick; a chain without a gate (Ergo: up, down) shows them on up
        std::function<void(ggml_tensor *, int)> each = [&](ggml_tensor * t, int depth) {
            if (!t || depth > 12) { return; }   // fork: 12, a per-expert scale puts a multiply and its gather between the products (was 6)
            if (t->op == GGML_OP_MUL_MAT_ID) {
                ggml_fork_mmid_set_src(t, GGML_FORK_MMID_SRC_TABLE, llama_moe_cache_bell_table_fork(mcache));
                ggml_fork_mmid_set_cache_absent(t, mcache->n_slots);
                if (strstr(t->src[0]->name, "gate_exps")) { first_mm = t; }
                if (strstr(t->src[0]->name, "up_exps"))   { up_mm = t; }
            }
            for (int j = 0; j < 2; ++j) { each(t->src[j], depth + 1); }
        };
        each(chain, 0);
        // all_h unattached stays out of the graph, unallocated: bell_serve's copy into it wrote to NULL (Ergo SIGSEGV in bell_split_cb)
        if (!first_mm) { first_mm = up_mm; }
        GGML_ASSERT(first_mm && "moe-cache: bell: the host chain has no gate or up product to show the picks");
        ggml_fork_mmid_set_src(first_mm, GGML_FORK_MMID_SRC_PICKS, all_h);
        ggml_set_output(chain);
        ggml_format_name(chain, "ffn_moe_bell_host-%d", il);
        llama_moe_cache_bell_chain_fork(mcache, mc_cpu_backend, x_h, ids_h, all_h, chain);
        experts = down_g;
        cb(experts, "ffn_moe_cache_merged", il);
    } else {
        // --moe down-chunk=1 (A/B): a big pass's expert chain, weighting and sum run in token chunks, each chunk's [n_embd, n_expert_used, t] down output no
        // larger than twice the layer's output and freed before the next: the pass's graph lends that much less of the expert cache (Qwen3.8 15.5k: the down
        // output, 1518 MiB, is the graph's peak)
        const bool down_chunk = llama_live_opt([]() -> bool { const char * e = moe_opt("down-chunk"); return e && atoi(e) != 0; });
        const int64_t n_used_c = (int64_t) hparams.n_expert_used(il);
        const int64_t n_chunk  = std::min<int64_t>((n_used_c + 1) / 2, n_tokens / 512);
        ggml_tensor * ids_c0 = mc_cpu_ids ? mc_cpu_ids : selected_experts;
        if (down_chunk && !mcache && n_chunk > 1 && n_used_c == n_expert_used && cur->ne[1] == 1 && cur->ne[2] == n_tokens && !down_exps_b && !post_exp_norm &&
                !weight_before_ffn && !defer_prev && moe_ranges.empty()) {
            ggml_tensor * out = nullptr;
            for (int64_t c = 0; c < n_chunk; ++c) {
                const int64_t t0 = n_tokens * c / n_chunk, nt = n_tokens * (c + 1) / n_chunk - t0;
                ggml_tensor * x_c   = ggml_view_3d(ctx0, cur, cur->ne[0], 1, nt, cur->nb[1], cur->nb[2], t0 * cur->nb[2]);
                ggml_tensor * ids_c = ggml_view_2d(ctx0, ids_c0, ids_c0->ne[0], nt, ids_c0->nb[1], t0 * ids_c0->nb[1]);
                ggml_tensor * w_c   = ggml_view_3d(ctx0, weights, 1, n_used_c, nt, weights->nb[1], weights->nb[2], t0 * weights->nb[2]);
                ggml_tensor * e = ggml_mul(ctx0, expert_chain(x_c, ids_c), w_c);
                cb(e, "ffn_moe_weighted", il);
                ggml_build_forward_expand(gf, e);
                ggml_tensor * v[LLAMA_MAX_EXPERTS] = { nullptr };
                for (int64_t i = 0; i < n_used_c; ++i) { v[i] = ggml_view_2d(ctx0, e, n_embd, nt, e->nb[2], i * e->nb[1]); ggml_build_forward_expand(gf, v[i]); }
                ggml_tensor * sum = v[0];
                for (int64_t i = 1; i < n_used_c; ++i) { sum = ggml_add(ctx0, sum, v[i]); ggml_build_forward_expand(gf, sum); }
                out = out ? ggml_concat(ctx0, out, sum, 1) : sum;
                ggml_build_forward_expand(gf, out);
            }
            { static int said = 0; if (said++ < 2) { LLAMA_LOG_WARN("%s: down-chunk: layer %d, %lld tokens in %lld chunks\n", __func__, il, (long long) n_tokens, (long long) n_chunk); } }
            cb(out, "ffn_moe_out", il);
            return out;
        }
        if (!dx) {
            experts = expert_chain(cur, ids_c0);
        } else {
            ggml_backend_t card_b = nullptr, cpu_b = nullptr;
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
                if (ggml_backend_get_device(b) == dx->dev) { card_b = b; }
                if (ggml_backend_dev_type(ggml_backend_get_device(b)) == GGML_BACKEND_DEVICE_TYPE_CPU) { cpu_b = b; }
            }
            GGML_ASSERT(card_b && cpu_b);
            const auto on_card = [&](ggml_tensor * t) { ggml_backend_sched_set_tensor_backend(sched, t, card_b); return t; };
            ggml_tensor * at = ggml_get_rows(ctx0, dx->dev_table, ggml_reshape_1d(ctx0, ggml_cont(ctx0, selected_experts), n_expert_used * n_tokens));
            on_card(at);
            at = ggml_reshape_2d(ctx0, at, n_expert_used, n_tokens);
            const auto product = [&](ggml_tensor * card, const ggml_tensor * w, ggml_tensor * x) {
                ggml_tensor * t = moe_mul_mat_id_fork(ctx0, card, x, at);
                set_prec_mm_id(t, w);
                return on_card(t);
            };
            ggml_tensor * up_c   = product(dx->card_up, up_exps, cur);
            ggml_tensor * gate_c = gate_exps ? product(dx->card_gate, gate_exps, cur) : nullptr;
            ggml_tensor * down_c = product(dx->card_down, down_exps, mc_act(gate_c, up_c));
            cb(down_c, "ffn_moe_draft_card", il);
            ggml_build_forward_expand(gf, down_c);
            experts = expert_chain(cur, ids_c0);   // the CPU's part: its products skip what the card holds
            std::function<void(ggml_tensor *)> on_cpu = [&](ggml_tensor * t) {
                ggml_backend_sched_set_tensor_backend(sched, t, cpu_b);
                if (t->op == GGML_OP_MUL_MAT_ID) {
                    ggml_fork_mmid_set_src(t, GGML_FORK_MMID_SRC_TABLE, dx->host_table);
                    ggml_fork_mmid_set_cache_absent(t, dx->n_slots);
                    if (t->src[0] != down_exps) { return; }
                    on_cpu(t->src[1]);
                    return;
                }
                for (ggml_tensor * s : { t->src[0], t->src[1] }) { if (s && s->op != GGML_OP_NONE) { on_cpu(s); } }
            };
            on_cpu(experts);
            experts = on_card(ggml_add(ctx0, down_c, experts));
            cb(experts, "ffn_moe_draft_merged", il);
        }
    }

    if (mcache && !mc_pp && !mc_bell && !mc_resident) {
        ggml_tensor * down_p = moe_scaled_product_fork(experts);   // the product, under a per-expert scale
        ggml_fork_mmid_set_src(down_p, GGML_FORK_MMID_SRC_TABLE, mcache->host_table);
        ggml_fork_mmid_set_cache_absent(down_p, mc_miss_ids && !mc_cpu_ids ? INT32_MIN : mcache->n_slots);
        if (mc_cpu_backend) {
            ggml_backend_sched_set_tensor_backend(sched, down_p, mc_cpu_backend);
            ggml_backend_sched_set_tensor_backend(sched, experts, mc_cpu_backend);
        }

        experts = ggml_add(ctx0, experts, down_g);
        cb(experts, "ffn_moe_cache_merged", il);
    }

    if (mc_defer_pk > 0) {
        // deferred ids resolved inside this layer's immediate host split, where the tables can't change (they only
        // change in split callbacks and step()) and match what the GPU chain used: cached ids -> -1, so the deferred
        // chain computes exactly the host misses among the deferred experts, whatever gets published before it runs
        // the immediate host run's down op (before the merge with the GPU chain) orders this after that run
        ggml_tensor * imm_dep = (experts->op == GGML_OP_ADD && experts->src[0]->op == GGML_OP_MUL_MAT_ID) ? experts->src[0] : experts;
        mc_ids_def = ggml_map_custom3(ctx0, mc_ids_all, mc_defer_mask, imm_dep,
                [](ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * m, const ggml_tensor *, int ith, int, void * ud) {
                    if (ith != 0) { return; }
                    const llama_moe_cache_layer_fork * mc = (const llama_moe_cache_layer_fork *) ud;
                    const int32_t * tbl = (const int32_t *) mc->host_table->data;
                    for (int64_t t = 0; t < a->ne[1]; ++t) {
                        for (int64_t i = 0; i < a->ne[0]; ++i) {
                            const int32_t v = *(const int32_t *) ((const char *) a->data + t*a->nb[1] + i*a->nb[0]);
                            const int32_t d = *(const int32_t *) ((const char *) m->data + t*m->nb[1] + i*m->nb[0]);
                            const bool keep = d && v >= 0 && tbl[v] == mc->n_slots; // deferred and still uncached
                            *(int32_t *) ((char *) dst->data + t*dst->nb[1] + i*dst->nb[0]) = keep ? v : -1;
                        }
                    }
                }, 1, (void *) mcache);
        ggml_backend_sched_set_tensor_backend(sched, mc_ids_def, mc_cpu_backend);
        cb(mc_ids_def, "ffn_moe_defer_ids", il);
        ggml_build_forward_expand(gf, mc_ids_def);
        // frozen "nothing cached" table for the deferred chain (the live table may change before it runs)
        const int32_t n_slots_c = mcache->n_slots;
        ggml_tensor * frozen = ggml_map_custom1(ctx0, mcache->host_table,
                [](ggml_tensor * dst, const ggml_tensor *, int ith, int, void * ud) {
                    if (ith != 0) { return; }
                    const int32_t v = (int32_t) (intptr_t) ud;
                    for (int64_t i = 0; i < ggml_nelements(dst); ++i) { ((int32_t *) dst->data)[i] = v; }
                }, 1, (void *) (intptr_t) n_slots_c);
        ggml_backend_sched_set_tensor_backend(sched, frozen, mc_cpu_backend);
        cb(frozen, "ffn_moe_defer_tbl", il);
        mc_defer_tbl = frozen;
    }
    if (mc_ids_def) {
        // host MUL_MAT_IDs of an expert chain, found from its down op
        std::function<void(ggml_tensor *, int, const std::function<void(ggml_tensor *)> &)> each_mmid =
                [&](ggml_tensor * t, int depth, const std::function<void(ggml_tensor *)> & f) {
            if (!t || depth > 4) { return; }
            if (t->op == GGML_OP_MUL_MAT_ID) { f(t); }
            for (int j = 0; j < 2; ++j) { each_mmid(t->src[j], depth + 1, f); }
        };
        // the immediate gate op observes the layer's full selection for the cache (its own ids hide the deferred ones)
        each_mmid(experts, 0, [&](ggml_tensor * t) {
            if (t->src[2] == selected_experts && strstr(t->src[0]->name, "gate_exps")) { ggml_fork_mmid_set_src(t, GGML_FORK_MMID_SRC_PICKS, mc_ids_all); if (probs && llama_moe_cache_wants_probs_fork()) { ggml_fork_mmid_set_src(t, GGML_FORK_MMID_SRC_PROBS, probs); } }
        });
        ggml_tensor * dexp = expert_chain(cur, mc_ids_def);
        each_mmid(dexp, 0, [&](ggml_tensor * t) {
            ggml_fork_mmid_set_src(t, GGML_FORK_MMID_SRC_TABLE, mc_defer_tbl);
            ggml_fork_mmid_set_cache_absent(t, mcache->n_slots);
            ggml_fork_mmid_set_src(t, GGML_FORK_MMID_SRC_AUX, nullptr); // no predictor handoff on the deferred gate op
            const char * kind = strstr(t->src[0]->name, "gate_exps") ? "gate" : strstr(t->src[0]->name, "up_exps") ? "up" : "down";
            ggml_format_name(t, "ffn_moe_defer_%s-%d", kind, il);
            ggml_backend_sched_set_tensor_backend(sched, t, mc_cpu_backend);
        });
        // weighted sum over the deferred experts in one host op (rows of cached / immediate experts are zero; the
        // per-op dispatch of a mul + n adds cost more than the math)
        ggml_tensor * dsum = ggml_map_custom3(ctx0, ggml_view_2d(ctx0, dexp, n_embd, n_tokens, dexp->nb[2], 0), dexp, mc_w_host,
                [](ggml_tensor * dst, const ggml_tensor *, const ggml_tensor * x, const ggml_tensor * w, int ith, int nth, void *) {
                    const int64_t ne = x->ne[0], nu = x->ne[1], nt = x->ne[2];
                    const int64_t r0 = ne*ith/nth, r1 = ne*(ith + 1)/nth;
                    for (int64_t t = 0; t < nt; ++t) {
                        float * d = (float *) ((char *) dst->data + t*dst->nb[1]);
                        for (int64_t i = r0; i < r1; ++i) { d[i] = 0.0f; }
                        for (int64_t e = 0; e < nu; ++e) {
                            const float we = *(const float *) ((const char *) w->data + e*w->nb[1] + t*w->nb[2]);
                            const float * xe = (const float *) ((const char *) x->data + e*x->nb[1] + t*x->nb[2]);
                            if (we == 0.0f) { continue; }
                            for (int64_t i = r0; i < r1; ++i) { d[i] += we*xe[i]; }
                        }
                    }
                }, GGML_N_TASKS_MAX, nullptr);
        ggml_backend_sched_set_tensor_backend(sched, dsum, mc_cpu_backend);
        cb(dsum, "ffn_moe_defer_out", il);
        moe_defer_pending = dsum; // expanded at the next MoE layer, after its attention
    }

    if (down_exps_s) {
        cb(experts, "ffn_moe_down_scaled", il);
    }

    if (down_exps_b) {
        experts = ggml_add_id(ctx0, experts, down_exps_b, selected_experts);
        cb(experts, "ffn_moe_down_biased", il);
    }

    // an expert output can be scaled by a norm weight, then normalized, before the router weights apply
    // ergo: each expert has its own norm weight [n_embd, n_expert], applied after the norm
    if (post_exp_norm && arch != LLM_ARCH_ERGO) {
        experts = ggml_mul(ctx0, experts, post_exp_norm);
        experts = ggml_rms_norm(ctx0, experts, post_exp_norm_eps);
        cb(experts, "ffn_moe_post_exp_norm", il);
    } else if (post_exp_norm) {
        GGML_ASSERT(post_exp_norm->ne[1] == n_expert);
        ggml_tensor * ids = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts);
        ids = ggml_reshape_1d(ctx0, ids, n_expert_used * n_tokens);
        ggml_tensor * norm_w = ggml_get_rows(ctx0, post_exp_norm, ids); // [n_embd, n_expert_used * n_tokens]
        norm_w = ggml_reshape_3d(ctx0, norm_w, experts->ne[0], n_expert_used, n_tokens);
        experts = ggml_rms_norm(ctx0, experts, post_exp_norm_eps);
        experts = ggml_mul(ctx0, experts, norm_w);
        cb(experts, "ffn_moe_post_exp_norm", il);
    }

    if (!weight_before_ffn) {
        experts = ggml_mul(ctx0, experts, weights);
        cb(experts, "ffn_moe_weighted", il);
    }

    ggml_build_forward_expand(gf, experts);

    ggml_tensor * cur_experts[LLAMA_MAX_EXPERTS] = { nullptr };

    assert(n_expert_used > 0);

    // order the views before the adds
    // Use per-layer n_expert_used to bound the graph even during warmup (avoids
    // the large-add-nodes issue for uniform arches; for Puzzle the per-layer
    // value is correct). ref: https://github.com/ggml-org/llama.cpp/pull/14753
    const uint32_t n_expert_used_il = hparams.n_expert_used(il);
    for (uint32_t i = 0; i < n_expert_used_il; ++i) {
        cur_experts[i] = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], i*experts->nb[1]);

        ggml_build_forward_expand(gf, cur_experts[i]);
    }

    // aggregate experts
    ggml_tensor * moe_out = cur_experts[0];
    // range_cache: the sum stays on the cache's card, where the experts were computed, and only each range's rows cross (below). Left to the scheduler it ran on
    // the last range's card, and each of the k strided views of the experts crossed as a copy with its parent's layout: 2 GiB each at 16384 tokens on GLM 3.0,
    // 58 GiB reserved on CUDA0 against a 5.4 GiB peak of the graph's own tensors, passes capped at 3776 tokens
    ggml_backend_t sum_b = nullptr;   // shortcut: upstream's expert cache (moe_cache) has no per-layer backend now; it is off in the fork (the fork's cache is --moe), wire build_lookup if it is ever used

    for (uint32_t i = 1; i < n_expert_used_il; ++i) {
        moe_out = ggml_add(ctx0, moe_out, cur_experts[i]);
        if (sum_b) { ggml_backend_sched_set_tensor_backend(sched, moe_out, sum_b); }

        ggml_build_forward_expand(gf, moe_out);
    }

    if (n_expert_used_il == 1) {
        // avoid returning a non-contiguous tensor
        moe_out = ggml_cont(ctx0, moe_out);
    }

    if (defer_prev) {
        moe_out = ggml_add(ctx0, moe_out, defer_prev);
        cb(moe_out, "ffn_moe_out_with_deferred", il);
    }

    if (range_cache) {   // the dense split's ranges (staging=0): each takes its rows of the cache's sum on its own card
        // shortcut: the rows cross as f32 (the staged split sends f16, llama_dsplit_hop_mode_range_fork); halve them if the hand-off shows in the pass time
        for (auto & rg : moe_ranges) {
            ggml_tensor * v = ggml_cont(ctx0, ggml_view_2d(ctx0, moe_out, n_embd, rg.t1 - rg.t0, moe_out->nb[1], rg.t0 * moe_out->nb[1]));
            ggml_backend_sched_set_tensor_backend(sched, v, rg.b);
            cb(v, "ffn_moe_out", il);
            rg.out = v;
        }
        return moe_ranges.back().out;
    }

    cb(moe_out, "ffn_moe_out", il);

    return moe_out;
}

// input embeddings with optional lora
ggml_tensor * llm_graph_context::build_moe_cache_slots(
         ggml_tensor * selected_experts,
         ggml_tensor * up_exps,
         ggml_tensor * gate_exps,
         ggml_tensor * down_exps,
         ggml_tensor * gate_up_exps,
                 int   il) const {
    // shortcut: upstream reworked its expert cache (llama_moe_cache::build_lookup); it stays off in the fork (moe_cache_size 0, the fork's cache is --moe),
    // so no slots: wire build_lookup here if upstream's cache is ever enabled
    GGML_UNUSED(selected_experts); GGML_UNUSED(up_exps); GGML_UNUSED(gate_exps); GGML_UNUSED(down_exps); GGML_UNUSED(gate_up_exps); GGML_UNUSED(il);
    return nullptr;
}

// input embeddings with optional lora
ggml_tensor * llm_graph_context::build_inp_embd(ggml_tensor * tok_embd, float tok_scale) const {
    const int64_t n_embd_inp = hparams.n_embd_inp();
    const int64_t n_embd     = hparams.n_embd;

    assert(n_embd_inp >= n_embd);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

    // mixed path (ubatch.is_mixed()): set_rows the token rows into a copy of the embd rows, with its own inputs as select branches must not share tensors
    // TODO: use inp->tokens and inp->embd once ggml_build_forward_select allows it
    const bool has_mixed = llm_arch_supports_mixed_batch(model.arch) && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT;

    const int64_t n_tok_rows = has_mixed ? llm_graph_n_tok_rows(ubatch) : 0;

    ggml_backend_t backend_embd = nullptr;
    if (cparams.embeddings_input_dev && model.hparams.n_layer() > 0) {
        const auto dev = model.dev_layer(0);
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
            auto * backend = ggml_backend_sched_get_backend(sched, i);
            if (ggml_backend_get_device(backend) == dev && backend != backend_cpu && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_META) {
                backend_embd = backend;
                break;
            }
        }
    }

    // we have 3 standard paths to produce the input embeddings for the first layer:
    // - embd0: extract from the token embeddings weight (`tok_embd`) using the input token ids
    // - embd1: pass raw embeddings, skipping the `tok_embd`
    // - embd2: mixed path of both tokens ids + raw embeddings (if supported)
    ggml_tensor * embd0 = nullptr;
    ggml_tensor * embd1 = nullptr;
    ggml_tensor * embd2 = nullptr;

    // construct the input tensors
    {
        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
        cb(inp->tokens, "inp_tokens", -1);
        ggml_set_input(inp->tokens);
        res->t_inp_tokens = inp->tokens;

        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
        cb(inp->embd, "inp_embd", -1);
        ggml_set_input(inp->embd);
        if (backend_embd) {
            ggml_backend_sched_set_tensor_backend(sched, inp->embd, backend_embd);
        }

        if (has_mixed) {
            inp->mixed_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tok_rows);
            cb(inp->mixed_tokens, "inp_mixed_tokens", -1);
            ggml_set_input(inp->mixed_tokens);
        }
    }

    // the embeddings placeholders for the 3 paths
    // we use ggml_build_forward_order to make the GET_ROWS ops stick at the beginning of the compute graph
    // this way the embeddings remain in the host buffer, and the GET_ROWS run before any other computations
    {
        embd0 = ggml_get_rows(ctx0, tok_embd, inp->tokens);
        ggml_build_forward_order(gf, embd0);

        embd1 = inp->embd;

        if (has_mixed) {
            embd2 = ggml_get_rows(ctx0, tok_embd, inp->mixed_tokens);
            ggml_build_forward_order(gf, embd2);
        }
    }

    // false if the token path has matmuls, which may run on another backend
    bool tok_no_mm = true;

    // helper for extracting token embeddings with lora and padding
    // TODO: when lora is active, this is likely going to cause issues similar to https://github.com/ggml-org/llama.cpp/pull/30160
    //       need to add lora tests and refactor the logic to make the lora GET_ROWS go at the front of the graph
    auto build_tok = [&](ggml_tensor * cur, ggml_tensor * ids) {
        // a Hadamard-latent table stores rotated rows: restore the primal basis, h = s * (H z)
        if (hdmd) {
            if (const auto it = hdmd->inv.find(tok_embd); it != hdmd->inv.end()) {
                tok_no_mm = false;
                cur = llama_mul_mat_hadamard(ctx0, cur, it->second.rot);
                if (it->second.signs) {
                    cur = ggml_mul(ctx0, cur, it->second.signs);
                }
            }
        }

        // apply lora for embedding tokens if needed
        for (const auto & lora : *loras) {
            llama_adapter_lora_weight * lw = lora.first->get_weight(tok_embd);
            if (lw == nullptr) {
                continue;
            }

            tok_no_mm = false;

            const float adapter_scale = lora.second;
            const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

            ggml_tensor * inpL_delta = ggml_scale(ctx0, ggml_mul_mat(
                        ctx0, lw->b, // non-transposed lora_b
                        ggml_get_rows(ctx0, lw->a, ids)
                        ), scale);

            cur = ggml_add(ctx0, cur, inpL_delta);
        }

        if (n_embd_inp != n_embd) {
            cur = ggml_pad(ctx0, cur, hparams.n_embd_inp() - n_embd, 0, 0, 0);
        }

        return cur;
    };

    // select one of the 3 inputs, based on the batch contents
    // ref: https://github.com/ggml-org/llama.cpp/pull/18550
    std::array<ggml_tensor *, 3> inps = {};

    // token embeddings path (ubatch.token != nullptr)
    inps[0] = build_tok(embd0, inp->tokens);

    // vector embeddings path
    inps[1] = embd1;

    assert(ggml_are_same_shape (inps[0], inps[1]));
    assert(ggml_are_same_stride(inps[0], inps[1]));

    if (has_mixed) {
        inp->mixed_slots = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tok_rows);
        cb(inp->mixed_slots, "inp_mixed_slots", -1);
        ggml_set_input(inp->mixed_slots);

        inp->mixed_embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
        cb(inp->mixed_embd, "inp_mixed_embd", -1);
        ggml_set_input(inp->mixed_embd);

        ggml_tensor * embd_mixed = build_tok(embd2, inp->mixed_tokens);
        if (backend_embd) {
            inps[2] = ggml_set_rows(ctx0, inp->mixed_embd, embd_mixed, inp->mixed_slots);
        }

        // find the backend that runs the GET_ROWS, same rule as the scheduler
        // note: is_host is not enough, device buffers can be host buffers too (ex: hexagon)
        ggml_backend_t backend_tok = nullptr;
        if (tok_embd->buffer) {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(tok_embd->buffer);
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched) && !backend_tok; ++i) {
                ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
                if (ggml_backend_supports_buft(backend, buft) && ggml_backend_supports_op(backend, embd2)) {
                    backend_tok = backend;
                }
            }
        }

        // for device input, move the text rows to the embeddings
        if (backend_embd && ggml_backend_supports_op(backend_embd, inps[2])) {
            ggml_backend_sched_set_tensor_backend(sched, inp->mixed_embd, backend_embd);
            ggml_backend_sched_set_tensor_backend(sched, inps[2], backend_embd);
        } else {
            ggml_tensor * embd_dup = ggml_dup(ctx0, inp->mixed_embd);
            inps[2] = ggml_set_rows(ctx0, embd_dup, embd_mixed, inp->mixed_slots);
            if (tok_no_mm && backend_cpu && backend_tok == backend_cpu) {
                // keep the same splits as the token path to avoid a graph reallocation
                ggml_backend_sched_set_tensor_backend(sched, embd_dup, backend_cpu);
                ggml_backend_sched_set_tensor_backend(sched, inps[2], backend_cpu);
            }
        }

        assert(ggml_are_same_shape (inps[0], inps[2]));
        assert(ggml_are_same_stride(inps[0], inps[2]));
    }

    const int idx = ubatch.is_mixed() ? 2 : ubatch.token ? 0 : 1;

    ggml_tensor * cur = ggml_build_forward_select(gf, inps.data(), has_mixed ? 3 : 2, idx);

    // keep the CPU -> GPU split for token lookup even when the batch only has embeddings
    if (backend_embd && tok_no_mm && tok_embd->buffer && !ggml_backend_supports_buft(backend_embd, ggml_backend_buffer_get_type(tok_embd->buffer))) {
        auto * tok = ggml_dup(ctx0, inps[0]);
        ggml_backend_sched_set_tensor_backend(sched, tok, backend_embd);
        ggml_build_forward_order(gf, tok);
    }

    if (n_embd_inp != n_embd) {
        cur = ggml_view_2d(ctx0, cur, n_embd, n_tokens, cur->nb[1], 0);
    }

    res->t_inp_embd = cur;

    // NOTE: For deepstack models, only apply scale to token inputs (ie text-only input).
    //  Raw embeddings are assumed to be multimodal inputs that should not be scaled.
    const bool scale_tok_only = hparams.f_embedding_scale != 0.0f && hparams.n_deepstack_layers > 0;

    // For Granite architecture
    if (hparams.f_embedding_scale && hparams.f_embedding_scale != 1.0f && !scale_tok_only) {
        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_scale(ctx0, cur, hparams.f_embedding_scale);
    }

    // scale the token rows only, applied after the select so that the graph is the same for any batch contents
    inp->scale_tok = tok_scale*(scale_tok_only ? hparams.f_embedding_scale : 1.0f);
    if (inp->scale_tok != 1.0f) {
        inp->scale_rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, ubatch.n_tokens);
        cb(inp->scale_rows, "inp_scale_rows", -1);
        ggml_set_input(inp->scale_rows);

        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_mul(ctx0, cur, inp->scale_rows);
    }

    cb(cur, "embd", -1);

    res->add_input(std::move(inp));

    // make sure the produced embeddings are immediately materialized in the ggml graph
    // ref: https://github.com/ggml-org/llama.cpp/pull/18599
    ggml_build_forward_expand(gf, cur);

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_embd_state(llm_graph_input_embd_h * inp, int64_t n_embd_state) const {
    if (ubatch.data && !ubatch.data->embd_state_row.empty()) {
        GGML_ASSERT(h_nextn_src != nullptr && h_nextn_src->ne[0] == n_embd_state);

        inp->h_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->h_rows);
        ggml_set_name(inp->h_rows, "mtp_h_rows");

        return ggml_get_rows(ctx0, h_nextn_src, inp->h_rows);
    }

    ggml_tensor * h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_state, n_tokens);
    ggml_set_input(h);
    ggml_set_name(h, "mtp_h_input");

    return h;
}

ggml_tensor * llm_graph_context::build_inp_pos() const {
    auto inp = std::make_unique<llm_graph_input_pos>(hparams.n_pos_per_embd(), hparams.rope_section_order);

    auto & cur = inp->pos;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t)n_tokens*hparams.n_pos_per_embd());
    ggml_set_input(cur);
    cb(cur, "inp_pos", -1);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_attn_scale() const {
    auto inp = std::make_unique<llm_graph_input_attn_temp>(hparams.n_attn_temp_floor_scale, hparams.f_attn_temp_scale, hparams.f_attn_temp_offset, hparams.attn_temp_pow);

    auto & cur = inp->attn_scale;

    // this need to be 1x1xN for broadcasting
    cur = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
    ggml_set_input(cur);
    cb(cur, "inp_attn_scale", -1);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_out_ids() const {
    // note: when all tokens are output, we could skip this optimization to spare the ggml_get_rows() calls,
    //       but this would make the graph topology depend on the number of output tokens, which can interfere with
    //       features that require constant topology such as pipeline parallelism
    //       ref: https://github.com/ggml-org/llama.cpp/pull/14275#issuecomment-2987424471
    //if (n_outputs < n_tokens) {
    //    return nullptr;
    //}

    auto inp = std::make_unique<llm_graph_input_out_ids>(hparams, cparams, n_outputs);

    auto & cur = inp->out_ids;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
    ggml_set_input(cur);
    ggml_set_name(cur, "out_ids");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_mean() const {
    auto inp = std::make_unique<llm_graph_input_mean>(cparams);

    auto & cur = inp->mean;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, llm_graph_n_pooled(cparams, ubatch));
    ggml_set_input(cur);
    ggml_set_name(cur, "mean");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_cls() const {
    auto inp = std::make_unique<llm_graph_input_cls>(cparams, model.arch);

    auto & cur = inp->cls;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, llm_graph_n_pooled(cparams, ubatch));
    ggml_set_input(cur);
    ggml_set_name(cur, "cls");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_moe_ids(int64_t n_used, int64_t n_rows) const {
    auto & ts = res->t_moe_ids;

    if (ts.empty()) {
        auto inp = std::make_unique<llm_graph_input_moe_ids>(hparams.n_expert);

        auto & cur = inp->ids;

        cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, hparams.n_expert_used_max(), n_tokens);
        ggml_set_input(cur);
        cb(cur, "inp_moe_ids", -1);

        ts.push_back(cur);

        res->add_input(std::move(inp));
    }

    // one tensor per shape: each distinct tensor is copied to the device on each ubatch
    for (auto * t : ts) {
        if (t->ne[0] == n_used && t->ne[1] == n_rows) {
            return t;
        }
    }

    ts.push_back(ggml_view_2d(ctx0, ts[0], n_used, n_rows, ts[0]->nb[1], 0));

    return ts.back();
}

ggml_tensor * llm_graph_context::build_inp_cross_embd() const {
    auto inp = std::make_unique<llm_graph_input_cross_embd>(cross);

    auto & cur = inp->cross_embd;

    // if we have the output embeddings from the encoder, use them directly
    // TODO: needs more work to be correct, for now just use the tensor shape
    //if (cross->t_embd) {
    //    cur = ggml_view_tensor(ctx0, cross->t_embd);

    //    return cur;
    //}

    const auto n_embd = !cross->v_embd.empty() ? cross->n_embd : hparams.n_embd_inp();
    const auto n_enc  = !cross->v_embd.empty() ? cross->n_enc  : hparams.n_ctx_train;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_enc);
    ggml_set_input(cur);
    ggml_set_name(cur, "cross_embd");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_enc() const {
    auto inp = std::make_unique<llm_graph_input_pos_bucket>(hparams);

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tokens, n_tokens);
    ggml_set_input(cur);
    ggml_set_name(cur, "pos_bucket_enc");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_dec() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_pos_bucket_kv>(hparams, mctx_cur);

    const auto n_kv = mctx_cur->get_n_kv();

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_tokens);
    ggml_set_input(cur);
    ggml_set_name(cur, "pos_bucket_dec");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_pos_bias(ggml_tensor * pos_bucket, ggml_tensor * attn_rel_b) const {
    ggml_tensor * pos_bucket_1d = ggml_reshape_1d(ctx0, pos_bucket, pos_bucket->ne[0] * pos_bucket->ne[1]);
    cb(pos_bucket_1d, "pos_bucket_1d", -1);

    ggml_tensor * pos_bias = ggml_get_rows(ctx0, attn_rel_b, pos_bucket_1d);

    pos_bias = ggml_reshape_3d(ctx0, pos_bias, pos_bias->ne[0], pos_bucket->ne[0], pos_bucket->ne[1]);
    pos_bias = ggml_permute   (ctx0, pos_bias, 2, 0, 1, 3);
    pos_bias = ggml_cont      (ctx0, pos_bias);

    cb(pos_bias, "pos_bias", -1);

    return pos_bias;
}

bool llama_kv_parts_on_fork();   // llama-kv-cache.cpp
// fork: the caller wants only the layer's K and V written (a call whose rows feed nothing after this layer's attention: a draft's catch-up, the
// fold's prompt rows): build_attn puts the K and V stores into the graph and returns nullptr, no Q, no attention. Before, the attention output was
// put into the graph anyway (build_attn_mha ends with an expand): computed over every row and read by nothing (fold, Qwen4 14k: 242 MiB FLASH_ATTN_EXT)
thread_local bool g_attn_kv_only_fork = false;
static thread_local bool g_attn_part_other_card = false;   // fork: --moe attn-split: build_attn is building the part of a layer on another card
// sort top_k cells ascending for deterministic attention summation order
static ggml_tensor * build_rows_in_cell_order(ggml_context * ctx, ggml_tensor * top_k, int64_t n_tokens) {
    const int64_t n_top = top_k->ne[0];

    ggml_tensor * rows  = ggml_reshape_2d(ctx, top_k, n_top, n_tokens);
    ggml_tensor * order = ggml_argsort(ctx, ggml_cast(ctx, rows, GGML_TYPE_F32), GGML_SORT_ORDER_ASC);

    return ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, rows, 1, n_top, n_tokens), order), n_top, n_tokens);
}

static std::atomic<uint64_t> g_kv_file_gathers{0};   // fork: for tests/test-llama-archs.cpp --kv-file, which must not pass on graphs that read the whole window
uint64_t llama_kv_file_gathers_fork() { return g_kv_file_gathers; }

// gather listed rows from file-backed K/V on CPU when smaller than the window
void llm_graph_context::build_attn_gather_file_kv(ggml_tensor *& k, ggml_tensor *& v, ggml_tensor *& kv_rows) const {
    if (kv_rows == nullptr || cparams.kv_offload_dir.empty() || ggml_backend_sched_get_n_backends(sched) <= 1 ||
            k->ne[3] != 1 || v->ne[3] != 1) {
        return;
    }

    const ggml_tensor * k_base = k->view_src ? k->view_src : k;
    const ggml_tensor * v_base = v->view_src ? v->view_src : v;
    const bool k_in_host = llama_kv_cache::tensor_in_file(k);
    const bool v_in_k    = v_base == k_base && v->type == k->type && v->nb[2] == k->nb[2] &&
                           v->view_offs >= k->view_offs && (v->view_offs - k->view_offs) < (size_t) k->nb[2];
    const bool v_in_host = v_in_k || llama_kv_cache::tensor_in_file(v);
    const size_t row_k   = ggml_row_size(k->type, k->ne[0]*k->ne[1]);
    const size_t row_v   = ggml_row_size(v->type, v->ne[0]*v->ne[1]);

    const bool rows_ok = row_k % sizeof(float) == 0 && (size_t) k->nb[2] == row_k &&
                         (v_in_k || (row_v % sizeof(float) == 0 && (size_t) v->nb[2] == row_v));
    if (!k_in_host || !v_in_host || !rows_ok || kv_rows->ne[0]*kv_rows->ne[1] >= k->ne[2]) {
        return;
    }

    const int64_t n_sel    = kv_rows->ne[0];
    const int64_t n_slices = kv_rows->ne[1];
    const int64_t n_rows   = n_sel*n_slices;

    // clamp -1 slots to 0 on CPU so store + gather stay in one split
    ggml_tensor * rows_f32 = ggml_cast(ctx0, ggml_reshape_1d(ctx0, kv_rows, n_rows), GGML_TYPE_F32);
    ggml_tensor * rows_clp = ggml_clamp(ctx0, rows_f32, 0.0f, (float) (k->ne[2] - 1));
    ggml_tensor * rows_i32 = ggml_cast(ctx0, rows_clp, GGML_TYPE_I32);
    ggml_backend_sched_set_tensor_backend(sched, rows_f32, backend_cpu);
    ggml_backend_sched_set_tensor_backend(sched, rows_clp, backend_cpu);
    ggml_backend_sched_set_tensor_backend(sched, rows_i32, backend_cpu);

    auto view_as = [&](ggml_tensor * t, ggml_type type, int64_t ne0, int64_t ne1) {
        ggml_tensor * r = ggml_new_tensor_2d(ctx0, type, ne0, ne1);
        GGML_ASSERT(r->nb[1] == t->nb[1]);
        r->view_src  = t->view_src ? t->view_src : t;
        r->view_offs = t->view_src ? t->view_offs : 0;
        r->op        = GGML_OP_VIEW;
        r->src[0]    = t;
        return r;
    };
    auto gather = [&](ggml_tensor * t, size_t row) {
        ggml_tensor * t2d = ggml_view_2d(ctx0, t, t->ne[0]*t->ne[1], t->ne[2], row, 0);
        ggml_tensor * g   = ggml_get_rows(ctx0, view_as(t2d, GGML_TYPE_F32, row/sizeof(float), t->ne[2]), rows_i32);
        ggml_backend_sched_set_tensor_backend(sched, g, backend_cpu);
        g = view_as(g, t->type, t->ne[0]*t->ne[1], n_rows);
        return ggml_reshape_4d(ctx0, g, t->ne[0], t->ne[1], n_sel, n_slices);
    };

    ggml_tensor * kg = gather(k, row_k);
    ggml_tensor * vg = v_in_k
        ? ggml_view_4d(ctx0, kg, v->ne[0], v->ne[1], n_sel, n_slices,
                kg->nb[1], kg->nb[2], kg->nb[3], v->view_offs - k->view_offs)
        : gather(v, row_v);
    k = kg;
    v = vg;
    kv_rows = nullptr;
    g_kv_file_gathers++;
}

ggml_tensor * llm_graph_context::build_attn_mha(
         ggml_tensor * q,
         ggml_tensor * k,
         ggml_tensor * v,
         ggml_tensor * kq_mask,
         ggml_tensor * kv_rows,
         ggml_tensor * bias,
         ggml_tensor * bias_idxs,
         ggml_tensor * sinks,
         ggml_tensor * v_mla,
             int64_t   n_kv_max,
               float   kq_scale,
                 int   il,
         ggml_tensor * k_scale,
         ggml_tensor * v_scale) const {
    const bool v_trans = v->nb[1] > v->nb[2];

    // split the batch into streams if needed
    const auto n_stream = kv_rows ? kv_rows->ne[1] : k->ne[3];

    // the stream dim steps over one stream's worth of dim-2 (tokens): (ne[2]/n_stream) rows of stride nb[2].
    // q->nb[3]/n_stream only equals that for a contiguous q; nope-only MLA (glm5-next) passes a permuted
    // q_absorbed where nb[3] != ne[2]*nb[2], so using nb[3] read another head's queries for streams s >= 1.
    q = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2]/n_stream, n_stream, q->nb[1], q->nb[2], q->nb[2]*(q->ne[2]/n_stream), 0);

    const bool use_flash_attn = cparams.flash_attn && (!bias || bias_idxs);
    GGML_ASSERT(use_flash_attn || kv_rows == nullptr);

    if (use_flash_attn && !v_trans) {
        build_attn_gather_file_kv(k, v, kv_rows);
    }

    q = ggml_permute(ctx0, q, 0, 2, 1, 3);
    k = ggml_permute(ctx0, k, 0, 2, 1, 3);
    v = ggml_permute(ctx0, v, 0, 2, 1, 3);

    ggml_tensor * cur;

    if (use_flash_attn) {
        GGML_ASSERT(!bias || bias_idxs);

        if (k_scale) {
            q = ggml_mul(ctx0, q, k_scale);
        }

        if (v_trans) {
            v = ggml_transpose(ctx0, v);
        }

        // this can happen when KV cache is not used (e.g. an embedding model with non-causal attn)
        if (k->type == GGML_TYPE_F32) {
            k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        }

        if (v->type == GGML_TYPE_F32) {
            v = ggml_cast(ctx0, v, GGML_TYPE_F16);
        }

        if (kv_rows) {
            cur = ggml_flash_attn_ext_rows(ctx0, q, k, v, kq_mask, kv_rows, kq_scale, hparams.f_max_alibi_bias,
                                           hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        } else {
            cur = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                                      hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        }
        {   // fork: the attention runs beside its KV, not beside the layer's weights (attn_on_kv_card_fork). --moe attn-on-kv-card=0: the scheduler places it, as before
            const bool on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("attn-on-kv-card"); return !e || atoi(e) != 0; });
            std::vector<ggml_tensor *> made;   // the concats a K of several caches is joined by
            ggml_backend_t kb = on ? ds_backend((ggml_backend_dev_t) attn_rows_dev_fork(k, [](ggml_tensor * t) -> void * {
                return ggml_backend_buffer_is_host(t->buffer) ? nullptr : (void *) ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer)); }, made)) : nullptr;
            bool runs = kb && ggml_backend_supports_op(kb, cur);
            for (ggml_tensor * m : made) { runs = runs && ggml_backend_supports_op(kb, m); }
            if (attn_on_kv_card_fork(on, kb != nullptr, runs, g_attn_part_other_card)) {
                for (ggml_tensor * m : made) { ggml_backend_sched_set_tensor_backend(sched, m, kb); }
                ggml_backend_sched_set_tensor_backend(sched, cur, kb);
            }
        }
        if (!g_attn_part_other_card) { res->add_fused_node({kv_rows ? LLM_FUSED_OP_FLASH_ATTN_KV_ROWS : LLM_FUSED_OP_FLASH_ATTN, cur, il}); }   // the check of the node's card (llama_context) is about the layer's own part

        ggml_flash_attn_ext_set_bias(cur, bias, bias_idxs);
        ggml_flash_attn_ext_set_sinks(cur, sinks);
        GGML_ASSERT(n_kv_max >= 0 && n_kv_max <= INT32_MAX);
        ggml_flash_attn_ext_set_n_kv_max(cur, static_cast<int32_t>(n_kv_max));
        // fork: from which K/V length the gather runs, as measured at load (llama-dsplit-fork.cpp dsplit_sparse_bench; 0: the backend's own rule). The bench times
        // prompt tiles (512 queries, each its own selection); a one-token pass keeps the backend's rule (twice its selection): its one query gathers just the
        // selection, the masked pass reads every cell. Qwen3.8 one card, gate 19995 cells: decode 80.2 t/s at 4k cells, 75.9 at 14k.
        // --moe sparse-gate-decode=1: the measured gate for one-token passes too, as before
        const bool gate_decode = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("sparse-gate-decode"); return e && atoi(e) != 0; });
        if (const int32_t smin = q->ne[1] > 1 ? llama_dsplit_sparse_min_pass_fork(k->ne[1], q->ne[1]) : llama_dsplit_sparse_min_fork();
            smin > 0 && n_kv_max > 0 && (q->ne[1] > 1 || gate_decode)) { ggml_flash_attn_ext_set_sparse_min(cur, smin); }
        ggml_prec_set_acc(cur, GGML_PREC_F32);

        if (v_mla) {
#if 0
            // v_mla can be applied as a matrix-vector multiplication with broadcasting across dimension 3 == n_tokens.
            // However, the code is optimized for dimensions 0 and 1 being large, so this is inefficient.
            cur = ggml_reshape_4d(ctx0, cur, v_mla->ne[0], 1, n_head, n_tokens);
            cur = build_lora_mm(v_mla, cur);
#else
            // It's preferable to do the calculation as a matrix-matrix multiplication with n_tokens in dimension 1.
            // The permutations are noops and only change how the tensor data is interpreted.
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = build_lora_mm(v_mla, cur);
            cb(cur, "fattn_mla", il);
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_cont(ctx0, cur); // Needed because ggml_reshape_2d expects contiguous inputs.
#endif
        }

        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
        if (v_scale) {
            cur = ggml_mul(ctx0, cur, v_scale);
        }
    } else {
        // add the bias to the mask
        if (bias) {
            ggml_tensor * bias_dense = bias;
            if (bias_idxs) {
                // convert the indexed bias to dense
                ggml_tensor * bias_table = ggml_cont(ctx0, ggml_permute(ctx0, bias, 1, 0, 2, 3));
                bias_dense = ggml_get_rows(ctx0, bias_table, bias_idxs);
                bias_dense = ggml_reshape_4d(ctx0, bias_dense, q->ne[2], bias_idxs->ne[0], q->ne[1], n_stream);
                bias_dense = ggml_permute(ctx0, bias_dense, 2, 0, 1, 3);
            }
            bias_dense = ggml_cast(ctx0, bias_dense, kq_mask->type);
            cb(bias_dense, "kq_bias", il);
            kq_mask = ggml_add(ctx0, bias_dense, kq_mask);
            cb(kq_mask, "kq_mask_bias", il);
        }
        // A cache without an exported scale uses a unit scale.
        if ((ggml_needs_scale(k->type) && !k_scale) || (ggml_needs_scale(v->type) && !v_scale)) {
            ggml_tensor * unit_scale = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1), 1.0f);
            if (ggml_needs_scale(k->type) && !k_scale) {
                k_scale = unit_scale;
            }
            if (ggml_needs_scale(v->type) && !v_scale) {
                v_scale = unit_scale;
            }
        }
        ggml_tensor * kq = ggml_mul_mat_ext(ctx0, k, q, k_scale, nullptr);
        cb(kq, "kq", il);

        ggml_prec_set_acc(kq, GGML_PREC_BF16);

        if (model.arch == LLM_ARCH_GROK) {
            // need to do the following:
            // multiply by attn_output_multiplier
            // and then :
            // kq = 30 * tanh(kq / 30)
            // before the softmax below

            kq = ggml_tanh(ctx0, ggml_scale(ctx0, kq, hparams.f_attn_out_scale / hparams.f_attn_logit_softcapping));
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled", il);
        }

        if (hparams.attn_soft_cap) {
            kq = ggml_scale(ctx0, kq, 1.0f / hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_1", il);
            kq = ggml_tanh (ctx0, kq);
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_2", il);
        }

        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias);
        ggml_soft_max_add_sinks(kq, sinks);
        cb(kq, "kq_soft_max", il);

        if (!v_trans) {
            // note: avoid this branch
            if (ggml_is_quantized(v->type)) { v = ggml_cast(ctx0, v, GGML_TYPE_F32); }   // a transpose moves single values, a block type has only whole blocks: unpack first
            v = ggml_cont(ctx0, ggml_transpose(ctx0, v));
            cb(v, "v_cont", il);
        }

        ggml_tensor * kqv = ggml_mul_mat_ext(ctx0, v, kq, v_scale, nullptr);
        cb(kqv, "kqv", il);

        // for MLA with the absorption optimization, we need to "decompress" from MQA back to MHA
        if (v_mla) {
            kqv = build_lora_mm(v_mla, kqv);
            cb(kqv, "kqv_mla", il);
        }

        cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);

        // recombine streams
        cur = ggml_cont_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);

        if (!cparams.offload_kqv) {
            // all nodes between the KV store and the attention output are run on the CPU
            ggml_backend_sched_set_tensor_backend(sched, cur, backend_cpu);
        }
    }

    ggml_build_forward_expand(gf, cur);

    return cur;
}

llm_graph_input_attn_no_cache * llm_graph_context::build_attn_inp_no_cache() const {
    auto inp = std::make_unique<llm_graph_input_attn_no_cache>(hparams, cparams);

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // note: there is no KV cache, so the KV values are the tokens of the batch, padded like the KV cache (see llama_kv_cache::get_n_kv)
    const int64_t n_kv = GGML_PAD(n_tokens, 256);

    inp->self_attn_mask.raw = ggml_new_tensor_4d(ctx0, type_mask, n_kv, n_tokens, 1, 1);
    ggml_set_input(inp->self_attn_mask.raw);
    cb(inp->self_attn_mask.raw, "self_kq_mask", -1);

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        inp->self_attn_mask_swa.raw = ggml_new_tensor_4d(ctx0, type_mask, n_kv, n_tokens, 1, 1);
        ggml_set_input(inp->self_attn_mask_swa.raw);
    } else {
        inp->self_attn_mask_swa.raw = nullptr;
    }

    return (llm_graph_input_attn_no_cache *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_no_cache * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    GGML_UNUSED(n_tokens);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const bool is_swa = hparams.is_swa(il);

    const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw : inp->self_attn_mask.raw;
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    // [TAG_NO_CACHE_PAD]
    // TODO: if ubatch.equal_seqs() == true, we can split the three tensors below into ubatch.n_seqs_unq streams
    //       but it might not be worth it: https://github.com/ggml-org/llama.cpp/pull/15636
    //assert(!ubatch.equal_seqs() || (k_cur->ne[3] == 1 && k_cur->ne[3] == ubatch.n_seqs_unq));

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    // the KV values and the KQ bias are padded with zeros up to the KV dimension of the mask
    const int64_t n_kv_pad = kq_mask->ne[0] - k->ne[2];

    k = ggml_pad(ctx0, k, 0, 0, n_kv_pad, 0);
    v = ggml_pad(ctx0, v, 0, 0, n_kv_pad, 0);

    if (kq_b) {
        kq_b = ggml_pad(ctx0, kq_b, n_kv_pad, 0, 0, 0);
    }

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_kv> build_attn_inp_kv_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_kv>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask = build_attn_inp_attn_mask(ctx0, mctx_cur, ubatch, cparams);
    }

    inp->self_k_rot = mctx_cur->get_k_rot();
    inp->self_v_rot = mctx_cur->get_v_rot();

    return inp;
}

llm_graph_input_attn_kv * llm_graph_context::build_attn_inp_kv() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_kv *) res->add_input(std::move(inp));
}

// fork: --moe attn-split (llama_kv_cache): the attention of each card's KV heads on that card. The home card goes last: a card's input is copied behind that card's earlier
// work and the other cards' parts need nothing from it but the query heads, so they all run while the home card runs its own. The concat starts a split of its own
// (ggml_backend_sched_split_graph): in the home card's split its inputs would be copied, waiting for the other cards, before the home card's own attention starts.
// Each part writes its own K / V rows, so the caller writes none. sinks: one per query head, sliced like them.
static ggml_tensor * attn_parts_fork(const llm_graph_context & g, const llama_kv_cache_context * mctx, ggml_tensor * k_idxs, ggml_tensor * v_idxs, ggml_tensor * kq_mask,
                                     ggml_tensor * q_cur, ggml_tensor * k_cur, ggml_tensor * v_cur, ggml_tensor * sinks, uint32_t n_parts, float kq_scale, int il) {
    ggml_context * ctx0 = g.ctx0;
    ggml_backend_t home = g.ds_backend(mctx->get_part_dev(il, 0));
    const int64_t qh = q_cur->ne[1] / n_parts, kh = k_cur->ne[1] / n_parts;
    std::vector<ggml_tensor *> out(n_parts, nullptr);
    for (int32_t part = (int32_t) n_parts - 1; part >= 0; --part) {
        g.ds_skip();
        ggml_tensor * q_p = ggml_view_3d(ctx0, q_cur, q_cur->ne[0], qh, q_cur->ne[2], q_cur->nb[1], q_cur->nb[2], part * qh * q_cur->nb[1]);
        q_p = part > 0 ? ggml_cont(ctx0, q_p) : q_p;   // only its own heads cross the link
        ggml_tensor * k_p = ggml_cont(ctx0, ggml_view_3d(ctx0, k_cur, k_cur->ne[0], kh, k_cur->ne[2], k_cur->nb[1], k_cur->nb[2], part * kh * k_cur->nb[1]));
        ggml_tensor * v_p = ggml_cont(ctx0, ggml_view_3d(ctx0, v_cur, v_cur->ne[0], kh, v_cur->ne[2], v_cur->nb[1], v_cur->nb[2], part * kh * v_cur->nb[1]));
        ggml_tensor * s_p = sinks ? ggml_view_1d(ctx0, sinks, qh, part * qh * ggml_element_size(sinks)) : nullptr;
        g.ds_pin(home);
        ggml_build_forward_expand(g.gf, mctx->cpy_k(ctx0, k_p, k_idxs, il, part));
        ggml_build_forward_expand(g.gf, mctx->cpy_v(ctx0, v_p, v_idxs, il, part));
        g.ds_skip();
        g_attn_part_other_card = part > 0;
        out[part] = g.build_attn_mha(q_p, mctx->get_k(ctx0, il, part), mctx->get_v(ctx0, il, part), kq_mask, nullptr, nullptr, nullptr, s_p, nullptr, 0, kq_scale, il);   // parts: dense mask, no kv_rows, no K/V scale (asserted by the caller)
        g_attn_part_other_card = false;
        g.ds_pin(g.ds_backend(mctx->get_part_dev(il, part)));
        ggml_build_forward_expand(g.gf, out[part]);
    }
    g.ds_skip();
    ggml_tensor * cur = out[0];
    for (uint32_t part = 1; part < n_parts; ++part) {
        cur = ggml_concat(ctx0, cur, out[part], 0);
        ggml_set_name(cur, "attn_parts_merge");   // not cb(): the scheduler starts a split at this name
    }
    g.ds_pin(home);
    return cur;
}

static void build_attn_scale_kv_inputs(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        ggml_tensor * & k,
        ggml_tensor * & v,
        int32_t il) {
    if (k) {
        if (ggml_tensor * scale = mctx->get_k_scale(il)) {
            k = ggml_div(ctx, k, scale);
        }
    }

    if (v) {
        if (ggml_tensor * scale = mctx->get_v_scale(il)) {
            v = ggml_div(ctx, v, scale);
        }
    }
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla, // TODO: remove
            float     kq_scale,
            int       il,
        ggml_tensor * mask,
        ggml_tensor * top_k) const {
    GGML_ASSERT(v_mla == nullptr);

    if (top_k) {
        mask = mask ? mask : inp->self_attn_mask.raw;
        if (cparams.training) {
            mask = build_top_k_mask(mask, top_k, il);
        }
    }

    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    const auto * mctx_cur = inp->mctx;

    build_attn_scale_kv_inputs(ctx0, mctx_cur, k_cur, v_cur, il);

    if (g_attn_kv_only_fork && !cparams.training && mctx_cur->get_n_parts(il) == 1) {
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, inp->get_k_idxs(), il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, inp->get_v_idxs(), il));
        return nullptr;
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    ggml_tensor * q = q_cur;
    ggml_tensor * k;
    ggml_tensor * v;

    ggml_tensor * kv_rows  = mask ? nullptr : inp->self_attn_mask.rows;   // fork: a mask of the caller or of top_k covers the whole window, not the lists
    int64_t       n_kv_max = top_k ? top_k->ne[0] : 0;                    // the kernel gathers the picked cells

    if (cparams.training) {
        GGML_ASSERT(mctx_cur->get_n_kv() == n_tokens);

        k = k_cur;
        v = v_cur;
    } else {
        const bool whole = mctx_cur->get_n_parts(il) == 1;   // fork: --moe attn-split: the parts of a layer read and store their own rows (attn_parts_fork)
        if (whole) {
            k = mctx_cur->get_k(ctx0, il);
            v = mctx_cur->get_v(ctx0, il);
        }

        if (top_k) {
            const int64_t n_top = top_k->ne[0];
            const bool gather_host_kv =
                whole && cparams.flash_attn && !cparams.kv_offload_dir.empty() &&
                ggml_backend_sched_get_n_backends(sched) > 1 &&
                k->ne[3] == 1 && llama_kv_cache::tensor_in_file(k) && llama_kv_cache::tensor_in_file(v) &&
                mask->ne[0] == k->ne[2] && mask->ne[1] == n_tokens && n_top*n_tokens < k->ne[2];

            if (gather_host_kv) {
                kv_rows = build_rows_in_cell_order(ctx0, top_k, n_tokens);
                ggml_tensor * sel_mask = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, mask, 1, mask->ne[0], n_tokens), kv_rows);
                mask = ggml_cast(ctx0, ggml_reshape_4d(ctx0, sel_mask, n_top, 1, 1, n_tokens), GGML_TYPE_F16);
                n_kv_max = 0;   // the list holds just the picked cells

                // finish selection before cpy_k so store + gather stay in one CPU split
                ggml_build_forward_expand(gf, kv_rows);
                ggml_build_forward_expand(gf, mask);
            } else {
                mask = build_top_k_mask(mask, top_k, il);
            }
        }

        if (whole) {
            const auto & k_idxs = inp->get_k_idxs();
            const auto & v_idxs = inp->get_v_idxs();

            ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
            ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
        }
    }

    auto * kq_mask = mask ? mask : inp->self_attn_mask.raw;

    ggml_tensor * cur = nullptr;
    const uint32_t n_parts = cparams.training ? 1 : mctx_cur->get_n_parts(il);
    if (n_parts > 1) {
        GGML_ASSERT(kq_b == nullptr && v_mla == nullptr && cparams.flash_attn && kv_rows == nullptr);
        GGML_ASSERT(!mctx_cur->get_k_scale(il) && !mctx_cur->get_v_scale(il));   // the parts apply no K / V cache scale   // fork: the parts attend with a dense mask
        cur = attn_parts_fork(*this, mctx_cur, inp->get_k_idxs(), inp->get_v_idxs(), kq_mask, q_cur, k_cur, v_cur, sinks, n_parts, kq_scale, il);
    } else {
        cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, n_kv_max, kq_scale, il, mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
        cb(cur, "kqv_out", il);
    }

    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k> build_attn_inp_k_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur, ubatch, cparams);
    }

    return inp;
}

llm_graph_input_attn_k * llm_graph_context::build_attn_inp_k() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_k *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const auto * mctx_cur = inp->mctx;

    // fork: a cache that stores rotated rows (quantized from the start, or converted in place by kv-fit) needs q and the new rows in its space
    // (this path ignored the rotation: after an in-place conversion DeepSeek V2/V3 read rotated keys with plain queries)
    ggml_tensor * k_rot = build_attn_k_rotate(mctx_cur, &q_cur, &k_cur, il);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    const auto & kq_mask = inp->self_attn_mask.raw;
    const auto & kv_rows = inp->self_attn_mask.rows;

    ggml_tensor * cur = build_attn_k_out(mctx_cur->get_k(ctx0, il), q_cur, k_rot, kq_mask, kv_rows, kq_b, sinks, v_mla, v_cur->ne[0], 0, kq_scale, il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_fused_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
                int   il) const {
    top_k = ggml_reshape_4d(ctx0, top_k, top_k->ne[0], kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3]);

    ggml_tensor * cur = ggml_top_k_mask(ctx0, kq_mask, top_k, nullptr, nullptr, nullptr);
    res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, cur, il});

    return cur;
}

ggml_tensor * llm_graph_context::build_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
                int   il) const {
    if (cparams.fused_top_k_mask) {
        return build_fused_top_k_mask(kq_mask, top_k, il);
    }

    // prepare new kq mask - starts filled with -INFINITY
    ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);

    // reshape KQ mask into tensor with rows of size 1:
    // [n_kv, n_batch, 1, n_stream] -> [1, n_kv, n_batch, n_stream]
    kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3], kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

    // reshape top_k indices: [n_top_k, n_batch, 1, n_stream] -> [n_top_k, n_batch, n_stream, 1]
    ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    // prepare zero-filled tensor with rows of size 1: [1, n_top_k, n_batch, n_stream]
    // this will be our source of zero values for unmasking top k mask elements
    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    // modify KQ mask by unmasking elements that are in top_k indices
    // ggml_set_rows([1, n_kv, n_batch, n_stream], [1, n_top_k, n_batch, n_stream], [n_top_k, n_batch, n_stream, 1])
    ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);

    // reshape to restore the original shape of KQ mask:
    // [1, n_kv, n_batch, n_stream] -> [n_kv, n_batch, 1, n_stream]
    kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3], kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

    // combine with the original kq mask
    return ggml_add(ctx0, kq_mask_top_k, kq_mask);
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_dsa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
        ggml_tensor * top_k,
            float     kq_scale,
            int       il) const {
    const auto * mctx_cur = inp->mctx->get_mla();

    // fork: a cache that stores rotated rows (quantized, or converted in place by kv-fit) needs q and the new rows in its space (this path ignored it)
    ggml_tensor * k_rot = build_attn_k_rotate(mctx_cur, &q_cur, &k_cur, il);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    // top_k indexes the cells, and the indexer mask of the same type is built the same way
    // let's use it, so when no other layer reads the MLA mask is not allocated
    ggml_tensor * kq_mask = inp->self_attn_mask_mla.raw;
    if (inp->self_attn_mask_lid.raw->type == kq_mask->type) {
        kq_mask = inp->self_attn_mask_lid.raw;
    }

    ggml_tensor * k = mctx_cur->get_k(ctx0, il);

    const bool gather_host_kv =
        cparams.flash_attn && !cparams.kv_offload_dir.empty() &&
        ggml_backend_sched_get_n_backends(sched) > 1 &&
        k->ne[3] == 1 && llama_kv_cache::tensor_in_file(k) &&
        top_k->ne[0]*q_cur->ne[2] < k->ne[2];

    ggml_tensor * kv_rows = nullptr;
    ggml_tensor * kq_mask_top_k = nullptr;
    if (gather_host_kv) {
        const int64_t n_tokens = q_cur->ne[2];
        kv_rows = build_rows_in_cell_order(ctx0, top_k, n_tokens);
        ggml_tensor * sel_mask = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, kq_mask, 1, kq_mask->ne[0], n_tokens), kv_rows);
        kq_mask_top_k = ggml_cast(ctx0, ggml_reshape_4d(ctx0, sel_mask, top_k->ne[0], 1, 1, n_tokens), GGML_TYPE_F16);

        // finish selection before cpy_k so store + gather stay in one CPU split
        ggml_build_forward_expand(gf, kv_rows);
        ggml_build_forward_expand(gf, kq_mask_top_k);
    }

    // store to KV cache
    // note: k_cur is null for layers that reuse the KV cache of another layer
    if (k_cur) {
        const auto & k_idxs = inp->get_k_idxs_mla();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    if (!gather_host_kv) {
        kq_mask_top_k = build_top_k_mask(kq_mask, top_k, il);
    }

    // MLA: V is a view of the first n_embd_v elements of K
    const int64_t n_embd_v = v_cur ? v_cur->ne[0] : v_mla->ne[0];
    ggml_tensor * cur = build_attn_k_out(k, q_cur, k_rot, kq_mask_top_k, kv_rows, kq_b, sinks, v_mla, n_embd_v, gather_host_kv ? 0 : top_k->ne[0], kq_scale, il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

// what the last block of the newest pass read: cells, of how many (tests/test-llama-archs.cpp --window-blocks; the log says it once per pass size)
static std::atomic<int64_t> g_blk_read{0}, g_blk_of{0};
void llama_kv_block_note_fork(int64_t read, int64_t of) { g_blk_read = read; g_blk_of = of; }
void llama_kv_block_last_fork(int64_t * read, int64_t * of) { *read = g_blk_read.exchange(0); *of = g_blk_of.exchange(0); }
// fork: the cells of one or two runs (llama_kv_block_runs_fork) of x along `dim` (2: K's or V's cells, 0: a mask's or an index's columns): a view, two joined
ggml_tensor * llama_kv_runs_view_fork(ggml_context * ctx, ggml_tensor * x, int dim, const llama_kv_runs_fork & c) {
    const auto part = [&](int64_t c0, int64_t c1) {
        int64_t ne[4] = { x->ne[0], x->ne[1], x->ne[2], x->ne[3] };
        GGML_ASSERT(c0 >= 0 && c0 < c1 && c1 <= ne[dim]);
        ne[dim] = c1 - c0;
        return ggml_view_4d(ctx, x, ne[0], ne[1], ne[2], ne[3], x->nb[1], x->nb[2], x->nb[3], c0*x->nb[dim]);
    };
    ggml_tensor * a = part(c.a0, c.a1);
    return c.b1 > c.b0 ? ggml_concat(ctx, a, part(c.b0, c.b1), dim) : a;
}

// fork: the cells `held` of a cache's K or V for queries on another card: one copy of them there, which the blocks of queries view. Each block's own view of the cache would cross the
// link by itself. Joined of two parts, because CUDA copies the strided rows of a quantized cache in a concat only
ggml_tensor * llama_kv_runs_copy_fork(ggml_context * ctx, ggml_tensor * x, llama_kv_runs_fork held) {
    const int64_t half = held.size() / 2 / llama_kv_cache::n_pad_cells * llama_kv_cache::n_pad_cells;
    if (held.b1 <= held.b0 && half > 0) { held = { held.a0, held.a0 + half, held.a0 + half, held.a1 }; }
    return llama_kv_runs_view_fork(ctx, x, 2, held);
}

// fork: a K-only (MLA) cache for the queries of a range on card dev: the cache where it is there, else one copy that K and V both view. Without it each crossed the link by
// itself, and the kernel that reads V from K's rows (576 = 512 + 64 wide) refused them: the tile kernel ran, or none for a head count it does not have
ggml_tensor * llama_ds_k_on_card_fork(ggml_context * ctx, ggml_tensor * k, ggml_backend_dev_t dev) {
    const ggml_tensor * mem = k->view_src ? k->view_src : k;
    if (!mem->buffer || ggml_backend_buft_get_device(ggml_backend_buffer_get_type(mem->buffer)) == dev) { return k; }
    return ggml_is_quantized(k->type) ? llama_kv_runs_copy_fork(ctx, k, { 0, k->ne[2], 0, 0 }) : ggml_cont(ctx, k);
}

// the outputs of the blocks of queries joined pairwise: a chain of concats copied the growing output once per block (a 12000-token pass in 94 blocks of 128:
// 47 x the output per layer; pairwise: 7 x)
static ggml_tensor * join_blocks(ggml_context * ctx, std::vector<ggml_tensor *> outs) {
    while (outs.size() > 1) {
        std::vector<ggml_tensor *> next;
        for (size_t i = 0; i + 1 < outs.size(); i += 2) {
            next.push_back(ggml_concat(ctx, outs[i], outs[i + 1], 1));
        }
        if (outs.size() % 2) {
            next.push_back(outs.back());
        }
        outs.swap(next);
    }
    return outs[0];
}

// the iswa build_attn with the KQ mask and kv_rows given by the caller, which has to keep them in sync
static ggml_tensor * build_attn_iswa_impl(
        const llm_graph_context & gctx,
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_mask,
        ggml_tensor * kv_rows,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il,
        ggml_tensor * bias = nullptr,
        ggml_tensor * bias_idxs = nullptr,
        const std::function<ggml_tensor * (int64_t t0, int64_t nt, ggml_tensor * after, llama_kv_runs_fork & c)> & mask_block = nullptr,   // fork: the queries in blocks, each with its own mask (over the K/V cells c)
            int64_t   n_block = 0) {
    ggml_context * ctx0 = gctx.ctx0;
    ggml_cgraph  * gf   = gctx.gf;

    const auto & hparams = gctx.hparams;
    const auto & cparams = gctx.cparams;

    const bool is_swa = hparams.is_swa(il);

    auto * k_rot = is_swa ? inp->self_k_rot_swa[il] : inp->self_k_rot[il];
    auto * v_rot = is_swa ? inp->self_v_rot_swa[il] : inp->self_v_rot[il];

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }
    if (v_rot) {
        if (v_cur) {
            v_cur = llama_mul_mat_hadamard(ctx0, v_cur, v_rot);
        }
    }

    const auto * mctx_iswa = inp->mctx;
    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    build_attn_scale_kv_inputs(ctx0, mctx_cur, k_cur, v_cur, il);

    // whole seq fits into batch in training mode
    const bool use_kv_cur = cparams.training && k_cur && v_cur;
    if (use_kv_cur) {
        GGML_ASSERT(mctx_cur->get_n_kv() == gctx.n_tokens);
    }

    const bool store_kv = !use_kv_cur || hparams.n_layer_kv_from_start >= 0;
    const uint32_t n_parts = use_kv_cur ? 1 : mctx_cur->get_n_parts(il);   // fork: --moe attn-split: the parts write their own rows (MiMo's full layers: sliding-window ones stay whole)

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // fork: each of k and v followed by its store, so its rope and the quantized cache's Hadamard rotation run on into the set_rows, which the fusers
    // take as one kernel (MiMo decode: rope, rotation and set_rows ran as three; q, k, v were expanded first and the stores after)
    const bool kv_only = g_attn_kv_only_fork && !cparams.training && n_parts == 1 && store_kv;   // fork: the K and V stores only (a draft's catch-up: nothing reads the attention)
    if (!kv_only) { ggml_build_forward_expand(gf, q_cur); }

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    // optionally store to KV cache
    if (store_kv && k_cur && n_parts == 1) {
        const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    if (store_kv && v_cur && n_parts == 1) {
        const auto & v_idxs = is_swa ? inp->get_v_idxs_swa() : inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    if (kv_only) {
        return nullptr;
    }

    ggml_tensor * cur = nullptr;
    if (n_parts > 1) {
        GGML_ASSERT(k_cur && v_cur && bias == nullptr && v_mla == nullptr && gctx.cparams.flash_attn && kv_rows == nullptr);
        GGML_ASSERT(!mctx_cur->get_k_scale(il) && !mctx_cur->get_v_scale(il));   // the parts apply no K / V cache scale   // fork: the parts attend with a dense mask
        cur = attn_parts_fork(gctx, mctx_cur, inp->get_k_idxs(), inp->get_v_idxs(), kq_mask, q_cur, k_cur, v_cur, sinks, n_parts, kq_scale, il);
    } else {
        ggml_tensor * q = q_cur;
        ggml_tensor * k = use_kv_cur ? k_cur : mctx_cur->get_k(ctx0, il);
        ggml_tensor * v = use_kv_cur ? v_cur : mctx_cur->get_v(ctx0, il);

        const int64_t n_q = q->ne[2];
        // fork: a sliding-window layer's queries read the whole ring in one call: every cell the pass wrote before a query, though it sees only its
        // window (MiMo-V2: 39 layers with a window of 128 in passes of 16384). Its queries attend in blocks, each over the cells its window
        // can reach (llama_kv_block_runs_fork) with that part of the mask; the block size from the measured attention costs
        // (llama_dsplit_att_block_fork). The cut cells are masked for every query of the block: the scores are unchanged.
        std::function<ggml_tensor * (int64_t, int64_t, ggml_tensor *, llama_kv_runs_fork &)> swa_block;
        // an indexed bias (Inkling 2 with flash attention) goes with its block: the queries' tables, the cells' part of the indices
        const bool bias_ok = (!bias && !bias_idxs) || (bias && bias_idxs && bias_idxs->type == GGML_TYPE_I32 && bias->ne[2] == n_q && bias->ne[3] == 1 &&
                bias_idxs->ne[0] == k->ne[2] && bias_idxs->ne[1] == n_q && bias_idxs->ne[2] == 1 && bias_idxs->ne[3] == 1);
        ggml_tensor * idxs_all = nullptr;
        if (!mask_block && is_swa && kq_mask && !kv_rows && bias_ok && !v_mla && !use_kv_cur && cparams.flash_attn && inp->blk_run_swa.h >= 0 &&
                hparams.swa_type == LLAMA_SWA_TYPE_STANDARD && kq_mask->type == GGML_TYPE_F16 && kq_mask->ne[1] == n_q && kq_mask->ne[2] == 1 && kq_mask->ne[3] == 1 &&
                kq_mask->ne[0] == k->ne[2] && v->nb[1] <= v->nb[2]) {
            const int64_t b = llama_dsplit_att_block_layer_fork(gctx.model, il);
            // a block counts its queries as the pass's tokens: Gemma 4's layers that read another layer's KV run the output rows only and got the wrong cells
            if (b > 0 && n_q >= 2 * b && n_q == gctx.n_tokens) {
                n_block = b;
                // one copy of the mask on the layer's card, the blocks view it (a view of a graph input is a split input of its own, see build_attn below)
                ggml_tensor * m_all = ggml_cont(ctx0, kq_mask);
                if (bias_idxs) {
                    idxs_all = ggml_cont(ctx0, bias_idxs);
                }
                const int64_t n_kv = kq_mask->ne[0];
                swa_block = [=, &gctx](int64_t t0, int64_t nt, ggml_tensor *, llama_kv_runs_fork & c) {
                    c = llama_kv_block_runs_fork(inp->blk_run_swa, t0, nt, n_kv, (int64_t) gctx.hparams.n_swa, llama_kv_cache::n_pad_cells);
                    if (t0 + nt >= n_q) { llama_kv_block_note_fork(c.size(), n_kv); }
                    if (c.size() < n_kv) {
                        inp->blk_used_swa = true;
                        static int64_t said = -1;   // once per cell count: the pass's last block
                        if (t0 + nt >= n_q && said != n_kv) {
                            said = n_kv;
                            LLAMA_LOG_WARN("build_attn: fork: window layers attend in blocks of %lld queries: layer %d, queries [%lld, %lld) read %lld of %lld cells: [%lld, %lld) + [%lld, %lld)\n",
                                    (long long) b, il, (long long) t0, (long long) (t0 + nt), (long long) c.size(), (long long) n_kv, (long long) c.a0, (long long) c.a1, (long long) c.b0, (long long) c.b1);
                        }
                    }
                    ggml_tensor * m = llama_kv_runs_view_fork(gctx.ctx0, ggml_view_2d(gctx.ctx0, m_all, n_kv, nt, m_all->nb[1], t0*m_all->nb[1]), 0, c);
                    return m->op == GGML_OP_CONCAT ? m : ggml_cont(gctx.ctx0, m);   // the op takes a contiguous mask
                };
            }
        }
        const auto & mask_block_use = swa_block ? swa_block : mask_block;
        if (mask_block_use && n_block > 0 && n_q > n_block) {
            // fork: a dense per-head mask (KV cells x tokens x heads) built for the whole pass grows with pass x context; the queries attend in
            // blocks, each with its own block of the mask, so only one block of it exists at a time (Inkling 2 relative bias, see build_attn below)
            std::vector<ggml_tensor *> outs;
            for (int64_t t0 = 0; t0 < n_q; t0 += n_block) {
                const int64_t nt = std::min(n_block, n_q - t0);
                ggml_tensor * q_b = ggml_view_3d(ctx0, q, q->ne[0], q->ne[1], nt, q->nb[1], q->nb[2], t0*q->nb[2]);
                // each block's mask waits for the block before (after): independent blocks are interleaved for the side streams and then every mask is live at once
                llama_kv_runs_fork c;
                ggml_tensor * m_b = mask_block_use(t0, nt, outs.empty() ? nullptr : outs.back(), c);
                ggml_tensor * k_b = k;
                ggml_tensor * v_b = v;
                if (m_b->ne[0] != k->ne[2]) {   // fork: the block reads only the cells its mask covers (a narrower mask would read as a trimmed start in the kernels)
                    GGML_ASSERT(v->nb[1] <= v->nb[2] && c.size() == m_b->ne[0]);   // cells in dim 2 (flash attention's V layout)
                    k_b = llama_kv_runs_view_fork(ctx0, k, 2, c);
                    v_b = llama_kv_runs_view_fork(ctx0, v, 2, c);
                }
                ggml_tensor * bias_b = nullptr;
                ggml_tensor * idxs_b = nullptr;
                if (idxs_all) {   // the window blocks under an indexed bias
                    bias_b = ggml_view_3d(ctx0, bias, bias->ne[0], bias->ne[1], nt, bias->nb[1], bias->nb[2], t0*bias->nb[2]);
                    idxs_b = llama_kv_runs_view_fork(ctx0, ggml_view_2d(ctx0, idxs_all, idxs_all->ne[0], nt, idxs_all->nb[1], t0*idxs_all->nb[1]), 0, c);
                    if (idxs_b->op != GGML_OP_CONCAT) { idxs_b = ggml_cont(ctx0, idxs_b); }
                }
                ggml_tensor * o_b = gctx.build_attn_mha(q_b, k_b, v_b, m_b, kv_rows, bias_b, idxs_b, sinks, v_mla, 0, kq_scale, il, mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
                outs.push_back(o_b);
            }
            cur = join_blocks(ctx0, outs);
        } else {
            cur = gctx.build_attn_mha(q, k, v, kq_mask, kv_rows, bias, bias_idxs, sinks, v_mla, 0, kq_scale, il, mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
        }
        gctx.cb(cur, "kqv_out", il);
    }

    if (v_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, v_rot);
    }

    if (wo) {
        cur = gctx.build_lora_mm(wo, cur);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw  : inp->self_attn_mask.raw;
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    return build_attn_iswa_impl(*this, inp, wo, wo_b, q_cur, k_cur, v_cur, kq_mask, kv_rows, sinks, v_mla, kq_scale, il, kq_b, nullptr);
}

// fork: attention over a K-only (MLA) cache, V a view of the first n_v of each K row. With a rotated K cache (k_rot: the cache's get_k_rot(), a quantized
// type built so or converted in place) q and the stored rows are in the rotated space, so the output is turned back before v_mla: inside build_attn_mha
// v_mla multiplied the still rotated latent (Hy4 window layers, glm5-next and kimi-k31 MLA layers on a quantized K cache). q must already be
// rotated by the caller (llm_graph_context::build_attn_k_rotate), as must the K it wrote.
ggml_tensor * llm_graph_context::build_attn_k_out(ggml_tensor * k, ggml_tensor * q, ggml_tensor * k_rot, ggml_tensor * kq_mask, ggml_tensor * kv_rows,
        ggml_tensor * kq_b, ggml_tensor * sinks, ggml_tensor * v_mla, int64_t n_v, int64_t n_sel, float kq_scale, int il) const {
    ggml_tensor * v = ggml_view_4d(ctx0, k, n_v, k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);
    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, k_rot ? nullptr : v_mla, n_sel, kq_scale, il);
    cb(cur, "kqv_out", il);
    static std::atomic<int> traced{0};   // fork: one trace per process per kind (0 plain, 1 rotated), so a run shows which path its K-only layers took
    if (!(traced.fetch_or(k_rot ? 2 : 1) & (k_rot ? 2 : 1))) {
        LLAMA_LOG_WARN("%s: layer %d: K-only cache read %s (K %s), v_mla %s\n", __func__, il, k_rot ? "rotated, output de-rotated" : "plain",
                ggml_type_name(k->type), v_mla ? (k_rot ? "after the de-rotation" : "inside attention") : "none");
    }
    if (k_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, k_rot);
        if (v_mla) {
            const int64_t n_head = q->ne[1];
            const int64_t n_tok  = q->ne[2];
            cur = ggml_permute(ctx0, ggml_reshape_3d(ctx0, cur, v_mla->ne[0], n_head, n_tok), 0, 2, 1, 3);
            cur = ggml_mul_mat(ctx0, v_mla, cur);   // [n_embd_v, n_tokens, n_head]
            cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 0, 2, 1, 3));
            cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], n_tok);
        }
    }
    return cur;
}

// fork: the layer's rotation of a K-only cache (null unless the stored rows are rotated), and q and k turned into its space before the write
ggml_tensor * llm_graph_context::build_attn_k_rotate(const llama_kv_cache_context * mctx, ggml_tensor ** q, ggml_tensor ** k, int il) const {
    ggml_tensor * k_rot = mctx->get_k_rot()[il];
    if (k_rot) {
        *q = llama_mul_mat_hadamard(ctx0, *q, k_rot);
        if (*k) {   // null for a layer that reads another layer's rows
            *k = llama_mul_mat_hadamard(ctx0, *k, k_rot);
        }
    }
    return k_rot;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il,
        ggml_tensor * kq_sel,
            int64_t   n_sel) const {
    const bool is_swa = hparams.is_swa(il);

    auto * k_rot = is_swa ? inp->self_k_rot_swa[il] : inp->self_k_rot[il];

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    const auto * mctx_iswa = inp->mctx;
    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    // optionally store to KV cache
    if (k_cur) {
        const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    ggml_tensor * kq_mask = kq_sel ? kq_sel  : (is_swa ? inp->self_attn_mask_swa.raw  : inp->self_attn_mask.raw);
    ggml_tensor * kv_rows = kq_sel ? nullptr : (is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows);

    // MLA-style attention: the cached K is used as V
    ggml_tensor * cur = build_attn_k_out(mctx_cur->get_k(ctx0, il), q_cur, k_rot, kq_mask, kv_rows, kq_b, sinks, v_mla, v_cur->ne[0], n_sel, kq_scale, il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

llm_graph_input_attn_cross * llm_graph_context::build_attn_inp_cross() const {
    auto inp = std::make_unique<llm_graph_input_attn_cross>(cross);

    const int32_t n_enc = !cross->v_embd.empty() ? cross->n_enc : hparams.n_ctx_train;

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    inp->cross_attn_mask.raw = ggml_new_tensor_4d(ctx0, type_mask, n_enc, n_tokens, 1, 1);
    ggml_set_input(inp->cross_attn_mask.raw);

    return (llm_graph_input_attn_cross *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_cross * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const auto & kq_mask = inp->cross_attn_mask.raw;
    const auto & kv_rows = inp->cross_attn_mask.rows;

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k_dsa> build_attn_inp_k_dsa_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_dsa_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs_mla = mctx_cur->get_mla()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask_mla.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_mla(), ubatch, cparams);
    }

    {
        inp->self_k_idxs_lid = mctx_cur->get_lid()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask_lid.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_lid(), ubatch, cparams, true);

        inp->self_k_rot_lid = mctx_cur->get_lid()->get_k_rot();
    }

    return inp;
}

llm_graph_input_attn_k_dsa * llm_graph_context::build_attn_inp_k_dsa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_context *>(mctx);

    auto inp = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_k_dsa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_k_dsa_iswa * llm_graph_context::build_attn_inp_k_dsa_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_iswa_context *>(mctx);

    auto inp_dsa = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_dsa());

    // build_attn_inp_k_impl rejects SWA caches, so construct the input directly
    auto inp_swa = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur->get_swa());

    inp_swa->self_k_idxs = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);

    inp_swa->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa_iswa>(std::move(inp_dsa), std::move(inp_swa), mctx_cur);

    return (llm_graph_input_attn_k_dsa_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_kv_msa * llm_graph_context::build_attn_inp_kv_msa(bool msa_enabled) const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_msa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_msa>(hparams, cparams, mctx_cur);

    const auto * mctx_base = mctx_cur->get_base();
    const auto * mctx_idx  = mctx_cur->get_idx();

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_base->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_base->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_base, ubatch, cparams);
    }

    inp->self_k_rot = mctx_base->get_k_rot();
    inp->self_v_rot = mctx_base->get_v_rot();

    if (msa_enabled) {
        inp->self_k_idxs_idx = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    }

    return (llm_graph_input_attn_kv_msa *) res->add_input(std::move(inp));
}

// TODO: maybe separate the inner implementation into a separate function
//       like with the non-sliding window equivalent
//       once sliding-window hybrid caches are a thing.
llm_graph_input_attn_kv_iswa * llm_graph_context::build_attn_inp_kv_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask = build_attn_inp_attn_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs_swa = mctx_cur->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask_swa = build_attn_inp_attn_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);

        if (inp->self_attn_mask_swa.rows == nullptr) {   // fork: the window layers attend in blocks over their own cells (build_attn_iswa_impl)
            inp->blk_run_swa = rel_run_fork(mctx_cur->get_swa(), inp->self_attn_mask_swa.raw, ubatch, cparams);
        }
    }

    inp->self_k_rot = mctx_cur->get_base()->get_k_rot();
    inp->self_v_rot = mctx_cur->get_base()->get_v_rot();

    inp->self_k_rot_swa = mctx_cur->get_swa()->get_k_rot();
    inp->self_v_rot_swa = mctx_cur->get_swa()->get_v_rot();

    return (llm_graph_input_attn_kv_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_k_iswa * llm_graph_context::build_attn_inp_k_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_k_iswa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask_swa.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
    }

    inp->self_k_rot = mctx_cur->get_base()->get_k_rot();

    inp->self_k_rot_swa = mctx_cur->get_swa()->get_k_rot();

    return (llm_graph_input_attn_k_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_dsv4 * llm_graph_context::build_inp_dsv4() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsv4_context *>(mctx);
    const auto * raw_ctx  = mctx_cur->get_raw();

    auto inp_raw = std::make_unique<llm_graph_input_dsv4_raw>(cparams, raw_ctx);

    const int64_t n_stream = mctx_cur->get_csa_plan(ubatch).n_stream;

    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "DSV4 expects SWA raw cache");

    inp_raw->self_k_idxs = raw_ctx->build_input_k_idxs(ctx0, ubatch);
    inp_raw->self_attn_mask.raw = dsv4_build_raw_kq_mask(ctx0, raw_ctx, ubatch, cparams, n_stream);
    inp_raw->blk_run = rel_run_fork(raw_ctx, inp_raw->self_attn_mask.raw, ubatch, cparams);

    // DSV4 hybrids keep their non-SWA layers (ERNIE 5.5 MLA) in the base half of the raw cache
    bool has_full = false;
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        has_full = has_full || !hparams.is_swa(il);
    }
    if (has_full) {
        const auto type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

        inp_raw->self_k_idxs_full = raw_ctx->build_input_k_idxs_full(ctx0, ubatch);

        GGML_ASSERT(ubatch.n_tokens % n_stream == 0);
        ggml_tensor * kq_mask = ggml_new_tensor_4d(ctx0, type, raw_ctx->get_n_kv_full(), ubatch.n_tokens/n_stream, 1, n_stream);
        ggml_set_input(kq_mask);
        ggml_set_name(kq_mask, "attn_inp_kq_mask_full");
        inp_raw->self_attn_mask_full.raw  = kq_mask;
        inp_raw->self_attn_mask_full.n_kv = raw_ctx->get_n_kv_full();

        // ERNIE 5.5 DSA: up to top_k + window cells the indexer would select them all, so attention stays dense
        if (hparams.indexer_top_k > 0 && raw_ctx->get_n_kv_full() > hparams.indexer_top_k + hparams.n_swa) {
            ggml_tensor * idx_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F16, raw_ctx->get_n_kv_full(), ubatch.n_tokens/n_stream, 1, n_stream);
            ggml_set_input(idx_mask);
            ggml_set_name(idx_mask, "attn_inp_kq_mask_idx");
            inp_raw->self_attn_mask_idx.raw  = idx_mask;
            inp_raw->self_attn_mask_idx.n_kv = raw_ctx->get_n_kv_full();
            inp_raw->idx_n_window = hparams.n_swa;
        }
    }

    inp_raw->self_k_rot = raw_ctx->get_k_rot();
    auto inp = std::make_unique<llm_graph_input_dsv4>(cparams, std::move(inp_raw), mctx_cur);

    dsv4_build_comp_inputs(ctx0, inp->inp_csa, mctx_cur->get_csa_plan(ubatch), "csa", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_hca, mctx_cur->get_hca_plan(ubatch), "hca", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_lid, mctx_cur->get_lid_plan(ubatch), "lid", cparams, n_stream);
    inp->inp_csa.k_rot = mctx_cur->get_csa()->get_k_rot();
    inp->inp_hca.k_rot = mctx_cur->get_hca()->get_k_rot();
    inp->inp_lid.k_rot = mctx_cur->get_lid()->get_k_rot();

    return (llm_graph_input_dsv4 *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        ggml_tensor * s,
        ggml_tensor * state_copy,
        ggml_tensor * state_copy_main,
            int32_t   state_size,
            int32_t   n_seqs,
           uint32_t   n_rs,
           uint32_t   rs_head,
           uint32_t   rs_size,
            int32_t   rs_zero,
        const llm_graph_get_rows_fn & get_state_rows,
               bool   in_place,
               bool   from_cache) const {

    GGML_UNUSED(rs_size);
    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);

    // Clear a single state which will then be copied to the other cleared states.
    // Note that this is a no-op when the view is zero-sized.
    ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size*(rs_zero >= 0), rs_zero*states->nb[1]*(rs_zero >= 0));
    ggml_build_forward_expand(gf, ggml_fill_inplace(ctx0, state_zero, 0.0f));

    // copy states
    // NOTE: assuming the copy destinations are ALL contained between rs_head and rs_head + n_rs
    // one gather of the states i0..n_rs (ubatch states then extra states), sized by n_rs so the reserve covers every split
    // {state_size, rs_size} -> {state_size, n_rs - i0}
    const int64_t i0 = n_rs - state_copy->ne[0];

    ggml_tensor * states_all = ggml_get_rows(ctx0, states, state_copy);

    ggml_tensor * output_states;
    if (get_state_rows) {
        output_states = get_state_rows(ctx0, states, state_copy_main);
    } else if (!from_cache) {
        // rollback snapshots: the states are never in place, so the readers read the gathered states directly
        output_states = ggml_view_2d(ctx0, states_all, state_size, n_seqs, states_all->nb[1], 0);
    } else {
        // move the gathered states into their cells, the readers then read them from the cache
        // when the states are already in place the gather and the move have no rows, so the graph only changes in size
        const int64_t n_move = in_place ? 0 : n_seqs;
        ggml_build_forward_expand(gf, ggml_cpy(ctx0,
                ggml_view_2d(ctx0, states_all, state_size, n_move, states_all->nb[1], 0),
                ggml_view_2d(ctx0, states,     state_size, n_move, states->nb[1],     rs_head*states->nb[1])));
        // view of the cache: all readers must run after the move and before the new states are stored over it
        output_states = ggml_view_2d(ctx0, states, state_size, n_seqs, states->nb[1], rs_head*states->nb[1]);
    }
    ggml_build_forward_expand(gf, output_states);

    // copy extra states which won't be changed further (between n_seqs and n_rs)
    ggml_tensor * states_extra = ggml_view_2d(ctx0, states_all, state_size, n_rs - n_seqs, states_all->nb[1], (n_seqs - i0)*states_all->nb[1]);
    ggml_build_forward_expand(gf,
        ggml_cpy(ctx0,
            states_extra,
            ggml_view_2d(ctx0, s, state_size, (n_rs - n_seqs), s->nb[1], (rs_head + n_seqs)*s->nb[1])));

    return output_states;
}

static std::unique_ptr<llm_graph_input_rs> build_rs_inp_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_memory_recurrent_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_rs>(mctx_cur);

    const int64_t n_rs   = mctx_cur->get_n_rs();
    const int64_t n_seqs = ubatch.n_seqs;

    inp->s_copy = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rs);
    ggml_set_input(inp->s_copy);
    ggml_set_name(inp->s_copy, "rs_s_copy");

    inp->s_copy_main = ggml_view_1d(ctx0, inp->s_copy, n_seqs, 0);
    inp->s_copy_tail = ggml_view_1d(ctx0, inp->s_copy, n_rs - 1, inp->s_copy->nb[0]);

    inp->head = mctx_cur->get_head();
    inp->rs_z = mctx_cur->get_rs_z();

    inp->rs_in_place = mctx_cur->get_rs_in_place();
    inp->s_copy_rows = ggml_view_1d(ctx0, inp->s_copy, inp->rs_in_place ? 0 : n_rs, 0);

    inp->rs_plain = mctx_cur->get_rs_plain();

    inp->has_rep = mctx_cur->get_rs_replay();
    if (inp->has_rep) {
        // the widest conv window of the model: the delta-net conv, or the PLE n-gram conv (qwen4exp)
        const int64_t n_conv_r = hparams.ssm_d_conv - 1;
        const int64_t n_conv_p = hparams.ple_conv_state() > 0 ? (int64_t) (hparams.ple_conv_kernel - 1)*hparams.ple_ngram_size : 0;

        inp->n_conv = std::max(n_conv_r, n_conv_p);
        inp->n_pend = cparams.n_rs_seq + 1;
        inp->n_rep_stride = hparams.ssm_householder_count > 0 ? hparams.ssm_householder_count : 1;

        inp->rep_cols = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, inp->n_conv, n_seqs);
        ggml_set_input(inp->rep_cols);
        ggml_set_name(inp->rep_cols, "rs_rep_cols");

        const auto win = [&](int64_t n) {
            return n == inp->n_conv ? inp->rep_cols : ggml_view_2d(ctx0, inp->rep_cols, n, n_seqs, inp->rep_cols->nb[1], 0);
        };

        inp->rep_cols_r = win(n_conv_r);
        inp->rep_cols_p = n_conv_p > 0 ? win(n_conv_p) : nullptr;

        inp->rep_n = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_seqs);
        ggml_set_input(inp->rep_n);
        ggml_set_name(inp->rep_n, "rs_rep_n");
    }

    return inp;
}

llm_graph_input_rs * llm_graph_context::build_rs_inp() const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    auto inp = build_rs_inp_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_rs *) res->add_input(std::move(inp));
}

// fork: a decode ubatch (one token, one sequence) whose cell already holds its state (the copy is the identity: s_copy(0) == head) reads that state where it
// is, through a view, instead of a gather of the whole state per layer and token (2 MB in each GDN layer of Qwen3.8). Only callers whose
// consumer reads each state element before it writes it back may ask (qwen4exp's GDN and conv rows). A graph built so names its s_copy "rs_s_copy_ip";
// llm_graph_input_rs::can_reuse keeps it only while the copy stays the identity. LLAMA_RS_INPLACE=0 turns it off.
bool llama_rs_inplace_fork(const llama_memory_recurrent_context * mctx, const llama_ubatch & ub, uint32_t n_rs_seq) {
    static const bool on = !getenv("LLAMA_RS_INPLACE") || atoi(getenv("LLAMA_RS_INPLACE")) != 0;
    return on && mctx != nullptr && n_rs_seq == 0 && ub.n_seqs == 1 && ub.n_tokens == 1 && mctx->get_n_rs() == 1 && mctx->s_copy(0) == (int32_t) mctx->get_head();
}

llm_graph_get_rows_fn llama_rs_inplace_getter_fork(llm_graph_input_rs * inp, const llama_ubatch & ub, uint32_t n_rs_seq) {
    if (!llama_rs_inplace_fork(inp->mctx, ub, n_rs_seq)) {
        return nullptr;
    }
    ggml_set_name(inp->s_copy, "rs_s_copy_ip");
    const size_t head = inp->mctx->get_head();
    return [head](ggml_context * ctx, ggml_tensor * states, ggml_tensor * ids) {
        return ggml_view_2d(ctx, states, states->ne[0], ids->ne[0], states->nb[1], head * states->nb[1]);
    };
}

ggml_tensor * llm_graph_context::build_rs(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
            int32_t   state_size,
            int32_t   n_seqs,
        const llm_graph_get_rows_fn & get_state_rows,
               bool   gathered) const {
    const auto * kv_state = inp->mctx;

    const bool in_place = inp->rs_in_place && !get_state_rows && !gathered;

    // the snapshot mode is fixed per context, so the graph shape is stable
    const bool from_cache = !gathered && !kv_state->get_rs_snapshots();
    GGML_ASSERT(get_state_rows || !from_cache || s->type == GGML_TYPE_F32); // the states are read from the cache, the gather is F32

    // a custom getter reads the states of the ubatch straight from the cache, so the gather skips the first
    // state: it still holds the n_rs - n_seqs extra states and copies no state of a single sequence ubatch
    ggml_tensor * state_copy = get_state_rows ? inp->s_copy_tail : from_cache ? inp->s_copy_rows : inp->s_copy;

    return build_rs(s, state_copy, inp->s_copy_main, state_size, n_seqs,
                    kv_state->get_n_rs(), kv_state->get_head(), kv_state->get_size(), kv_state->get_rs_z(),
                    get_state_rows, in_place, from_cache);
}

void llm_graph_context::build_conv_state_store(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
        ggml_tensor * conv_x,
            int64_t   n_cols,
             size_t   offs) const {
    const auto * mctx_cur = inp->mctx;

    const int64_t n        = conv_x->ne[0] - n_cols; // n_seq_tokens
    const int64_t channels = conv_x->ne[1];
    const int64_t n_seqs   = conv_x->ne[2];

    const size_t row_size  = s->nb[1];
    const size_t cell_offs = mctx_cur->get_head()*row_size + offs;

    if (cparams.n_rs_seq == 0) {
        ggml_tensor * last = ggml_view_3d(ctx0, conv_x,
                n_cols, channels, n_seqs,
                conv_x->nb[1], conv_x->nb[2],
                ggml_row_size(conv_x->type, n));

        ggml_tensor * cell = ggml_view_2d(ctx0, s,
                n_cols*channels, n_seqs,
                row_size, cell_offs);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, last, cell));
        return;
    }

    // [TAG_RECURRENT_ROLLBACK_SPLITS]
    // this logic assumes that the last (n_rs_seq + 1) tokens of a sequence in a batch are inside
    //   the same ubatch, which `split_equal()` guarantees via its n_keep_tail argument
    // a rollback of k tokens reads slot k, and the memory allows k < n only (see rs_max), so slots from n on are left unwritten
    const int64_t K  = (int64_t) cparams.n_rs_seq + 1;
    const int64_t Kw = std::min(n, K);

    // each conv layer builds its own slot order {K-1, ..., 0}, on the device of the layer, and takes its tail
    // {Kw-1, ..., 0}; the size K never depends on the ubatch, so the reserved graph covers them all
    ggml_tensor * s_slot_rev = ggml_arange(ctx0, 0.0f, (float) K, 1.0f);
    s_slot_rev = ggml_scale_bias(ctx0, s_slot_rev, -1.0f, (float) (K - 1));
    s_slot_rev = ggml_cast(ctx0, s_slot_rev, GGML_TYPE_I32);
    cb(s_slot_rev, "s_slot_rev", -1);

    ggml_tensor * slot_order = ggml_view_1d(ctx0, s_slot_rev, Kw, ggml_row_size(GGML_TYPE_I32, K - Kw));

    // window w starts at column n - (Kw - 1) + w (ascending time) and is rollback slot Kw - 1 - w,
    // consecutive windows start one element apart, so they overlap
    ggml_tensor * windows = ggml_view_4d(ctx0, conv_x,
            n_cols, Kw, channels, n_seqs,
            ggml_element_size(conv_x), conv_x->nb[1], conv_x->nb[2],
            ggml_row_size(conv_x->type, n - (Kw - 1)));

    // [n_cols, slot, channel, seq] view of the cells of this ubatch
    ggml_tensor * slots = ggml_view_4d(ctx0, s,
            n_cols, K, channels, n_seqs,
            (size_t) mctx_cur->get_size()*row_size, ggml_row_size(s->type, n_cols), row_size,
            cell_offs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, slots, windows, slot_order));
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_load(
    llm_graph_input_rs * inp,
    const llama_ubatch & ubatch,
                   int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;

    const int64_t n_seqs  = ubatch.n_seqs;

    ggml_tensor * token_shift_all = mctx_cur->get_r_l(il);

    ggml_tensor * token_shift = build_rs(
            inp, token_shift_all,
            hparams.n_embd_r(), n_seqs);

    token_shift = ggml_reshape_3d(ctx0, token_shift, hparams.n_embd, token_shift_count, n_seqs);

    return token_shift;
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_store(
         ggml_tensor * token_shift,
  const llama_ubatch & ubatch,
                 int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;
    const auto n_embd = hparams.n_embd;

    const int64_t n_seqs = ubatch.n_seqs;

    const auto kv_head = mctx_cur->get_head();

    return ggml_cpy(
        ctx0,
        ggml_view_1d(ctx0, token_shift, n_embd * n_seqs * token_shift_count, 0),
        ggml_view_1d(ctx0, mctx_cur->get_r_l(il), hparams.n_embd_r()*n_seqs, hparams.n_embd_r()*kv_head*ggml_element_size(mctx_cur->get_r_l(il)))
    );
}

llm_graph_input_mem_hybrid * llm_graph_context::build_inp_mem_hybrid() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_k * llm_graph_context::build_inp_mem_hybrid_k() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_k>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_k *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_iswa * llm_graph_context::build_inp_mem_hybrid_iswa() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());

    // build iswa attention input
    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    {
        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs = attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask = build_attn_inp_attn_mask(ctx0, attn_ctx->get_base(), ubatch, cparams);
    }

    {
        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs_swa = attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask_swa = build_attn_inp_attn_mask(ctx0, attn_ctx->get_swa(), ubatch, cparams);
    }

    inp_attn->self_k_rot = attn_ctx->get_base()->get_k_rot();
    inp_attn->self_v_rot = attn_ctx->get_base()->get_v_rot();

    inp_attn->self_k_rot_swa = attn_ctx->get_swa()->get_k_rot();
    inp_attn->self_v_rot_swa = attn_ctx->get_swa()->get_v_rot();

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_iswa *) res->add_input(std::move(inp));
}

// fork: the relative bias of one stream as flash attention's indexed bias (upstream's build_attn: the kernel adds table[bin] per query, key and head from
// the dense distances); without flash attention the fork's [n_kv, n_tokens, n_head] mask (ggml_rel_bias_mask). Several streams take the distances always.
// No switch now: Inkling 2 Mini 12k on the two-card machine tied the mask (338-346 i/s, 15.6-15.9 o/s both), PPL equal, and the MMA kernel takes it for prompts.
static bool llm_rel_fa_bias_fork(const llama_cparams & cparams) {
    return cparams.flash_attn;
}

llm_graph_input_mem_hybrid_iswa_rel * llm_graph_context::build_inp_mem_hybrid_iswa_rel(
        uint32_t extent,
        uint32_t extent_swa) const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());

    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    // dense masks: the bias is gathered by the distance to each cell of the K/V view
    {
        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs = attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, attn_ctx->get_base(), ubatch, cparams);
    }

    {
        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs_swa = attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask_swa.raw = build_attn_inp_kq_mask(ctx0, attn_ctx->get_swa(), ubatch, cparams);
    }

    inp_attn->self_k_rot = attn_ctx->get_base()->get_k_rot();
    inp_attn->self_v_rot = attn_ctx->get_base()->get_v_rot();

    inp_attn->self_k_rot_swa = attn_ctx->get_swa()->get_k_rot();
    inp_attn->self_v_rot_swa = attn_ctx->get_swa()->get_v_rot();

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa_rel>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur, extent, extent_swa);

    if (inp->inp_attn->self_attn_mask.raw->ne[3] > 1 || llm_rel_fa_bias_fork(cparams)) {   // several streams, or the bias in the attention kernel: the dense distances
        inp->self_rel_pos = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, attn_ctx->get_base()->get_n_kv(), ubatch.n_tokens);
        ggml_set_input(inp->self_rel_pos);
        ggml_set_name(inp->self_rel_pos, "attn_inp_rel_pos");

        inp->self_rel_pos_swa = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, attn_ctx->get_swa()->get_n_kv(), ubatch.n_tokens);
        ggml_set_input(inp->self_rel_pos_swa);
        ggml_set_name(inp->self_rel_pos_swa, "attn_inp_rel_pos_swa");

        // fork: the window layers of the indexed-bias path attend in blocks over their own cells (build_attn_iswa_impl; one stream: rel_run_fork)
        inp->inp_attn->blk_run_swa = rel_run_fork(attn_ctx->get_swa(), inp->inp_attn->self_attn_mask_swa.raw, ubatch, cparams);
    } else {   // fork: one stream, positions only (ggml_rel_bias_mask computes the distances)
        inp->self_kv_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, attn_ctx->get_base()->get_n_kv());
        ggml_set_input(inp->self_kv_pos);
        ggml_set_name(inp->self_kv_pos, "attn_inp_kv_pos");

        inp->self_kv_pos_swa = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, attn_ctx->get_swa()->get_n_kv());
        ggml_set_input(inp->self_kv_pos_swa);
        ggml_set_name(inp->self_kv_pos_swa, "attn_inp_kv_pos_swa");

        inp->self_tok_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
        ggml_set_input(inp->self_tok_pos);
        ggml_set_name(inp->self_tok_pos, "attn_inp_tok_pos");

        inp->run     = rel_run_fork(attn_ctx->get_base(), inp->inp_attn->self_attn_mask.raw,     ubatch, cparams);
        inp->run_swa = rel_run_fork(attn_ctx->get_swa(),  inp->inp_attn->self_attn_mask_swa.raw, ubatch, cparams);
    }

    return (llm_graph_input_mem_hybrid_iswa_rel *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_mem_hybrid_iswa_rel * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * table,
        ggml_tensor * rel_pos,
        ggml_tensor * sinks,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    auto * inp_attn = inp->get_attn();

    const auto & attn_mask = is_swa ? inp_attn->self_attn_mask_swa : inp_attn->self_attn_mask;

    GGML_ASSERT(attn_mask.rows == nullptr);
    ggml_tensor * bias_idxs = is_swa ? inp->self_rel_pos_swa : inp->self_rel_pos;

    if (llm_rel_fa_bias_fork(cparams) && bias_idxs && attn_mask.raw->ne[3] == 1) {   // table [bins, n_head, n_tokens] as the kernel reads it (upstream)
        return build_attn_iswa_impl(*this, inp_attn, wo, wo_b, q_cur, k_cur, v_cur, attn_mask.raw, nullptr, sinks, nullptr, kq_scale, il,
                table, bias_idxs);
    }
    table = ggml_cont(ctx0, ggml_permute(ctx0, table, 1, 0, 2, 3));   // fork: [n_head, bins, n_tokens], one head's bins a row for the gather below

    ggml_tensor * raw = attn_mask.raw;   // [n_kv, n_tokens/n_stream, 1, n_stream]
    const int64_t n_kv     = raw->ne[0];
    const int64_t n_tokens = raw->ne[1]*raw->ne[3];
    const int64_t n_head   = table->ne[0];
    const int64_t n_stream = raw->ne[3];
    ggml_tensor * kv_pos   = is_swa ? inp->self_kv_pos_swa : inp->self_kv_pos;   // one stream
    if (kv_pos && kv_pos->ne[0] > n_kv) {   // fork: a mask trimmed to start at cell k0 (kq_mask_k0) covers the last n_kv cells only; the positions follow it
        kv_pos = ggml_view_1d(ctx0, kv_pos, n_kv, (kv_pos->ne[0] - n_kv)*kv_pos->nb[0]);
    }

    // fork: a block of queries reads the cells c only (llama_kv_block_runs_fork): of the pass's own cells nothing past the block's last token, and on a
    // sliding-window layer nothing before the first token its first query still sees. The cut cells are masked for every query of the block, so the
    // scores are unchanged. Without a run of cells (h < 0): all n_kv cells as before
    const llama_kv_run_fork & run = is_swa ? inp->run_swa : inp->run;
    const bool run_cut = n_stream == 1 && kv_pos && run.h >= 0;

    // the mask of queries [t0, t0 + nt): their bias gathered by distance, plus the causal / window mask, one head per plane
    auto mask_of = [&](int64_t t0, int64_t nt, ggml_tensor * after, llama_kv_runs_fork & c) {
        ggml_tensor * tb = ggml_view_3d(ctx0, table, table->ne[0], table->ne[1], nt, table->nb[1], table->nb[2], t0*table->nb[2]);
        if (after) {   // + 0 x one value of the block before: the order, at the cost of one pass over this block's table (n_head x extent x nt)
            tb = ggml_add(ctx0, tb, ggml_scale(ctx0, ggml_view_1d(ctx0, after, 1, 0), 0.0f));
        }
        c = { 0, n_kv, 0, 0 };
        if (run_cut && nt < n_tokens) {
            c = llama_kv_block_runs_fork(run, t0, nt, n_kv, is_swa && hparams.swa_type == LLAMA_SWA_TYPE_STANDARD ? (int64_t) hparams.n_swa : 0, llama_kv_cache::n_pad_cells);
            if (is_swa && t0 + nt >= n_tokens) { llama_kv_block_note_fork(c.size(), n_kv); }
            if (c.size() < n_kv) {
                (is_swa ? inp->run_used_swa : inp->run_used) = true;
                static int64_t said[2] = { -1, -1 };   // once per layer kind and cell count: the pass's last block (a window layer's cut is at both ends there)
                if (t0 + nt >= n_tokens && said[is_swa] != n_kv) {
                    said[is_swa] = n_kv;
                    LLAMA_LOG_WARN("%s: fork: query block cut (%s layers): layer %d, queries [%lld, %lld) read %lld of %lld cells: [%lld, %lld) + [%lld, %lld)\n", __func__,
                            is_swa ? "SWA" : "full", il, (long long) t0, (long long) (t0 + nt), (long long) c.size(), (long long) n_kv, (long long) c.a0, (long long) c.a1, (long long) c.b0, (long long) c.b1);
                }
            }
        }
        const int64_t w = c.size();
        ggml_tensor * m = nt == n_tokens ? raw : llama_kv_runs_view_fork(ctx0, ggml_view_4d(ctx0, raw, n_kv, nt, raw->ne[2], raw->ne[3], raw->nb[1], raw->nb[2], raw->nb[3], t0*raw->nb[1]), 0, c);
        if (n_stream == 1) {
            // fork: one op gathers the bias and adds the mask, writing the attention's mask type (it was get_rows, a permute copy, two casts and an add:
            // 45% of an Inkling 2 prompt pass, nsys)
            ggml_tensor * tp = nt == n_tokens ? inp->self_tok_pos : ggml_view_1d(ctx0, inp->self_tok_pos, nt, t0*inp->self_tok_pos->nb[0]);
            ggml_tensor * kp = w == n_kv ? kv_pos : llama_kv_runs_view_fork(ctx0, kv_pos, 0, c);
            m = ggml_rel_bias_mask(ctx0, tb, kp, tp, m, cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32);
            m = ggml_reshape_4d(ctx0, m, w, nt, n_head, 1);
            cb(m, "kq_mask_rel_pos", il);
            return m;
        }
        ggml_tensor * rp = ggml_view_2d(ctx0, rel_pos, n_kv, nt, rel_pos->nb[1], t0*rel_pos->nb[1] + (rel_pos->ne[0] - n_kv)*rel_pos->nb[0]);   // fork: from cell k0, as the trimmed mask
        ggml_tensor * kq_b = ggml_get_rows(ctx0, tb, rp);                                   // [n_head, n_kv, nt]
        kq_b = ggml_reshape_4d(ctx0, kq_b, n_head, n_kv, nt/n_stream, n_stream);
        kq_b = ggml_cont(ctx0, ggml_permute(ctx0, kq_b, 2, 0, 1, 3));                       // [n_kv, nt/n_stream, n_head, n_stream]
        cb(kq_b, "kq_b", il);
        if (m->type != GGML_TYPE_F32) {
            m = ggml_cast(ctx0, m, GGML_TYPE_F32);
        }
        m = ggml_add(ctx0, kq_b, m);
        if (cparams.flash_attn) {
            m = ggml_cast(ctx0, m, GGML_TYPE_F16);
        }
        cb(m, "kq_mask_rel_pos", il);
        return m;
    };

    // fork: blocks of queries whose f32 bias stays under 512 MiB (a power of two, at least 64 tokens); one stream only (the blocks cut the token dim)
    // shortcut: fixed 512 MiB budget per block, size it from the compute buffer the pass may use if a model needs bigger blocks
    int64_t n_block = 0;
    if (n_stream == 1) {
        const int64_t per_token = n_kv * n_head * (int64_t) sizeof(float);
        int64_t b = 64;
        while (b * 2 * per_token <= (int64_t) 512 * 1024 * 1024 && b * 2 < n_tokens) { b *= 2; }
        n_block = b < n_tokens ? b : 0;
    }
    if (n_block == 0) {
        llama_kv_runs_fork c;   // the whole pass: all cells
        return build_attn_iswa_impl(*this, inp_attn, wo, wo_b, q_cur, k_cur, v_cur, mask_of(0, n_tokens, nullptr, c), nullptr, sinks, nullptr, kq_scale, il);
    }
    // fork: one copy of the mask on the layer's card, the blocks view that copy. A view of a graph input is a split input of its own: every block's
    // view was copied to the card separately and held for the whole graph (Inkling 2 at 29.7k context, 1024-token pass: 123 GiB reserved on CUDA0)
    raw = ggml_cont(ctx0, raw);
    return build_attn_iswa_impl(*this, inp_attn, wo, wo_b, q_cur, k_cur, v_cur, nullptr, nullptr, sinks, nullptr, kq_scale, il, nullptr, nullptr, mask_of, n_block);
}

void llm_graph_context::build_dense_out(
    ggml_tensor * dense_2,
    ggml_tensor * dense_2_b,
    ggml_tensor * dense_3) const {
    if (!cparams.embeddings || !(dense_2 || dense_2_b || dense_3)) {
        return;
    }
    ggml_tensor * cur = res->t_embd_pooled != nullptr ? res->t_embd_pooled : res->t_embd;
    GGML_ASSERT(cur != nullptr && "missing t_embd_pooled/t_embd");

    const bool is_span = cur == res->t_embd_span;

    if (dense_2) {
        cur = build_lora_mm(dense_2, cur);
    }
    if (dense_2_b) {
        cur = ggml_add(ctx0, cur, dense_2_b);
    }
    if (dense_3) {
        cur = build_lora_mm(dense_3, cur);
    }
    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;
    if (is_span) {
        res->t_embd_span = cur;
    }
    ggml_build_forward_expand(gf, cur);
}


void llm_graph_context::build_pooling(
        ggml_tensor * cls,
        ggml_tensor * cls_b,
        ggml_tensor * cls_out,
        ggml_tensor * cls_out_b,
        ggml_tensor * cls_norm) const {
    const llm_arch arch = model.arch;

    if (!cparams.embeddings) {
        // a graph without logits still computes t_embd, so that it is never empty
        if (res->t_logits == nullptr && res->t_embd != nullptr) {
            ggml_build_forward_expand(gf, res->t_embd);
        }
        return;
    }

    ggml_tensor * inp = res->t_embd;

    //// find result_norm tensor for input
    //for (int i = ggml_graph_n_nodes(gf) - 1; i >= 0; --i) {
    //    inp = ggml_graph_node(gf, i);
    //    if (strcmp(inp->name, "result_norm") == 0 || strcmp(inp->name, "result_embd") == 0) {
    //        break;
    //    }

    //    inp = nullptr;
    //}

    GGML_ASSERT(inp != nullptr && "missing result_norm/result_embd tensor");

    ggml_tensor * cur;

    switch (pooling_type) {
        case LLAMA_POOLING_TYPE_NONE:
            {
                cur = inp;
            } break;
        case LLAMA_POOLING_TYPE_MEAN:
            {
                ggml_tensor * inp_mean = build_inp_mean();
                cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
            } break;
        case LLAMA_POOLING_TYPE_CLS:
        case LLAMA_POOLING_TYPE_LAST:
            {
                ggml_tensor * inp_cls = build_inp_cls();
                cur = ggml_get_rows(ctx0, inp, inp_cls);
            } break;
        case LLAMA_POOLING_TYPE_RANK:
            {
                if (hparams.pooling_type_cls == LLAMA_POOLING_TYPE_MEAN) {
                    // modern bert with classifier_pooling = "mean" builds mean first then applies prediction head and classifier
                    // https://github.com/huggingface/transformers/blob/main/src/transformers/models/modernbert/modular_modernbert.py#L1404-1411
                    ggml_tensor * inp_mean = build_inp_mean();
                    cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
                } else {
                    ggml_tensor * inp_cls = build_inp_cls();
                    cur = ggml_get_rows(ctx0, inp, inp_cls);
                }

                // classification head
                // https://github.com/huggingface/transformers/blob/5af7d41e49bbfc8319f462eb45253dcb3863dfb7/src/transformers/models/roberta/modeling_roberta.py#L1566
                if (cls) {
                    cur = build_lora_mm(cls, cur);
                    if (cls_b) {
                        cur = ggml_add(ctx0, cur, cls_b);
                    }
                    cur = ggml_unary(ctx0, cur, hparams.act_cls);
                    if (cls_norm) {
                        // head norm
                        cur = build_norm(cur, cls_norm, NULL, LLM_NORM, -1);
                    }
                }

                // some models don't have `cls_out`, for example: https://huggingface.co/jinaai/jina-reranker-v1-tiny-en
                // https://huggingface.co/jinaai/jina-reranker-v1-tiny-en/blob/cb5347e43979c3084a890e3f99491952603ae1b7/modeling_bert.py#L884-L896
                // Single layer classification head (direct projection)
                // https://github.com/huggingface/transformers/blob/f4fc42216cd56ab6b68270bf80d811614d8d59e4/src/transformers/models/bert/modeling_bert.py#L1476
                if (cls_out) {
                    cur = build_lora_mm(cls_out, cur);
                    if (cls_out_b) {
                        cur = ggml_add(ctx0, cur, cls_out_b);
                    }
                }

                // softmax for qwen3 reranker
                if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_QWEN3VL) {
                    cur = ggml_soft_max(ctx0, cur);
                }
            } break;
        default:
            {
                GGML_ABORT("unknown pooling type");
            }
    }

    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;

    // a model with its own head has set it already
    if (res->t_embd_span == nullptr && !llm_graph_pooling_spans(cparams, ubatch).empty()) {
        res->t_embd_span = cur;
    }

    ggml_build_forward_expand(gf, cur);
}

void llm_graph_context::build_logits() const {
    // a pooled embeddings context outputs one vector per sequence, so its graph skips the LM head
    // the dense modules mark an embedding model: its outputs are the projected rows, see build_dense_out()
    const bool has_dense = model.dense_2_out_layers || model.dense_2_out_layers_b || model.dense_3_out_layers;
    if (cparams.embeddings && (pooling_type != LLAMA_POOLING_TYPE_NONE || has_dense)) {
        res->t_logits = nullptr;
    }

    // the models declare t_logits without expanding it, so the LM head is computed only when it is expanded here
    if (res->t_logits != nullptr) {
        ggml_build_forward_expand(gf, res->t_logits);
    }
}

void llm_graph_context::build_layer_inp_dev() const {
    if (!cparams.embeddings_layer_inp_dev || layer_inp_dev == nullptr) {
        return;
    }
    bool llama_layer_inp_graph_rows_any_fork();   // llama-context.cpp (no header edit)
    if (llama_layer_inp_graph_rows_any_fork()) {
        // the draft reads the layer inputs from this graph after the pass: outputs, so the allocator keeps them to the graph's end (in its lent area)
        for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
            if (cparams.embeddings_layer_inp[il]) {
                ggml_tensor * src = res->t_layer_inp[il];
                GGML_ASSERT(src != nullptr && src->ne[0] == n_embd && ggml_is_contiguous(src) && "layer input tensor for the draft");
                ggml_set_output(src);
                ggml_build_forward_expand(gf, src);
            }
        }
        return;
    }

    auto inp = std::make_unique<llm_graph_input_batch_idxs>();

    inp->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
    ggml_set_input(inp->idxs);
    bool llama_layer_inp_per_pass_any_fork();   // llama-context.cpp (no header edit)
    if (llama_layer_inp_per_pass_any_fork()) {
        ggml_set_name(inp->idxs, "layer_inp_idxs_pass");   // the buffer holds this pass's rows (set_input: row i of the pass)
    }

    // row layout: [layer_0 | layer_1 | ...] in ascending layer id order
    int64_t col = 0;
    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }

        ggml_tensor * src = res->t_layer_inp[il];
        GGML_ASSERT(src != nullptr && "layer input tensor is null");
        GGML_ASSERT(src->ne[0] == n_embd);

        ggml_tensor * dst = ggml_view_2d(ctx0, layer_inp_dev, n_embd, layer_inp_dev->ne[1], layer_inp_dev->nb[1], col*n_embd*ggml_element_size(layer_inp_dev));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, dst, ggml_reshape_2d(ctx0, src, n_embd, n_tokens), inp->idxs));
        col++;
    }
    GGML_ASSERT(col*n_embd == layer_inp_dev->ne[0]);

    res->add_input(std::move(inp));
}

void llm_graph_context::build_h_nextn_dev() const {
    ggml_tensor * src = res->t_h_nextn;
    if (h_nextn_dev == nullptr || src == nullptr) {
        return;
    }

    // the device buffer is only enabled for the unmasked extraction, which has a row per batch token
    GGML_ASSERT(src->ne[0] == h_nextn_dev->ne[0] && ggml_nrows(src) == n_tokens);

    auto inp = std::make_unique<llm_graph_input_batch_idxs>();

    inp->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
    ggml_set_name(inp->idxs, "h_nextn_idxs");   // fork: set_input maps these to the kept tail rows
    ggml_set_input(inp->idxs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, h_nextn_dev, ggml_reshape_2d(ctx0, src, src->ne[0], n_tokens), inp->idxs));

    res->add_input(std::move(inp));
}

void llm_graph_context::build_sampling() const {
    if (samplers.empty() || !res->t_logits) {
        return;
    }
    if (!res->t_sampling_all.empty() || !res->t_sampled.empty()) {
        return;   // fork: built already by the model (qwen4exp's folded MTP layer embeds the sampled tokens)
    }

    std::array<ggml_tensor *, 2> outs;
    outs[0] = res->t_logits;

    auto inp_sampling = std::make_unique<input_sampling_kept>(samplers);
    auto & kept_inps = inp_sampling->inps;   // the graph owns the object from here on
    res->add_input(std::move(inp_sampling));

    std::map<llama_seq_id, std::vector<uint32_t>> sampling_rows;
    uint32_t n_rows = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.output[i]) {
            sampling_rows[ubatch.seq_id[i][0]].push_back(n_rows++);
        }
    }

    res->t_sampled.resize(n_rows, nullptr);
    res->t_sampled_probs.resize(n_rows, nullptr);
    res->t_sampled_logits.resize(n_rows, nullptr);
    res->t_candidates.resize(n_rows, nullptr);

    // res->t_logits will contain logits for all tokens that want the logits calculated (logits=1 or output=1)
    GGML_ASSERT(res->t_logits != nullptr && "missing t_logits tensor");

    // the padding row gives the chains without a row of the ubatch a valid input, even with no output at all
    ggml_tensor * logits_t = ggml_pad(ctx0, res->t_logits, 0, 1, 0, 0);

    for (const auto & entry : samplers) {
        if (entry.second->iface->backend_reset) {
            entry.second->iface->backend_reset(entry.second);
        }
    }

    static const std::vector<uint32_t> no_rows;

    // every sampler builds n_outputs_max_per_seq chains, like the reserve, so the graph keeps its topology
    // whatever rows the ubatch outputs: a chain without a row works on the first row and is not selected
    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        const auto & rows = it != sampling_rows.end() ? it->second : no_rows;

        for (uint32_t i = 0; i < cparams.n_outputs_max_per_seq; ++i) {
            const bool     active = i < rows.size();
            const uint32_t row    = active ? rows[i] : 0;
            const int      i_out  = active ? 1       : 0;

            ggml_tensor * logits_seq = ggml_view_1d(ctx0, logits_t, logits_t->ne[0], row * logits_t->nb[1]);
            ggml_format_name(logits_seq, "logits_seq_%d_%u", seq_id, i);

            struct llama_sampler_data data = {
                /*.logits       =*/ logits_seq,
                /*.probs        =*/ nullptr,
                /*.sampled      =*/ nullptr,
                /*.candidates   =*/ nullptr,
            };

            assert(sampler->iface->backend_apply);
            sampler->iface->backend_apply(sampler, ctx0, gf, &data);

            if (data.sampled     != nullptr) { res->t_sampling_all.push_back(data.sampled);     }
            if (data.probs       != nullptr) { res->t_sampling_all.push_back(data.probs);       }
            if (data.logits      != nullptr) { res->t_sampling_all.push_back(data.logits);      }
            if (data.candidates  != nullptr) { res->t_sampling_all.push_back(data.candidates);  }

            if (data.sampled != nullptr) {
                if (active) {
                    res->t_sampled[row] = data.sampled;
                }
                outs[1] = data.sampled;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.probs != nullptr) {
                if (active) {
                    res->t_sampled_probs[row] = data.probs;
                }
                outs[1] = data.probs;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.logits != nullptr) {
                if (active) {
                    res->t_sampled_logits[row] = data.logits;
                }
                outs[1] = data.logits;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.candidates != nullptr) {
                if (active) {
                    res->t_candidates[row] = data.candidates;
                }
                outs[1] = data.candidates;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }
        }
    }

    for (const auto & [seq_id, sampler] : samplers) { size_t at = 0; llama_sampler_inputs_fork(sampler, kept_inps[seq_id], at, true); }

    // TODO: Call backend_accept after all samplers have been applied.
    /*
    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        if (it == sampling_rows.end()) {
            continue;
        }

        for (uint32_t row : it->second) {
            ggml_tensor * selected_token = res->t_sampled[row];
            if (selected_token != nullptr && sampler->iface->backend_accept) {
                sampler->iface->backend_accept(sampler, ctx0, gf, selected_token);
            }
        }
    }
    */
}

int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional) {
    // TODO move to hparams if a T5 variant appears that uses a different value
    const int64_t max_distance = 128;

    if (bidirectional) {
        n_buckets >>= 1;
    }

    const int64_t max_exact = n_buckets >> 1;

    int32_t relative_position = x - y;
    int32_t relative_bucket = 0;

    if (bidirectional) {
        relative_bucket += (relative_position > 0) * n_buckets;
        relative_position = std::abs(relative_position);
    } else {
        relative_position = -std::min<int32_t>(relative_position, 0);
    }

    int32_t relative_position_if_large = floorf(max_exact + logf(1.0 * relative_position / max_exact) * (n_buckets - max_exact) / log(1.0 * max_distance / max_exact));
    relative_position_if_large = std::min<int32_t>(relative_position_if_large, n_buckets - 1);
    relative_bucket += (relative_position < max_exact ? relative_position : relative_position_if_large);

    return relative_bucket;
}

// ---- fork: dense split kit ------------------------------------------------------------------------------------------------------------------------------------
// Shared by the model builders that cut a prompt pass into token ranges, one per card (see llama-dsplit-fork.cpp for the why and the measurements). A builder
// calls ds_plan() once; if it returns true, it builds every per-token block once per range between ds_skip() and ds_pin(card) (with the range's copy of the
// layer, llama_dsplit_layer_fork), the KV-cache attention with ds_attn_kv(), the experts with build_moe_ffn in range mode (moe_ranges), and joins the ranges
// for the output head with ds_join(). Recurrent blocks hand their state from range to range in the builder (the state of a range is the start of the next).

bool llama_dsplit_in_pass_loop_fork();   // llama-context.cpp
void llama_dsplit_single_dev_fork(ggml_backend_dev_t dev);   // llama-dsplit-fork.cpp
bool llama_dsplit_single_pays_fork(const llama_model & model, int64_t n_tokens);   // llama-dsplit-fork.cpp

static std::atomic<int64_t> g_ds_graphs { 0 };
static std::atomic<int64_t> g_ds_refused { 0 };
int64_t llama_ds_refused_fork() { return g_ds_refused.load(); }   // graphs of passes the planner chose the split for and the builder made whole (the same test)
int64_t llama_ds_graphs_fork() { return g_ds_graphs.load(); }   // the graphs built in token ranges since the start of the process (tests/test-llama-archs.cpp --token-ranges)

bool llm_graph_context::ds_plan(int64_t min_tokens) const {
    // The planner chose the split for this pass and the builder cannot give it: say why. DeepSeek 4.1: every 12k pass was planned, timed and reported
    // as a dense split while its graph had no ranges; the balance's "0 cards in the range" was the only trace.
    const auto refuse = [&](const char * why) {
        static int n_log = 0;
        const bool planned = llama_dsplit_cur_fork() == 1 || (llama_lm_phase_fork() == 2 && llama_lm_split_fork());
        if (planned) { g_ds_refused++; }
        if (planned && n_log++ < 4) {
            LLAMA_LOG_WARN("DECISION dense_split: the planner chose it for this pass of %lld tokens, the graph is built without ranges: %s\n", (long long) n_tokens, why);
        }
        return false;
    };
    if (const char * w = llama_dsplit_ctx_refusal_fork(llama_dsplit_rs_seq_fork(cparams.n_rs_seq, cparams.rs_replay, model.arch == LLM_ARCH_QWEN4EXP || model.arch == LLM_ARCH_QWEN3NEXT || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_NEMOCHONK || model.arch == LLM_ARCH_GLM5_NEXT || model.arch == LLM_ARCH_KIMI_K31, model.arch == LLM_ARCH_DEEPSEEK4 || model.arch == LLM_ARCH_DEEPSEEK41 || model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP), loras->size(), llama_kv_parts_on_fork())) { return refuse(w); }   // qwen4exp runs the replay layout in ranges (its builder)   // the planner's rule too (llama-splitplan-fork.h)
    ds_r.clear();
    ds_cut.clear();
    ds_mark = nullptr;
    const double  share0  = llama_live_opt([]() -> double { const char * e = llama_moe_get_opt("dense-split-share"); return e ? atof(e) : -1.0; });   // set: fixed by hand (tests)
    const int64_t min_tok = llama_live_opt([]() -> int64_t { const char * e = llama_moe_get_opt("dense-split-min");   return e ? (int64_t) atoll(e) : (int64_t) 64; });   // 64: the planner's own least split
    // --moe one-range=1 (research, off): a pass that runs on one card (the split planner or the measured choice said so) still takes the token-range path, as
    // ONE range on the card with the fastest link: every layer's dense part then runs there from that card's copies of the other cards' layers, instead of on
    // the card that owns the layer with two hand-offs per layer (nsys, Qwen3.8-Flash-Next 3k tokens on one x16: the x4's 8 layers cost about 0.27 s of a
    // 2.46 s pass). Measured (same model and prompt, four passes each): same perplexity as the plain one-card pass (1.1251 / 1.1086), but SLOWER, 1091-1146
    // prompt tokens/s against 1132-1211: the x16 card then computes the 8 layers the x4 card ran, and its pool is 635 MiB smaller by the copies.
    const bool one_range = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("one-range"); return e && atoi(e) != 0; });
    const int cur = llama_dsplit_cur_fork();
    const bool single = cur == 0 && one_range && llama_dsplit_single_pays_fork(model, n_tokens);
    llama_dsplit_single_dev_fork(nullptr);   // set below when this graph is a one-range pass: it reads the copies, so it goes behind them
    const bool lm_split = llama_lm_phase_fork() == 2 && llama_lm_split_fork();   // a layer-major FFN half under --moe lm-split: the switch is the choice
    if (!sched || (cur != 1 && !single && !lm_split) || n_tokens < std::max(min_tok, min_tokens)) {
        return false;   // (a pass under the minimum is the rule, not a refusal: a call's last few tokens)
    }
    // a split is possible only when every layer's dense part sits on a card: under stock
    // placement most layers run on the CPU and the ranges had no card copies to run on (Ergo 8 GB, 6 of 64 layers on the cards: view assert building the graph)
    for (int il = 0; il < n_layer; ++il) {
        if (ggml_backend_dev_type(model.dev_layer(il)) == GGML_BACKEND_DEVICE_TYPE_CPU) { return refuse("a layer runs on the CPU (stock placement): no split"); }
    }
    if (lm_split && !llama_dsplit_ready_fork(model)) { return refuse("layer-major split: the dense copies are not on the cards"); }
    if (ubatch.n_seqs_unq != 1) { return refuse("the pass holds more than one sequence"); }   // not n_seqs: a simple split counts every token as a sequence set, Hy 4.1 ran each prompt with its cards taking turns
    // the cards of the split (llama-dsplit-fork.cpp, g_cards): every GPU whose copies have memory, the slowest link first and the expert card (the fastest
    // link) last; any number of cards, any links and compute. Each takes one range of the tokens, sized by the live balance (equal time per card).
    std::vector<ggml_backend_dev_t> cards;
    llama_dsplit_cards_fork(cards);
    std::vector<ggml_backend_t> be;
    std::vector<ggml_backend_dev_t> devs;
    for (ggml_backend_dev_t d : cards) {
        ggml_backend_t b = ds_backend(d);
        if (b) { be.push_back(b); devs.push_back(d); }
    }
    if (devs.size() < 2) {
        return refuse("fewer than two cards with a backend in this context");
    }
    if (single) {
        ds_r.push_back({ be.back(), devs.back(), 0, n_tokens });
        llama_dsplit_single_dev_fork(devs.back());
        return true;
    }
    // the token shares: the live balance's; --moe dense-split-share=X (tests) gives the first card X and the others the rest in equal parts
    std::vector<double> share;
    if (share0 >= 0.0) {
        share.assign(devs.size(), devs.size() > 1 ? (1.0 - std::min(1.0, share0)) / (double) (devs.size() - 1) : 1.0);
        share[0] = std::min(1.0, share0);
    } else {
        share = llama_dsplit_bal_shares_fork(n_tokens, devs);
    }
    if (share.size() != devs.size()) {
        share.assign(devs.size(), 1.0 / (double) devs.size());
    }
    // Tokens per card: the expert card takes 100% of what fits it in EVERY pass, min(its card limit, the pass), and only the other cards vary.
    // They share the rest of the pass by the zero-wait shares, each at most what it finishes in the expert card's time (llama_dsplit_pass_size_fork sizes a
    // full pass so that the rest is exactly that). A pass no bigger than the expert card's limit -- a short prompt, the last pass of a call -- runs on the
    // expert card alone (one range). --moe dense-split-share (tests): the old cut by fixed shares.
    const size_t  xi   = devs.size() - 1;
    const int64_t minr = std::max<int64_t>(1, min_tokens);
    const int64_t lim  = (int64_t) llama_dsplit_card_lim_fork();
    std::vector<int64_t> cnt(devs.size(), 0);
    // Only a pass the pass loop sized for all cards (forced split, llama_context::decode) is bigger than the card limit: there the expert card takes its whole
    // limit. Every other pass (auto mode, --moe split-pass=0, a pass at most one card's micro-batch) is cut by the shares: with the expert-card-first rule there,
    // the expert card took the whole pass and the other cards got 0 tokens (GLM 3.0, 60k prompt: cuda0x4 0 tokens at a 36% share, waiting 53% of every pass).
    const bool pass_loop = llama_dsplit_in_pass_loop_fork();
    if (share0 < 0.0 && pass_loop) {
        cnt[xi] = lim > 0 ? std::min<int64_t>(lim, n_tokens) : n_tokens;
        const int64_t rest = n_tokens - cnt[xi];
        double hs = 0.0;
        for (size_t i = 0; i < xi; ++i) { hs += share[i]; }
        int64_t given = 0;
        int     last  = -1;
        for (size_t i = 0; i < xi && rest > 0; ++i) {
            cnt[i] = hs > 0.0 ? (int64_t) ((double) rest * share[i] / hs) : 0;
            given += cnt[i];
            last   = (int) i;
        }
        if (rest > 0) { if (last >= 0) { cnt[last] += rest - given; } else { cnt[xi] += rest; } }
        // a range shorter than the builder's minimum (the conv window) takes it from the expert card's range: only a call's last few tokens come out that short
        for (size_t i = 0; i < xi; ++i) {
            if (cnt[i] > 0 && cnt[i] < minr && cnt[xi] - (minr - cnt[i]) >= minr) { cnt[xi] -= minr - cnt[i]; cnt[i] = minr; }
        }
    } else {
        int64_t llama_split_step_fork();   // llama-context.cpp (no header edit)
        cnt = dsb_counts_step(n_tokens, share, minr, (int) xi, llama_split_step_fork());
    }
    // No card's range is bigger than the one-card pass limit (what one card's buffers hold, llama_dsplit_card_lim_fork): the tokens over a card's limit go to
    // the cards under theirs, by their shares (a helper whose share of the rest is over the limit, more than two cards).
    if (const int64_t cap = lim; cap > 0 && n_tokens > cap) {
        for (int round = 0; round < (int) cnt.size(); ++round) {   // the excess of one card can push another over its limit (more than two cards)
            int64_t extra = 0;
            for (auto & c : cnt) { if (c > cap) { extra += c - cap; c = cap; } }
            if (extra == 0) { break; }
            double room = 0.0;
            for (size_t i = 0; i < cnt.size(); ++i) { if (cnt[i] < cap) { room += share[i]; } }
            if (room <= 0.0) { cnt.back() += extra; break; }   // every card at its limit: cannot happen, a pass is at most limit / largest share
            int64_t given = 0;
            int last = -1;
            for (size_t i = 0; i < cnt.size(); ++i) {
                if (cnt[i] < cap && share[i] > 0.0) { const int64_t g = (int64_t) ((double) extra * share[i] / room); cnt[i] += g; given += g; last = (int) i; }
            }
            if (last >= 0) { cnt[last] += extra - given; } else { cnt.back() += extra; break; }
        }
    }
    // The ranges in token order, the expert card's range FIRST (the other cards first before). A range continues the recurrent state, the conv
    // window and the KV of every range before it, layer by layer: the card with the later tokens waits, in every layer, for the cards with the earlier ones.
    // With the helpers first, that card was the expert card: Qwen3.8-Flash-Next 60k prompt on x16 + x4, the x16 card waited 19-37% of every pass for the x4
    // card's scan (13 + 30 ms a layer), while the x4 card waited for the x16's experts anyway (12k prompt, measured: 1832 -> 1925 prompt t/s, the x16's
    // wait 20% -> 14%). With the expert card first, its tokens depend on nothing the other cards compute in this pass; the other cards wait for it instead.
    // The expert card is found by llama_ds_xr_fork, not by position.
    std::vector<size_t> ord;
    ord.push_back(devs.size() - 1);
    for (size_t i = 0; i + 1 < devs.size(); ++i) { ord.push_back(i); }
    int64_t t0 = 0;
    for (size_t i : ord) {
        if (cnt[i] <= 0) { continue; }
        ds_r.push_back({ be[i], devs[i], t0, t0 + cnt[i] });
        t0 += cnt[i];
    }
    llama_dsplit_note_ranges_fork(devs, cnt);
    g_ds_graphs++;
    static int logged = 0;
    if (logged++ < 4) {
        std::string txt;
        for (const auto & r : ds_r) { txt += format(" %s %lld-%lld", ggml_backend_name(r.b), (long long) r.t0, (long long) r.t1); }
        LLAMA_LOG_WARN("dense split: graph of %lld tokens:%s\n", (long long) n_tokens, txt.c_str());
    }
    return true;
}

void llm_graph_context::ds_skip() const {
    ggml_tensor * t = ds_mark ? ds_mark : ggml_get_first_tensor(ctx0);
    if (t == nullptr) { return; }
    for (ggml_tensor * n = ggml_get_next_tensor(ctx0, t); n; n = ggml_get_next_tensor(ctx0, n)) { t = n; }
    ds_mark = t;
}

// Whether card b can run node t of a token range. A backend refuses a node whose source lies in another card's memory, though the scheduler copies such a source
// over. The rotation of a quantized cache was refused that way (its constants lie beside the cache) and left to the scheduler, which ran it on the cache's card:
// the range's queries and its attention's output crossed the link there and back (DeepSeek V4 Flash with a q8_0 cache, 12335 tokens in one pass, two RTX 3090:
// 1.2 GB a crossing, 23.9 s a pass, both cards idle two thirds of it). So a second question with that source's place left out, when the source is
// smaller than what would cross instead: the node's other sources and what it makes. there: the bytes that lie on another card
static bool ds_runs_on(ggml_backend_t b, const ggml_tensor * t, size_t & there) {
    there = 0;
    if (ggml_backend_supports_op(b, t)) { return true; }
    ggml_tensor node = *t, src[GGML_MAX_SRC];
    size_t cross = ggml_nbytes(t);
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        const ggml_tensor * s = t->src[i];
        if (!s) { continue; }
        if (!s->buffer || ggml_backend_supports_buft(b, ggml_backend_buffer_get_type(s->buffer))) { cross += ggml_nbytes(s); continue; }
        src[i] = *s;
        src[i].buffer = nullptr;
        node.src[i] = &src[i];
        there += ggml_nbytes(s);
    }
    return there > 0 && there <= cross && ggml_backend_supports_op(b, &node);
}
void llm_graph_context::ds_pin(ggml_backend_t b) const {
    for (ggml_tensor * t = ds_mark ? ggml_get_next_tensor(ctx0, ds_mark) : ggml_get_first_tensor(ctx0); t; t = ggml_get_next_tensor(ctx0, t)) {
        ds_mark = t;
        if (b == nullptr || t->op == GGML_OP_NONE || t->buffer != nullptr) { continue; }
        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) { continue; }
        if (t->view_src != nullptr && t->view_src->buffer != nullptr) { continue; }   // writes into the memory (KV cache, recurrent state) run where it is
        size_t there = 0;
        if (!ds_runs_on(b, t, there)) {   // no kernel on the card (NemoChonk Flash's 8 indexer heads aborted in CUDA): the scheduler places it
            static std::array<std::atomic<bool>, GGML_OP_COUNT> said{};
            if (!said[t->op].exchange(true)) {
                LLAMA_LOG_WARN("dense split: %s (%s) of a token range does not run on %s (%.1f MiB of its sources lie on another card, it makes %.1f MiB): the scheduler places it, its data may cross the link\n",
                        ggml_op_name(t->op), t->name, ggml_backend_name(b), there / 1048576.0, ggml_nbytes(t) / 1048576.0);
            }
            continue;
        }
        ggml_backend_sched_set_tensor_backend(sched, t, b);
    }
}

ggml_backend_t llm_graph_context::ds_backend(ggml_backend_dev_t dev) const {
    for (int i = 0; sched && i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(b) == dev) { return b; }
    }
    return nullptr;
}

ggml_tensor * llm_graph_context::ds_rows(ggml_tensor * x, size_t r) const {
    const auto key = std::make_pair((const ggml_tensor *) x, r);
    auto it = ds_cut.find(key);
    if (it != ds_cut.end()) { return it->second; }
    int d = GGML_MAX_DIMS - 1;
    while (d > 0 && x->ne[d] == 1) { --d; }   // the token dim: the last one that is not 1
    int64_t ne[4] = { x->ne[0], x->ne[1], x->ne[2], x->ne[3] };
    ne[d] = ds_r[r].t1 - ds_r[r].t0;
    ggml_tensor * v = ggml_view_4d(ctx0, x, ne[0], ne[1], ne[2], ne[3], x->nb[1], x->nb[2], x->nb[3], ds_r[r].t0 * x->nb[d]);
    ds_cut[key] = v;
    return v;
}

std::vector<ggml_tensor *> llm_graph_context::ds_slice(ggml_tensor * x) const {
    std::vector<ggml_tensor *> out;
    for (size_t r = 0; r < ds_r.size(); ++r) { out.push_back(ds_rows(x, r)); }
    return out;
}

std::vector<ggml_tensor *> llm_graph_context::ds_pos(ggml_tensor * inp_pos) const {
    const int64_t npe = hparams.n_pos_per_embd();
    if (npe <= 1) { return ds_slice(inp_pos); }
    const int64_t n_all = inp_pos->ne[0] / npe;
    const size_t  es    = ggml_element_size(inp_pos);
    std::vector<ggml_tensor *> out(ds_r.size());
    for (size_t r = 0; r < ds_r.size(); ++r) {
        const int64_t nr = ds_r[r].t1 - ds_r[r].t0;
        ds_skip();
        ggml_tensor * t = nullptr;
        for (int64_t k = 0; k < npe; ++k) {
            ggml_tensor * v = ggml_view_1d(ctx0, inp_pos, nr, (size_t) (k * n_all + ds_r[r].t0) * es);
            t = t ? ggml_concat(ctx0, t, v, 0) : v;
        }
        out[r] = t;
        ds_pin(ds_r[r].b);
    }
    return out;
}

std::vector<ggml_tensor *> llm_graph_context::ds_conv_chain(ggml_tensor * rows, ggml_tensor * states_all, size_t dst_off, const std::vector<ggml_tensor *> & xs,
                                                             int64_t state_cols, int64_t channels) const {
    std::vector<ggml_tensor *> out(ds_r.size());
    ds_skip();
    ggml_tensor * tail = ggml_reshape_3d(ctx0, rows, state_cols, channels, 1);   // the stored history, where the memory is
    for (size_t r = 0; r < ds_r.size(); ++r) {
        const int64_t nr = ds_r[r].t1 - ds_r[r].t0;
        ds_skip();
        ggml_tensor * in  = ggml_concat(ctx0, tail, ggml_transpose(ctx0, xs[r]), 0);
        ggml_tensor * win = ggml_cont(ctx0, ggml_view_3d(ctx0, in, state_cols, channels, 1, in->nb[1], in->nb[2], (size_t) nr * in->nb[0]));
        out[r] = in;
        ds_pin(ds_r[r].b);
        if (r + 1 == ds_r.size()) {
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, win, ggml_view_2d(ctx0, states_all, state_cols * channels, 1, states_all->nb[1], dst_off)));
            ds_skip();   // the write runs where the memory is
        } else {
            tail = win;
        }
    }
    return out;
}

ggml_tensor * llm_graph_context::ds_join(const std::vector<ggml_tensor *> & xs, int dim, ggml_backend_t b) const {
    ds_skip();
    ggml_tensor * acc = xs[0];
    for (size_t i = 1; i < xs.size(); ++i) { acc = ggml_concat(ctx0, acc, xs[i], dim); }
    ds_pin(b);
    return acc;
}

std::vector<ggml_tensor *> llm_graph_context::ds_attn_kv(llm_graph_input_attn_kv * inp, const std::vector<ggml_tensor *> & q, const std::vector<ggml_tensor *> & k,
                                                          const std::vector<ggml_tensor *> & v, const std::vector<ggml_tensor *> & sinks, float kq_scale, int il) const {
    return ds_attn_cache(inp->mctx, inp->get_k_idxs(), inp->get_v_idxs(), inp->self_attn_mask.raw, q, k, v, sinks, inp->self_k_rot[il], inp->self_v_rot[il], kq_scale, il);
}

std::vector<ggml_tensor *> llm_graph_context::ds_attn_kv(llm_graph_input_attn_kv_iswa * inp, const std::vector<ggml_tensor *> & q, const std::vector<ggml_tensor *> & k,
                                                          const std::vector<ggml_tensor *> & v, const std::vector<ggml_tensor *> & sinks, float kq_scale, int il) const {
    const bool swa = hparams.is_swa(il);
    inp->blk_used_swa = inp->blk_used_swa || (swa && inp->blk_run_swa.h >= 0);   // its blocks cut the K / V for these cells (ds_attn_cache)
    return ds_attn_cache(swa ? inp->mctx->get_swa() : inp->mctx->get_base(), swa ? inp->get_k_idxs_swa() : inp->get_k_idxs(),
                         swa ? inp->get_v_idxs_swa() : inp->get_v_idxs(), swa ? inp->self_attn_mask_swa.raw : inp->self_attn_mask.raw, q, k, v, sinks,
                         (swa ? inp->self_k_rot_swa : inp->self_k_rot)[il], (swa ? inp->self_v_rot_swa : inp->self_v_rot)[il], kq_scale, il);
}

// the relative bias of the attention ds_attn_cache builds: each range's table [bins, n_head, tokens] and the pass's distances [n_kv, tokens]; null: none
static thread_local const std::vector<ggml_tensor *> * g_ds_bias      = nullptr;
static thread_local ggml_tensor *                      g_ds_bias_idxs = nullptr;

std::vector<ggml_tensor *> llm_graph_context::ds_attn_cache(const llama_kv_cache_context * mctx_cur, ggml_tensor * k_idxs, ggml_tensor * v_idxs, ggml_tensor * kq_mask,
                                                             const std::vector<ggml_tensor *> & q, const std::vector<ggml_tensor *> & k, const std::vector<ggml_tensor *> & v,
                                                             const std::vector<ggml_tensor *> & sinks, ggml_tensor * k_rot, ggml_tensor * v_rot, float kq_scale, int il) const {
    GGML_ASSERT(cparams.flash_attn && !cparams.training);
    // 0. a rotated KV (quantized K / V): each range rotates its own rows on its own card, as build_attn does on one card; its answer rotates back in step 2.
    // The constants sit on the cache's card; the card's fast transform does not read them.
    std::vector<ggml_tensor *> q_r(q), k_r(k), v_r(v);
    for (size_t r = 0; r < ds_r.size() && (k_rot || v_rot); ++r) {
        ds_skip();
        if (k_rot) { q_r[r] = llama_mul_mat_hadamard(ctx0, q[r], k_rot); k_r[r] = llama_mul_mat_hadamard(ctx0, k[r], k_rot); }
        if (v_rot) { v_r[r] = llama_mul_mat_hadamard(ctx0, v[r], v_rot); }
        ds_pin(ds_r[r].b);
    }
    if (mctx_cur->get_k_scale(il) || mctx_cur->get_v_scale(il)) {   // a cache with K / V scales stores scaled rows, as build_attn does on one card
        for (size_t r = 0; r < ds_r.size(); ++r) { ds_skip(); build_attn_scale_kv_inputs(ctx0, mctx_cur, k_r[r], v_r[r], il); ds_pin(ds_r[r].b); }
    }
    // 1. every range's K/V into the cache (these writes run where the cache is, behind the range's projections)
    ds_skip();
    const int order = split_order_fork();
    // each card's own projections first: built behind the other range's writes, a card stood still until those rows had crossed (8.8 ms of a 107 ms layer, MiMo V2.6)
    for (size_t r = 0; r < ds_r.size() && order != 0; ++r) { for (ggml_tensor * t : { q_r[r], k_r[r], v_r[r] }) { ggml_build_forward_expand(gf, t); } }
    const auto store = [&](size_t r) {
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_r[r], ds_rows(k_idxs, r), il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_r[r], ds_rows(v_idxs, r), il));
    };
    // 2. every range's queries over the whole cache, with its rows of the mask (the cache view is read after both writes: they were issued first)
    std::vector<ggml_tensor *> out(ds_r.size());
    std::vector<ggml_backend_dev_t> rdev;
    for (const auto & rr : ds_r) { rdev.push_back(rr.dev); }
    // A sliding-window layer: the range's queries attend in blocks over the cells their window reaches, as in build_attn_iswa_impl on one card. Whole, a query reads every cell from the
    // cache's first to its own: MiMo V2.6, 12450 tokens over two cards, 39 layers with a window of 128: 8.2 s a pass. --moe split-window-blocks=0: whole, as before
    const bool win_on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("split-window-blocks"); return !e || atoi(e) != 0; });
    llama_kv_run_fork run;   // where the pass's tokens lie in the cache; h = -1: not known (a reserve)
    if (win_on && hparams.is_swa(il) && hparams.swa_type == LLAMA_SWA_TYPE_STANDARD && kq_mask->type == GGML_TYPE_F16 && kq_mask->ne[2] == 1) { run = rel_run_fork(mctx_cur, kq_mask, ubatch, cparams); }
    const int64_t b = run.h >= 0 ? llama_dsplit_att_block_fork() : 0;
    const ggml_tensor * kmem = mctx_cur->get_k(ctx0, il);
    kmem = kmem->view_src ? kmem->view_src : kmem;
    const ggml_backend_dev_t kdev = kmem->buffer ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(kmem->buffer)) : nullptr;
    // split-order=2: a cache on another card than the first range's: that range attends as soon as its own rows lie there, before the later ranges' rows (its mask hides them). It waits for
    // the other card's projections there, 8.3 ms of a 107 ms layer. Not the default: in the first pass on a new KV zone the later rows still hold the bytes of evicted experts
    // (kv_tail_pad_zero clears only the rows past the pass), and a masked NaN stays NaN: they must be zeroed first
    const bool in_turn = order == 2 && kdev != nullptr && rdev[0] != kdev;
    for (size_t r = 0; r < ds_r.size() && !in_turn; ++r) { store(r); }
    ds_skip();
    std::vector<size_t> turns = llama_dsplit_attn_order_fork(rdev, mctx_cur->get_k(ctx0, il));   // the range on the cache's own card last (see there)
    if (in_turn) { std::iota(turns.begin(), turns.end(), (size_t) 0); }
    for (size_t r : turns) {
        const int64_t nr = ds_r[r].t1 - ds_r[r].t0;
        if (in_turn) { ds_skip(); store(r); }
        ds_skip();
        ggml_tensor * kc = mctx_cur->get_k(ctx0, il);
        ggml_tensor * vc = mctx_cur->get_v(ctx0, il);
        const auto attend = [&](ggml_tensor * q_b, ggml_tensor * k_b, ggml_tensor * v_b, ggml_tensor * m_b, ggml_tensor * bias, ggml_tensor * idxs) {
            return build_attn_mha(q_b, k_b, v_b, m_b, nullptr, bias, idxs, sinks.empty() ? nullptr : sinks[r], nullptr, 0, kq_scale, il,
                                  mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
        };
        if (b > 0 && vc->nb[1] <= vc->nb[2]) {   // a range shorter than a block too: it copies and reads the cells of its window only
            const auto cells_of = [&](int64_t t0, int64_t nt) { return llama_kv_block_runs_fork(run, ds_r[r].t0 + t0, nt, kq_mask->ne[0], hparams.n_swa, llama_kv_cache::n_pad_cells); };
            llama_kv_runs_fork held = { 0, kc->ne[2], 0, 0 };   // beside the cache the blocks view it
            if (rdev[r] != kdev) {
                held = cells_of(0, nr);
                kc   = llama_kv_runs_copy_fork(ctx0, kc, held);
                vc   = llama_kv_runs_copy_fork(ctx0, vc, held);
            }
            std::vector<ggml_tensor *> outs;
            for (int64_t t0 = 0; t0 < nr; t0 += b) {
                const int64_t nt = std::min(b, nr - t0);
                const llama_kv_runs_fork c = cells_of(t0, nt), at = llama_kv_runs_in_fork(held, c);
                ggml_tensor *& m = ds_cut[{ kq_mask, ds_r.size()*(1 + t0/b) + r }];   // the block's rows and cells of the mask, cut once for all layers (behind the ranges' rows, ds_rows)
                if (!m) {
                    m = llama_kv_runs_view_fork(ctx0, ggml_view_2d(ctx0, kq_mask, kq_mask->ne[0], nt, kq_mask->nb[1], (ds_r[r].t0 + t0)*kq_mask->nb[1]), 0, c);
                    if (m->op != GGML_OP_CONCAT) { m = ggml_cont(ctx0, m); }   // the op takes a contiguous mask
                }
                ggml_tensor * q_b = ggml_view_3d(ctx0, q_r[r], q_r[r]->ne[0], q_r[r]->ne[1], nt, q_r[r]->nb[1], q_r[r]->nb[2], t0*q_r[r]->nb[2]);
                ggml_tensor * bias = nullptr, * idxs = nullptr;
                if (g_ds_bias) {   // the block's queries' tables, its cells of the distances (cut once for all layers, as the mask)
                    ggml_tensor * tb = (*g_ds_bias)[r];
                    bias = ggml_view_3d(ctx0, tb, tb->ne[0], tb->ne[1], nt, tb->nb[1], tb->nb[2], t0*tb->nb[2]);
                    ggml_tensor *& ix = ds_cut[{ g_ds_bias_idxs, ds_r.size()*(1 + t0/b) + r }];
                    if (!ix) {
                        ix = llama_kv_runs_view_fork(ctx0, ggml_view_2d(ctx0, g_ds_bias_idxs, g_ds_bias_idxs->ne[0], nt, g_ds_bias_idxs->nb[1], (ds_r[r].t0 + t0)*g_ds_bias_idxs->nb[1]), 0, c);
                        if (ix->op != GGML_OP_CONCAT) { ix = ggml_cont(ctx0, ix); }
                    }
                    idxs = ix;
                }
                outs.push_back(attend(q_b, llama_kv_runs_view_fork(ctx0, kc, 2, at), llama_kv_runs_view_fork(ctx0, vc, 2, at), m, bias, idxs));
                if (ds_r[r].t0 + t0 + nt == n_tokens) { llama_kv_block_note_fork(c.size(), kq_mask->ne[0]); }
            }
            out[r] = join_blocks(ctx0, outs);
        } else {
            out[r] = attend(q_r[r], kc, vc, ds_rows(kq_mask, r), g_ds_bias ? (*g_ds_bias)[r] : nullptr, g_ds_bias ? ds_rows(g_ds_bias_idxs, r) : nullptr);   // its rows of the mask, cut once for all layers
        }
        if (v_rot) { out[r] = llama_mul_mat_hadamard(ctx0, out[r], v_rot); }
        ds_pin(ds_r[r].b);
        if (in_turn) { ggml_build_forward_expand(gf, out[r]); }   // in the graph before the next range's rows
    }
    return out;
}

// ds_attn_kv with a relative bias (Inkling 2): each range's queries with their own tables
std::vector<ggml_tensor *> llama_ds_attn_rel_fork(const llm_graph_context & g, llm_graph_input_mem_hybrid_iswa_rel * inp, const std::vector<ggml_tensor *> & q,
        const std::vector<ggml_tensor *> & k, const std::vector<ggml_tensor *> & v, const std::vector<ggml_tensor *> & tables, const std::vector<ggml_tensor *> & sinks,
        float kq_scale, int il) {
    g_ds_bias      = &tables;
    g_ds_bias_idxs = g.hparams.is_swa(il) ? inp->self_rel_pos_swa : inp->self_rel_pos;
    auto out = g.ds_attn_kv(inp->get_attn(), q, k, v, sinks, kq_scale, il);
    g_ds_bias      = nullptr;
    g_ds_bias_idxs = nullptr;
    return out;
}
