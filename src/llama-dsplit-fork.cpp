// Fork: dense split of a prompt pass over several GPUs.
//
// Problem. In the multi-GPU prompt split the routed experts of a layer are shared out by id range (every card uploads and computes its own range), but the
// dense part of the layer (hyper-connection mixing, norms, attention or the recurrent KDA block, router, shared expert) runs on the one card that holds the
// layer: on GLM-5.3-Flash at 8k tokens that is 150-165 ms of a 255-285 ms layer, and the other card waits for it (nsys, lanes chart: the x4 card idle 59% of
// the layer). Dense work is per token, so it splits by TOKENS: every card computes the dense part of its own token range of every layer, at the same time.
//
// What that needs:
//   weights  every card needs the dense weights of every layer. They are copied here ONCE at load (GLM-5.3-Flash: 184 MB per layer, 6.8 GB onto the x4
//            card, 1.5 GB onto the x16 card) and never sent again; the routed experts are not copied (they stay shared by id range).
//   ranges   the graph builder cuts the pass into token ranges, one per card (llama_model_glm5_next::graph, --moe dense-split-share), and keeps every range's
//            residual stream on its card for the whole pass. Per layer only what really depends on other tokens crosses: the recurrent state and the conv
//            window of the KDA layers (4.2 MB + 295 KB, range after range), the hidden states that the expert chains of the other cards need, the partial
//            sums that come back, and (first version) the attention layers, which run on the layer's own card for all tokens.
//
// Memory: the copies come out of the expert cache pool of the receiving card (the pool is sized from the memory that is free after the model is loaded).

#include "llama-cardstat-fork.h"
#include "llama-liveopt-fork.h"
#include <deque>
#include "llama-dsplit-fork.h"
int64_t llama_split_step_fork();   // llama-context.cpp (no header edit): the tokens a card's share moves in
#include "llama-kvpad-fork.h"   // llama_kv_block_size_fork
#include "llama-fork.h"   // fork API
#include "ggml-backend-fork.h"   // fork API
#include "llama-backend-fork.h"   // llama_fork_proc_dev
#include "ggml-fork.h"   // fork API
#include "llama-splitplan-fork.h"
#include "llama-pipe-fork.h"   // llama_pipe_pass_us
#include "llama-passcalc-fork.h"    // what a pass takes, calculated from its inputs
#include "llama-passprice-fork.h"   // the one price of a prompt pass, by the way it runs
#include "llama-passplan-fork.h"   // ppx_att_kind: the attention kinds of the shared pass planner
#include "llama-dsv41-prune-fork.h"   // the one-card pass of a pruning model
#include "llama-gpu-probe-fork.h"
#include "llama-moecache-fork.h"
#include "llama-moestate-fork.h"
#include "llama-lockrank-fork.h"
#include "llama-estimate-fork.h"   // dsplit_hw_due
#include "llama-kvtier-fork.h"     // kvx_att_pts (--moe kv-keep-experts)
#include "llama-attshape-fork.h"   // att_shapes: one attention probe per distinct shape of the layers
#include "llama-sparsegate-fork.h"  // the sparse attention gate from the probe and the measured lists

#include "llama-arch.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama.h"

#include <chrono>
#include <algorithm>
#include <numeric>
#include <climits>
#include <fstream>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "llama-rls-fork.h"   // the learned planner's estimator (one RLS per path)
extern "C" int ggml_backend_vram_guard_mode_fork(void);   // ggml-backend.cpp: >0 once the pool owns the cards
LLAMA_API void llama_model_wait_loaded_fork(const struct llama_model * m);

void llama_moe_stats_log_fork(const char * kind, const char * text);   // llama-moestate-fork.cpp: --moe stats

// a card of the dense split: a GPU that computes at least a quarter of the fastest one (Radeon 780M next to an RTX 4060: 1/11, attention 18x slower, a forced split took a 12k
// prompt from 2446 to 169 prompt t/s). Without a probe every GPU counts.
static bool dsplit_card(const llama_model & model, ggml_backend_dev_t d) {
    if (!ggml_backend_dev_is_gpu(d)) { return false; }
    double top = 0.0;
    for (const auto & c : model.devices) { if (const auto * r = llama_gpu_probe_find_fork(c.dev)) { top = std::max(top, r->compute); } }
    const auto * r = llama_gpu_probe_find_fork(d);
    // suspect: a quarter comes from one laptop (its second GPU had 1/11). A card of 1/5 can still save time where the uploads decide, one of 1/3 can cost time behind a slow
    // link. The price of the cut with that card (llama_dsplit_prices_fork) should decide.
    return !r || r->compute >= 0.25 * top;
}

int llama_moe_cache_split_mode_fork();   // llama-moecache-fork.cpp: --moe moe-split, 1 home, 0 expert, -1 unset (the expert card, as staged)
bool llama_moe_cache_home_holds_all_fork();   // llama-moecache-fork.cpp: every card holds every expert of its own layers (the last prompt call's count)

namespace {

// --moe mirror-pool (default on with the compute alias): one card's copies live at the start of its expert pool buffer, in the blocks a prompt pass that
// splits borrows anyway (llama_moe_cache_alias_fork lends them, the graph is placed behind them). Decode never reads a copy (a layer's dense part runs on
// the card that holds the layer), so in decode those blocks hold experts again, and the next pass that splits copies the weights back in (cross-card,
// card to card): MiMo-V2.6-Flash keeps ~9 GB of copies, which a load-time buffer took from the expert cache for the whole session.
struct dsplit_copies {
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> pairs;   // original, copy
    std::vector<size_t> off;       // byte offset of each copy in the region
    size_t              bytes  = 0;
    ggml_context *      ctx    = nullptr;
    bool                placed = false;   // the copies have memory: the pool region, or a buffer of their own
    bool                pooled = false;   // in the pool region: they hold the weights only from an upload until a graph that does not split reuses it
    bool                valid  = false;
};
struct dsplit_set {
    std::vector<std::pair<ggml_context *, ggml_backend_buffer_t>> bufs;
    std::map<ggml_backend_dev_t, std::unordered_map<const ggml_tensor *, ggml_tensor *>> mirror;
    std::map<ggml_backend_dev_t, dsplit_copies> copies;
    bool resident = false;   // every weight is in VRAM, or the micro-batch pipeline runs the layer split (llama_dsplit_resident_fork): no dense split at all (no split graph reserved, no per-pass decision)
    bool failed = false;   // the copies could not be made at load: the dense split stays off
    // cards whose copies got no memory (a small card, a long context): they take no token range, the other cards still split (one such card
    // used to turn the split off for all of them)
    std::set<ggml_backend_dev_t> bad;
};

bool dsplit_pool_mode() {
    const char * e = llama_moe_get_opt("mirror-pool");
    const char * a = llama_moe_get_opt("alias");
    const char * p = llama_moe_get_opt("pool");
    return !(e && atoi(e) == 0) && !(a && atoi(a) == 0) && !(p && atoi(p) == 0);
}

// the model's precision rules are keyed by the weight tensor: a copy takes the rule of its original
void dsplit_copy_prec(llama_model & model, const ggml_tensor * src, ggml_tensor * dst) {
    // (llama_prec_policy: "this weight cannot take 4-bit activations"). Without it the copies of such weights ran with 4-bit activations on the other card
    // (Qwen3.8-Flash-Next, the linear-attention weights: perplexity 4360 where one card gives 1.125, with copies that were byte for byte right).
    auto p1 = model.prec_policy.prec_src1.find(src);
    if (p1 != model.prec_policy.prec_src1.end()) { const ggml_prec v = p1->second; model.prec_policy.prec_src1[dst] = v; }
    auto pa = model.prec_policy.prec_acc.find(src);
    if (pa != model.prec_policy.prec_acc.end()) { const ggml_prec v = pa->second; model.prec_policy.prec_acc[dst] = v; }
}

std::mutex                                 g_mu;
std::map<const llama_model *, dsplit_set>  g_sets;
std::atomic<int>                           g_resident_n{0};   // the micro-batch pipeline has the passes (llama_dsplit_resident_fork): said in the prefill line

// --moe dense-split=auto|1|0|one. Default auto (the prompt features are on by default, as every release before): on two or more GPUs the dense
// weights are copied to every card once at load (out of the expert pool) and the planner / measured choice picks one card or the split per prompt size.
// dense-split=0 turns it off (no copies, no pool cost, the expert split alone).
const char * dsplit_opt() {
    // --fork off: no copies (bug-log 52). Its per-call hooks are skipped (fork_resident), so the copies laid out at load were never placed nor left out
    if (const char * fo = llama_moe_get_opt("fork-off"); fo && atoi(fo) != 0) { return "0"; }
    const char * e = llama_moe_get_opt("dense-split");
    return e ? e : "auto";
}

bool dsplit_opt_on() {
    const char * e = dsplit_opt();
    return atoi(e) != 0 || strcmp(e, "auto") == 0 || strcmp(e, "one") == 0;
}

// --moe dense-split=one (tests): the copies are made, every prompt pass runs on one card (with --moe one-range=1: as one token range on the fastest card)
bool dsplit_opt_one() {
    return strcmp(dsplit_opt(), "one") == 0;
}

bool dsplit_opt_auto() {
    return strcmp(dsplit_opt(), "auto") == 0;
}

}  // namespace

// the bytes dev's pool holds for its copies while a prompt pass splits (the pool of a dense model is sized with them)
size_t llama_dsplit_copy_bytes_fork(const llama_model & model, ggml_backend_dev_t dev) {
    std::lock_guard<std::mutex> lk(g_mu);
    const auto it = g_sets.find(&model);
    if (it == g_sets.end() || it->second.resident) { return 0; }
    const auto c = it->second.copies.find(dev);
    return c == it->second.copies.end() ? 0 : c->second.bytes;
}

void llama_dsplit_mirror_build_fork(llama_model & model) {
    uint32_t llm_arch_caps_fork(llm_arch arch);   // llama-arch.cpp: what the model's graph file has code for (1 token ranges, 2 layer by layer)
    uint32_t caps = llm_arch_caps_fork(model.arch);
    if (model.arch == LLM_ARCH_GEMMA4 && !llama_dsplit_gemma4_ranges_fork(model.hparams.n_expert, model.hparams.n_embd_per_layer, model.hparams.n_layer_kv_from_start, model.hparams.n_layer())) {
        caps &= ~1u;   // the graph file has ranges, not for this model of the family
    }
    size_t n_cards = 0;
    for (const auto & d : model.devices) { n_cards += ggml_backend_dev_is_gpu(d.dev); }
    if (n_cards >= 2 && !(caps & 1)) {
        LLAMA_LOG_WARN("%s: WARNING: the two-card split is not implemented for %s (src/models): it needs token ranges in the model's graph file. Prompts run in stock mode, "
                       "layer by layer over the cards\n", __func__, llm_arch_name(model.arch));
    }
    if (n_cards >= 1 && model.hparams.n_expert > 0 && !(caps & 2)) {
        LLAMA_LOG_WARN("%s: WARNING: the layer-by-layer prompt (each expert uploaded once) is not implemented for %s (src/models). Prompts run in stock mode, in passes\n",
                       __func__, llm_arch_name(model.arch));
    }
    // no entry in g_sets without ranges: the planner only manages a model it can split. An entry for every model made it plan, time and report a split for
    // NemoChonk whose graph had no ranges ("dense-split", 0 cards in the range, CUDA1 idle 9.5 of 16 s)
    if (!dsplit_opt_on() || !(caps & 1)) {
        return;
    }
    std::vector<ggml_backend_dev_t> gpus;
    for (const auto & d : model.devices) {
        if (dsplit_card(model, d.dev)) { gpus.push_back(d.dev); }
    }
    if (gpus.size() < 2) {
        size_t n_gpu = 0;
        std::string rates;
        for (const auto & d : model.devices) {
            if (!ggml_backend_dev_is_gpu(d.dev)) { continue; }
            n_gpu++;
            const auto * r = llama_gpu_probe_find_fork(d.dev);
            rates += format(" %s %.1f", ggml_backend_dev_name(d.dev), r ? r->compute : -1.0);
        }
        // two GPUs and one left out by its probe (under 1/4 of the fastest): said, a contended probe silently cost Ergo its split (ergo2g e2g-def p1u)
        if (strcmp(dsplit_opt(), "auto") != 0 || n_gpu >= 2) {   // set by the user, or two GPUs
            LLAMA_LOG_WARN("%s: dense split needs two GPUs, %zu of %zu qualify (probe compute:%s): off\n", __func__, gpus.size(), n_gpu, rates.c_str());
        }
        return;
    }
    const int n_layer = (int) model.hparams.n_layer();
    dsplit_set S;
    for (ggml_backend_dev_t D : gpus) {
        std::vector<ggml_tensor *> src;
        size_t bytes = 0;
        int n_nobuf = 0, n_host = 0, n_same = 0, n_weak = 0;
        for (const auto & nt : model.tensors_by_name) {
            const std::string & name = nt.first;
            ggml_tensor * t = nt.second;
            int il = -1;
            if (sscanf(name.c_str(), "blk.%d.", &il) != 1 || il < 0 || il >= n_layer) { continue; }   // trunk layers only (no MTP head)
            if (name.find("_exps") != std::string::npos) { continue; }                               // routed experts stay shared by id range
            if (t == nullptr || t->buffer == nullptr) { n_nobuf++; continue; }
            ggml_backend_dev_t td = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
            if (td == nullptr || !ggml_backend_dev_is_gpu(td)) { n_host++; continue; }
            if (td == D) { n_same++; continue; }
            if (!dsplit_card(model, td)) { n_weak++; continue; }
            src.push_back(t);
            bytes += ggml_nbytes(t);
        }
        if (src.empty() && n_host > 0 && n_same == 0 && n_weak == 0) {
            // every dense weight spilled to RAM (dense + KV did not fit the cards): nothing to copy, each card's share of a pass uploads the layer's dense from
            // RAM as one card alone does (no mirror: llama_dsplit_mirror_fork hands out the RAM tensor). The split then halves the compute and doubles the links.
            dsplit_copies c;
            c.placed = true; c.valid = true;
            S.mirror[D];   // the card takes part, with no copies
            S.copies[D] = std::move(c);
            LLAMA_LOG_WARN("%s: dense split: %s takes part with the dense in RAM (%d tensors spilled, nothing copied: each pass uploads its layer's dense)\n",
                           __func__, ggml_backend_dev_name(D), n_host);
            continue;
        }
        if (src.empty()) {   // say why (Ergo: no copies and no line, the prefill said only "dense split not set up")
            LLAMA_LOG_WARN("%s: dense split: nothing to copy to %s: dense tensors without a buffer %d, in host memory %d, already on it %d, on a card too slow %d\n",
                           __func__, ggml_backend_dev_name(D), n_nobuf, n_host, n_same, n_weak);
            continue;
        }
        ggml_init_params ip = { ggml_tensor_overhead() * (src.size() + 8), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        std::vector<ggml_tensor *> dst;
        dst.reserve(src.size());
        for (ggml_tensor * t : src) {
            ggml_tensor * m = ggml_dup_tensor(ctx, t);
            ggml_set_name(m, t->name);
            dst.push_back(m);
        }
        if (dsplit_pool_mode()) {
            // the copies wait for this card's expert pool (llama_dsplit_mirror_place_fork): only their places are laid out here, nothing is allocated
            dsplit_copies c;
            c.ctx = ctx;
            ggml_backend_buffer_type_t bt = ggml_backend_dev_buffer_type(D);
            size_t cur = 0;
            for (size_t i = 0; i < src.size(); ++i) {
                cur = GGML_PAD(cur, 256);
                c.pairs.push_back({ src[i], dst[i] });
                c.off.push_back(cur);
                cur += ggml_backend_buft_get_alloc_size(bt, dst[i]);
                S.mirror[D][src[i]] = dst[i];
                dsplit_copy_prec(model, src[i], dst[i]);
            }
            c.bytes = GGML_PAD(cur, (size_t) 2 << 20);
            LLAMA_LOG_WARN("%s: dense split: %zu dense tensors (%.1f MiB) for %s, held in its expert pool only while a prompt pass splits\n", __func__, src.size(),
                    c.bytes / 1048576.0, ggml_backend_dev_name(D));
            llama_moe_decision_fork("stage", "dense-split copy lists built for one card", "");
            S.copies[D] = std::move(c);
            continue;
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(D));
        if (buf == nullptr) {
            LLAMA_LOG_WARN("%s: no room for %.1f MiB of dense weights on %s: dense split off\n", __func__, bytes / 1048576.0, ggml_backend_dev_name(D));
            ggml_free(ctx);
            for (auto & b : S.bufs) { ggml_backend_buffer_free(b.second); ggml_free(b.first); }
            return;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        llama_model_wait_loaded_fork(&model);   // fork: LLAMA_ASYNC_LOAD: the copies read the weights now
        const int64_t t0 = ggml_time_us();
        for (size_t i = 0; i < src.size(); ++i) {
            ggml_backend_tensor_copy(src[i], dst[i]);
            S.mirror[D][src[i]] = dst[i];
            dsplit_copy_prec(model, src[i], dst[i]);
        }
        S.bufs.push_back({ ctx, buf });
        LLAMA_LOG_INFO("%s: dense split: %zu dense tensors (%.1f MiB) copied to %s in %.2f s\n", __func__, src.size(), bytes / 1048576.0,
                ggml_backend_dev_name(D), (ggml_time_us() - t0) / 1e6);
    }
    // a copy's quant scales: upstream keys them by the weight (llama_weight_scales), so a copy gets its own entries, the scale's copy on the same card when the
    // scale was copied too (a ".scale" tensor of the layer), else the scale itself. Set before any graph reads the map.
    for (auto & dm : S.mirror) {
        for (const auto & pr : dm.second) {
            for (auto * mp : { &model.w_scales.scale, &model.w_scales.input_scale }) {
                const auto it = mp->find(pr.first);
                if (it == mp->end()) { continue; }
                const auto sc = dm.second.find(it->second);
                ggml_tensor * s = sc != dm.second.end() ? sc->second : it->second;
                (*mp)[pr.second] = s;
            }
        }
    }
    // a copy of a weight that reads a rotated input (prism.hadamard) needs its own entry, with the rotation and signs of its card: without one the graph multiplies the
    // plain input, a wrong answer and no error (Bonsai 27B). A card that holds a layer has them; else the original's, over the link
    if (!model.hdmd.rot.empty()) {
        const auto on = [](const ggml_tensor * t, ggml_backend_dev_t d) { return t && t->buffer && ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer)) == d; };
        const llama_hadamard_rotations rot = model.hdmd.rot;
        for (auto & dm : S.mirror) {
            for (const auto & pr : dm.second) {
                const auto it = rot.find(pr.first);
                if (it == rot.end()) { continue; }
                llama_hadamard_transform t = it->second;
                for (const auto & e : rot) {
                    if (on(e.second.rot, dm.first) && e.second.rot->ne[0] == t.rot->ne[0]) { t.rot = e.second.rot; }
                    if (t.signs && on(e.second.signs, dm.first) && e.second.signs->ne[0] == t.signs->ne[0]) { t.signs = e.second.signs; }
                }
                model.hdmd.rot[pr.second] = t;
            }
        }
    }
    std::lock_guard<std::mutex> lk(g_mu);
    g_sets[&model] = std::move(S);
}

namespace {
int dsplit_n_gpus(const llama_model & model) {
    int n = 0;
    for (const auto & d : model.devices) { n += dsplit_card(model, d.dev); }
    return n;
}

// The probed upload rate of a card, read ONCE: cards are not hot-swapped, so the rate (and with it the card order, the expert card, the planner's and the
// balance's hand-off costs) is fixed by the first valid probe and never re-derived per decision, plan or pass. Own mutex: callers hold g_mu or g_plan_mu.
std::mutex                                  g_link_mu;
std::map<ggml_backend_dev_t, double>        g_link_rate;
void dsplit_link_forget() { std::lock_guard<std::mutex> lk(g_link_mu); g_link_rate.clear(); }   // a changed card or link: the next ask reads the rates again
double dsplit_link_once(ggml_backend_dev_t d) {
    auto & mu = g_link_mu; auto & rate = g_link_rate;
    std::lock_guard<std::mutex> lk(mu);
    auto it = rate.find(d);
    if (it != rate.end()) { return it->second; }
    const double g = llama_moe_cache_link_gbs_fork(d);
    if (g > 0.0) { rate[d] = g; }   // before the probe the rate is 0: not stored, asked again
    return g;
}

// The cards of a split pass (any number of cards, any links and compute): every GPU whose copies have memory, in range order, the slowest link
// first and the expert card last. The expert card computes the experts of every layer while the helpers hold none (the dense split alone); it is the card
// with the fastest compute, then the fastest link, since every pass uploads the experts it does not hold (on a tie: the card the one-card passes run on). Nothing here is about two
// cards: three cards on x16, x8 and x4 links get three ranges, the x16 card computes the experts, and the live balance gives each card the tokens that make
// them take equally long (llama-splitplan-fork.h, dsb_target). Under g_mu.
std::vector<ggml_backend_dev_t> g_cards;
std::vector<ggml_backend_dev_t> g_card_order;   // every GPU in range order, fixed at the first update: a measured rate that wobbles must not reorder the cards
void dsplit_cards_update(const llama_model & model, const dsplit_set & S) {
    if (g_card_order.empty()) {
        std::vector<std::pair<double, ggml_backend_dev_t>> v;
        for (const auto & d : model.devices) {
            if (!dsplit_card(model, d.dev)) { continue; }
            bool seen = false;
            for (const auto & p : v) { seen = seen || p.second == d.dev; }
            if (!seen) { v.push_back({ dsplit_link_once(d.dev), d.dev }); }
        }
        if (v.size() < 2) { g_cards.clear(); return; }
        double top = 0.0;
        for (const auto & p : v) { top = std::max(top, p.first); }
        if (top <= 0.0) { g_cards.clear(); return; }   // no link rates yet (before the probe): no split
        // rates within 10% of each other count as the same link (two x16 cards measure 25.8 and 26.0 GB/s): their order is the model's. Classes from the
        // fastest down, a new class where a rate is under 90% of its class's first; then the slowest class first (a strict order for the sort).
        std::vector<double> desc;
        for (const auto & p : v) { desc.push_back(p.first); }
        std::sort(desc.begin(), desc.end(), std::greater<double>());
        // suspect: 10 % is the spread of two equal links on one board. Where equal links measure further apart, the order of the cards changes from start to start. It should
        // be the spread of the probe's own repeats.
        auto cls = [&](double r) { int c = 0; double head = desc[0]; for (double d : desc) { if (d < 0.9 * head) { ++c; head = d; } if (d == r) { break; } } return c; };
        std::stable_sort(v.begin(), v.end(), [&](const auto & a, const auto & b) { return cls(a.first) > cls(b.first); });
        // the expert card: the fastest compute first (a shared-memory GPU's "link" is a memcpy, it says nothing about what the card can compute: Radeon 780M 29 GB/s
        // against an RTX 4060's 13, at 1/11 of its compute); cards within 30% of the best count as equal, so two like cards on x16 and x4 still go by link. Among
        // those the fastest link, and within 10% of that the card the one-card passes run on. No probe (compute 0): every card is a candidate, the link decides.
        auto comp = [](ggml_backend_dev_t d) { const auto * r = llama_gpu_probe_find_fork(d); return r ? llama_gpu_probe_rate_fork(*r) : 0.0; };   // the sustained rate (a cold short batch read like cards 0.69:1)
        double ctop = 0.0;
        for (const auto & p : v) { ctop = std::max(ctop, comp(p.second)); }
        double ltop = 0.0;
        // suspect: two cards at 1 : 0.71 count as equal, at 1 : 0.69 not: a power limit can move the experts to the card with the slow link. The expert card should be the one
        // whose cut has the lowest price: price both.
        for (const auto & p : v) { if (comp(p.second) >= 0.7 * ctop) { ltop = std::max(ltop, p.first); } }
        const ggml_backend_dev_t off = model.dev_offload < model.devices.size() ? model.devices[model.dev_offload].dev : nullptr;
        size_t xi = v.size() - 1;
        for (size_t i = 0; i < v.size(); ++i) { if (comp(v[i].second) >= 0.7 * ctop && v[i].first >= 0.9 * ltop) { xi = i; } }
        for (size_t i = 0; i < v.size(); ++i) { if (v[i].second == off && comp(off) >= 0.7 * ctop && v[i].first >= 0.9 * ltop) { xi = i; } }
        std::rotate(v.begin() + xi, v.begin() + xi + 1, v.end());   // the expert card to the end, the others keep their order
        for (const auto & p : v) { g_card_order.push_back(p.second); }
        std::string txt;
        for (const auto & p : v) { txt += format(" %s %.1f GB/s", ggml_backend_dev_name(p.second), p.first); }
        LLAMA_LOG_WARN("dense split: cards in range order:%s (the last computes the experts)\n", txt.c_str());
    }
    g_cards.clear();
    for (ggml_backend_dev_t d : g_card_order) { if (!S.bad.count(d)) { g_cards.push_back(d); } }
    if (g_cards.size() < 2 || S.bad.count(g_card_order.back())) { g_cards.clear(); }   // fewer than two cards with copies, or the expert card has none: no split
}
}  // namespace

// the cards of a split pass, the expert card last (empty: no split; see g_cards). For the graph builders, which have no model at hand.
void llama_dsplit_cards_fork(std::vector<ggml_backend_dev_t> & out) {
    std::lock_guard<std::mutex> lk(g_mu);
    out = g_cards;
}

// The order in which a graph builder issues its ranges' attention over one layer's KV cache: the ranges on other cards first, the range on the cache's own card
// last. A range on another card reads the cache through a copy, and the scheduler queues that copy on the CACHE's card stream, behind whatever that card has
// queued by then. Issued in token order, the copy for the x16 card stood behind the x4 card's own attention whenever the layer's cache was on the x4 card, so
// the two attentions ran one after the other: Qwen3.8-Flash-Next 60k prompt, x16 + x4, the x16 card idle 397 ms in front of its 285 ms attention
// split, behind the x4's 182 ms one. Issued first, the copy leaves right behind the K/V writes and both cards attend at the same time. Any order is correct: the
// writes of every range come first, and the ranges' attentions do not read each other. range_devs: each range's card, in token order; cache: a view of the
// layer's cache (its K).
std::vector<size_t> llama_dsplit_attn_order_fork(const std::vector<ggml_backend_dev_t> & range_devs, const ggml_tensor * cache) {
    const ggml_tensor * base = cache && cache->view_src ? cache->view_src : cache;
    const ggml_backend_dev_t cd = base && base->buffer ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(base->buffer)) : nullptr;
    std::vector<size_t> order;
    for (size_t r = 0; r < range_devs.size(); ++r) { if (range_devs[r] != cd) { order.push_back(r); } }
    for (size_t r = 0; r < range_devs.size(); ++r) { if (range_devs[r] == cd) { order.push_back(r); } }
    return order;
}

void llama_dsplit_mirror_free_fork(const llama_model & model) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_sets.find(&model);
    if (it == g_sets.end()) { return; }
    for (auto & b : it->second.bufs) {
        ggml_backend_buffer_free(b.second);
        ggml_free(b.first);
    }
    for (auto & kv : it->second.copies) {
        if (kv.second.ctx) { ggml_free(kv.second.ctx); }   // the pooled copies' headers (a buffer of their own took its context into bufs)
    }
    g_sets.erase(it);
}

namespace {
// What filling the mirror copies costs before the next split pass (us). The copies live in lent cache blocks (mirror-pool), decode reuses those blocks for
// experts, so EVERY request that splits starts with this copy. Measured: GLM 3-bit 1k-token prompt 419 prompt t/s split against 512 on one card, MiMo 538
// against 691 (a difference of 0.44 s and 0.40 s, 2.3-2.7 GB at ~6.6 GB/s over the x4 link).
// llama_context::moe_mirror_fill issues the copies of every card before it waits (before, one card after the other with a wait after each:
// Qwen3.8-Flash-Next 13.7k, 2078 MiB on the x4 card in 365 ms, then 1878 MiB on the x16 in 325 ms; GLM-5.3-Flash 4523 MiB in 848 ms, then 4000 MiB in 750 ms).
// A copy crosses the source card's link out and the receiving card's link in, and a link carries both directions at once, so the fill takes as long as the
// busiest link in its busier direction: max over the cards of max(bytes in, bytes out) / its upload rate (with two cards on x16 + x4: the x4 card's larger
// direction alone, not both cards' sum).

static std::atomic<double> g_mirror_fill_us { 0.0 };
static void dsplit_update_fill(const dsplit_set & S) {
    std::map<ggml_backend_dev_t, double> in, out;
    for (const auto & kv : S.copies) {
        if (!kv.second.pooled || kv.second.valid) { continue; }
        for (const auto & pr : kv.second.pairs) {
            const double nb = (double) ggml_nbytes(pr.first);
            in[kv.first] += nb;
            ggml_backend_dev_t ds = pr.first->buffer ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(pr.first->buffer)) : nullptr;
            if (ds) { out[ds] += nb; }
        }
    }
    double t = 0.0;
    auto busy = [&](ggml_backend_dev_t d, double b) {
        const double g = dsplit_link_once(d);
        if (g > 0.0) { t = std::max(t, b / (g * 1e3)); }
    };
    for (const auto & kv : in)  { busy(kv.first, std::max(kv.second, out.count(kv.first) ? out[kv.first] : 0.0)); }
    for (const auto & kv : out) { if (!in.count(kv.first)) { busy(kv.first, kv.second); } }
    g_mirror_fill_us.store(t);
}

// the copies can be used: made, and every card's placed or left out (mirror-pool places them at the first decode)
bool dsplit_copies_ready(const dsplit_set & S) {
    if (S.mirror.empty() || S.failed || S.resident) { return false; }
    for (const auto & kv : S.copies) {
        if (!kv.second.placed && !S.bad.count(kv.first)) { return false; }
    }
    return true;
}
}  // namespace

// The micro-batch pipeline on the cache path (llama_context, at the expert cache's start): each layer computes where it sits and the cards overlap the passes, so no
// pass splits by tokens. Reserved for the split, the graphs took the dense split's layout, whose many card crossings a layer the pipeline copies four times and
// never frees: Qwen3.6 two cards, 8192 tokens, CUDA0 graph 57097 MiB against 2612 for 16384 without the pipeline, passes cut to 3072 and the first request's KV
// put at q4_0 (fd-12k-pipe). Off again when the pipeline is dropped (a reserve that does not fit).
void llama_dsplit_resident_fork(const llama_model & model, bool on) {
    std::lock_guard<std::mutex> lk(g_mu);
    const auto it = g_sets.find(&model);
    if (it != g_sets.end()) { it->second.resident = on; g_resident_n.store(on ? 1 : 0); }
}

bool llama_dsplit_ready_fork(const llama_model & model) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_sets.find(&model);
    return it != g_sets.end() && dsplit_copies_ready(it->second);
}

size_t llama_moe_cache_split_room_fork(ggml_backend_dev_t dev);   // src/llama-moecache-fork.cpp (no header edit)
size_t llama_moe_cache_draft_area_fork(ggml_backend_dev_t dev, size_t need, ggml_backend_buffer_t * buf);
void llama_dsplit_mirror_place_fork(const llama_model & model, const std::vector<llama_moe_alias_buf_fork> & pools) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_sets.find(&model);
    if (it == g_sets.end()) {
        return;
    }
    dsplit_set & S = it->second;
    if (S.resident) { return; }   // the pipeline has the passes: no copies
    for (auto & kv : S.copies) {
        dsplit_copies & c = kv.second;
        if (c.placed) {
            continue;
        }
        const llama_moe_alias_buf_fork * pb = nullptr;
        for (const auto & p : pools) {
            if (p.dev == kv.first) { pb = &p; }
        }
        // the graph, its scratch and the KV of a split pass go behind the copies (split_copies_fit_fork)
        // (--moe staging=0: of what it lends beside a stream pass's ring of whole layers, llama_moe_cache_split_room_fork)
        // a dense model has no experts to leave room for: one pass with its KV behind the copies is enough (Qwen3.8 27B, 7 GiB of copies in a 12 GiB pool: never split)
        size_t llama_moe_cache_dense_pass_fork(ggml_backend_dev_t dev);   // llama-moecache-fork.cpp
        const size_t room_b = pb ? std::min(pb->capacity, llama_moe_cache_split_room_fork(kv.first)) : 0;
        const size_t pass_b = llama_moe_cache_dense_pass_fork(kv.first);
        if (pb != nullptr) {
            LLAMA_LOG_WARN("%s: dense split: %s: copies %.1f MiB, room %.1f MiB, the largest pass with its KV %.1f MiB\n", __func__, ggml_backend_dev_name(kv.first),
                    c.bytes / 1048576.0, room_b / 1048576.0, pass_b / 1048576.0);
        }
        if (pb != nullptr && split_copies_fit_fork(c.bytes, room_b, model.hparams.n_expert == 0, pass_b, pools.size())) {
            // behind the draft's area: its weights are there already (llama_dsplit_mirror_shift_fork moves the copies when the area changes)
            uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(pb->buf) + llama_moe_cache_draft_area_fork(kv.first, 0, nullptr);
            for (size_t i = 0; i < c.pairs.size(); ++i) {
                ggml_tensor * t = c.pairs[i].second;
                t->buffer = pb->buf;
                t->data   = base + c.off[i];
            }
            c.placed = true;
            c.pooled = true;
            c.valid  = false;
            dsplit_update_fill(S);
            llama_moe_cache_alias_mirror_fork(kv.first, c.bytes);   // the pass planner keeps room for them
            LLAMA_LOG_WARN("%s: dense split: the %.1f MiB of copies for %s sit at the start of its expert pool (%.1f GiB lendable): filled when a prompt pass "
                    "splits, expert blocks again in decode\n", __func__, c.bytes / 1048576.0, ggml_backend_dev_name(kv.first), pb->capacity / 1073741824.0);
            continue;
        }
        // no pool on this card, or no room for them in it: a buffer of their own, filled now (the behaviour before mirror-pool)
        // a card without room to spare (small card, long context): the copies would eat what the graph buffers need later (measured: Qwen3.6 on a simulated 8 GB
        // card, 1.5 GiB of copies, the next graph allocation failed and decode ran at 0.6x of stock). The split is a prefill gain only: leave them out.
        size_t mem_free = 0, mem_total = 0;
        ggml_backend_dev_memory(kv.first, &mem_free, &mem_total);
        if (ggml_backend_vram_guard_mode_fork() > 0) {   // fork: the pool owns the cards (no VRAM outside it): no buffer of their own. Inkling 2 Mini on two cards at
            // 8 GB limits (rc3c rows 43218/43219): 616 MiB of copies for CUDA1 outside the pool ("no expert pool on the card"), the guard's error, then the run died
            LLAMA_LOG_WARN("%s: %.1f MiB of dense weights for %s: %s, and the pool owns the cards: %s takes no token range, the other cards split\n", __func__,
                    c.bytes / 1048576.0, ggml_backend_dev_name(kv.first), pb ? "no room for the largest pass behind them in its pool" : "no expert pool on the card", ggml_backend_dev_name(kv.first));
            S.bad.insert(kv.first);
            continue;
        }
        if (mem_free < 2 * c.bytes + ((size_t) 1 << 30)) {
            LLAMA_LOG_WARN("%s: no room to spare for %.1f MiB of dense weights on %s (%.1f MiB free): %s takes no token range, the other cards split\n", __func__,
                    c.bytes / 1048576.0, ggml_backend_dev_name(kv.first), mem_free / 1048576.0, ggml_backend_dev_name(kv.first));
            S.bad.insert(kv.first);
            continue;
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(c.ctx, ggml_backend_dev_buffer_type(kv.first));
        if (buf == nullptr) {
            LLAMA_LOG_WARN("%s: no room for %.1f MiB of dense weights on %s: it takes no token range, the other cards split\n", __func__, c.bytes / 1048576.0,
                    ggml_backend_dev_name(kv.first));
            S.bad.insert(kv.first);
            continue;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto & pr : c.pairs) {
            ggml_backend_tensor_copy(pr.first, pr.second);
        }
        S.bufs.push_back({ c.ctx, buf });
        c.ctx    = nullptr;
        c.placed = true;
        c.pooled = false;
        c.valid  = true;
        LLAMA_LOG_WARN("%s: dense split: %.1f MiB of copies for %s in a buffer of their own (%s)\n", __func__, c.bytes / 1048576.0, ggml_backend_dev_name(kv.first),
                pb ? "no room for the largest pass behind them in the pool" : "no expert pool on the card");
    }
    // A split needs two cards with copies, the expert card among them (g_cards). Without that no pass ever splits, but the pass planner went on keeping room for
    // the copies placed in the other cards' pools: Qwen3.8 on 2 x 8 GiB with --moe staging=0, CUDA1's copies refused, CUDA0 kept 1878 MiB for its own, room for
    // the graph 1978 MiB instead of 3815, prompt passes of 2816 tokens (884.8 against 1331.4 prompt t/s staged). The room goes back.
    if (dsplit_copies_ready(S)) {
        size_t good = 0;
        for (const auto & kv : S.copies) { good += !S.bad.count(kv.first); }
        if (good > 0 && (good < 2 || (!g_card_order.empty() && S.bad.count(g_card_order.back())))) {
            for (auto & kv : S.copies) {
                dsplit_copies & c = kv.second;
                if (S.bad.count(kv.first) || !c.pooled) { continue; }   // copies in a buffer of their own are paid for: left
                llama_moe_cache_alias_mirror_fork(kv.first, 0);
                c.pooled = false;
                S.bad.insert(kv.first);
                LLAMA_LOG_WARN("%s: dense split: no two cards hold their copies, nothing will split: the %.1f MiB kept for %s's copies go back to its expert pool\n", __func__,
                        c.bytes / 1048576.0, ggml_backend_dev_name(kv.first));
            }
            dsplit_update_fill(S);
        }
    }
}

std::vector<std::pair<ggml_tensor *, ggml_tensor *>> llama_dsplit_mirror_take_upload_fork(const llama_model & model, ggml_backend_dev_t dev) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_sets.find(&model);
    if (it == g_sets.end()) {
        return {};
    }
    auto ct = it->second.copies.find(dev);
    if (ct == it->second.copies.end() || !ct->second.pooled || ct->second.valid) {
        return {};
    }
    ct->second.valid = true;   // the caller fills them before the graph runs
    dsplit_update_fill(it->second);
    return ct->second.pairs;
}

void llama_dsplit_mirror_invalidate_fork(const llama_model & model, ggml_backend_dev_t dev) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_sets.find(&model);
    if (it == g_sets.end()) {
        return;
    }
    auto ct = it->second.copies.find(dev);
    if (ct != it->second.copies.end() && ct->second.pooled) {
        ct->second.valid = false;
        dsplit_update_fill(it->second);
    }
}

// the speculative draft's compute area took the first `front` bytes of dev's pool (llama_moe_cache_draft_area_fork): the copies there move behind it, filled again
// before the next split
void llama_dsplit_mirror_shift_fork(ggml_backend_dev_t dev, size_t front) {
    std::lock_guard<std::mutex> lk(g_mu);
    for (auto & st : g_sets) {
        auto ct = st.second.copies.find(dev);
        if (ct == st.second.copies.end() || !ct->second.pooled) {
            continue;
        }
        dsplit_copies & c = ct->second;
        for (size_t i = 0; i < c.pairs.size(); ++i) {
            ggml_tensor * t = c.pairs[i].second;
            t->data = (uint8_t *) ggml_backend_buffer_get_base(t->buffer) + front + c.off[i];
        }
        c.valid = false;
        dsplit_update_fill(st.second);
    }
}

ggml_tensor * llama_dsplit_mirror_fork(const llama_model & model, ggml_tensor * t, ggml_backend_dev_t dev) {
    if (t == nullptr) { return nullptr; }
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_sets.find(&model);
    if (it == g_sets.end() || it->second.bad.count(dev)) { return t; }   // a card left out has copies without memory: never handed out
    auto mt = it->second.mirror.find(dev);
    if (mt == it->second.mirror.end()) { return t; }
    auto tt = mt->second.find(t);
    return tt == mt->second.end() ? t : tt->second;
}

// ---- --moe dense-split=auto: which cards a prompt pass runs on, per pass size, from measured pass times ------------------------------------------------------
// Whether a second card pays back depends on the pass size: a short pass is bound by the uploads of the experts (every pass uploads all of them), where the
// second card's link adds bandwidth but its share of the experts must fit its link, and every layer pays fixed hand-off costs; a long pass is bound by
// compute, which the split divides. Measured on GLM-5.3-Flash, x16 + x4 (prompt tokens per second, one card / split): 1.8k 403 / 354, 5.5k 589 / 776,
// 8k 566 / 790. The break-even depends on the cards, their links and the model, so it is measured, not assumed:
//   configurations  0 = one card (the default layout: experts and dense on the fastest link), 1 = dense + expert split over the cards
//   buckets         pass sizes in steps of sqrt(2) (256, 362, 512, ... 8192, 11585, ...); a bucket keeps the mean wall time per prompt token of each
//                   configuration (from llama_context::synchronize: all passes of one decode call, attributed to the size of its largest pass)
//   choice          both measured: the faster, and the slower one again every 16 passes of the bucket (to follow the machine); one measured: the other
//                   one (once); none: the nearest bucket with both measured; no data at all: the split first. No switch point is built in: it depends
//                   on the model (expert bytes per layer, quantisation, dense-to-expert ratio, attention) and on the cards, so every size is measured.
//   models          any model on two or more GPUs: config 1 is the expert split, plus the dense split where the model has a token-range graph
//                   (glm5-next); config 0 is one card.
// --moe dense-split=1 / =0 force the split on / off for every pass of --moe dense-split-min tokens or more.
namespace {
struct dsplit_bucket { double us_tok[2] = { 0.0, 0.0 }; int n[2] = { 0, 0 }; int passes = 0; bool prior[2] = { false, false }; };   // prior: loaded from the state file, replaced by the first live measurement
std::map<int, dsplit_bucket> g_buckets;
int     g_cur      = -1;   // choice for the graph being built
int     g_built    = -1;   // choice the last graph was built with
int     g_pending  = -1;   // choice of the passes not reported yet (-2: mixed)
int64_t g_pend_max = 0;    // their largest pass
// the per-prompt decision line (llama_dsplit_report_fork): why the passes not reported yet run as they do, and the cards (names, once)
const char * g_why      = "";
std::string  g_dev_off, g_dev_rest, g_dev_all;
int          g_ngpus = 0, g_pf_choice = -1;   // for GET /moe/stats: cards the split can use, and the last prompt pass's choice (g_cur is reset to -1 by every decode pass)
std::string  g_pf_why;

}  // namespace
uint64_t llama_moe_cache_pp_cells_get_fork();   // llama-moecache-fork.cpp: the cells the planned call ends at
namespace {
// A size bucket is the pass size AND the context it runs at: the time per token grows with the cells (attention), so a speed measured at 2k cells
// said nothing about the same pass size at 200k, and once stored it decided every later run. Bands: under 16k cells, then each doubling up to 512k.
int dsplit_bucket_of(int64_t n) {
    const int b = dsplit_size_class(n);   // llama-splitplan-fork.h
    const uint64_t cells = llama_moe_cache_pp_cells_get_fork();
    int band = 0;
    for (uint64_t c = 16384; cells >= c && band < 6; c *= 2) { ++band; }
    return b + 64 * band;
}
}  // namespace

// LLAMA_DS_VERIFY=1 (debug): once, before the first prompt pass, every copy is read back and compared with its original, byte for byte. A copy that differs
// was made before its original had its final content (a weight that is filled or rewritten after the load).
static void dsplit_verify(const dsplit_set & S) {
    size_t n = 0, n_bad = 0;
    std::vector<uint8_t> a, b;
    for (const auto & dm : S.mirror) {
        for (const auto & pr : dm.second) {
            const ggml_tensor * src = pr.first;
            const ggml_tensor * dst = pr.second;
            const size_t nb = ggml_nbytes(src);
            a.resize(nb); b.resize(nb);
            ggml_backend_tensor_get(src, a.data(), 0, nb);
            ggml_backend_tensor_get(dst, b.data(), 0, nb);
            ++n;
            if (memcmp(a.data(), b.data(), nb) != 0) {
                size_t first = 0, cnt = 0;
                for (size_t i = 0; i < nb; ++i) { if (a[i] != b[i]) { if (cnt++ == 0) { first = i; } } }
                if (n_bad++ < 24) {
                    LLAMA_LOG_WARN("dense split: copy of %s (%s, %zu bytes) on %s differs from its original: %zu bytes, the first at %zu\n", src->name,
                            ggml_type_name(src->type), nb, ggml_backend_dev_name(dm.first), cnt, first);
                }
            }
        }
    }
    LLAMA_LOG_WARN("dense split: %zu copies of dense weights checked against their originals, %zu differ\n", n, n_bad);
}

// ---- the split planner: does a second card pay for a prompt pass of n tokens, and with which shares ---------------------------------------------------
// The choice that comes first (the measured choice below only confirms it): the split runs only where this model says the second card pays on THIS model
// and THESE cards, and it hands the split its start shares. Per layer and card, from what is known at run time:
//   compute  c: the measured compute of one prompt token on the offload card, all layers (the pass planner, llama_moe_cache_compute_us_fork). Split per
//            layer by the weights a token reads: the experts' part X = active expert elements over all elements of the layer (Qwen3.8-Flash-Next: 39%;
//            nsys at 3k tokens: 17 of 41 ms), the dense part D the rest. The helper computes at its probed speed relative to the offload card.
//   uploads  every pass streams the experts a card computes and does not hold: f x E_l x (1 - held_l) / link rate, held_l = the share of layer l's
//            experts in that card's pool (llama_moe_cache_resident_frac_fork). They run ahead of the compute, so a card's layer time is the larger of the two.
//   hops     the token ranges' hidden states cross the helper's link: to the card that computes the experts and back (f16, n_embd per token); both cards
//            wait for them (they sit on the layer's critical path).
//   layer    one card: max(c_l x T, upload_l). Split with the helper's token share s and expert share f_l: the larger of the two cards' times.
// The search: s from 0.30 to 0.85, per layer the f_l that gives the shortest layer (0 to 1 in steps of 5%); the split is taken when its sum beats one card
// by 5%. Measured (Qwen3.8-Flash-Next, 3k tokens, x16 + x4, ms per layer): one card 51, split with f = 0 and s = 0.62: 42 (model 39); f = 5%: slower,
// as the model says (the x4's link carries the extra hops); the controller's 21% of the experts on the x4: 48.7.
namespace {
struct dsplit_plan_cache {
    int64_t n_tokens = 0;
    double  c_us     = 0.0;
    double  fill     = -1.0;   // the pending mirror fill the plan was made with: the first pass of a request pays it, the later ones do not
    llama_dsplit_plan_fork plan;
    std::vector<double> f_help;   // per layer
    std::vector<double> s_cards;  // the plan's token share of every card of the split (g_cards order)
};
std::map<int, dsplit_plan_cache> g_plans;   // per pass-size bucket
llama_checked_mutex g_plan_mu("g_plan_mu");   // order checked at run time (llama-lockrank-fork.h)
// The split tuner (under g_plan_mu): the planner gives the start, the measured pass times of a size decide (the model is good to 20-25% on the split;
// a share it gets wrong costs every pass of that size). Per pass-size bucket, one parameter at a time, steps halved when the time gets worse:
//   phase 0  gx, a factor on the plan's per-layer expert shares of the helper (0 = no experts on it, the dense split alone): step 0.5, down to 0.125
//   phase 1  s, the helper's share of the tokens: step 0.08, down to 0.02
//   phase 2  settled: the best measured (gx, s) stays for the rest of the run; at most 12 measurements per size
// Every change rebuilds the graph of the next pass of that size (llama_dsplit_decide_fork says "changed").
struct dsplit_tune {
    int    phase = 0, dir = -1, n = 0;
    double gx = 1.0, s = -1.0, step = 0.5;
    double best_gx = 1.0, best_s = -1.0, best_t = 0.0;
    // phase 0: K whole MoE layers give their experts to the helper, in g_layer_order; K starts at 0 (the dense split alone: its
    // copies were uploaded once, the helper computes without uploading). K grows 1, 2, 4 ... while the pass gets faster, then bisects between the best K and
    // the first slower one: the helper's share grows until its time reaches the offload card's. The settled K and s are stored (dsplit_tune_save).
    int    K = 0, best_K = 0, k_hi = -1, k_step = 1;
    // phase 2 never stops: the two levers keep drifting. A probe moves one lever one small step (lever 0: the helper's share of the
    // tokens, lever 1: the number of MoE layers whose experts the helper takes), runs two passes, and is taken when it is 1% faster per token than the base
    // measured the same way; if not, that lever goes the other way next time and after two misses its step halves. The helper (x4) late means a share that is
    // too big: the probes walk it down until it is not late any more, and back up when the other card is. A step that has shrunk to its floor probes rarely.
    bool   dr_init = false, dr_probe = false;
    int    dr_lever = 0, dr_nb = 0, dr_np = 0, dr_base_K = 0, dr_fail[2] = {0, 0}, dr_dir[2] = {-1, -1};
    double dr_bt = 0.0, dr_pt = 0.0, dr_ds = 0.02, dr_base_s = 0.0;
};
std::map<int, dsplit_tune> g_tune;
bool g_tune_changed = false;
std::vector<int> g_layer_order;   // MoE layers in the order the helper takes them: the layers whose experts its pool holds most first (they cost it the fewest uploads)
std::vector<int> g_layer_rank;    // per layer: its place in g_layer_order, -1 for a layer without experts
}

// measured over modelled split time (EMA over measured split passes). Starts at 1.25, not 1.0: the model leaves out waits it cannot see, and every split
// measured on 2x RTX 3090 (x16 + x4) ran longer than planned: Qwen3.8-Flash-Next +7% (3k), +9% (3k), +20% (12k), +27% (12k); earlier 21-26%
// (comment at dsplit_plan_compute). A split the model puts more than 25% ahead is still tried; the first measured split pass replaces the prior.
// suspect: with the learned planner on (the default) no measured pass ever replaced it, so it stayed on every price (GLM 5.4 with the experts shared: 6.6 s for 1024 tokens that
// took 5.2; other models lie between 0.95 and 3.25). The one price (llama-passprice-fork.h) does without it; only the plan's own t_split_ms still holds it: the old rules
// (--moe split-model=0) and the floor of the fitted models (--moe pass-price=0). It goes with them.
static std::atomic<double> g_split_calib { 1.25 };
// The calibration is learned from the first measured split pass (it was a 30% step per pass from 1.0: GLM 3-bit at 3.2k tokens ran 1.68x its plan, so the first
// requests kept choosing a split that lost to one card by 18%) and kept per model in the state file, so a restart starts from what was measured.
static std::atomic<int> g_calib_n { 0 };
// Per pass size: the measured over the modelled time of each size, for the split and for one card, from that size's passes (first sets it, later ones
// average in half). The model misses different things at different sizes (the split at 4096 tokens of GLM-5.3-Flash 3.5-bit ran 1.94x its plan, at 4233
// 0.98x; one card at 3.5k tokens on Qwen3.8-Flash-Next 0.73x, at 13.7k 1.00x), so one global factor fit no size. A size not measured takes the nearest
// measured one, else the prior (split 1.25, one card 1.0). Kept per model, cards and build in the state file. Under g_plan_mu.
static std::map<int, double> g_calib_split_b, g_calib_one_b;
static std::map<int, double> g_one_raw_b;   // the model's one-card time per token of the last plan of each size (us), raw: what a measured one-card pass is set against
static double calib_near(const std::map<int, double> & m, int b, double dflt) {
    if (m.empty()) { return dflt; }
    auto it = m.find(b);
    if (it != m.end()) { return it->second; }
    int best = -1, dist = 1 << 30;
    for (const auto & kv : m) { if (std::abs(kv.first - b) < dist) { dist = std::abs(kv.first - b); best = kv.first; } }
    return best >= 0 ? m.at(best) : dflt;
}
static std::string g_calib_section;
// Everything learned here is stored under a key of the HARDWARE it was learned on: the cards in model order, each as name, PCI bus id (the physical slot), memory and
// the measured link class (rounded to 5 GB/s). Move a card to another slot, add or remove one, or reorder the devices and the key changes: the old entries stay in the
// file, are not used, and the planner starts again from its model. Same cards in the same slots find their entries again.
int llama_dsplit_hop_mode_range_fork();   // below: the dense split's hand-off precision (f16 both ways by default)
static std::string g_hw_key;
static std::string dsplit_pci_file(const std::string & busid, const char * file) {   // one line of /sys/bus/pci/devices/<id>/<file> (Linux), "" elsewhere or when missing
    std::string path = "/sys/bus/pci/devices/" + busid + "/" + file, line;
    for (auto & ch : path) { ch = (char) std::tolower((unsigned char) ch); }
    FILE * f = fopen(path.c_str(), "r");
    if (!f) { return ""; }
    char buf[128] = {0}; if (fgets(buf, sizeof buf, f)) { line = buf; }
    fclose(f);
    while (!line.empty() && (line.back() == '\n' || line.back() == ' ')) { line.pop_back(); }
    return line;
}
static std::string dsplit_hw_key(const llama_model & model, bool log = true, bool with_gen = true) {
    std::string desc;
    for (const auto & d : model.devices) {
        if (!dsplit_card(model, d.dev)) { continue; }
        ggml_backend_dev_props p; ggml_backend_dev_get_props(d.dev, &p);
        const std::string bus = p.device_id ? p.device_id : "";
        // vendor + device id and the slot say which card sits where; "generation x width" the link it has there (4x16 = PCIe 4.0 x16): short, stable, no measuring
        std::string ven = dsplit_pci_file(bus, "vendor"), dev = dsplit_pci_file(bus, "device"), spd = dsplit_pci_file(bus, "current_link_speed"), wid = dsplit_pci_file(bus, "current_link_width");
        if (ven.compare(0, 2, "0x") == 0) { ven = ven.substr(2); }
        if (dev.compare(0, 2, "0x") == 0) { dev = dev.substr(2); }
        // --moe simlink=16,4 (lanes per CUDA card, ggml-cuda.cu caps the copies): what is learned on the simulated link goes under the simulated machine's key
        if (const char * sl = llama_moe_get_opt("simlink"); sl && p.name && strncmp(p.name, "CUDA", 4) == 0) {
            for (int i = atoi(p.name + 4); i > 0 && sl; --i) { sl = strchr(sl, ','); sl = sl ? sl + 1 : nullptr; }
            if (sl && atoi(sl) > 0 && atoi(sl) < 16) { wid = std::to_string(atoi(sl)); }
        }
        const double gt = atof(spd.c_str());   // "16.0 GT/s PCIe"
        const int gen = gt >= 31.0 ? 5 : gt >= 15.0 ? 4 : gt >= 7.0 ? 3 : gt >= 4.0 ? 2 : gt > 0.0 ? 1 : 0;
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d.dev);
        desc += dsplit_card_key(reg ? ggml_backend_reg_name(reg) : "?", ven.empty() ? std::string(p.name ? p.name : "?") : ven + dev,   // no sysfs (Windows): the name stands in
                                bus.size() > 5 ? bus.substr(5) : bus, gen, wid, with_gen);   // 0000:0b:00.0 -> 0b:00.0
    }
    uint64_t h = 1469598103934665603ull; for (char ch : desc) { h = (h ^ (uint8_t) ch) * 1099511628211ull; }
    char k[24]; snprintf(k, sizeof k, "%08x", (unsigned) (h ^ (h >> 32)));
    if (log) { LLAMA_LOG_WARN("split planner: hardware key %s = %s\n", k, desc.c_str()); }
    return k;
}
// State keys carry a format number (calib3, arm2): the calibration was learned against the planner's old model (no attention, a stale compute per token),
// and the arms were bucketed by pass size only. Read under the new model, MiMo's stored 1.714 made every split look 1.7x slower, the planner never chose one, and
// only a measured split pass can change the calibration: stuck. The old entries stay in the file, unused.
// Stored again now (the ini-fix kept the calibration and the measured arms per session only). Without them every server start
// paid one split pass the planner predicted ahead and the cards then measured slower: Qwen3.8-Flash-Next on 2x RTX 3090 (x16 + x4), second prompt of each
// start, one card -> split 1421 -> 1091 (3k, -23%), 1358 -> 1177 (3k, -13%), 1535 -> 1459 (12k, -5%) prompt t/s. Both are measurements on these cards, inputs.
// Key: the model's section + cards/slots/links + build: a new build, card or slot measures again; older keys stay in the file, unused.
static std::string dsplit_state_key(const std::string & what) {
    const char * bid = llama_moe_get_opt("build-id");
    return what + "@" + g_hw_key + "#" + (bid ? bid : "");
}
// The planner's posteriors (dsf.rls.*, pp.rls.*) also carry the run's regime (common.cpp: rampool on/off, load mode, simulated VRAM/RAM): the same
// features give a different time across them (the pool's SSD wait, the pin ring, the bytes held), so a posterior of one regime is no prior for another.
// The balance's share factors too (dsplit_zw5): a staged run's factor 0.61 started the staging=0 run after it at 36% of the tokens for the helper.
static std::string rls_key(const char * what) {
    const char * r = llama_moe_get_opt("regime");
    return std::string(what) + "%" + (r ? r : "-");
}
// --moe verify: its readbacks run inside the timed calls, so its samples are no path's time; a verify row stored a decode chain posterior with the upload x11.2
// and the next row of the build (fillread2, GLM 3.0 100 tokens) read one card 24.08 s against 2.27, tried the split: 5.6 s against about 2.1
// No stored planner state: the posteriors, the split factors, the
// decode chain's parts and the KV measurements are learned in this process only. the 8 GB laptop Qwen3.6 12k: stored prompt-path posteriors of another session (cold and
// warm passes mixed) made k x2 / k x4 the picks, 30% slower than the stream measured here (bug-log, test-bugreplay-fork). --moe planner-state=1 reads and
// writes the state file as before (to replay an old run only).
static bool dsplit_state_on() {
    const bool verify = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("verify"); return e && atoi(e) != 0; });
    const bool on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("planner-state"); return e && atoi(e) != 0; });
    return on && !verify && !g_calib_section.empty() && !g_hw_key.empty() && llama_moe_get_opt("build-id");   // no build id (a tool without common's setup): session only
}
// ---- dense-split factors learned from every request
// ------------------------------------------------------------------------------------------------------------------------
// Every prompt pass, one card or split, is timed: wall time from its decision to the synchronize before the next pass (or the end of its call), the copy
// fill and the expert card's waits for expert uploads taken out, per token: the pass's compute per token (the upload is added back per planned pass size
// as max(upload, compute), llama_moe_cache_pass_upload_ms_fork). Kept per context bucket of 8192 cells, because a token costs more the more cells it attends to and the sparse-attention gate
// makes that curve jump (GLM 3.0: 1302 us/token at 24-33k cells, 924 at 33-42k): one-card passes in dsf.one.k<b>, split passes in dsf.split.k<b>. A split
// pass also keeps each card's dense us/token (dsf.dense.<card>.k<b>). Only these go to the state file, per model, cards AND build (a new build can be faster
// or slower, it learns its own; "store only what is hard to get, like attention": what a start measures cheaply - link rates, hand-off bytes, the copy fill,
// a card's matmul rate - is measured again at every start and kept in memory). Loaded at the first decision.
// The decision for a pass at context c with R tokens left in its call: split when R x (one(c) - split(c)) beats the copy fill still to pay (0 when the copies
// are valid) by split_min_gain of the one-card time. A side not measured at c takes its nearest measured context; a side never measured comes from the other
// side and the cards' dense factors: with equal dense time on every card a token's dense part costs 1 / sum_i 1 / (d_i + hop_i) instead of d_x, so the
// split saves sigma = d_x - 1 / sum_i 1 / (d_i + hop_i) per token. Nothing measured yet (a new build's first request): the planner as before.
// ponytail: the nearest context is taken as it is (no attention correction between buckets), one value per bucket whatever the pass size.
// a measured value: the median of its last DSF_KEEP samples (one slow pass - cold caches, a clock dip, a
// background job - cannot move a median of five), n = samples seen
static constexpr size_t DSF_KEEP = 5;
struct dsf_pt {
    std::vector<double> s;
    std::vector<double> tk;   // the pass size of each sample (tokens; 0: not known): a pass costs a fixed part plus its tokens, the fit separates them
    int n = 0;
    double us = 0.0;   // the median of s
};
static llama_checked_mutex g_dsf_mu("g_dsf_mu");   // under g_mu and g_plan_mu, never the other way; g_pp_mu is taken under it (dsf_decide reads the cells, one_draw)
static std::map<int, dsf_pt> g_dsf_one, g_dsf_split;
static std::map<std::string, std::map<int, dsf_pt>> g_dsf_dense;
static std::map<std::string, dsf_pt> g_dsf_hop;
static dsf_pt g_dsf_fill;
static bool g_dsf_loaded = false;
static constexpr int64_t DSF_CELLS = 8192;
// fill_ms: the copy fill without its staging pins (the old rules' sample); fill_wall_ms: the whole moe_mirror_fill wall, pins included - the one quantity
// a split pass sample is taken without (the pins are a one-time cost the fill model also leaves out). mu/sd/lo: the learned plan's prediction of this pass,
// and the lowest predicted mean of any path, for the regret.
struct dsf_pass { int choice = -1; int64_t T = 0, pos0 = -1, t0 = 0; double fill_ms = 0.0, fill_wall_ms = 0.0, fill_before_ms = 0.0, fill_est_us = 0.0; ggml_backend_dev_t xdev = nullptr; double U_us = -1.0;
                  double mu = -1.0, sd = 0.0, lo = -1.0, att = 0.0; int xm = 0; bool lm = false;
                  ppw_times t {}, bare {}; double fit = -1.0, up_us = 0.0, end = 0.0; std::vector<double> fx; };   // t, bare: every way's price and its calculation alone; fit: what the fitted model of the way said; up_us: the longest card's upload; end: the request's last cell; fx: the helpers' shares of the experts
                    // xm: the pass's split mode (0 alone, 1 + experts fraction, 2 + experts whole layers); lm: a layer-major step (dsf_lm_step), timed, never a sample
double llama_moe_cache_pass_upload_ms_fork(uint32_t n_tokens, uint32_t n_used, uint32_t n_expert);   // llama-moecache-fork.cpp: a pass's expert upload (ms)
void   llama_lm_window_fork(int n_layer, int & lo, int & hi);   // llama-graph.cpp: the layer-major window the next graph builds
int    llama_lm_phase_fork();                                   // llama-graph.cpp: the layer-major half (0 whole layers)
bool   llama_moe_cache_pp_chain_pass_fork();   // llama-moecache-fork.cpp: the graph that ran has layers on the prompt chain
bool   llama_moe_cache_pp_chain_takes_fork(int64_t n_tokens);   // llama-moecache-fork.cpp: a pass of this size of this call goes on the prompt chain
bool   llama_moe_cache_pp_dec_pass_fork();                      // llama-moecache-fork.cpp: the graph that ran was the decode chain
ggml_backend_dev_t llama_moe_cache_home_dev_fork(int il);     // llama-moecache-fork.cpp: the card whose blocks hold the layer's experts
double llama_moe_cache_pp_comp_us_fork(int64_t n_tokens);      // llama-moecache-fork.cpp: the calculated compute of a pass on one card (us)
double llama_moe_cache_pp_path_us_fork(int64_t n_tokens);      // llama-moecache-fork.cpp: the call's one-card path measured at this pass size (us), 0 = not yet
double llama_moe_cache_pp_saving_us_fork();                     // llama-moecache-fork.cpp: what the call's path is calculated to save over the stream (us)
double llama_moe_cache_pp_best_one_us_fork(int64_t n_tokens);  // llama-moecache-fork.cpp: the fastest one-card path measured at this pass size (us), 0 = none
bool   llama_moe_cache_pp_no_dense_fork();                      // llama-moecache-fork.cpp: a one-card path was measured faster than the split at this size
bool   llama_moe_cache_pp_planned_fork();                       // llama-moecache-fork.cpp: this call has one-card candidates (the moe-cache planned it)
bool   llama_moe_cache_shared_stream_call_fork();   // llama-moecache-fork.cpp: this prompt call was moved from the prompt chain to the split's stream
bool   llama_moe_cache_pp_yield_fork(const char * why);         // llama-moecache-fork.cpp: the call's one-card path gives the pass to the split (the stream runs); false: a path the user set keeps it
static dsf_pass g_dsf_ps;                // the prompt pass decided last (open until the synchronize after it)
double llama_moe_cache_pp_one_draw_fork(int64_t n, int64_t c, double * mu, double * var, int * path, bool * known, int * n_obs);   // llama-moecache-fork.cpp: the call's lowest drawn one-card pass
std::string llama_moe_cache_pp_path_name_fork(int p);
double llama_moe_cache_att_us_cell_fork();   // the moe-cache's measured attention per token and cell (us), 0 = not fitted yet
// ---- the learned planner (fork/docs/rampool.md "Robust planner design"): the split pass and the copy fill are one RLS each (llama-rls-fork.h); the one-card
// paths are the moe-cache's. --moe split-model=0 keeps the old rules (the cascade in llama_dsplit_decide_fork, the factors, the buckets) for one release.
static bool dsplit_split_model_on() { static const bool on = [] { const char * o = llama_moe_get_opt("split-model"); return !o || atoi(o) != 0; }(); return on; }
static dsf_rls  g_rls_split, g_rls_fill;   // phi = (1, T, T x a x cells, the pass's calculated expert upload us); phi = (the planner's fill estimate us)
static dsf_rls  g_rls_splitx;              // the split as "dense split + experts" (experts on the helpers): its own model, the same features as g_rls_split
static dsf_rls  g_rls_splitl;              // the split as "dense split + experts by whole layers": its own model
static std::atomic<bool> g_dsf_home{false};   // the dense split alone, decided last: each layer's experts on the card that holds them
bool llama_dsplit_experts_home_fork() { return g_dsf_home.load(std::memory_order_relaxed); }
static std::atomic<int> g_dsf_xl_K{0};     // the whole-layer mode's K for the pass decided last (0: not that mode), applied by llama_dsplit_card_f_fork
static std::atomic<bool> g_xl_on{false};   // the pass running now gives the helpers whole layers (the whole-layer mode or --moe split-experts-layers=1)
static std::vector<double> g_dsf_fx;       // the experts mode's shares for the pass decided last (empty: the dense split alone), set by dsf_plan, applied by its caller
static double   g_split_T_seen[3] = {};    // the longest pass each split mode ran in this process (dense alone, a fraction of the experts, whole layers)
static double   g_one_T_seen = 0.0;        // the longest pass g_rls_one was taught in this process
static dsf_rls  g_rls_one;                 // one card where the moe-cache plans no candidate (a model without the cache, chain off, a fixed pass size)
static std::atomic<double>  g_dsf_split_mu_pass{-1.0};   // the split's predicted mean for the pass decided last (us), -1: none
static std::atomic<int64_t> g_dsf_split_mu_pos0{-1};     // and that pass's first cell
// the planner's invariants (planner-rules.md section 3): a violation is logged once per class to stats.log as INV, never an abort
static void dsplit_inv(const char * name, const std::string & text) {
    static std::set<std::string> seen;
    static std::mutex mu;
    { std::lock_guard<std::mutex> l(mu); if (!seen.insert(name).second) { return; } }
    const std::string t = std::string(name) + ": " + text;
    LLAMA_LOG_WARN("split planner: INV %s\n", t.c_str());
    llama_moe_stats_log_fork("INV", t.c_str());
}
// for the moe-cache's one-card regret: the split's mean for a pass starting at pos0 (-1: the split was not weighed for it)
double llama_dsplit_split_mu_fork(int64_t pos0) { return g_dsf_split_mu_pos0.load() == pos0 ? g_dsf_split_mu_pass.load() : -1.0; }
static bool     g_rls_dirty = false;       // a sample since the last flush
static bool     g_rls_split_loaded = false;   // g_rls_split came from the state file (its prior is then the stored posterior, not the ratio)
static uint64_t g_dsf_seed = 0;            // the draws of the running request
static uint64_t g_dsf_call_id = 0;       // counts the calls (the end of each adds one): what a pass knows of "this call"
static double   g_dsf_call_fill_ms = 0.0;  // the fill walls of the running call (the per-size display takes them out of the call time)
static bool     g_dsf_redraw = true;       // the last split pass surprised its model (NIS > 1)
static std::string g_plan_why;             // the learned plan's line for the pass decided last (g_why points into it)
static dsf_pass g_dsf_plan_last;           // the learned plan's numbers for the pass it decided last (mu, sd, lo), copied into g_dsf_ps
static std::atomic<long>   g_plan_picks{0}, g_plan_hits{0};
static std::atomic<double> g_plan_regret_s{0.0};
void llama_dsplit_plan_book_fork(double regret_us, bool hit) {
    g_plan_picks++; if (hit) { g_plan_hits++; }
    double o = g_plan_regret_s.load();
    while (!g_plan_regret_s.compare_exchange_weak(o, o + regret_us / 1e6)) {}
}
static int64_t  g_dsf_next_pos0 = -1;    // the first position of the pass about to be decided (llama_context)
// Measured fallback: the curves decide a pass from what was measured at
// other contexts, and extrapolate where the split has not run yet. MiMo 400k, x16 + x4: from 245k cells the split passes took 35 s for 10.9k tokens, one card 22 s,
// and the verdict still flipped back to the split on the last pass of every call. So a split pass that took longer than the one-card curve says it would have taken at
// that context ends the split for the rest of this request (a position lower than the last one seen is a new request, which decides from the curves again).
static bool     g_dsf_ban = false;
static int64_t  g_dsf_seen_pos0 = -1;
// The upload estimate (expert bytes not held / the probed link rate) came out ~25% above what passes take (Qwen3.8: 2441 tokens in 2.2 s, estimate 2.8 s).
// A pass is never shorter than its real upload, so the smallest observed (pass time / estimate) is a correction that cannot go below the truth; in memory
// only (the link and the cache are measured again at every start). The old rules learn it from every pass (dsf_decide); the learned planner from its
// split passes, for the split pass's floor (dsf_pick u_share).
static double   g_dsf_urat = 1.0;
static void dsf_med(dsf_pt & p) {
    std::vector<double> t = p.s;
    std::sort(t.begin(), t.end());
    p.us = t.empty() ? 0.0 : (t.size() % 2 ? t[t.size() / 2] : 0.5 * (t[t.size() / 2 - 1] + t[t.size() / 2]));
}
static void dsf_upd(dsf_pt & p, double v, double tk = 0.0) {
    p.s.push_back(v);
    p.tk.resize(p.s.size() - 1, 0.0);
    p.tk.push_back(tk);
    if (p.s.size() > DSF_KEEP) { p.s.erase(p.s.begin()); p.tk.erase(p.tk.begin()); }
    p.n = std::min(p.n + 1, 1000000);
    dsf_med(p);
}
static std::string dsf_val(const dsf_pt & p) {   // "n v1@t1 v2@t2 ...": samples seen, then the kept samples (oldest first) with their pass sizes
    std::string o = std::to_string(p.n);
    for (size_t i = 0; i < p.s.size(); ++i) {
        char b[48];
        const double t = i < p.tk.size() ? p.tk[i] : 0.0;
        if (t > 0.0) { snprintf(b, sizeof b, " %.3f@%.0f", p.s[i], t); } else { snprintf(b, sizeof b, " %.3f", p.s[i]); }
        o += b;
    }
    return o;
}
static bool dsf_parse(const std::string & v, dsf_pt & p) {
    const char * c = v.c_str();
    char * e = nullptr;
    p.n = (int) strtol(c, &e, 10);
    if (e == c) { return false; }
    for (c = e; ; c = e) {
        const double x = strtod(c, &e);
        if (e == c) { break; }
        double t = 0.0;
        if (*e == '@') { c = e + 1; t = strtod(c, &e); }
        p.s.push_back(x); p.tk.push_back(t);
    }
    if (p.s.size() > DSF_KEEP) { p.s.erase(p.s.begin(), p.s.end() - DSF_KEEP); p.tk.erase(p.tk.begin(), p.tk.end() - DSF_KEEP); }
    dsf_med(p);
    return !p.s.empty();
}
static void dsf_save(const std::vector<std::pair<std::string, std::string>> & kv) {   // under g_dsf_mu
    if (!dsplit_state_on() || kv.empty()) { return; }
    std::vector<std::pair<std::string, std::string>> o;
    for (const auto & e : kv) { o.push_back({ dsplit_state_key(e.first), e.second }); }
    moe_state_set(g_calib_section, o);
}
// the samples are kept live in memory; the state file is written once at the end of a call,
// only the buckets that got a sample since
static std::set<std::string> g_dsf_dirty;                  // keys (dsf.one.k3, dsf.dense.CUDA0.k3, ...) with samples not written yet
static std::map<std::string, const dsf_pt *> g_dsf_ref;    // the value behind each key (std::map nodes do not move)
static void dsf_mark(const std::string & key, const dsf_pt & p) { g_dsf_dirty.insert(key); g_dsf_ref[key] = &p; }
static void dsf_flush() {   // under g_dsf_mu
    // the learned planner's posteriors: stored only when determined and quiet (n >= k + 1, running NIS <= 1; feedback_stored_values_policy), never samples
    if (g_rls_dirty) {
        g_rls_dirty = false;
        std::vector<std::pair<std::string, std::string>> kv;
        if (g_rls_split.storable()) { kv.push_back({ rls_key("dsf.rls.split"), rls_str(g_rls_split) }); }
        if (g_rls_fill.storable())  { kv.push_back({ rls_key("dsf.rls.fill"),  rls_str(g_rls_fill) }); }
        if (g_rls_one.storable())   { kv.push_back({ rls_key("dsf.rls.one"),   rls_str(g_rls_one) }); }
        if (g_rls_splitx.storable()) { kv.push_back({ rls_key("dsf.rls.splitx"), rls_str(g_rls_splitx) }); }
        if (g_rls_splitl.storable()) { kv.push_back({ rls_key("dsf.rls.splitl"), rls_str(g_rls_splitl) }); }
        dsf_save(kv);
    }
    if (g_dsf_dirty.empty()) { return; }
    std::vector<std::pair<std::string, std::string>> kv;
    for (const auto & k : g_dsf_dirty) { auto it = g_dsf_ref.find(k); if (it != g_dsf_ref.end() && it->second) { kv.push_back({ k, dsf_val(*it->second) }); } }
    g_dsf_dirty.clear();
    dsf_save(kv);
}
static void dsf_load() {   // under g_dsf_mu: this build's factors from the state file, once
    if (g_dsf_loaded || !dsplit_state_on()) { return; }
    g_dsf_loaded = true;
    std::vector<std::pair<std::string, std::string>> kv;
    if (!moe_state_section_kv(g_calib_section, kv)) { return; }
    const std::string suf = dsplit_state_key("");
    auto kidx = [](const std::string & w) { const size_t q = w.rfind(".k"); return q == std::string::npos ? -1 : atoi(w.c_str() + q + 2); };
    for (const auto & e : kv) {
        const std::string & k = e.first;
        if (k.rfind("dsf.", 0) != 0 || k.size() <= suf.size() + 4 || k.compare(k.size() - suf.size(), suf.size(), suf) != 0) { continue; }
        const std::string w = k.substr(4, k.size() - suf.size() - 4);   // one.k3, split.k3, dense.CUDA0.k3, hop.CUDA0, fill
        dsf_pt pt;
        if (!dsf_parse(e.second, pt)) { continue; }
        if (w.rfind("one.k", 0) == 0) { g_dsf_one[kidx(w)] = pt; }
        else if (w.rfind("split.k", 0) == 0) { g_dsf_split[kidx(w)] = pt; }
        else if (w.rfind("dense.", 0) == 0 && w.rfind(".k") != std::string::npos) { g_dsf_dense[w.substr(6, w.rfind(".k") - 6)][kidx(w)] = pt; }
        else if (w.rfind("hop.", 0) == 0) { g_dsf_hop[w.substr(4)] = pt; }
        else if (w == "fill") { g_dsf_fill = pt; }
    }
    // a stored posterior of this build is the learned planner's prior (k: 4 for the pass, 1 for the fill)
    for (const auto & e : kv) {
        const std::string & k = e.first;
        if (k == dsplit_state_key(rls_key("dsf.rls.split"))) { g_rls_split_loaded = rls_parse(g_rls_split, 4, e.second); }
        if (k == dsplit_state_key(rls_key("dsf.rls.fill")))  { rls_parse(g_rls_fill, 1, e.second); }
        if (k == dsplit_state_key(rls_key("dsf.rls.one")))   { rls_parse(g_rls_one, 4, e.second); }
        if (k == dsplit_state_key(rls_key("dsf.rls.splitx"))) { rls_parse(g_rls_splitx, 4, e.second); }
        if (k == dsplit_state_key(rls_key("dsf.rls.splitl"))) { rls_parse(g_rls_splitl, 4, e.second); }
    }
    // the key once, with what it found (R4: the next start of this build and regime begins from these)
    LLAMA_LOG_WARN("split planner: stored posteriors under %s: split %s, fill %s, one card %s\n", dsplit_state_key(rls_key("dsf.rls.*")).c_str(),
            g_rls_split.k ? format("n=%d", g_rls_split.n).c_str() : "none", g_rls_fill.k ? format("n=%d", g_rls_fill.n).c_str() : "none",
            g_rls_one.k ? format("n=%d", g_rls_one.n).c_str() : "none");
    LLAMA_LOG_WARN("split factors: %zu one-card and %zu split contexts, dense curves of %zu cards, copy fill %.0f ms (%d prompts) from the state file (this build)\n",
            g_dsf_one.size(), g_dsf_split.size(), g_dsf_dense.size(), g_dsf_fill.us, g_dsf_fill.n);
}

// the moe-cache's posteriors go to the same section and key as the split's (this model, cards and build). false: the section is not known yet (before the
// first managed prompt pass); true with v empty: known, nothing stored
// with the state file off (the default): this process's own values in memory, so a measurement kept between requests (kvkeep.*, the KV tier's) still
// adds up within the session; a fresh process starts empty (no state from another session)
static std::mutex g_mem_state_mu;
static std::map<std::string, std::string> g_mem_state;
// only the KV tier's measurements (kvkeep.*) live in memory: the prompt-path posteriors (pp.rls.*, pp.dec) start empty every call's process as with no store
// (92983de436: stored posteriors picked k x2 / k x4, 30% slower)
static bool mem_state_key(const char * what) { return strncmp(what, "kvkeep.", 7) == 0; }
bool llama_dsplit_state_get_fork(const char * what, std::string & v) {
    if (!dsplit_state_on() && !mem_state_key(what)) { return false; }
    if (!dsplit_state_on()) {
        std::lock_guard<std::mutex> lk(g_mem_state_mu);
        auto it = g_mem_state.find(what);
        if (it == g_mem_state.end()) { v.clear(); } else { v = it->second; }
        return true;
    }
    if (!moe_state_get(g_calib_section, dsplit_state_key(rls_key(what)), v)) { v.clear(); }   // (only the moe-cache's pp.rls.* use these two)
    return true;
}
void llama_dsplit_state_set_fork(const char * what, const std::string & v) {
    if (!dsplit_state_on()) { if (mem_state_key(what)) { std::lock_guard<std::mutex> lk(g_mem_state_mu); g_mem_state[what] = v; } return; }
    moe_state_set(g_calib_section, { { dsplit_state_key(rls_key(what)), v } });
}

// the copy fill this prompt still owes (us): 0 while the copies are in place, else the learned fill (the planner's estimate before the first one). Under g_dsf_mu.
static double dsf_fill_owed_us() {
    const double est = g_mirror_fill_us.load();
    return est > 0.0 ? (g_dsf_fill.n ? g_dsf_fill.us * 1e3 : est) : 0.0;
}

static void dsplit_calib_load(const llama_model & model) {
    if (!g_calib_section.empty()) { return; }
    g_calib_section = moe_state_section(model);
    g_hw_key = dsplit_hw_key(model);
    std::string v;
    if (dsplit_state_on()) {   // every size's stored factors (this model, cards and build)
        std::vector<std::pair<std::string, std::string>> kv;
        const std::string suf = dsplit_state_key("");
        if (moe_state_section_kv(g_calib_section, kv)) {
            for (const auto & p : kv) {
                const std::string & k = p.first;
                if (k.size() <= suf.size() || k.compare(k.size() - suf.size(), suf.size(), suf) != 0) { continue; }
                const double c = atof(p.second.c_str());
                if (c < 0.3 || c > 3.0) { continue; }
                if (k.rfind("dsplit_calib5_b", 0) == 0) { g_calib_split_b[atoi(k.c_str() + 15)] = c; }
                if (k.rfind("dsplit_calib7_b", 0) == 0) { g_calib_one_b[atoi(k.c_str() + 15)] = c; }
            }
            if (!g_calib_split_b.empty() || !g_calib_one_b.empty()) {
                LLAMA_LOG_WARN("split planner: %zu split and %zu one-card size factors from the state file\n", g_calib_split_b.size(), g_calib_one_b.size());
            }
        }
    }
    if (dsplit_state_on() && moe_state_get(g_calib_section, dsplit_state_key("dsplit_calib4"), v)) {
        const double c = atof(v.c_str());
        if (c >= 0.5 && c <= 3.0) { g_split_calib.store(c); g_calib_n = 0; LLAMA_LOG_WARN("split planner: calibration %.2f from the state file (a prior: the first measured split pass replaces it)\n", c); }
    }
}
static void dsplit_calib_b_save(const char * what, int b, double c) {   // a size's factor (dsplit_calib5_b: split, dsplit_calib7_b: one card)
    if (!dsplit_state_on()) { return; }
    char v[32]; snprintf(v, sizeof v, "%.4f", c);
    moe_state_set(g_calib_section, { { dsplit_state_key(std::string(what) + std::to_string(b)), v } });
}
static void dsplit_calib_save(double c) {
    if (!dsplit_state_on()) { return; }
    char v[32]; snprintf(v, sizeof v, "%.3f", c);
    moe_state_set(g_calib_section, { { dsplit_state_key("dsplit_calib4"), v } });
}
// the measured per-token time of each arm in a size bucket, kept per hardware and build: "us_one n_one us_split n_split" (counts capped at 3 so new measurements still move it)
static std::set<int> g_bucket_loaded;
static void dsplit_bucket_load(int b) {
    if (!dsplit_state_on() || !g_bucket_loaded.insert(b).second) { return; }
    std::string v;
    if (!moe_state_get(g_calib_section, dsplit_state_key("dsplit_arm4_b" + std::to_string(b)), v)) { return; }
    double u0, u1; int n0, n1;
    if (sscanf(v.c_str(), "%lf %d %lf %d", &u0, &n0, &u1, &n1) == 4 && u0 >= 0 && u1 >= 0) {
        dsplit_bucket & B = g_buckets[b];
        if (n0 > 0 && B.n[0] == 0) { B.us_tok[0] = u0; B.n[0] = n0; B.prior[0] = true; }
        if (n1 > 0 && B.n[1] == 0) { B.us_tok[1] = u1; B.n[1] = n1; B.prior[1] = true; }
        LLAMA_LOG_WARN("split planner: size bucket %d from the state file: one card %s, split %s\n", b, n0 > 0 ? (std::to_string((int) (1e6 / u0)) + " tokens/s").c_str() : "-", n1 > 0 ? (std::to_string((int) (1e6 / u1)) + " tokens/s").c_str() : "-");
    }
}
// every stored bucket of this model, cards and build, once per process: the first pass of a size never measured takes the nearest measured size's arm
// ("measured: the nearest size") instead of one card. Before, only the pass's own bucket was read, so GLM-5.3-Flash 3.5-bit ran the first
// 4233-token chunk of a 12k prompt on one card at 240 t/s while the stored 4096-token bucket said split, 312 t/s.
static void dsplit_bucket_load_all() {
    static bool done = false;
    if (done || !dsplit_state_on()) { return; }
    done = true;
    std::vector<std::pair<std::string, std::string>> kv;
    if (!moe_state_section_kv(g_calib_section, kv)) { return; }
    const std::string pre = "dsplit_arm4_b", suf = dsplit_state_key("");   // keys are pre + bucket + "@<hw>#<build>"
    for (const auto & p : kv) {
        const std::string & k = p.first;
        if (k.compare(0, pre.size(), pre) != 0 || k.size() <= suf.size() || k.compare(k.size() - suf.size(), suf.size(), suf) != 0) { continue; }
        dsplit_bucket_load(atoi(k.c_str() + pre.size()));
    }
}
static void dsplit_bucket_save(int b) {
    if (!dsplit_state_on()) { return; }
    const dsplit_bucket & B = g_buckets[b];
    char v[96]; snprintf(v, sizeof v, "%.3f %d %.3f %d", B.us_tok[0], std::min(B.n[0], 3), B.us_tok[1], std::min(B.n[1], 3));
    moe_state_set(g_calib_section, { { dsplit_state_key("dsplit_arm4_b" + std::to_string(b)), v } });
}

double   llama_moe_cache_compute_att_us_fork();   // llama-moecache-fork.cpp: the attention part of the compute per token at the planned cells (declared here, no header edit)
uint64_t llama_moe_cache_pp_cells_get_fork();     // the cells the planned call ends at
static std::atomic<int64_t> g_request_cells_fork { 0 };   // the prompt end of the server's current request (0: not a server request)
LLAMA_API void llama_dsplit_request_cells_fork(int64_t n) { g_request_cells_fork.store(n); }   // the server, at a request's first prompt call (declared there: no header edit)
// the planner's numbers for the live balance (llama-splitplan-fork.h, dsb_card), set with every plan (under g_plan_mu): the bytes per token that cross between
// a range's card and the expert card, there and back, over all layers with experts; and per attention layer the card that holds its KV cache and the bytes
// of it that a range on another card reads (each pass)
static double g_hop_bytes_tok = 0.0;
static std::vector<std::pair<ggml_backend_dev_t, double>> g_kv_layers;
static double g_xf_avg = -1.0;   // the model's expert share of a token's compute: active expert weights over all weights a token reads (dsplit_zw), -1: not known
static std::atomic<uint32_t> g_n_expert{0};   // the model's experts per layer (dsplit_link_model): the least share a helper can take (dsplit_least_share)
static double g_w_bytes_tok = 0.0;   // the weight bytes one token reads (dense + its active experts): the compute per token from a probed matmul rate
static double g_xb_a = 0.0, g_xb_b = 0.0;   // a hand-off that blocks the host: us per crossing and per byte (dsplit_xcopy_probe; 0, 0: in stream order)
// Both from the model, for every split pass whatever chose it (llama_dsplit_decide_fork; the first version set them in the planner only, so a forced split
// balanced on the dense compute alone and put 56% of GLM-5.3-Flash's tokens on the x4 card): the layers with experts and the attention layers' KV rows
// are read once, the cells the KV holds come with every call (under g_plan_mu).
static void dsplit_link_model(const llama_model & model, int64_t T) {
    struct att_layer { ggml_backend_dev_t dev; double row; bool swa; };
    static const llama_model *    cached = nullptr;
    static int                    n_moe  = 0;
    static std::vector<att_layer> att;
    if (cached != &model) {
        cached = &model;
        n_moe  = 0;
        att.clear();
        const int L = (int) model.hparams.n_layer();
        const double n_used = (double) std::max<uint32_t>(1, model.hparams.n_expert_used_max());
        const double n_exp  = (double) std::max<uint32_t>(1, model.hparams.n_expert);
        g_n_expert.store(model.hparams.n_expert, std::memory_order_relaxed);
        double w_act = 0.0, w_all = 0.0, w_b = 0.0;   // the weights a token reads: its active experts' and everything else's (as dsplit_plan_compute counts them), and their bytes
        for (int il = 0; il < L && il < (int) model.layers.size(); ++il) {
            const llama_layer & ly = model.layers[il];
            const ggml_tensor * const * p = reinterpret_cast<const ggml_tensor * const *>(&ly);
            bool moe = false;
            for (size_t i = 0; i < sizeof(llama_layer) / sizeof(ggml_tensor *) && !moe; ++i) { moe = p[i] && strstr(p[i]->name, "_exps"); }
            n_moe += moe;
            for (size_t i = 0; i < sizeof(llama_layer) / sizeof(ggml_tensor *); ++i) {
                const ggml_tensor * t = p[i];
                if (!t || ggml_n_dims(t) < 2 || strstr(t->name, "nextn")) { continue; }
                const double sh = strstr(t->name, "_exps") ? n_used / n_exp : 1.0;
                const double e  = (double) ggml_nelements(t) * sh;
                w_all += e;
                w_b   += (double) ggml_nbytes(t) * sh;
                if (strstr(t->name, "_exps")) { w_act += e; }
            }
            if (!model.hparams.is_recr(il)) {
                // MLA (DeepSeek, GLM-DSA, Kimi): the cache holds the compressed latent and its rope part, one K row per cell and no V
                const double row = model.hparams.is_mla() ? (double) (model.hparams.n_lora_kv + model.hparams.n_rot())
                                                          : (double) (model.hparams.n_embd_k_gqa(il) + model.hparams.n_embd_v_gqa(il));
                att.push_back({ model.dev_layer(il), row, model.hparams.is_swa(il) });
            }
        }
        g_xf_avg = w_all > 0.0 && w_act > 0.0 ? w_act / w_all : -1.0;
        g_w_bytes_tok = w_b;
    }
    const int    hop_mode = llama_dsplit_hop_mode_range_fork();
    const double b_in  = (double) model.hparams.n_embd * (hop_mode != 0 ? 2.0 : 4.0);
    const double b_out = (double) model.hparams.n_embd * (hop_mode == 1 ? 2.0 : 4.0);
    g_hop_bytes_tok = (double) n_moe * (b_in + b_out);
    const double cells = (double) llama_moe_cache_pp_cells_get_fork();
    g_kv_layers.clear();
    for (const auto & a : att) {
        const double seen = a.swa ? std::min(cells, (double) model.hparams.n_swa + (double) T) : cells;   // a sliding-window layer: only its window
        if (seen > 0.0) { g_kv_layers.push_back({ a.dev, seen * a.row * 2.0 }); }
    }
}
static double g_att_calc_us = 0.0;   // the attention of one token at the planned cells from the fitted latency curve (expert card), until passes are timed; under g_plan_mu
static double dsplit_mm_rate(ggml_backend_dev_t d);   // below: the measured matmul rate of a card (weight bytes x tokens per second)
static dsxn_in g_sched_in;                                  // the last plan's inputs (under g_plan_mu)
static std::vector<double> g_sched_swa;                     // per layer: its sliding window, 0 none
static passcalc_prune g_sched_prune;   // under g_plan_mu
static double g_sched_cells = 0.0;
static void dsplit_plan_compute(const llama_model & model, int64_t T, double c_us, bool c_timed, llama_dsplit_plan_fork & out, std::vector<double> & f_help, std::vector<double> & s_cards) {
    out = llama_dsplit_plan_fork();
    f_help.clear();
    s_cards.clear();
    const std::vector<ggml_backend_dev_t> cards = g_cards;   // the cards of a split pass, the expert card last (the caller holds g_mu)
    const int n = (int) cards.size(), x = n - 1;
    if (n < 2 || c_us <= 0.0 || T <= 0) {
        return;
    }
    const ggml_backend_dev_t dm = cards[x];
    std::vector<double> B(n, 0.0), rel(n, 1.0);   // per card: upload rate, compute against the expert card's (probed at load)
    for (int i = 0; i < n; ++i) {
        B[i] = dsplit_link_once(cards[i]);
        if (B[i] <= 0.0) {
            return;
        }
        // compute against the expert card's: the measured matmul latencies (dsplit_mm_bench), else the probe's short burst
        const double ri = dsplit_mm_rate(cards[i]), rx = dsplit_mm_rate(dm);
        if (ri > 0.0 && rx > 0.0) { rel[i] = ri / rx; }
    }
    const int    L      = (int) model.hparams.n_layer();
    const double n_used = (double) std::max<uint32_t>(1, model.hparams.n_expert_used_max());
    const double n_exp  = (double) std::max<uint32_t>(1, model.hparams.n_expert);
    // per layer: the share of the layer's compute in the whole token (by weight elements), its expert share, its expert bytes
    std::vector<double> w(L, 0.0), xf(L, 0.0), E(L, 0.0);
    double w_sum = 0.0, dense_bytes = 0.0;
    for (int il = 0; il < L && il < (int) model.layers.size(); ++il) {
        const llama_layer & ly = model.layers[il];
        const ggml_tensor * const * p = reinterpret_cast<const ggml_tensor * const *>(&ly);
        double dense = 0.0, act = 0.0;
        for (size_t i = 0; i < sizeof(llama_layer) / sizeof(ggml_tensor *); ++i) {
            const ggml_tensor * t = p[i];
            if (!t || ggml_n_dims(t) < 2) { continue; }
            if (strstr(t->name, "_exps")) {
                act  += (double) ggml_nelements(t) * n_used / n_exp;
                E[il] += (double) ggml_nbytes(t);
            } else if (!strstr(t->name, "nextn")) {
                dense += (double) ggml_nelements(t);
                dense_bytes += (double) ggml_nbytes(t);
            }
        }
        w[il]  = dense + act;
        xf[il] = w[il] > 0.0 ? act / w[il] : 0.0;
        w_sum += w[il];
    }
    if (w_sum <= 0.0) {
        return;
    }
    // Attention over the context: c_us is the compute per token at the planned cells, base + a x cells (llama-moecache-fork.cpp, pp_c_at). The
    // a x cells part is attention, which grows with the context and is spread over the layers evenly, not by weights; it is dense work, so a split shares it by
    // tokens. MiMo 3-bit at 230k cells: 4.6 ms of a token's compute, three quarters of it attention; the planner without this saw 8 us and an upload-bound pass.
    // A split range attends to the whole cache of its layer, which sits on the layer's own card: a range on another card reads it over the slower of the two
    // links, every layer, every pass (f16 K and V of every cell the layer sees; a sliding-window layer only its window).
    const double att_meas = llama_moe_cache_compute_att_us_fork();   // measured from timed prompt passes (base + a x cells), 0 before the first
    const double att_tok = std::min(c_us, std::max(0.0, att_meas > 0.0 ? att_meas : g_att_calc_us));
    const double c_base  = c_us - att_tok;
    const double cells   = (double) llama_moe_cache_pp_cells_get_fork();
    // recurrent layers (Qwen3.5/3.6, Qwen3-Next: linear attention) hold no KV and do no attention over the cells: the attention goes to the others
    std::vector<double> kv_b(L, 0.0), att_w(L, 0.0), lB(L, 1e9);
    std::vector<int> lcard(L, -1);
    int n_att = 0;
    for (int il = 0; il < L; ++il) { if (!model.hparams.is_recr(il)) { n_att++; } }
    for (int il = 0; il < L; ++il) {
        const ggml_backend_dev_t ld = model.dev_layer(il);   // where the layer's KV cache or recurrent state is
        for (int i = 0; i < n; ++i) { if (cards[i] == ld) { lcard[il] = i; } }
        if (ld && ggml_backend_dev_is_gpu(ld)) { lB[il] = dsplit_link_once(ld); }
        if (lB[il] <= 0.0) { lB[il] = 1e9; }
        if (model.hparams.is_recr(il)) { continue; }
        att_w[il] = 1.0 / std::max(1, n_att);
        const double cl_seen = model.hparams.is_swa(il) ? std::min(cells, (double) model.hparams.n_swa + (double) T) : cells;
        // MLA (DeepSeek, GLM-DSA, Kimi): the cache holds the compressed latent and its rope part, one K row per cell and no V
        const double row = model.hparams.is_mla() ? (double) (model.hparams.n_lora_kv + model.hparams.n_rot())
                                                  : (double) (model.hparams.n_embd_k_gqa(il) + model.hparams.n_embd_v_gqa(il));
        kv_b[il] = cl_seen * row * 2.0;
    }
    // bytes per token that cross per layer, there and back (llama_dsplit_hop_mode_fork: f16 both ways, f16 there and f32 back, or f32 both ways)
    const int    hop_mode = llama_dsplit_hop_mode_range_fork();
    dsxn_in in;   // the model of a split pass over the cards and its shares: llama-splitplan-fork.h
    in.T = T; in.L = L; in.w = w; in.xf = xf; in.E = E; in.kv_b = kv_b; in.att_w = att_w; in.w_sum = w_sum; in.lcard = lcard; in.lB = lB;
    in.c_base = c_base; in.att_tok = att_tok; in.rel = rel; in.B = B; in.x = x;
    double llama_moe_ram_read_gbs_fork(void);   // llama-moecache-fork.cpp (no header edit)
    in.ram = llama_moe_ram_read_gbs_fork();
    in.b_in = (double) model.hparams.n_embd * (hop_mode != 0 ? 2.0 : 4.0); in.b_out = (double) model.hparams.n_embd * (hop_mode == 1 ? 2.0 : 4.0);
    if (c_timed) { dsxn_timed_compute(in, c_us, att_meas > 0.0 ? att_meas : g_att_calc_us, att_meas > 0.0); }
    in.xb_a = g_xb_a; in.xb_b = g_xb_b;
    in.c0 = std::max(0.0, cells - (double) T);   // the cells before the pass: each range's attention by its tokens' position (dsxn_att_pos)
    in.held.assign(n, std::vector<double>(L, 0.0));
    for (int i = 0; i < n; ++i) { for (int il = 0; il < L; ++il) { in.held[i][il] = llama_moe_cache_resident_frac_fork(il, cards[i]); } }
    if (g_layer_order.empty()) {   // the layer tuner's order (split-balance=0), fixed at the first plan: the first helper's own layers first
        for (int il = 0; il < L; ++il) { if (E[il] > 0.0) { g_layer_order.push_back(il); } }
        std::stable_sort(g_layer_order.begin(), g_layer_order.end(), [&](int a, int b) { return in.held[0][a] > in.held[0][b]; });
        g_layer_rank.assign(L, -1);
        for (size_t r = 0; r < g_layer_order.size(); ++r) { g_layer_rank[g_layer_order[r]] = (int) r; }
    }
    dsxn_out so = dsxn_plan(in);
    if (moe_no_staging()) {   // the experts stream into the cache's blocks: a layer no split shares out runs on the expert card or on the card that holds it
        std::vector<int> home(L, -1);
        for (int il = 0; il < L; ++il) {
            const ggml_backend_dev_t d = llama_moe_cache_home_dev_fork(il);
            for (int i = 0; i < n && d; ++i) { if (cards[i] == d) { home[il] = i; } }
        }
        out.home = dsxn_split_home(in, home, so.s, so.t_split);
        if (out.home) { in.home = home; }
    }
    g_sched_in = in; g_sched_cells = cells; g_sched_swa.assign(L, 0.0);   // the one price of both planners calculates other passes with them (llama_dsplit_prices_fork)
    for (int il = 0; il < L; ++il) { if (model.hparams.is_swa(il)) { g_sched_swa[il] = (double) model.hparams.n_swa; } }
    g_sched_prune = passcalc_prune();
    if (model.arch == LLM_ARCH_DEEPSEEK41) {   // from the model's layers, until one of its graphs says
        std::vector<bool> ple(L);
        for (int il = 0; il < L; ++il) { ple[il] = model.hparams.is_ple(il); }
        const int pl = dsv41_prune_layer_fork(model.hparams.dsv41_kv_src.data(), L);
        if (dsv41_prune_allowed_fork(pl, L, model.hparams.dsv41_cand_src, ple)) { g_sched_prune = { pl, L, dsv41_keep_window_fork(pl, L, model.hparams.n_swa, 0) }; }
    }
    // both estimates scaled by what passes of this size (or the nearest measured size) measured against the model (g_calib_split_b, g_calib_one_b)
    const int    bk      = dsplit_bucket_of(T);
    g_one_raw_b[bk] = so.t_one / (double) T;
    const double c_one   = calib_near(g_calib_one_b, bk, 1.0);
    const double c_split = calib_near(g_calib_split_b, bk, g_split_calib.load());
    const double t_one   = so.t_one * c_one;
    // the split's estimate is scaled by what earlier split passes measured against their plan (llama_dsplit_report_fork); one card's estimate held to
    // within 4% (Qwen3.8-Flash-Next: 2603 / 2697 ms at 3k, 2038 / 2104 at 1.9k), the split's was 21-26% short (waits the model does not see)
    const double raw_split  = so.t_split;
    double       best_split = raw_split * c_split;
    // What the split costs after the prompt: its mirror copies of the dense weights sit in lent cache blocks, and the experts they displaced have to be
    // uploaded again before decode is back at full speed. How much of that a prompt really displaces grows with its length and saturates: the fraction of a
    // layer's experts that n tokens touch, 1 - (1 - k/E)^n (a 1-token prompt displaces nothing worth counting, a long one the whole lent area). The refill
    // is one more upload of the lent bytes over the expert card's link, charged to the split's time (one-off seconds, same unit as the pass).
    // Both are paid once per request, so they are spread over its passes (before every pass carried the whole refill: 63 times over in a 255k prompt).
    // The passes of the request so far are about cells / T (the call's cells include the earlier calls of the same prompt).
    const double n_pass = std::max(1.0, cells / std::max<double>(1.0, (double) T));
    best_split += g_mirror_fill_us.load() / n_pass;   // the copy of the dense weights into the lent blocks, before the first layer (see dsplit_update_fill)
    {
        const double touched = 1.0 - std::pow(1.0 - n_used / n_exp, (double) T);
        best_split += touched * dense_bytes / (B[x] * 1e3) * llama_moe_live_get("refill_weight") / n_pass;   // live: POST /moe/params
    }
    out.valid      = true;
    // clearly ahead after the calibration (20%), else one card: a split predicted 5-15% ahead measured slower on every Qwen3.8-Flash-Next size
    // suspect: 20 % were asked for because the plan leaves waits out; it keeps a cut away that is 15 % faster. Only --moe split-model=0 reads it; it goes with the old plan.
    out.split      = best_split > 0.0 && best_split < 0.80 * t_one;
    out.share      = 1.0 - so.s[x];   // the helpers' share of the tokens together
    out.t_one_ms   = t_one / 1e3;
    out.t_split_ms = best_split / 1e3;
    out.t_raw_ms   = raw_split / 1e3;
    out.t_add_ms   = (best_split - raw_split * c_split) / 1e3;
    out.fx        = dsxn_expert_shares(in);   // "dense split + experts": the shares that end the cards' expert chains together, on the dense split's token shares
    out.t_rawx_ms = dsxn_split_x_us(in, so.s, out.fx) / 1e3;
    // (with the stream into the cache's blocks the graph puts a layer with one part on the expert card: whole layers would be the dense split alone at another price)
    if (!moe_no_staging()) { const dsxn_layers_out lo = dsxn_split_layers_us(in, so.s); out.t_rawl_ms = lo.K > 0 ? lo.t / 1e3 : 0.0; out.xl_K = lo.K; }
    f_help.assign(L, 0.0);   // the plan keeps the experts on the expert card: experts on the helpers are a measured trial (the live balance)
    s_cards = so.s;
    dsplit_link_model(model, T);   // what the live balance models per card (dsplit_bal_step)
}

static void dsplit_tune_load(int b);   // below: a size settled by an earlier start
// ---- matmul latency per card, measured once before the first prompt --------------------
// The probe's matmul (a fixed Q4_K shape at 512 tokens, before the model is known) set the cards' compute ratio and, with no prompt pass timed yet, nothing
// else. Here each card of the split times ONE matmul shaped like the model's largest dense weight (its type, its width; a zeroed weight: the speed does not
// depend on the values) at two token counts. The slope between them is the card's cost per token at a prompt pass's size (one count alone mixes in the fixed
// launch and weight-read cost, which dominates at few tokens). Result: weight bytes x tokens per second per card, in g_mm_rate; about 100 MB of VRAM for a
// few milliseconds. A card whose buffers cannot be allocated keeps the probe's rate.
static std::map<ggml_backend_dev_t, double> g_mm_rate;   // under g_plan_mu
// The card's weight read rate (bytes/s): the same two matmul timings through 0 tokens, the weight read alone (Qwen3.8-Flash-Next on a 3090: 34 us for
// 22 MB, 650 GB/s). What a pass pays per weight byte when its tokens are few: the decode chain's 4-token chunks read every token's experts at this rate.
static std::map<ggml_backend_dev_t, double> g_mm_read;   // under g_plan_mu
// The timing runs when the first context is created - at startup that is the parameter fit, which mutes the log - so its lines are kept here and printed once
// at the first prompt decision (llama_dsplit_decide_fork), where fork/run.py reads them (the attention layer kinds go to models.ini).
static std::string g_bench_log;   // under g_plan_mu
static bool        g_bench_logged = false;
#define BENCH_LOG(...) do { const std::string bl_ = format(__VA_ARGS__); g_bench_log += bl_; LLAMA_LOG_WARN("%s", bl_.c_str()); } while (0)
// attention per card: one flash-attention
// op of the model's first full-attention layer (its heads and head sizes; MLA: the compressed cache, one KV head) for ATT_T query tokens over 2k, 8k and 32k cells,
// fitted exactly by t(c) = a + b c + g c^2 (us for ATT_T tokens, one layer). b is the cost per cell, g what grows faster than the cells (cache effects; ~0 when
// attention is linear per token). The per-token cost of a layer at c cells is t(c) / ATT_T.
struct dsplit_att_fit { double a = 0.0, b = 0.0, g = 0.0; bool ok = false; };
// --moe att-shapes=0: one probed layer (the first full-attention one) stands for every attention layer, in both attention probes and every sum over them, as.
// Default: one probe per distinct shape.
static bool dsplit_att_per_shape() {
    const bool on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("att-shapes"); return !e || atoi(e) != 0; });
    return on;
}
// One fit per distinct attention shape (att_shapes) and each layer's shape: a layer is priced from its own shape's fit. Gemma 4 31B's 50 window layers have
// 256-wide heads, its 10 full layers 512-wide ones: an answer token measured 41 us for a window layer at 1536 cells (0.017 to 0.027 us a cell) and 174 us for
// a full layer at 16384 (0.011 us a cell), so the full layer's fit does not price a window layer.
struct dsplit_att_fits {
    std::vector<dsplit_att_fit> fit;   // per shape
    std::vector<int>            of;    // each layer's shape, -1: recurrent
    // the fit of layer il, nullptr: none. One shape: that one for every layer asked (also a second model's, as when one probed layer stood for all)
    const dsplit_att_fit * at(int il) const {
        const int s = fit.size() == 1 ? 0 : il >= 0 && (size_t) il < of.size() ? of[il] : -1;
        return s >= 0 && (size_t) s < fit.size() && fit[s].ok ? &fit[s] : nullptr;
    }
};
static std::map<ggml_backend_dev_t, dsplit_att_fits> g_att_fit;   // under g_plan_mu
static std::map<ggml_backend_dev_t, att_sums> g_att_sum;   // each card's attention over the prompt's positions, whole model, from the start's probe; under g_plan_mu
static constexpr int64_t ATT_T = 512;
static std::atomic<int64_t> g_att_block { 0 };
// --moe swa-block=N: N queries per block of a sliding-window layer, 0 off; -1: not set
static int64_t att_block_by_hand() {
    return llama_live_opt([]() -> int64_t { const char * e = llama_moe_get_opt("swa-block"); return e ? (int64_t) atoll(e) : (int64_t) -1; });
}
// queries per block of a sliding-window layer (0: no blocks, the attention was not measured), by hand as above
int64_t llama_dsplit_att_block_fork() {
    const int64_t fix = att_block_by_hand();
    return fix >= 0 ? fix : g_att_block.load(std::memory_order_relaxed);
}
// ... of layer il: none for a layer in RAM, unless set by hand. Its cells are sent to the card for a long pass, and every block would send its window's part again (Gemma 4 31B on an 8 GB card,
// 42 of 60 layers in RAM: 2304 tokens 8.9 s in blocks, 8.1 without)
int64_t llama_dsplit_att_block_layer_fork(const llama_model & model, int il) {
    return att_block_by_hand() < 0 && ggml_backend_dev_type(model.dev_layer(il)) == GGML_BACKEND_DEVICE_TYPE_CPU ? 0 : llama_dsplit_att_block_fork();
}
// --moe window-blocks=0: the window layers of DeepSeek V4's graph (ERNIE 5.5 too) attend over their whole pass, as earlier; the graph and the pass planner ask here
bool llama_window_blocks_fork() {
    const bool on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("window-blocks"); return !e || atoi(e) != 0; });
    return on;
}
// --moe attn-ranges=0: in a dense split pass of DeepSeek V4's graph (ERNIE 5.5 too) a layer's attention with its matrices runs whole on the card that holds the
// layer's KV, as earlier: the other card waited there, half of every pass (ERNIE 5.5, 11.5k tokens: 9.1 and 7.8 s of 18.5 s). On: every card attends for
// its own tokens
bool llama_attn_ranges_fork() {
    const bool on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("attn-ranges"); return !e || atoi(e) != 0; });
    return on;
}
static bool g_mm_done = false;
static double dsplit_mm_rate(ggml_backend_dev_t d) {
    auto it = g_mm_rate.find(d);
    if (it != g_mm_rate.end() && it->second > 0.0) { return it->second; }
    const auto * p = llama_gpu_probe_find_fork(d);
    return p ? (p->compute_sust > 0.0 ? p->compute_sust : p->compute) : 0.0;
}
// ---- sparse attention gate (models whose attention selects cells: an indexer's top-k, hp.indexer_top_k > 0) ---------------------------------------------
// Their attention runs with n_kv_max = the selection (glm5-next, qwen4exp), and the CUDA kernel gathers just those cells - but only from a K/V length its own
// rule fixes (max(4096, 2 x queries per tile x selection): ~33k cells for GLM-5.3-Flash prompt passes). Below that it attends to every cell with a mask, and
// the cost per token grows with the context: GLM 3.0 on an RTX 3090, 1302 us per token at 24-33k cells on the masked path, 924 at 33-42k on the gather.
// Here both paths are timed at load for the model's attention (its heads and head sizes) at 4k, 8k, 16k and 32k cells, over a mask that gives every
// query its own scattered selection, as a prompt's are (llama_sparse_probe_cell_fork), and
// the gate is set where the gather starts to win (interpolated), the largest over the cards. --moe sparse-gate=0: the kernel's own rule.
// The probe's selections overlap by chance only, the real ones of neighbouring queries more: every prompt pass counts the cells of its 8-query lists (the CUDA
// backend sums the counts of the gather's compaction, or of a count-only pass over the mask on the masked path, into host memory: no sync), and the gate is
// picked again from the probe's times with the gather scaled to the measured lists (llama-sparsegate-fork.h). Until a pass measured them (the state file
// holds the last value of this model, cards and build when --moe planner-state=1) the probe's own lists decide, as before.
// Qwen4-35B-A3B 16k prompt, RTX 3090: real lists 1.75-1.83x top-k, the gather 117 against 226 ms a layer masked; the probe's lists made it lose at 16k.
struct sparse_probe_t { std::string dev; int64_t C[4]; double td[4], ts[4], lp[4]; int kn = 0; };
static std::mutex g_sparse_mu;
static std::vector<sparse_probe_t> g_sparse_probe;   // under g_sparse_mu: one per measured card
static int64_t g_sparse_nsel = 0;                     // the selection of a list's query at the probe's longest length
static double g_sparse_overlap = 0.0;                 // the lists' mean cells over the selection, 0: not measured
static uint64_t g_sparse_seen[2] = {};                // the backend's counts (cells, lists) at the last pick
static std::atomic<int32_t> g_sparse_min{0};
static std::string g_sparse_section;                 // the model's state section: its hot map's (run.py -gh carries the line with the map), under g_sparse_mu
std::string llama_moe_shipped_hot_path_fork(const std::string & section);   // llama-moecache-fork.cpp: hotmaps/<section>.ini beside the program
using sparse_lists_fn_t = void (*)(unsigned long long *);
static std::atomic<sparse_lists_fn_t> g_sparse_lists_fn{nullptr};

static void sparse_lists_read(ggml_backend_dev_t d, uint64_t out[2]) {
    out[0] = out[1] = 0;
    if (g_sparse_lists_fn.load() == nullptr && d != nullptr) {
        if (ggml_backend_reg_t r = ggml_backend_dev_backend_reg(d)) {
            g_sparse_lists_fn = (sparse_lists_fn_t) ggml_backend_reg_get_proc_address(r, "ggml_backend_cuda_fa_lists_fork");
        }
    }
    if (sparse_lists_fn_t f = g_sparse_lists_fn.load()) { unsigned long long v[2] = {}; f(v); out[0] = v[0]; out[1] = v[1]; }
}

// the gate of every measured card from its probe and the overlap known now; one line with the overlap, its source, the pick and the times. Under g_sparse_mu
static void sparse_gate_pick(const char * source) {
    static const char * const CK[4] = { "4k", "8k", "16k", "32k" };
    bool all = !g_sparse_probe.empty();
    int32_t mx = 0;
    std::string tm;
    for (const auto & p : g_sparse_probe) {
        const int32_t gate = llama_sparse_gate_pick_fork(p.C, p.td, p.ts, p.lp, p.kn, g_sparse_overlap, g_sparse_nsel);
        all = all && gate > 0;
        mx  = std::max(mx, gate);
        tm += (tm.empty() ? "" : "; ") + p.dev + ": masked / gather";
        for (int k = 0; k < p.kn; ++k) {
            tm += format(" %.0f/%.0f us at %s", p.td[k], llama_sparse_gather_us_fork(p.ts[k], p.lp[k], p.C[k], g_sparse_overlap, g_sparse_nsel), CK[k]);
        }
        tm += gate > 0 ? format(", from %d cells", gate) : std::string(", never");
    }
    g_sparse_min = all ? mx : 0;
    LLAMA_LOG_WARN("sparse attention gate: list overlap %s (%s), selection %lld cells: %s: the gather from %s\n",
            g_sparse_overlap > 0.0 ? format("%.2fx the selection", g_sparse_overlap).c_str() : "not measured, the probe's own lists", source,
            (long long) g_sparse_nsel, tm.c_str(), g_sparse_min.load() > 0 ? format("%d cells", g_sparse_min.load()).c_str() : "no length (the kernel's own rule)");
}

int32_t llama_dsplit_sparse_min_fork() {
    const bool on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("sparse-gate"); return !e || atoi(e) != 0; });
    // --moe sparse-min=N: the gather from N cells, whatever the load-time bench measured (dev: the gather on real selections)
    const int32_t forced = llama_live_opt([]() -> int32_t { const char * e = llama_moe_get_opt("sparse-min"); return e ? atoi(e) : 0; });
    if (forced > 0) { return forced; }
    if (!on) { return 0; }
    if (g_sparse_lists_fn.load() != nullptr) {   // the lists the passes since the last pick counted (read when a graph is built: the previous pass ran)
        std::lock_guard<std::mutex> lk(g_sparse_mu);
        uint64_t v[2];
        sparse_lists_read(nullptr, v);
        if (!g_sparse_probe.empty() && v[1] > g_sparse_seen[1] && v[0] >= g_sparse_seen[0]) {
            const double ov = llama_sparse_overlap_fork(v[0] - g_sparse_seen[0], v[1] - g_sparse_seen[1], g_sparse_nsel);
            g_sparse_seen[0] = v[0];
            g_sparse_seen[1] = v[1];
            if (ov > 0.0) {
                g_sparse_overlap = ov;
                if (!g_sparse_section.empty()) { moe_state_set(g_sparse_section, { { "sparse.overlap", format("%.4f", ov) } }); }   // beside the hot map: the next start picks from it
                sparse_gate_pick("this pass");
            }
        }
    }
    return g_sparse_min.load();
}

// one prompt pass: the gate from the probe with the masked pass priced at the cells its n_q queries see of n_kv (llama_sparse_gather_wins_fork). The gather
// is taken when it wins on every measured card (as the gate's largest length). Returns the K/V length for ggml_flash_attn_ext_set_sparse_min: 1 = the gather,
// n_kv + 1 = the masked pass; --moe sparse-min=N, sparse-gate=0 and --moe sparse-visible=0 (the gate's one length, priced at every cell) keep their rule
int32_t llama_dsplit_sparse_min_pass_fork(int64_t n_kv, int64_t n_q) {
    const int32_t g = llama_dsplit_sparse_min_fork();
    const bool on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("sparse-visible"); return !e || atoi(e) != 0; });
    static const bool forced = llama_moe_get_opt("sparse-min") != nullptr;
    if (!on || forced || g <= 0 || n_kv <= 0) { return g; }
    std::lock_guard<std::mutex> lk(g_sparse_mu);
    if (g_sparse_probe.empty()) { return g; }
    bool wins = true;
    for (const auto & p : g_sparse_probe) {
        wins = wins && llama_sparse_gather_wins_fork(p.C, p.td, p.ts, p.lp, p.kn, g_sparse_overlap, g_sparse_nsel, n_kv, n_q);
    }
    const int32_t pick = wins ? 1 : (int32_t) std::min<int64_t>(n_kv + 1, INT32_MAX);
    static std::atomic<int> logged{0};
    if (((wins ? 1 : 0) != (n_kv >= g ? 1 : 0)) && logged.fetch_add(1) < 4) {
        LLAMA_LOG_WARN("sparse attention gate: a pass of %lld queries over %lld cells sees %.0f%% of them: the %s, not the %s of the one length (%d cells)\n",
                (long long) n_q, (long long) n_kv, 100.0 * llama_sparse_visible_share_fork(n_kv, n_q), wins ? "gather" : "masked pass",
                wins ? "masked pass" : "gather", g);
    }
    return pick;
}
static void dsplit_sparse_bench(const llama_model & model, ggml_backend_dev_t d, ggml_backend_t be, int64_t hsk, int64_t hsv, int64_t nh, int64_t nkv, bool mla) {
    const auto & hp = model.hparams;
    if (hp.indexer_top_k == 0) { return; }
    const int64_t kpool = std::max<int64_t>(1, hp.indexer_kpool);
    const int64_t C[4] = { 4096, 8192, 16384, 32768 };
    double td[4], ts[4], lp[4] = {};
    int64_t nsel_last = 0;
    int kn = 0;   // lengths measured: the first where the gather wins ends it, the gate needs no longer one (DS: wins at 4k, the 8k-32k timings took 0.8 s per card)
    for (int k = 0; k < 4; ++k) {
        const int64_t n_pool = C[k] / kpool;
        const int64_t n_sel  = kpool * std::min<int64_t>(n_pool, (int64_t) hp.indexer_top_k / kpool) + (hp.indexer_kpool_select_tail ? kpool - 1 : 0);
        nsel_last = n_sel;
        ggml_init_params ip = { 16 * ggml_tensor_overhead() + 3 * ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hsk, ATT_T, nh, 1);
        ggml_tensor * kt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hsk, C[k], nkv, 1);
        ggml_tensor * vt = mla ? ggml_view_4d(ctx, kt, hsv, C[k], nkv, 1, kt->nb[1], kt->nb[2], kt->nb[3], 0)
                               : ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hsv, C[k], nkv, 1);
        ggml_tensor * m  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, C[k], ATT_T, 1, 1);
        const float scale = 1.0f / sqrtf((float) hsk);
        ggml_tensor * fd = ggml_flash_attn_ext(ctx, q, kt, vt, m, scale, 0.0f, 0.0f);
        ggml_tensor * fs = ggml_flash_attn_ext(ctx, q, kt, vt, m, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_n_kv_max(fs, (int32_t) n_sel);
        ggml_flash_attn_ext_set_sparse_min(fs, 1);   // the gather whatever the length
        ggml_cgraph * gd = ggml_new_graph(ctx); ggml_build_forward_expand(gd, fd);
        ggml_cgraph * gs = ggml_new_graph(ctx); ggml_build_forward_expand(gs, fs);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        td[k] = ts[k] = 1e30;
        if (buf) {
            ggml_backend_buffer_clear(buf, 0);
            std::vector<ggml_fp16_t> mh((size_t) C[k] * ATT_T, ggml_fp32_to_fp16(-INFINITY));
            for (int64_t r = 0; r < ATT_T; ++r) {
                for (int64_t j = 0; j < n_sel; ++j) { mh[(size_t) (r * C[k] + llama_sparse_probe_cell_fork(r, j, n_sel, C[k], kpool))] = ggml_fp32_to_fp16(0.0f); }
            }
            ggml_backend_tensor_set(m, mh.data(), 0, mh.size() * sizeof(ggml_fp16_t));
            ggml_cgraph * g2[2] = { gd, gs };
            double * t2[2] = { &td[k], &ts[k] };
            uint64_t l0[2] = {}, l1[2] = {};
            for (int a = 0; a < 2; ++a) {
                if (a == 1) { sparse_lists_read(d, l0); }
                for (int r = 0; r < 2; ++r) { ggml_backend_graph_compute(be, g2[a]); }
                ggml_backend_synchronize(be);
                for (int r = 0; r < 5; ++r) {
                    const int64_t t0 = ggml_time_us();
                    ggml_backend_graph_compute(be, g2[a]);
                    ggml_backend_synchronize(be);
                    *t2[a] = std::min(*t2[a], (double) (ggml_time_us() - t0));
                }
            }
            sparse_lists_read(d, l1);
            lp[k] = l1[1] > l0[1] ? (double) (l1[0] - l0[0]) / (double) (l1[1] - l0[1]) : 0.0;   // 0 (no counts from this backend): its time unscaled
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
        if (!buf) { BENCH_LOG("split planner: sparse attention gate on %s not measured (no buffer at %lld cells)\n", ggml_backend_dev_name(d), (long long) C[k]); return; }
        kn = k + 1;
        if (ts[k] < td[k]) { break; }
    }
    // the gate: where the gather starts to win (llama_sparse_gate_pick_fork), over every card measured, with the overlap stored for this model or measured since
    std::lock_guard<std::mutex> lk(g_sparse_mu);
    sparse_probe_t p;
    p.dev = ggml_backend_dev_name(d);
    p.kn  = kn;
    for (int k = 0; k < kn; ++k) { p.C[k] = C[k]; p.td[k] = td[k]; p.ts[k] = ts[k]; p.lp[k] = lp[k]; }
    g_sparse_probe.push_back(p);
    g_sparse_nsel = nsel_last;
    // the overlap a pass of this model measured before: the line beside its hot map (the state section; a -gh map carries it into a clean state), else the
    // program's shipped map of the model (hotmaps/<section>.ini), else none (the probe's own lists until this process's first prompt pass)
    const char * source = g_sparse_overlap > 0.0 ? "measured in this process" : "none yet";
    g_sparse_section = moe_state_section(model);
    std::string sv;
    if (g_sparse_overlap <= 0.0 && moe_state_get(g_sparse_section, "sparse.overlap", sv) && atof(sv.c_str()) > 0.0) {
        g_sparse_overlap = atof(sv.c_str());
        source = "the model's hot map (state section)";
    }
    if (g_sparse_overlap <= 0.0) {
        const std::string path = llama_moe_shipped_hot_path_fork(g_sparse_section);
        std::ifstream in(path);
        for (std::string line; in && std::getline(in, line); ) {
            if (line.compare(0, 14, "sparse.overlap") == 0 && line.find('=') != std::string::npos) {
                g_sparse_overlap = std::max(0.0, atof(line.c_str() + line.find('=') + 1));
                source = g_sparse_overlap > 0.0 ? "the shipped hot map" : source;
            }
        }
    }
    sparse_lists_read(d, g_sparse_seen);   // the passes count from here: the probe's lists are no prompt's
    BENCH_LOG("split planner: sparse attention probe on %s (selection %lld cells, %lld query heads, K %lld V %lld%s, %lld tokens): %d lengths, the probe's lists %.0f cells "
                   "at the last\n", ggml_backend_dev_name(d), (long long) nsel_last, (long long) nh, (long long) hsk, (long long) hsv, mla ? ", MLA" : "",
            (long long) ATT_T, kn, kn > 0 ? lp[kn - 1] : 0.0);
    sparse_gate_pick(source);
}

static void dsplit_att_bench_shape(const llama_model & model, ggml_backend_dev_t d, ggml_backend_t be, int il, bool sparse, bool block, dsplit_att_fit & fit);
static void dsplit_att_bench(const llama_model & model, ggml_backend_dev_t d, ggml_backend_t be) {
    const auto & hp = model.hparams;
    {   // which layers grow with the context, from the GGUF (run.py stores the line in models.ini)
        static const llama_model * said = nullptr;
        if (said != &model) {
            said = &model;
            int full = 0, swa = 0, lin = 0;
            for (uint32_t i = 0; i < hp.n_layer(); ++i) { if (hp.is_recr(i)) { lin++; } else if (hp.is_swa(i)) { swa++; } else { full++; } }
            BENCH_LOG("split planner: attention layers: %d full (grow with the context), %d sliding-window (window %u), %d linear (no context term), sparse top-k %u%s\n",
                    full, swa, hp.n_swa, lin, hp.indexer_top_k,
                    hp.indexer_top_k > 0 ? " (the attention gathers only the selected cells above the sparse gate, dsplit_sparse_bench)" : "");
        }
    }
    // one probe per distinct shape of the attention layers, at the shape's first full-attention layer, else its first layer (one shape: the layer and the
    // numbers of the one-layer probe)
    std::vector<att_layer> layers(hp.n_layer());
    for (uint32_t i = 0; i < hp.n_layer(); ++i) {
        att_layer & l = layers[i];
        l.recr = hp.is_recr(i);
        if (!l.recr) { l.swa = hp.is_swa(i); l.n_head = (int) hp.n_head(i); l.n_head_kv = (int) hp.n_head_kv(i); l.head_k = (int) hp.n_embd_head_k(i); l.head_v = (int) hp.n_embd_head_v(i); }
    }
    std::vector<int> of;
    const std::vector<att_shape> shapes = att_shapes(layers, &of, dsplit_att_per_shape());
    if (shapes.empty()) { return; }   // no attention layer (all recurrent): nothing grows with the context
    dsplit_att_fits & fits = g_att_fit[d];
    fits.fit.assign(shapes.size(), dsplit_att_fit());
    fits.of = of;
    size_t first = 0;   // the shape of the model's first full-attention layer (else of its first attention layer): the sparse gate is measured with it
    int    n_swa = 0;
    for (size_t s = 0; s < shapes.size(); ++s) {
        if (shapes[s].first_full >= 0 && (shapes[first].first_full < 0 || shapes[s].first_full < shapes[first].first_full)) { first = s; }
        n_swa += shapes[s].n_swa;
    }
    for (size_t s = 0; s < shapes.size(); ++s) {
        // the block of the window layers comes from the shapes that have window layers (a model without any: as before, never read)
        dsplit_att_bench_shape(model, d, be, shapes[s].layer(), s == first, n_swa == 0 || shapes[s].n_swa > 0, fits.fit[s]);
        if (shapes.size() > 1) {
            BENCH_LOG("split planner: attention shape %zu of %zu on %s: the latency of layer %d prices %d full and %d sliding-window layers (%d heads / %d KV heads, K %d V %d; "
                      "--moe att-shapes=0: one shape for all, as before)\n", s + 1, shapes.size(), ggml_backend_dev_name(d), shapes[s].layer(), shapes[s].n_full, shapes[s].n_swa,
                      shapes[s].n_head, shapes[s].n_head_kv, shapes[s].head_k, shapes[s].head_v);
        }
    }
}
// the probe of one attention shape at its layer il; fit: its curve (not ok: not measured)
static void dsplit_att_bench_shape(const llama_model & model, ggml_backend_dev_t d, ggml_backend_t be, int il, bool sparse, bool block, dsplit_att_fit & fit) {
    const auto & hp = model.hparams;
    // MLA by its cache rows too: [kv latent | rope], V the latent (ERNIE 5.5 is no is_mla() model but its full layers read V from K that way); its rows carry the indexer key behind them (704), the attention reads the first 576
    const bool mla = hp.is_mla() || (hp.n_lora_kv > 0 && hp.n_embd_head_k(il) >= hp.n_lora_kv + hp.n_rot());
    const int64_t hsk = mla ? (int64_t) (hp.n_lora_kv + hp.n_rot()) : (int64_t) hp.n_embd_head_k(il);
    const int64_t hsv = mla ? (int64_t) hp.n_lora_kv : (int64_t) hp.n_embd_head_v(il);
    const int64_t nh = hp.n_head(il), nkv = mla ? 1 : std::max<int64_t>(1, hp.n_head_kv(il));
    if (hsk <= 0 || hsv <= 0 || nh <= 0) { return; }
    const int64_t C[3] = { 2048, 8192, 32768 };
    ggml_init_params ip = { 24 * ggml_tensor_overhead() + 4 * ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hsk, ATT_T, nh, 1);
    ggml_cgraph * g[3];
    for (int k = 0; k < 3; ++k) {
        ggml_tensor * kt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hsk, C[k], nkv, 1);
        ggml_tensor * vt = mla ? ggml_view_4d(ctx, kt, hsv, C[k], nkv, 1, kt->nb[1], kt->nb[2], kt->nb[3], 0)
                               : ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hsv, C[k], nkv, 1);
        ggml_tensor * m  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, C[k], ATT_T, 1, 1);   // all zero: every cell visible
        g[k] = ggml_new_graph(ctx);
        ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, kt, vt, m, 1.0f / sqrtf((float) hsk), 0.0f, 0.0f);
        if (!ggml_backend_dev_supports_op(d, fa)) {   // a shape the backend has no kernel for: no timing, not an abort at load (ERNIE 5.5)
            BENCH_LOG("split planner: attention probe skipped: %s has no flash attention for K %lld, V %lld\n", ggml_backend_dev_name(d), (long long) hsk, (long long) hsv);
            ggml_free(ctx);
            return;
        }
        ggml_build_forward_expand(g[k], fa);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    double t[3] = { 1e30, 1e30, 1e30 };
    if (buf) {
        ggml_backend_buffer_clear(buf, 0);
        for (int k = 0; k < 3; ++k) {
            for (int r = 0; r < 2; ++r) { ggml_backend_graph_compute(be, g[k]); }   // warm (the card is at its sustained clocks from the matmul loop)
            ggml_backend_synchronize(be);
            double v[5];
            for (double & x : v) {
                const int64_t t0 = ggml_time_us();
                ggml_backend_graph_compute(be, g[k]);
                ggml_backend_synchronize(be);
                x = (double) (ggml_time_us() - t0);
            }
            std::sort(v, v + 5);
            t[k] = v[2];   // the median: a card at its power limit runs one of five at full clock now and then (100 W: 32k cells 10.2 ms once, 41.7 else, less than 8k), and the fastest gave no block at all
        }
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
    if (!buf) { BENCH_LOG("split planner: attention latency on %s not measured (no buffer)\n", ggml_backend_dev_name(d)); return; }
    // exact quadratic through the three points (divided differences)
    const double d1 = (t[1] - t[0]) / (double) (C[1] - C[0]), d2 = (t[2] - t[1]) / (double) (C[2] - C[1]);
    dsplit_att_fit f;
    f.g = (d2 - d1) / (double) (C[2] - C[0]);
    f.b = d1 - f.g * (double) (C[0] + C[1]);
    f.a = t[0] - f.b * (double) C[0] - f.g * (double) C[0] * (double) C[0];
    f.ok = f.b > 0.0 || f.g > 0.0;
    fit = f;
    // the block of a sliding-window layer that attends in blocks (llama_kv_block_size_fork): the op's fixed cost against a cell's, the largest over the cards
    if (block)  { g_att_block = std::max<int64_t>(g_att_block, llama_kv_block_size_fork(f.a, f.b / (double) ATT_T, 256)); }
    if (sparse) { dsplit_sparse_bench(model, d, be, hsk, hsv, nh, nkv, mla); }
    BENCH_LOG("split planner: attention latency on %s (layer %d, %lld heads / %lld KV heads, K %lld V %lld%s, %lld tokens): %.0f / %.0f / %.0f us at 2k / 8k / 32k cells: "
                   "t(c) = %.1f + %.5f c + %.3g c^2 us, %.4f us per token per cell (at 32k cells %.0f%% of it from the c^2 term)\n",
            ggml_backend_dev_name(d), il, (long long) nh, (long long) nkv, (long long) hsk, (long long) hsv, mla ? ", MLA" : "", (long long) ATT_T, t[0], t[1], t[2],
            f.a, f.b, f.g, f.b / (double) ATT_T, t[2] > 0.0 ? 100.0 * f.g * 32768.0 * 32768.0 / t[2] : 0.0);
}
// --moe kv-keep-experts by time (kv_fit_select): what one layer's attention costs per KV type ([0] f16, [1] q8_0), as the graph runs it:
// - the cache's layout: K and V of all the card's attention layers are rows of one record per cell (kv-token-major), each layer's K / V a strided view of it;
// - the write: a pass's K and V rows set into the cache (set_rows, quantized for q8_0) before the attention reads them;
// - the flash-attention op on that view, a prompt pass of KVX_PP_T query tokens and a decode step of one.
// Timed at 2k, 8k, 32k, 128k and 256k cells up to the model's context (the prompt shape to 32k: a pass at 256k takes seconds), the median of 5 after 2 warm runs.
// A first probe (contiguous K/V, 512 tokens, no write) put q8_0 at +1% where the two-card machine Qwen3.8 12k lost 17% of its prompt speed with q8_0.
static constexpr int64_t KVX_PP_T = 4096;
// One curve set per distinct attention shape (att_shapes) and each layer's shape (-1: recurrent): a layer is priced from its own shape's curves (Gemma 4 31B:
// 256-wide heads in its 50 window layers, 512-wide in its 10 full layers). Stored only when every shape was timed.
struct dsplit_att_kv { std::vector<kvx_att_pts> pts; std::vector<int> of; };
static std::map<ggml_backend_dev_t, dsplit_att_kv> g_att_kv;   // under g_plan_mu
static void dsplit_att_kv_bench_shape(const llama_model & model, ggml_backend_dev_t d, ggml_backend_t be, int il, int n_l, int64_t rec_e, const std::vector<int64_t> & cells, kvx_att_pts & pts);
// What one more cell costs a one-token pass on a model the probe below does not time (MLA layout: f16 only, so nothing to compare with q8_0, and g_att_kv
// stays empty for the KV tier rule and the pass planner). Without it the decode pad (llama-kvpad-fork.h) read "no probe" as its input and fell back to the
// rebuild share alone: GLM 5.3 Flash 226.1 ms a rebuild against 282.32 ms a token went from 1024 to 256, the size with the most rebuilds.
// One flash-attention op per attention shape in the cache's layout (K rows [latent | rope], V the latent, one KV head), one query token, f16, every cell
// visible, at 2048 and 8192 cells, the median of 5 after 2 warm runs. Both counts are read whole (no selection is set), so the slope is one read's and not
// the step between two kernels. This is the read of a pass below the sparse gather's start; above it the attention reads only its selection, so the slope
// is the upper end there. us[s]: us a cell for one layer of shape s; stored only when every shape gave a rising time. --moe pad-cell-any=0: not timed.
struct dsplit_att_cell { std::vector<double> us; std::vector<int> of; };
static std::map<ggml_backend_dev_t, dsplit_att_cell> g_att_cell;   // under g_plan_mu
static void dsplit_att_cell_bench(const llama_model & model, ggml_backend_dev_t d, ggml_backend_t be, const std::vector<int> & at, const std::vector<int> & of) {
    const bool on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("pad-cell-any"); return !e || atoi(e) != 0; });
    if (!on) { return; }
    const auto & hp = model.hparams;
    const int64_t C[2] = { 2048, 8192 };
    dsplit_att_cell cell;
    cell.of = of;
    for (const int il : at) {
        const bool mla = hp.is_mla() || (hp.n_lora_kv > 0 && hp.n_embd_head_k(il) >= hp.n_lora_kv + hp.n_rot());
        const int64_t hsk = mla ? (int64_t) (hp.n_lora_kv + hp.n_rot()) : (int64_t) hp.n_embd_head_k(il);
        const int64_t hsv = mla ? (int64_t) hp.n_lora_kv : (int64_t) hp.n_embd_head_v(il);
        const int64_t nh = hp.n_head(il), nkv = mla ? 1 : std::max<int64_t>(1, hp.n_head_kv(il));
        if (hsk <= 0 || hsv <= 0 || nh <= 0) { return; }
        ggml_init_params ip = { 16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hsk, 1, nh, 1);
        ggml_cgraph * g[2];
        for (int k = 0; k < 2; ++k) {
            ggml_tensor * kt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hsk, C[k], nkv, 1);
            ggml_tensor * vt = mla ? ggml_view_4d(ctx, kt, hsv, C[k], nkv, 1, kt->nb[1], kt->nb[2], kt->nb[3], 0)
                                   : ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hsv, C[k], nkv, 1);
            ggml_tensor * m  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, C[k], 1, 1, 1);   // all zero: every cell visible
            ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, kt, vt, m, 1.0f / sqrtf((float) hsk), 0.0f, 0.0f);
            if (!ggml_backend_dev_supports_op(d, fa)) {   // a shape the backend has no kernel for: no timing, not an abort at load
                BENCH_LOG("decode pad: one-token attention probe skipped: %s has no flash attention for K %lld, V %lld\n", ggml_backend_dev_name(d), (long long) hsk, (long long) hsv);
                ggml_free(ctx);
                return;
            }
            g[k] = ggml_new_graph(ctx);
            ggml_build_forward_expand(g[k], fa);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        double t[2] = { 0.0, 0.0 };
        if (buf) {
            ggml_backend_buffer_clear(buf, 0);
            for (int k = 0; k < 2; ++k) {
                for (int r = 0; r < 2; ++r) { ggml_backend_graph_compute(be, g[k]); }
                ggml_backend_synchronize(be);
                double tr[5];
                for (int r = 0; r < 5; ++r) {
                    const int64_t t0 = ggml_time_us();
                    ggml_backend_graph_compute(be, g[k]);
                    ggml_backend_synchronize(be);
                    tr[r] = (double) (ggml_time_us() - t0);
                }
                std::sort(tr, tr + 5);
                t[k] = tr[2];
            }
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
        if (!buf) { BENCH_LOG("decode pad: one-token attention probe on %s not measured (no buffer)\n", ggml_backend_dev_name(d)); return; }
        const double us = (t[1] - t[0]) / (double) (C[1] - C[0]);
        BENCH_LOG("decode pad: one-token attention probe on %s (layer %d, %lld heads / %lld KV heads, K %lld V %lld%s, f16, median of 5): %.0f us at %lld cells, %.0f us at "
                  "%lld cells: %.5f us a cell for one layer%s\n", ggml_backend_dev_name(d), il, (long long) nh, (long long) nkv, (long long) hsk, (long long) hsv,
                  mla ? ", MLA" : "", t[0], (long long) C[0], t[1], (long long) C[1], us, us > 0.0 ? "" : " (no rising time: not used)");
        if (!(us > 0.0)) { return; }   // the larger read was not slower: timing noise, no cost of a cell
        cell.us.push_back(us);
    }
    g_att_cell[d] = cell;
}
// What one more cell costs a one-token pass of the whole model (us), from the probe above on the card the experts run on (the last of the split's cards, as
// llama_dsplit_att_kv_fork): each shape's slope times its layers that read every cell (a sliding window's read stays at its window, a recurrent layer reads
// none). 0: no layer reads every cell, a calculated fact that needs no probe (not said of a model with a sparse selection, indexer_top_k > 0: its window
// layers also read cells selected from the whole context). Below 0: no value.
double llama_dsplit_att_cell_us_fork(const llama_model & model) {
    {
        int n_all = 0;   // the layers that read every cell
        for (uint32_t i = 0; i < model.hparams.n_layer(); ++i) { n_all += !model.hparams.is_recr(i) && !model.hparams.is_swa(i) ? 1 : 0; }
        if (n_all == 0) { return model.hparams.indexer_top_k == 0 ? 0.0 : -1.0; }
    }
    std::lock_guard<llama_checked_mutex> lk(g_plan_mu);
    const dsplit_att_cell * c = nullptr;
    for (auto it = g_cards.rbegin(); it != g_cards.rend() && !c; ++it) {
        auto f = g_att_cell.find(*it);
        if (f != g_att_cell.end()) { c = &f->second; }
    }
    if (!c && !g_att_cell.empty()) { c = &g_att_cell.begin()->second; }
    const auto & hp = model.hparams;
    if (!c || c->us.empty() || (c->us.size() > 1 && c->of.size() != hp.n_layer())) { return -1.0; }   // one shape: every attention layer of this model
    double us = 0.0;
    for (uint32_t i = 0; i < hp.n_layer(); ++i) {
        if (hp.is_recr(i) || hp.is_swa(i)) { continue; }
        const int s = c->us.size() == 1 ? 0 : c->of[i];
        if (s < 0 || (size_t) s >= c->us.size()) { return -1.0; }
        us += c->us[s];
    }
    return us;
}
static void dsplit_att_kv_bench(const llama_model & model, ggml_backend_dev_t d, ggml_backend_t be) {
    const auto & hp = model.hparams;
    std::vector<att_layer> layers(hp.n_layer());
    for (uint32_t i = 0; i < hp.n_layer(); ++i) {
        att_layer & l = layers[i];
        l.recr = hp.is_recr(i);
        if (!l.recr) { l.swa = hp.is_swa(i); l.n_head = (int) hp.n_head(i); l.n_head_kv = (int) hp.n_head_kv(i); l.head_k = (int) hp.n_embd_head_k(i); l.head_v = (int) hp.n_embd_head_v(i); }
        l.card = model.dev_layer(i) == d ? 0 : 1;   // 0: on this card (its K and V are rows of this card's record)
    }
    dsplit_att_kv kv;
    const std::vector<att_shape> shapes = att_shapes(layers, &kv.of, dsplit_att_per_shape());
    std::vector<int> at(shapes.size());   // the layer a shape is probed at: its first full-attention layer, else its first layer with a KV cache of its own
    bool none = shapes.empty();
    for (size_t s = 0; s < shapes.size(); ++s) {
        at[s] = shapes[s].first_full;
        // every layer sliding-window (DeepSeek 4.1: window rings plus compressed records read by the sparse gather): its first attention layer's shape stands for them;
        // without a probe kv_fit_select fell back to the byte rule and took q8_0 for 96 MiB of 42 GiB of experts
        for (uint32_t i = 0; i < hp.n_layer() && at[s] < 0; ++i) { if (kv.of[i] == (int) s && hp.has_kv(i)) { at[s] = (int) i; } }
        none = none || at[s] < 0;
    }
    if (none || hp.is_mla() || hp.n_lora_kv > 0) {   // MLA reads K unquantized (ERNIE 5.5: f16 only): no q8_0 to time
        BENCH_LOG("kv-keep-experts: no attention probe on %s (%s): no time estimate for the KV format, the one in force stays (--moe kv-byte-rule=1: the byte rule)\n", ggml_backend_dev_name(d), none ? "no attention layer" : "MLA layout");
        if (!none) { dsplit_att_cell_bench(model, d, be, at, kv.of); }   // the decode pad still needs what a cell costs a one-token pass
        return;
    }
    for (size_t s = 0; s < shapes.size(); ++s) {
        const int64_t hsk = shapes[s].head_k, hsv = shapes[s].head_v, nh = shapes[s].n_head, nkv = std::max(1, shapes[s].n_head_kv);
        if (hsk <= 0 || hsv <= 0 || nh <= 0 || (hsk * nkv) % 32 != 0 || (hsv * nkv) % 32 != 0) { return; }
    }
    const std::vector<int64_t> CC = { 2048, 8192, 32768, 131072, 262144 };
    const int64_t cmax  = std::max<int64_t>(32768, (int64_t) hp.n_ctx_train);
    // suspect: 1.5 GiB was chosen: attention at the longest contexts is extended from the last two points, not measured. The free VRAM at the start should set it.
    const int64_t limit = (int64_t) (1.5 * 1073741824.0);   // the f16 record above 1.5 GiB: the slope of the last points stands
    kv.pts.resize(shapes.size());
    for (size_t s = 0; s < shapes.size(); ++s) {
        // the record of a shape: this card's layers of that shape (a card without any: one), K then V. Gemma 4 31B, card 0 of two: 5 full layers with 512-wide
        // heads, 26 window layers with 256-wide ones; one record of all 31 at 512 was 4.2 GiB at 8192 cells and left the probe without a curve.
        const int     n_l   = std::max(1, shapes[s].on_card[0]);
        const int64_t rec_e = (int64_t) n_l * (shapes[s].head_k + shapes[s].head_v) * std::max(1, shapes[s].n_head_kv);
        // a shape of window layers only is timed at the cells such a layer reads: its window and a pass (--moe att-shapes=0: one shape, up to the context).
        // Not with a sparse selection (indexer_top_k > 0, DeepSeek 4.1): its window layers also read the cells selected from the compressed records of the
        // whole context, so its curve goes up to the context, as before
        const bool window = shapes[s].n_full == 0 && hp.indexer_top_k == 0 && dsplit_att_per_shape();
        const std::vector<int64_t> cells = att_probe_cells(CC, window ? (int64_t) hp.n_swa + KVX_PP_T : cmax, rec_e * (int64_t) ggml_type_size(GGML_TYPE_F16), limit, window);
        dsplit_att_kv_bench_shape(model, d, be, at[s], n_l, rec_e, cells, kv.pts[s]);
        if (kv.pts[s].n < 2 || kv.pts[s].n_pp < 2) { return; }
        if (shapes.size() > 1) {
            BENCH_LOG("kv-keep-experts: attention shape %zu of %zu on %s: the probe of layer %d prices %d full and %d sliding-window layers, timed up to %lld cells "
                      "(--moe att-shapes=0: one shape for all, as before)\n", s + 1, shapes.size(), ggml_backend_dev_name(d), at[s], shapes[s].n_full, shapes[s].n_swa,
                      (long long) cells.back());
        }
    }
    g_att_kv[d] = kv;
}
// the probe of one attention shape at its layer il, in a record of n_l layers with rec_e elements a row, at the cell counts cells; pts: its curves (fewer than
// 2 points: not timed)
static void dsplit_att_kv_bench_shape(const llama_model & model, ggml_backend_dev_t d, ggml_backend_t be, int il, int n_l, int64_t rec_e, const std::vector<int64_t> & cells, kvx_att_pts & pts) {
    const auto & hp = model.hparams;
    const int64_t hsk = hp.n_embd_head_k(il), hsv = hp.n_embd_head_v(il), nh = hp.n_head(il), nkv = std::max<int64_t>(1, hp.n_head_kv(il));
    pts.T = (double) KVX_PP_T;
    const ggml_type TY[2] = { GGML_TYPE_F16, GGML_TYPE_Q8_0 };
    const int64_t   QT[2] = { KVX_PP_T, 1 };
    for (const int64_t c : cells) {   // one buffer per cell count, freed before the next
        const int  n_s = c <= 32768 ? 2 : 1;   // shapes timed: prompt and decode to 32k, decode beyond
        const int  s0  = 2 - n_s;
        if ((double) rec_e * 2.0 * (double) c > 1.5 * 1073741824.0) { break; }   // the f16 record above 1.5 GiB: the slope of the last points stands
        ggml_init_params ip = { 96 * ggml_tensor_overhead() + 16 * ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * g[2][2] = {}, * gw[2][2] = {};
        // the pass lengths of the kind's curve: the step of the lengths, the longest one timed, and the one between them (as many steps from the first as the last is from it)
        static constexpr int64_t PL[3] = { 128, 768, KVX_PP_T };
        ggml_cgraph * gp[2][2] = {};   // the first two; the third is g[ty][0]
        ggml_tensor * qp[2] = {}, * mp[2] = {};
        for (int i = 0; n_s == 2 && i < 2; ++i) {
            qp[i] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hsk, nh, PL[i]);
            mp[i] = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c, PL[i], 1, 1);
        }
        bool ok = true;
        ggml_tensor * q[2] = {}, * m[2] = {}, * src[2] = {}, * idx[2] = {};
        for (int s = s0; s < 2; ++s) {
            q[s]   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hsk, nh, QT[s]);   // as the graph has it: heads, then tokens (permuted for the op)
            m[s]   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c, QT[s], 1, 1);   // all zero: every cell visible
            src[s] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hsk * nkv, QT[s]);  // the pass's new K rows (V the same size or less: K stands for both)
            idx[s] = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, QT[s]);             // all zero: every row to cell 0 (the write's cost, not its place)
        }
        for (int ty = 0; ty < 2 && ok; ++ty) {
            const size_t ts = ggml_type_size(TY[ty]), bs = ggml_blck_size(TY[ty]);
            ggml_tensor * rec = ggml_new_tensor_2d(ctx, TY[ty], rec_e, c);
            const size_t kb = (size_t) hsk * ts / bs, vb = (size_t) hsv * ts / bs;
            ggml_tensor * kt = ggml_permute(ctx, ggml_view_3d(ctx, rec, hsk, nkv, c, kb, rec->nb[1], 0), 0, 2, 1, 3);
            ggml_tensor * vt = ggml_permute(ctx, ggml_view_3d(ctx, rec, hsv, nkv, c, vb, rec->nb[1], kb * nkv), 0, 2, 1, 3);
            ggml_tensor * kr = ggml_view_2d(ctx, rec, hsk * nkv, c, rec->nb[1], 0);
            for (int s = s0; s < 2 && ok; ++s) {
                ggml_tensor * fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q[s], 0, 2, 1, 3), kt, vt, m[s], 1.0f / sqrtf((float) hsk), 0.0f, 0.0f);
                ggml_tensor * wr = ggml_set_rows(ctx, kr, src[s], idx[s]);
                ok = ggml_backend_dev_supports_op(d, fa) && ggml_backend_dev_supports_op(d, wr);
                if (!ok) {
                    BENCH_LOG("kv-keep-experts: attention probe skipped: %s has no flash attention or row write for %s K %lld V %lld\n", ggml_backend_dev_name(d),
                              ggml_type_name(TY[ty]), (long long) hsk, (long long) hsv);
                    break;
                }
                g[ty][s] = ggml_new_graph(ctx);  ggml_build_forward_expand(g[ty][s], fa);
                gw[ty][s] = ggml_new_graph(ctx); ggml_build_forward_expand(gw[ty][s], wr);
            }
            for (int i = 0; n_s == 2 && i < 2 && ok; ++i) {
                gp[ty][i] = ggml_new_graph(ctx);
                ggml_build_forward_expand(gp[ty][i], ggml_flash_attn_ext(ctx, ggml_permute(ctx, qp[i], 0, 2, 1, 3), kt, vt, mp[i], 1.0f / sqrtf((float) hsk), 0.0f, 0.0f));
            }
        }
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(d, &free_b, &total_b);
        // asked only for what the card has free: a card without memory figures (0) is asked as it is
        const bool fits = total_b == 0 || ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, ggml_backend_get_default_buffer_type(be)) <= free_b;
        ggml_backend_buffer_t buf = ok && fits ? ggml_backend_alloc_ctx_tensors(ctx, be) : nullptr;
        if (buf) {
            ggml_backend_buffer_clear(buf, 0);
            const auto med = [&](ggml_cgraph * gr) {
                for (int r = 0; r < 2; ++r) { ggml_backend_graph_compute(be, gr); }
                ggml_backend_synchronize(be);
                double t[5];
                for (int r = 0; r < 5; ++r) {
                    const int64_t t0 = ggml_time_us();
                    ggml_backend_graph_compute(be, gr);
                    ggml_backend_synchronize(be);
                    t[r] = (double) (ggml_time_us() - t0);
                }
                std::sort(t, t + 5);
                return t[2];
            };
            for (int ty = 0; ty < 2; ++ty) {
                for (int s = s0; s < 2; ++s) {
                    const double w = 2.0 * med(gw[ty][s]);   // K and V
                    const double att = med(g[ty][s]);
                    (s == 0 ? pts.pp : pts.dec)[ty][pts.n] = att + w;
                    if (s == 0) { pts.by[ty][2][pts.n] = att; }
                    BENCH_LOG("kv-keep-experts: attention probe on %s: %s %lld cells, %lld tokens: flash attention %.0f us, K/V write %.0f us\n", ggml_backend_dev_name(d),
                              ggml_type_name(TY[ty]), (long long) c, (long long) QT[s], (s == 0 ? pts.pp : pts.dec)[ty][pts.n] - w, w);
                }
            }
            for (int ty = 0; n_s == 2 && ty < 2; ++ty) { for (int i = 0; i < 2; ++i) { pts.by[ty][i][pts.n] = med(gp[ty][i]); } }
            if (n_s == 2) { pts.n_pp = pts.n + 1; pts.np = 3; for (int i = 0; i < 3; ++i) { pts.P[i] = (double) PL[i]; } }
            pts.C[pts.n++] = (double) c;
            ggml_backend_buffer_free(buf);
        } else if (ok) {
            BENCH_LOG("kv-keep-experts: attention probe on %s: no buffer for %lld cells, the larger counts are left out\n", ggml_backend_dev_name(d), (long long) c);
        }
        ggml_free(ctx);
        if (!buf) { break; }
    }
    if (pts.n < 2 || pts.n_pp < 2) { return; }
    std::string tm;
    for (int k = 0; k < pts.n; ++k) {
        tm += k < pts.n_pp ? format("%s%.0fk: %lld tokens f16 %.0f q8_0 %.0f us, one token f16 %.0f q8_0 %.0f us", k ? "; " : "", pts.C[k] / 1024.0, (long long) KVX_PP_T,
                                    pts.pp[0][k], pts.pp[1][k], pts.dec[0][k], pts.dec[1][k])
                           : format("; %.0fk: one token f16 %.0f q8_0 %.0f us", pts.C[k] / 1024.0, pts.dec[0][k], pts.dec[1][k]);
    }
    BENCH_LOG("kv-keep-experts: attention probe on %s (layer %d, %lld heads / %lld KV heads, K %lld V %lld, in a record of %d layers, write + attention, median of 5): %s\n",
              ggml_backend_dev_name(d), il, (long long) nh, (long long) nkv, (long long) hsk, (long long) hsv, n_l, tm.c_str());
}
// the probe of the card the experts run on (the last of the split's cards, as the planner's attention term), false = not probed.
// pts: the curves of each distinct attention shape; of: each layer's index into them (-1: a recurrent layer)
bool llama_dsplit_att_kv_fork(std::vector<kvx_att_pts> & pts, std::vector<int> & of) {
    std::lock_guard<llama_checked_mutex> lk(g_plan_mu);
    for (auto it = g_cards.rbegin(); it != g_cards.rend(); ++it) {
        auto f = g_att_kv.find(*it);
        if (f != g_att_kv.end()) { pts = f->second.pts; of = f->second.of; return true; }
    }
    if (g_att_kv.empty()) { return false; }
    pts = g_att_kv.begin()->second.pts; of = g_att_kv.begin()->second.of;
    return true;
}

// The query tokens from which the card of layer il leaves out the masked cells of a prompt pass's own tokens (ppx_att_kind::skip), as its backend says; 0: it reads
// them all, or its backend does not say. --moe pass-att-skip=0: 0 everywhere, every pass priced at all its cells, as earlier
int llama_dsplit_att_skip_fork(const llama_model & model, int il) {
    const char * e = llama_moe_get_opt("pass-att-skip");
    if (e && atoi(e) == 0) { return 0; }
    const auto fn = (int (*)(void)) llama_fork_proc_dev(model.dev_layer(il), "ggml_backend_fork_att_skip_fork");
    return fn ? fn() : 0;
}

// What the attention of layer il costs a token per cell it reads, us, on the card that holds the layer (cards differ: at 100 W one RTX 3090 took 8.6 ns where the
// other took 2.7), else on the split's last card. From the prompt curve of the KV type in use; a layout without curves (MLA rows: one KV type, nothing to
// compare) takes the latency probe's mean slope over its 2k to 32k cells. ERNIE 5.5 had no cost at all: the planner took the fewest passes, one of 12560 tokens at
// 254-267 prompt t/s against 394 in two. < 0: not measured. --moe pass-att-lat=0: no cost without curves, as before
double llama_dsplit_att_layer_us_fork(const llama_model & model, int il, bool q8) {
    const bool lat = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("pass-att-lat"); return !e || atoi(e) != 0; });
    std::lock_guard<llama_checked_mutex> lk(g_plan_mu);
    std::vector<ggml_backend_dev_t> at = { model.dev_layer(il) };
    at.insert(at.end(), g_cards.rbegin(), g_cards.rend());
    for (const auto & e : g_att_kv) { at.push_back(e.first); }
    for (ggml_backend_dev_t d : at) {
        const auto e = g_att_kv.find(d);
        if (e == g_att_kv.end()) { continue; }
        const dsplit_att_kv & kv = e->second;
        const int s = kv.pts.size() == 1 ? 0 : il >= 0 && (size_t) il < kv.of.size() ? kv.of[il] : -1;   // one shape: every attention layer
        if (s < 0 || (size_t) s >= kv.pts.size()) { return -1.0; }
        const kvx_att_pts & p = kv.pts[s];
        const int np = p.n_pp > 0 ? p.n_pp : p.n;
        if (np < 2 || p.C[np - 1] <= p.C[0] || p.T <= 0.0) { return -1.0; }
        return std::max(0.0, (p.pp[q8 ? 1 : 0][np - 1] - p.pp[q8 ? 1 : 0][0]) / (p.C[np - 1] - p.C[0]) / p.T);
    }
    for (ggml_backend_dev_t d : at) {
        const auto e = g_att_fit.find(d);
        const dsplit_att_fit * f = lat && e != g_att_fit.end() ? e->second.at(il) : nullptr;
        if (f) { return std::max(0.0, f->b + f->g * (2048.0 + 32768.0)) / (double) ATT_T; }
    }
    return -1.0;
}

// The measured curve of layer il's attention (ppx_att_kind::us: pass lengths x cells), from the same card as llama_dsplit_att_layer_us_fork. A layout without the KV probe (MLA)
// has the 512-token fit over 2k to 32k cells only: its cells bend as measured, its pass length is not measured. false: no probe
bool llama_dsplit_att_curve_fork(const llama_model & model, int il, bool q8, ppx_att_kind & a) {
    std::lock_guard<llama_checked_mutex> lk(g_plan_mu);
    a.np = a.nc = 0;
    std::vector<ggml_backend_dev_t> at = { model.dev_layer(il) };
    at.insert(at.end(), g_cards.rbegin(), g_cards.rend());
    for (const auto & e : g_att_kv) { at.push_back(e.first); }
    for (ggml_backend_dev_t d : at) {
        const auto e = g_att_kv.find(d);
        if (e == g_att_kv.end()) { continue; }
        const dsplit_att_kv & kv = e->second;
        const int s = kv.pts.size() == 1 ? 0 : il >= 0 && (size_t) il < kv.of.size() ? kv.of[il] : -1;
        if (s < 0 || (size_t) s >= kv.pts.size() || kv.pts[s].np < 2 || kv.pts[s].n_pp < 2) { return false; }
        const kvx_att_pts & p = kv.pts[s];
        a.np = p.np; a.nc = p.n_pp;
        std::copy(p.P, p.P + 4, a.P); std::copy(p.C, p.C + 8, a.C);
        for (int i = 0; i < p.np; ++i) { std::copy(p.by[q8 ? 1 : 0][i], p.by[q8 ? 1 : 0][i] + 8, a.us[i]); }
        return true;
    }
    for (ggml_backend_dev_t d : at) {
        const auto e = g_att_fit.find(d);
        const dsplit_att_fit * f = e != g_att_fit.end() ? e->second.at(il) : nullptr;
        if (!f) { continue; }
        a.np = 1; a.nc = 3; a.P[0] = (double) ATT_T;
        for (int j = 0; j < 3; ++j) { const double c = a.C[j] = (double) (2048 << (2 * j)); a.us[0][j] = std::max(0.0, f->a + f->b * c + f->g * c * c); }
        return true;
    }
    return false;
}

// --moe attn-split=2: from how many cells a request runs the attention on several cards (--moe attn-split-cells: by hand). A layer's attention over c cells takes t(c) per token, on p cards
// t(c)/p on each, plus the query heads to the other cards and their outputs back over the slowest link (the home card's part alone needs no copy). It pays from t(c) = 2 x copy for
// two cards. The factor 2.2 on the copy is measured: Qwen3.6 on x16 + x4 crossed near 40k cells (-3% at 32k, +12-16% at 65k) where bytes / link rate alone say 18k: the copies go
// through host memory and each is a split. Prompts cross there, decode (one token, each copy a sync) only about twice as far: 1.5 x the crossing, about 60k there.
size_t llama_dsplit_attn_split_cells_fork(const llama_model & model) {
    const size_t by_hand = llama_live_opt([]() -> size_t { const char * e = llama_moe_get_opt("attn-split-cells"); return e ? (size_t) atoll(e) : (size_t) 0; });
    if (by_hand > 0) { return by_hand; }
    static size_t cached = 0;
    if (cached > 0) { return cached; }
    std::lock_guard<llama_checked_mutex> lk(g_plan_mu);
    const auto & hp = model.hparams;
    int il = -1;
    for (uint32_t i = 0; i < hp.n_layer(); ++i) { if (!hp.is_recr(i) && !hp.is_swa(i) && hp.has_kv(i)) { il = (int) i; break; } }
    double b = 0.0, gbs = 0.0;
    for (ggml_backend_dev_t d : g_cards) {
        auto it = g_att_fit.find(d);
        const dsplit_att_fit * f = it != g_att_fit.end() ? it->second.at(il) : nullptr;   // the fit of the full layer's shape
        if (f) { b = std::max(b, f->b); }
        const double g = llama_moe_cache_link_gbs_fork(d);
        if (g > 0.0) { gbs = gbs > 0.0 ? std::min(gbs, g) : g; }
    }
    // suspect: the number of one model on one pair of cards for every model whose attention or link was not measured; 1.5 below was chosen. The planner should price the pass
    // with and without the attention shared.
    size_t t_on = 60000;   // not measured here: Qwen3.6's number on x16 + x4
    if (il >= 0 && b > 0.0 && gbs > 0.0) {
        uint32_t p = std::min<uint32_t>((uint32_t) std::max<size_t>(g_cards.size(), 1), hp.n_head_kv(il));
        while (p > 1 && (hp.n_head_kv(il) % p != 0 || hp.n_head(il) % p != 0)) { --p; }
        const double bytes = 2.0 * (double) hp.n_head(il) * (double) hp.n_embd_head_k(il) * 4.0 / std::max<uint32_t>(p, 1);   // per token per layer: query heads there, outputs back
        const double copy_us = bytes / (gbs * 1e3);
        const double cross = 2.0 * 2.2 * copy_us * (double) ATT_T / b;
        t_on = (size_t) (1.5 * cross);
        LLAMA_LOG_WARN("attn-split: the KV moves to %u cards from %zu cells (attention %.3f us per cell for %lld tokens, %.0f bytes per token per layer over %.1f GB/s; --moe attn-split-cells sets it)\n",
                p, t_on, b, (long long) ATT_T, bytes, gbs);
        cached = t_on;
    }
    return t_on;
}

// the attention of ONE token over the whole model at c cells on card d (us): every full-attention layer at c, a sliding-window layer at its window (0 = no fit)
static double dsplit_att_us_tok(const llama_model & model, ggml_backend_dev_t d, double c, double T) {
    auto it = g_att_fit.find(d);
    if (it == g_att_fit.end()) { return 0.0; }
    const auto & hp = model.hparams;
    double us = 0.0;
    for (uint32_t i = 0; i < hp.n_layer(); ++i) {
        if (hp.is_recr(i)) { continue; }
        if (!it->second.at((int) i)) { return 0.0; }   // a shape without a fit: no estimate
        const auto & f = *it->second.at((int) i);   // the fit of this layer's own shape
        const double ci = hp.is_swa(i) ? std::min(c, (double) hp.n_swa + T) : c;
        us += std::max(0.0, f.a + f.b * ci + f.g * ci * ci) / (double) ATT_T;
    }
    return us;
}

// the attention of the prompt's tokens up to `end` on every card of the split, each token at its own position, from the start's probe; returns the expert card's
static att_sums dsplit_att_grow(const llama_model & model, int64_t end) {
    std::lock_guard<llama_checked_mutex> pk(g_plan_mu);
    static const llama_model * of = nullptr;
    if (of != &model) { of = &model; g_att_sum.clear(); }
    for (ggml_backend_dev_t d : g_cards) { g_att_sum[d].grow(end, [&](int64_t p) { return dsplit_att_us_tok(model, d, (double) p, 0.0); }); }
    return g_cards.empty() ? att_sums() : g_att_sum[g_cards.back()];
}
// us a token and cell for a pass of T tokens from pos on: the tokens' own costs summed, over the feature the learned models multiply it with (T x mean cells); not probed: the fit of the timed passes
static double dsplit_att_rate(const att_sums & a, double fit, int64_t pos, int64_t T) {
    const double us = a.us(pos, pos + T), cells = (double) T * ((double) pos + 0.5 * (double) T);
    return us > 0.0 && cells > 0.0 ? us / cells : fit;
}

// What one further part costs a layer on a card: the same experts computed whole and in two parts (each token's ids of the other part are -1, the two sums added), at two
// pass lengths. The difference is the price: launches, and the rows every part passes over. us for one layer = a + b x tokens.
struct dsplit_part_line { double a = 0.0, b = 0.0; };
static std::map<ggml_backend_dev_t, dsplit_part_line> g_part_us;   // under g_plan_mu
static void dsplit_part_bench(const llama_model & model, ggml_backend_dev_t d, ggml_backend_t be) {
    const auto & hp = model.hparams;
    for (int il = 0; il < (int) model.layers.size(); ++il) {
        const auto & l = model.layers[il];
        const ggml_tensor * up = l.ffn_up_exps ? l.ffn_up_exps : l.ffn_gate_up_exps;   // gate and up apart, both in one tensor (Inkling 2), or no gate (Ergo, NemoChonk)
        if (!up || !l.ffn_down_exps) { continue; }
        const int64_t k = hp.n_expert_used(il), G = std::min<int64_t>(up->ne[2], 2 * k), T[2] = { 256, 1024 };
        ggml_init_params ip = { 512 * ggml_tensor_overhead() + 4 * ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        const auto like = [&](const ggml_tensor * t) { return ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], G); };
        ggml_tensor * U = like(up), * V = l.ffn_up_exps && l.ffn_gate_exps ? like(l.ffn_gate_exps) : nullptr, * D = like(l.ffn_down_exps), * ids[2][3];
        ggml_cgraph * g[2][2];
        for (int t = 0; t < 2; ++t) {
            ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, U->ne[0], 1, T[t]), * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, k, T[t]);
            const auto chain = [&](ggml_tensor * id) {
                ggml_tensor * h = ggml_mul_mat_id(ctx, U, x, id);
                h = V ? ggml_mul(ctx, ggml_silu(ctx, ggml_mul_mat_id(ctx, V, x, id)), h) : l.ffn_up_exps ? ggml_silu(ctx, h) : ggml_swiglu(ctx, h);
                ggml_tensor * e = ggml_mul(ctx, ggml_mul_mat_id(ctx, D, h, id), w), * sum = ggml_view_2d(ctx, e, e->ne[0], T[t], e->nb[2], 0);
                for (int64_t i = 1; i < k; ++i) { sum = ggml_add(ctx, sum, ggml_view_2d(ctx, e, e->ne[0], T[t], e->nb[2], i * e->nb[1])); }
                return sum;
            };
            for (int i = 0; i < 3; ++i) { ids[t][i] = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, T[t]); }
            g[t][0] = ggml_new_graph(ctx); ggml_build_forward_expand(g[t][0], chain(ids[t][0]));
            ggml_tensor * one = chain(ids[t][1]);
            g[t][1] = ggml_new_graph(ctx); ggml_build_forward_expand(g[t][1], ggml_add(ctx, one, chain(ids[t][2])));
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        bool runs = buf != nullptr;
        for (int i = 0; runs && i < ggml_graph_n_nodes(g[0][1]); ++i) { runs = ggml_backend_supports_op(be, ggml_graph_node(g[0][1], i)); }
        if (runs) {
            ggml_backend_buffer_clear(buf, 0);
            double best[2][2] = { { 1e30, 1e30 }, { 1e30, 1e30 } };
            for (int t = 0; t < 2; ++t) {
                std::vector<int32_t> v[3];
                for (int64_t i = 0; i < T[t] * k; ++i) {
                    const int32_t e = (int32_t) ((i / k + (i % k) * std::max<int64_t>(1, G / k)) % G);   // every token k different experts, all experts alike
                    v[0].push_back(e); v[1].push_back(e < G / 2 ? e : -1); v[2].push_back(e < G / 2 ? -1 : e);
                }
                for (int i = 0; i < 3; ++i) { ggml_backend_tensor_set(ids[t][i], v[i].data(), 0, ggml_nbytes(ids[t][i])); }
                for (int n = 0; n < 8; ++n) {   // in turn, so both see the same clocks; the first two warm the card
                    for (int q = 0; q < 2; ++q) {
                        const int64_t t0 = ggml_time_us();
                        ggml_backend_graph_compute(be, g[t][q]); ggml_backend_synchronize(be);
                        if (n >= 2) { best[t][q] = std::min(best[t][q], (double) (ggml_time_us() - t0)); }
                    }
                }
            }
            const double p0 = std::max(0.0, best[0][1] - best[0][0]), p1 = std::max(p0, best[1][1] - best[1][0]);
            auto & o = g_part_us[d];
            o.b = (p1 - p0) / (double) (T[1] - T[0]); o.a = std::max(0.0, p0 - o.b * (double) T[0]);
            BENCH_LOG("stream parts: one further part of a layer on %s costs %.0f us + %.3f us a token (%lld experts whole and in two: %.0f and %.0f us at %lld tokens, %.0f and %.0f at %lld)\n",
                    ggml_backend_dev_name(d), o.a, o.b, (long long) G, best[0][0], best[0][1], (long long) T[0], best[1][0], best[1][1], (long long) T[1]);
        } else {
            BENCH_LOG("stream parts: the price of a further part is not measured on %s (%s)\n", ggml_backend_dev_name(d), buf ? "an operation it does not run" : "no buffer");
        }
        if (buf) { ggml_backend_buffer_free(buf); }
        ggml_free(ctx);
        return;
    }
}
// us one further part adds to a layer in a pass of n tokens on card d, < 0: not measured
double llama_dsplit_part_us_fork(ggml_backend_dev_t d, double n) {
    std::lock_guard<llama_checked_mutex> lk(g_plan_mu);
    const auto it = g_part_us.find(d);
    return it == g_part_us.end() ? -1.0 : it->second.a + it->second.b * n;
}

static void dsplit_mm_bench(const llama_model & model, const std::vector<ggml_backend_dev_t> & devs) {
    if (g_mm_done || devs.empty()) { return; }   // one card is timed too: the decode chain's crossover needs its weight read rate
    g_mm_done = true;
    const ggml_tensor * big = nullptr;   // the largest dense weight of the model's first layers: its type and width stand for the dense part
    for (int il = 0; il < (int) model.layers.size() && il < 4; ++il) {
        const ggml_tensor * const * pt = reinterpret_cast<const ggml_tensor * const *>(&model.layers[il]);
        for (size_t i = 0; i < sizeof(llama_layer) / sizeof(ggml_tensor *); ++i) {
            const ggml_tensor * t = pt[i];
            if (!t || ggml_n_dims(t) != 2 || strstr(t->name, "_exps") || strstr(t->name, "nextn")) { continue; }
            if (!big || ggml_nbytes(t) > ggml_nbytes(big)) { big = t; }
        }
    }
    if (!big) { return; }
    const int64_t K = big->ne[0], N = std::min<int64_t>(big->ne[1], 8192);
    const int64_t T0 = 256, T1 = 1024;
    for (ggml_backend_dev_t d : devs) {
        ggml_backend_t be = ggml_backend_dev_init(d, nullptr);
        if (!be) { continue; }
        ggml_init_params ip = { 8 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * W  = ggml_new_tensor_2d(ctx, big->type, K, N);
        ggml_tensor * X0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T0);
        ggml_tensor * X1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T1);
        ggml_tensor * M0 = ggml_mul_mat(ctx, W, X0), * M1 = ggml_mul_mat(ctx, W, X1);
        ggml_cgraph * g0 = ggml_new_graph(ctx); ggml_build_forward_expand(g0, M0);
        ggml_cgraph * g1 = ggml_new_graph(ctx); ggml_build_forward_expand(g1, M1);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        // a card that cannot run this type's matmul (Vulkan has no PTQ1_0 kernel: Bonsai aborted at load) is not timed; the scheduler runs the
        // model's matmuls of that type elsewhere. Asked with the buffer in place: supports_op reads the tensors' offsets in it
        const bool runs = buf && ggml_backend_supports_op(be, M0) && ggml_backend_supports_op(be, M1);
        if (buf && !runs) {
            BENCH_LOG("split planner: matmul latency on %s not measured: it does not run %s matmuls\n", ggml_backend_dev_name(d), ggml_type_name(big->type));
            ggml_backend_buffer_free(buf);
            buf = nullptr;
        }
        double best[2] = { 1e30, 1e30 };
        if (buf) {
            ggml_backend_buffer_clear(buf, 0);
            ggml_cgraph * gs[2] = { g0, g1 };
            for (int k = 0; k < 2; ++k) {
                // a long loop first: 300 ms of the same matmul, so the card runs at the clocks its power cap holds in a long pass, not its
                // boost clocks (the probe's short burst read a x4 card at 220 W 6% fast, its 3 s burst 20%)
                for (const int64_t t_end = ggml_time_us() + 300000; ggml_time_us() < t_end; ) { ggml_backend_graph_compute(be, gs[k]); ggml_backend_synchronize(be); }
                for (int r = 0; r < 5; ++r) {
                    const int64_t t0 = ggml_time_us();
                    ggml_backend_graph_compute(be, gs[k]);
                    ggml_backend_synchronize(be);
                    best[k] = std::min(best[k], (double) (ggml_time_us() - t0));
                }
            }
            ggml_backend_buffer_free(buf);
        }
        if (buf && best[1] > best[0]) {
            const double rate = (double) ggml_nbytes(W) * (double) (T1 - T0) / ((best[1] - best[0]) / 1e6);   // weight bytes x tokens per second
            g_mm_rate[d] = rate;
            BENCH_LOG("split planner: matmul latency on %s (%s %lldx%lld): %.0f us at %lld tokens, %.0f us at %lld: %.2f us per token, %.1f GB*token/s (probe %.1f)\n",
                    ggml_backend_dev_name(d), ggml_type_name(big->type), (long long) K, (long long) N, best[0], (long long) T0, best[1], (long long) T1,
                    (best[1] - best[0]) / (double) (T1 - T0), rate / 1e9, [&] { const auto * p = llama_gpu_probe_find_fork(d); return p ? (p->compute_sust > 0 ? p->compute_sust : p->compute) / 1e9 : 0.0; }());
            // the line through both timings at 0 tokens: the weight read alone
            // suspect: it is no read rate: from model to model it comes out at 0.2 to 4 times what the same card's memory can deliver, and the fixed part of a pass and the decode chain's
            // crossover are priced with it. todo: time a plain read of a block of video memory larger than the caches, and take off what the uploads write meanwhile
            const double a0 = best[0] - (best[1] - best[0]) / (double) (T1 - T0) * (double) T0;
            if (a0 > 0.0) {
                g_mm_read[d] = (double) ggml_nbytes(W) / (a0 / 1e6);
                BENCH_LOG("split planner: weight read on %s: %.0f us for %.1f MB at 0 tokens (the line through both timings): %.0f GB/s\n", ggml_backend_dev_name(d), a0,
                        ggml_nbytes(W) / 1e6, g_mm_read[d] / 1e9);
            }
        } else {
            BENCH_LOG("split planner: matmul latency on %s not measured (no buffer): the probe's rate stands\n", ggml_backend_dev_name(d));
        }
        ggml_free(ctx);
        dsplit_part_bench(model, d, be);
        dsplit_att_bench(model, d, be);
        dsplit_att_kv_bench(model, d, be);
        ggml_backend_free(be);
    }
}

// The hand-off between two cards timed at the host, through the copy the scheduler makes (ggml_backend_tensor_copy_async): a pair that copies in stream order
// returns at once (CUDA: peer copies, ggml_cuda_xstage_copy) and the plan prices the bytes at link speed, overlapped; a pair that falls back to ggml's blocking
// copy (both cards drained, then the bytes moved; Vulkan copies async only within one device) returns when the bytes are over, and the dense split pays that at
// every crossing with both cards idle (MiMo 11k on two Vulkan cards: split 13.5-16.5 s against one card 11.0 s, planned at 0.91 x one card).
// us per crossing and per byte from two sizes (dsxn_in::xb_a, xb_b); 0, 0 when the call returned in under a quarter of the copy's time.
// Every ordered pair of cards is timed (any number of cards, mixed backends or links; the plan prices the slowest
// pair, as a crossing can go between any two ranges (the conv / state chain range to range, every range to and from the expert card).
static void dsplit_xcopy_probe(const std::vector<ggml_backend_dev_t> & devs) {
    static bool done = false;
    if (done || devs.size() < 2) { return; }
    done = true;
    const int64_t S[2] = { 4ll << 20, 32ll << 20 };   // bytes: 512 and 4096 tokens of 4096 f16 values
    double worst_a = 0.0, worst_b = 0.0;
    for (size_t si = 0; si < devs.size(); ++si) {
        for (size_t di = 0; di < devs.size(); ++di) {
            if (si == di) { continue; }
            ggml_backend_t bs = ggml_backend_dev_init(devs[si], nullptr), bd = ggml_backend_dev_init(devs[di], nullptr);
            ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
            ggml_context * cs = ggml_init(ip), * cd = ggml_init(ip);
            ggml_tensor * src[2], * dst[2];
            for (int k = 0; k < 2; ++k) { src[k] = ggml_new_tensor_1d(cs, GGML_TYPE_I8, S[k]); dst[k] = ggml_new_tensor_1d(cd, GGML_TYPE_I8, S[k]); }
            ggml_backend_buffer_t buf_s = bs ? ggml_backend_alloc_ctx_tensors(cs, bs) : nullptr, buf_d = bd ? ggml_backend_alloc_ctx_tensors(cd, bd) : nullptr;
            double call[2] = { 1e30, 1e30 }, all[2] = { 1e30, 1e30 };
            if (buf_s && buf_d) {
                ggml_backend_buffer_clear(buf_s, 0); ggml_backend_buffer_clear(buf_d, 0);
                for (int k = 0; k < 2; ++k) {
                    for (int r = 0; r < 6; ++r) {   // the first is the warm-up (staging buffers, kernels)
                        const int64_t t0 = ggml_time_us();
                        ggml_backend_tensor_copy_async(bs, bd, src[k], dst[k]);
                        const int64_t t1 = ggml_time_us();
                        ggml_backend_synchronize(bs); ggml_backend_synchronize(bd);
                        const int64_t t2 = ggml_time_us();
                        if (r > 0) { call[k] = std::min(call[k], (double) (t1 - t0)); all[k] = std::min(all[k], (double) (t2 - t0)); }
                    }
                }
                double xa = 0.0, xb = 0.0;
                // suspect: a copy counts as blocking the host when its call takes a quarter of its whole time; chosen between two cases seen (nearly 0, nearly all). It should
                // be the spread of the probe's repeats.
                if (call[1] >= 0.25 * all[1]) {
                    xb = std::max(0.0, (call[1] - call[0]) / (double) (S[1] - S[0]));
                    xa = std::max(0.0, call[0] - xb * (double) S[0]);
                }
                if (xa + xb * (double) S[1] > worst_a + worst_b * (double) S[1]) { worst_a = xa; worst_b = xb; }
                BENCH_LOG("split planner: hand-off copy %s -> %s: the call returns in %.0f / %.0f us, done in %.0f / %.0f us (%lld / %lld MiB): %s\n",
                        ggml_backend_dev_name(devs[si]), ggml_backend_dev_name(devs[di]), call[0], call[1], all[0], all[1], (long long) (S[0] >> 20), (long long) (S[1] >> 20),
                        xa > 0.0 || xb > 0.0 ? format("it blocks the host (both cards drained): %.0f us a crossing + %.1f GB/s",
                                                      xa, xb > 0.0 ? 1e-3 / xb : 0.0).c_str() : "in stream order (link speed)");
            } else {
                BENCH_LOG("split planner: hand-off copy %s -> %s not measured (no buffer)\n", ggml_backend_dev_name(devs[si]), ggml_backend_dev_name(devs[di]));
            }
            if (buf_s) { ggml_backend_buffer_free(buf_s); }
            if (buf_d) { ggml_backend_buffer_free(buf_d); }
            ggml_free(cs); ggml_free(cd);
            if (bs) { ggml_backend_free(bs); }
            if (bd) { ggml_backend_free(bd); }
        }
    }
    g_xb_a = worst_a; g_xb_b = worst_b;
    BENCH_LOG("split planner: hand-off priced at the slowest of %zu card pairs: %s\n", devs.size() * (devs.size() - 1),
            g_xb_a > 0.0 || g_xb_b > 0.0 ? format("blocks the host, %.0f us a crossing + %.1f GB/s, serial in the plan", g_xb_a, g_xb_b > 0.0 ? 1e-3 / g_xb_b : 0.0).c_str()
                                         : "in stream order (the plan prices the bytes at link speed)");
}

// The matmul and attention latencies are timed when the first context is created, before its KV cache and the expert pool take the VRAM. At the first prompt
// (where they ran in pre7/pre8) the pool had left 96-358 MiB on each card: the timing's own backend, buffers and kernel scratch did not fit, and auto mode died
// with "CUDA error: out of memory" in cuMemCreate (MiMo 60k, pre7; forced dense split never reached the planner, so it never timed and never failed).
// the weight read rate of a card (bytes/s) from the matmul timing at load, 0 = not timed
double llama_dsplit_read_rate_fork(ggml_backend_dev_t d) {
    std::lock_guard<llama_checked_mutex> pk(g_plan_mu);
    const auto it = g_mm_read.find(d);
    return it != g_mm_read.end() ? it->second : 0.0;
}

void llama_dsplit_bench_fork(const llama_model & model) {
    std::vector<ggml_backend_dev_t> devs;
    for (const auto & d : model.devices) { if (dsplit_card(model, d.dev)) { devs.push_back(d.dev); } }
    std::lock_guard<llama_checked_mutex> lk(g_plan_mu);
    // the planner's figures are the target's: a draft's (its load, then its context) took their place, and every first prompt with a draft was planned without a compute
    // figure (GLM 5.3 on 8 GB: 2 passes instead of 1, 107 against 164 i/s)
    static std::set<const llama_model *> drafts;
    const char * dl = llama_moe_get_opt("draft-loading");
    if (dl && atoi(dl) != 0) { drafts.insert(&model); }
    if (drafts.count(&model)) { return; }
    { void llama_mem_ledger_fork(const char *); llama_mem_ledger_fork("weights read, before the split planner's probes"); }
    // --moe start-probes=0: a text encoder reads one short prompt on one card, no plan is made for it (0.85 s of a 23 s picture)
    const char * sp = llama_moe_get_opt("start-probes");
    if (!sp || atoi(sp) != 0) {
        dsplit_mm_bench(model, devs);
        dsplit_xcopy_probe(devs);
    }
    { void llama_mem_ledger_fork(const char *); llama_mem_ledger_fork("after the split planner's probes"); }
    dsplit_link_model(model, 0);   // the weight bytes a token reads, for llama_dsplit_compute_calc_us_fork before the first split plan
    // the state file's section and hardware key now, under the reads: the moe-cache's posteriors (pp.rls.*) are read through them. Set only by the first
    // split plan before, after the first prompt call had planned from the priors (fillread2 GLM 100 tokens: its plan saw decode chain n=0, the split plan the
    // stored n=1 one); a machine that never plans a split (one card) may never have set them
    dsplit_calib_load(model);
}

// The compute per token of a prompt pass on card d before one was timed: the weight bytes a token reads over the card's matmul rate probed at load (us),
// 0 = not probed. The calculation llama_dsplit_plan_get_fork logs, without its attention term (that needs the model and the call's cells).
// shortcut: no attention term (GLM 3.0 at 6k cells: 230 of 396 us per token); add it once the caller passes the model and cells.
double llama_dsplit_compute_calc_us_fork(ggml_backend_dev_t d) {
    std::lock_guard<llama_checked_mutex> lk(g_plan_mu);
    const double rate = dsplit_mm_rate(d);
    return g_w_bytes_tok > 0.0 && rate > 0.0 ? g_w_bytes_tok / rate * 1e6 : 0.0;
}

llama_dsplit_plan_fork llama_dsplit_plan_get_fork(const llama_model & model, int64_t n_tokens) {
    const bool plan_on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("split-plan"); return !e || atoi(e) != 0; });   // --moe split-plan=0: no model, the measured choice and the old start shares
    if (!plan_on) {
        return llama_dsplit_plan_fork();
    }
    double c_us = llama_moe_cache_compute_us_fork();
    const bool c_timed = c_us > 0.0;   // by an unsplit pass: each layer on the card that holds it
    std::lock_guard<llama_checked_mutex> lk(g_plan_mu);
    // Calculated, not measured, for the first prompt: before any prompt pass is timed the compute per token
    // is the weight bytes a token reads (dense weights + its active experts, dsplit_link_model) over the expert card's matmul rate measured at start (probe:
    // weight bytes x tokens per second, the sustained burst when there is one). Without it the plan was invalid and the first prompt ran on one card
    // ("no plan or measurement yet: one card first"). The first measured pass replaces it (the probe's small Q4_K graph is only an estimate of the real kernels).
    if (c_us <= 0.0 && g_w_bytes_tok > 0.0 && !g_cards.empty()) {
        {
            const double rate = dsplit_mm_rate(g_cards.back());
            if (rate > 0.0) {
                // the attention at the cells this call ends at, less half the call (its tokens see from the start to the end of the call: the average)
                const double cells = std::max(0.0, (double) llama_moe_cache_pp_cells_get_fork() - 0.5 * (double) n_tokens);
                g_att_calc_us = dsplit_att_us_tok(model, g_cards.back(), cells, (double) n_tokens);
                c_us = g_w_bytes_tok / rate * 1e6 + g_att_calc_us;
                static bool said = false;
                if (!said) { said = true; LLAMA_LOG_WARN("split planner: compute per token calculated (no prompt pass timed yet): %.0f MB of weights per token / %.1f GB*token/s (matmul latency) + attention %.1f us at %.0f cells (fitted curve) on %s = %.1f us per token\n",
                        g_w_bytes_tok / 1e6, rate / 1e9, g_att_calc_us, cells, ggml_backend_dev_name(g_cards.back()), c_us); }
            }
        }
    }
    dsplit_calib_load(model);
    const int b = dsplit_bucket_of(n_tokens);
    auto & pc = g_plans[b];
    const double fill_now = g_mirror_fill_us.load();
    if (pc.n_tokens != n_tokens || pc.c_us != c_us || pc.fill != fill_now) {
        pc.fill     = fill_now;
        pc.n_tokens = n_tokens;
        pc.c_us     = c_us;
        dsplit_plan_compute(model, n_tokens, c_us, c_timed, pc.plan, pc.f_help, pc.s_cards);
        dsplit_tune_load(b);   // a size settled by an earlier start (layer count, token share)
        static int logged = 0;
        if (pc.plan.valid && logged++ < 32) {
            std::string sh;   // every card's planned token share, in range order (the expert card last)
            for (size_t i = 0; i < pc.s_cards.size() && i < g_cards.size(); ++i) {
                sh += format("%s%s %.0f%%", i ? ", " : "", ggml_backend_dev_name(g_cards[i]), 100.0 * pc.s_cards[i]);
            }
            const std::string line = format("%lld tokens: one card %.0f ms, split %.0f ms (tokens: %s; experts on %s): %s",
                    (long long) n_tokens, pc.plan.t_one_ms, pc.plan.t_split_ms, sh.c_str(), g_cards.empty() ? "-" : ggml_backend_dev_name(g_cards.back()),
                    pc.plan.split ? "split" : "one card");
            LLAMA_LOG_WARN("split planner: %s\n", line.c_str());
            llama_moe_stats_log_fork("SPL", line.c_str());
        }
    }
    return pc.plan;
}

static void dsplit_sched_rel(dsxn_in & in);   // below: the cards' speeds as the last pass measured them
static unsigned dsplit_ways_now();             // below: the ways a prompt pass can run now
// ---- One price of a prompt pass, for the planner that cuts the prompt (llama_moe_cache_dense_pass_pick_fork) and for the one that puts a pass on one card or cuts it over the
// cards (dsf_plan): llama-passprice-fork.h. They had one each: on GLM 5.4 at 8,192 cells the first priced the split of 4,096 tokens at 9.2 s, the second at 19.0 (a fitted
// formula whose attention grows with every cell), it takes 8.3, and one card ran the pass in 14.9
static ppw_book g_pass_book;   // the prompt passes that ran, each under the way it ran; under g_plan_mu
// Every way's time of a pass, by the plan's inputs, the cards' speeds as measured, the attention kinds at the pass's own place and every pass that ran so far. add_us: what the
// caller knows a pass sends besides (weights in RAM). Its fixed part is every weight read once by the kernels (measured at start, g_mm_read) and the graph's build and launch.
// s (if asked): each card's share of the tokens in a cut. Empty: no plan of this model yet. For one planning step: it holds a copy of the state
struct dsplit_calc {
    dsxn_in base;
    std::vector<ppx_att_kind> att;
    double fixed = 0.0, cells = 0.0, n_exp = 0.0;
    passcalc_prune pr;
    std::vector<double> swa;
    unsigned ways = 0;
    dsxn_in at(const ppw_place & q) const;
    passcalc_in in(const ppw_place & q) const;   // what the calculation reads, all of it
    ppw_times operator()(const ppw_place & q, std::vector<double> * s = nullptr) const;
};
static bool dsplit_calc_now(const std::vector<ppx_att_kind> & att, double add_us, dsplit_calc & c) {   // under g_plan_mu
    if (g_sched_in.L <= 0 || g_cards.empty()) { return false; }
    c.base = g_sched_in; c.att = att; c.cells = g_sched_cells; c.swa = g_sched_swa; c.ways = dsplit_ways_now(); c.n_exp = (double) g_n_expert.load();
    dsplit_sched_rel(c.base);
    double llama_lm_graph_us_fork();   // llama-context.cpp
    c.fixed = add_us + llama_lm_graph_us_fork();
    if (const auto rd = g_mm_read.find(g_cards.back()); rd != g_mm_read.end() && rd->second > 0.0) { c.fixed += g_w_bytes_tok / rd->second * 1e6; }
    c.pr = g_sched_prune;
    { int pl = -1, nl = 0; int64_t kw = 0; if (llama_dsv41_prune_get_fork(&pl, &nl, &kw) || nl > 0) { c.pr = { pl, nl, kw }; } }   // what its graph set stands above the model's layers
    return true;
}
dsxn_in dsplit_calc::at(const ppw_place & q) const {
    dsxn_in in = base;
    const double p = (double) q.n, end = q.c0 + p;
    in.T = q.n; in.c0 = q.c0;
    if (!att.empty()) { in.att_tok = 0.0; }   // none known: the plan's
    for (const auto & a : att) { in.att_tok += ppx_att_us(a, p, ppx_att_rows(a, p, end)); }
    for (int il = 0; il < in.L; ++il) {   // the other cards read the cells this pass sees
        const double w = swa[il], seen0 = w > 0.0 ? std::min(cells, w + (double) base.T) : cells, seen = w > 0.0 ? std::min(end, w + p) : end;
        if (seen0 > 0.0) { in.kv_b[il] *= seen / seen0; }
    }
    return in;
}
passcalc_in dsplit_calc::in(const ppw_place & q) const { return { at(q), fixed, n_exp, std::max(q.c0 + (double) q.n, q.end), ways, pr }; }
ppw_times dsplit_calc::operator()(const ppw_place & q, std::vector<double> * s) const { return passcalc(in(q), s); }
ppw_price_fn llama_dsplit_prices_fork(const std::vector<ppx_att_kind> & att, double add_us) {
    std::lock_guard<llama_checked_mutex> lk(g_plan_mu);
    dsplit_calc calc;
    if (!dsplit_calc_now(att, add_us, calc)) { return {}; }
    const auto P = std::make_shared<ppw_prices<dsplit_calc>>(g_pass_book, calc);
    return [P, calc](const ppw_place & q, ppw_times * bare, std::vector<double> * s) { if (s) { (void) calc(q, s); } return P->at(q, bare); };
}
// The calculated and corrected time (us) of a pass of n tokens after c0 cells as the dense split with every layer's experts shared over the cards. -1: not possible here, or no plan yet
double llama_dsplit_shared_stream_us_fork(double c0, int64_t n, const std::vector<ppx_att_kind> & att, double add_us) {
    if (n < DSF_LEAST_SPLIT_T || !dsplit_opt_auto() || !dsplit_split_model_on() || llama_dsplit_experts_mode_fork() != -1) { return -1.0; }
    const ppw_price_fn at = llama_dsplit_prices_fork(att, add_us);
    return at ? at({ c0, (uint32_t) n, c0 + (double) n }, nullptr, nullptr)[PPW_SHARED] : -1.0;
}

double llama_dsplit_plan_share_fork(int64_t n_tokens) {
    std::lock_guard<llama_checked_mutex> lk(g_plan_mu);
    const int b = dsplit_bucket_of(n_tokens);
    auto tt = g_tune.find(b);
    if (tt != g_tune.end() && tt->second.s >= 0.0) { return tt->second.s; }
    auto it = g_plans.find(b);
    return it == g_plans.end() || !it->second.plan.valid ? -1.0 : it->second.plan.share;
}

// --moe split-experts=auto|0|1: who decides whether the helpers in a split also take experts. 0 (tune the dense split alone
// first, so its timing problems are not mixed with the experts'; the experts on the prefill cards come after): dense split only, the helpers take token
// ranges of the dense part and no experts (the card with the fastest link computes them all). auto (the default now): the balance's trial (dsplit_expert_trial) decides from what the measured pass leaves idle; the older split planner and tuner,
// per layer and pass size. 1: dense split plus experts as before the planner (the link-ratio start and the per-layer controller), whatever the planner says.
struct xo_call { std::string kind, pick; int64_t tokens; bool forced; double us; };
static std::mutex g_xo_mu;
static std::vector<xo_call> g_xo;
static bool xo_on() { static const bool on = llama_moe_get_opt("stats") != nullptr; return on; }   // a -dbg run (run.py passes stats=)
static std::deque<xo_call> g_xo_ring;   // the last 256 calls, always kept: /moe/stats streams them and the crossovers they show (one record a prompt call)
void llama_xo_rec_fork(const char * kind, int64_t tokens, const std::string & pick, bool forced, double us) {
    std::lock_guard<std::mutex> lk(g_xo_mu);
    g_xo_ring.push_back({ kind, pick, tokens, forced, us });
    if (g_xo_ring.size() > 256) { g_xo_ring.pop_front(); }
    if (xo_on()) { g_xo.push_back({ kind, pick, tokens, forced, us }); }
}
void llama_xo_add_us_fork(const char * kind, double us) {
    std::lock_guard<std::mutex> lk(g_xo_mu);
    for (auto it = g_xo_ring.rbegin(); it != g_xo_ring.rend(); ++it) { if (it->kind == kind) { it->us += us; break; } }
    if (!xo_on()) { return; }
    for (auto it = g_xo.rbegin(); it != g_xo.rend(); ++it) { if (it->kind == kind) { it->us += us; return; } }
}
// /moe/stats: "calls" (the last 256 prompt calls: kind, tokens, pick, forced, ms per token) and "crossovers" (per kind, the planner's own settled pick per call
// size and where it changes, numbered from 1, with the ms per token at the switch and at the size before it), the same rule as tools/crossover_db.py
std::string llama_xo_json_fork() {
    std::vector<xo_call> v;
    { std::lock_guard<std::mutex> lk(g_xo_mu); v.assign(g_xo_ring.begin(), g_xo_ring.end()); }
    auto esc = [](std::string x) { for (char & c : x) { if (c == '"' || c == '\\' || c < ' ') { c = ' '; } } return x; };
    std::string o = "\"calls\":[";
    for (size_t i = 0; i < v.size(); ++i) {
        o += format("%s{\"kind\":\"%s\",\"tokens\":%lld,\"pick\":\"%s\",\"forced\":%d,\"ms_tok\":%.4f}", i ? "," : "", v[i].kind.c_str(), (long long) v[i].tokens,
                    esc(v[i].pick).c_str(), (int) v[i].forced, v[i].tokens > 0 ? v[i].us / 1e3 / (double) v[i].tokens : 0.0);
    }
    o += "],\"crossovers\":[";
    std::map<std::string, std::map<int64_t, std::pair<std::string, double>>> by;   // kind -> size -> (settled pick, ms per token)
    for (const auto & c : v) { if (!c.forced && c.us > 0.0 && c.tokens > 0) { by[c.kind][c.tokens] = { c.pick, c.us / 1e3 / (double) c.tokens }; } }
    bool first = true;
    for (const auto & [kind, m] : by) {
        int idx = 0;
        for (auto a = m.begin(), b = std::next(m.begin()); a != m.end() && b != m.end(); ++a, ++b) {
            if (a->second.first == b->second.first) { continue; }
            o += format("%s{\"kind\":\"%s\",\"idx\":%d,\"from\":\"%s\",\"to\":\"%s\",\"pos\":%lld,\"ms_tok\":%.4f,\"pos_before\":%lld,\"ms_tok_before\":%.4f}",
                        first ? "" : ",", kind.c_str(), ++idx, esc(a->second.first).c_str(), esc(b->second.first).c_str(), (long long) b->first, b->second.second,
                        (long long) a->first, a->second.second);
            first = false;
        }
    }
    return o + "]";
}
void llama_xo_flush_fork() {
    if (!xo_on()) { return; }
    std::vector<xo_call> v;
    { std::lock_guard<std::mutex> lk(g_xo_mu); v.swap(g_xo); }
    for (const auto & c : v) {
        llama_moe_stats_log_fork("XOC", format("kind=%s tokens=%lld pick=%s forced=%d us=%.0f", c.kind.c_str(), (long long) c.tokens, c.pick.c_str(), (int) c.forced, c.us).c_str());
    }
}
static std::atomic<int64_t> g_force_call{0};
void llama_force_window_call_fork(int64_t n_tokens) { g_force_call.store(n_tokens, std::memory_order_relaxed); }
bool llama_force_window_now_fork() {
    const double from = llama_live_opt([]() -> double { const char * e = llama_moe_get_opt("force-from"); return e ? atof(e) : 0.0; });
    static const double len  = [] { const char * e = llama_moe_get_opt("force-len");  return e ? atof(e) : 0.0; }();
    return force_window_in(from, len > 0.0 ? from + len : 0.0, (double) g_force_call.load(std::memory_order_relaxed));
}
int llama_dsplit_experts_mode_fork() {
    const int forced = llama_dsplit_experts_mode_set_fork();
    return forced == 1 && !llama_force_window_now_fork() ? -1 : forced;   // outside the force window the trial decides
}
int llama_dsplit_experts_mode_set_fork() {
    static const int mode = [] {
        const char * e = llama_moe_get_opt("split-experts");
        if (!e) { return -1; }   // auto: the balance tries experts on the helpers by what the measured pass leaves idle (dsplit_expert_trial)
        if (strcmp(e, "auto") == 0) { return -1; }
        return atoi(e) != 0 ? 1 : 0;
    }();
    return mode;
}

// --moe split-f16=0|in|1 (default 0): the precision of what crosses between the cards in a split layer (expert split and dense split alike). Two tensors cross per
// layer, both [n_embd, tokens]: the hidden state, to the card that computes experts on it, and the experts' weighted sum, back to the card that holds the
// tokens. As f16 they are half the bytes on the helper's link, where they sit on the layer's critical path (GLM-5.3-Flash, 8k tokens: 131 MB each way,
// 20 ms + 21 ms of a x4 link per layer as f32).
//   1   f16 both ways: half the bytes
//   in  f16 there, f32 back: the experts' matmuls quantise their input to 8 bits anyway, the sum that goes into the residual stream keeps all its bits
//   0   f32 both ways: bit-for-bit what one card computes, up to the order of the additions
int llama_dsplit_hop_mode_fork() {
    static const int mode = [] {
        const char * e = llama_moe_get_opt("split-f16");
        if (!e) { return 0; }   // f32 by default: f16 hops cost up to +0.4% perplexity where the dense split ran (Next IQ3_S, 10 chunks paired, f16 vs f32 +0.33 +- 0.17%); split-f16=1 trades that for half the link bytes
        if (strcmp(e, "in") == 0) { return 2; }
        return atoi(e) != 0 ? 1 : 0;
    }();
    return mode;
}

// The hand-offs of the DENSE split (token ranges; the expert-only split keeps llama_dsplit_hop_mode_fork): f16 both ways unless --moe split-f16 says otherwise
// (enable it only in the dense split and see what the balance comes to). The helper's tokens cross to the expert card and their experts' sum
// comes back every MoE layer, 2 x n_embd x 4 bytes per token as f32: MiMo's x4 card spent 238 us per token on that, more than its dense compute (182 us).
// Perplexity: f16 hops measured +0.33 +- 0.17% (Next IQ3_S, 10 chunks paired) before; the paired check on the models that split is still to be repeated.
int llama_dsplit_hop_mode_range_fork() {
    static const int mode = [] {
        const char * e = llama_moe_get_opt("split-f16");
        return e ? llama_dsplit_hop_mode_fork() : 1;
    }();
    return mode;
}

// ---- the live balance of the dense split (any number of cards) ---------------------------------------------------------------
// Two kinds of share per card, each balanced on its own part of the cards' busy time in the pass just run (ggml_sched_card_stat: device stamps in front of
// and behind every split, the expert chains apart from the rest):
//   s_i  card i's share of the tokens (its range): the dense parts. A token of its range costs card i its measured dense time over its tokens, plus the
//        hand-offs of that token over its link to the expert card and back (modelled from the probed link rates and the bytes per token: a copy has no
//        stamp), plus once per pass the KV caches of the attention layers other cards hold, read over its link (llama-splitplan-fork.h, dsb_card). The
//        shares that make every card take equally long are the target (dsb_target): the first measured pass of a size moves all the way there, later
//        passes half way, and nothing moves while the cards end within 3% of each other: fast at the start, then small moves that follow the drift for
//        as long as the server runs. A card too slow to help (even split-min-share of the tokens would make it the last) gets no range; it comes back
//        when the others get slower. Without the hand-offs the first balance put 52-54% of GLM-5.3-Flash's tokens on the x4 card of 2x RTX 3090, where a
//        fixed 45% was the fastest of 15/30/45/60% (15k prompt: 420 against 387-389 prompt t/s at 30% and 60%).
//   f_i  card i's share of each layer's experts: the MoE parts. All on the expert card (the dense split alone) until the token shares have held for two
//        passes; then the experts go on at the same ratio, f_i = s_i, and are kept only if the pass gets faster per token than the dense split alone.
//        Slower: the helpers' f halve, pass by pass, and below 2% together the experts are abandoned: the dense split alone again. Kept: f is balanced
//        on the cards' expert times as s is on the dense ones. A pass whose graph does not fit with the helpers' experts drops them at once.
// Before anything is measured every card takes an equal share (from the card count, 50% each on two cards; the start from the link ratio,
// 30% on the x4 card, was wrong: the dense weights are copied once, a token's dense work does not cross a link). A size not measured yet starts from the
// nearest measured size, else from the last shares of an earlier run (state file). Per pass-size bucket, stored per model, cards and build
// (dsplit_state_key). --moe split-balance=0: the planner's shares and no experts on the helpers; --moe dense-split-share=X fixes the first card's share
// by hand (tests: the other cards split the rest equally).
using dsplit_card_stat = sched_card_stat;
extern "C" {
    GGML_API uint64_t ggml_backend_sched_upload_bytes_fork(ggml_backend_dev_t dev);   // a card's uploaded bytes since the last read (pass statistics)
    GGML_API void     ggml_backend_sched_link_bytes_fork(ggml_backend_dev_t dev, uint64_t * in_host, uint64_t * in_card, uint64_t * out_card);   // its other link traffic
}
namespace {
struct dsplit_bal {
    std::vector<ggml_backend_dev_t> dev;   // the cards, in range order (the expert card last)
    std::vector<double> s, f;              // the next pass's token and expert shares
    std::vector<double> s_run, f_run;      // the shares the measured pass ran with
    std::vector<double> c;                 // dense us per token of each card's own range (the last measured; kept while a card has no range)
    std::vector<double> hop, k;            // modelled per card: hand-offs (us per token), KV reads (us per pass)
    std::vector<double> d, m;              // dense and expert ms of each card in the measured pass
    std::vector<std::vector<double>> seg;   // each card's dense us a token, layer by layer; empty: the cards' layers did not match
    std::vector<double> wd, wm, wx;        // measured idle ms of each card before its dense / expert splits, and its longest single wait (ggml_sched_card_stat)
    std::vector<double> up;                // ms each card's link spent on host uploads in the measured pass: its uploaded bytes / its measured link rate
    // The pass on each card by cause, all measured by stream stamps (ggml_sched_card_stat):
    // d + m (kernels) + uw (waiting for its expert uploads) + xw (waiting for another card's result) + st (the rest: nothing queued, and the
    // time before its first and after its last split) = span, the pass on the cards. ln: its upload stream's busy time (overlaps the kernels).
    std::vector<double> uw, xw, st, ln;
    std::vector<double> gb_up, gb_host, gb_in, gb_out;   // GB over its link in the pass: expert uploads, other inputs from host memory, from other cards, to other cards
    double span = 0.0;                     // ms, the measured pass: first split start to last split end over all cards
    std::vector<int64_t> tok;              // tokens of each card in the measured pass
    uint32_t cap = 0;                      // the card limit that pass ran under (the limit changes from pass to pass when the pools shrink it): %limit is of this, not of a later pass's
    uint32_t plim = 0;                     // the pass limit that pass ran under (all cards): a pass with fewer tokens is its call's last, the rest of the prompt
    int    phase = 0, n = 0, still = 0;    // phase: 0 balancing the token shares, 1 experts on trial, 2 the dense split alone (experts abandoned), 3 with experts, 5 the reference pass of a pair
    double ref_v = 0.0;                    // us per token of the dense split alone: the trial's reference
    double exp_v = 0.0;                    // us per token of the last pass with experts on the helpers (compared against the reference pass that follows it)
    std::vector<double> exp_f;             // the helpers' expert shares that pass ran with
    int    wait = 2;                       // dense-alone passes to measure before the next try of experts on the helpers (2 at first, 8 after an abandoned try)
    double v = 0.0;                        // us per token of the last pass (its span on the cards)
    std::string last;                      // what the last step did (/moe/stats, the log)
};
std::map<int, dsplit_bal>       g_bal;                // under g_plan_mu
// each card's dense cost by position, for the next pass's own place in the prompt (dsb_cost_at)
struct dsb_range { int64_t from, to, T; double c; };   // a card's tokens in a pass of T, and their dense us a token
std::map<ggml_backend_dev_t, std::vector<dsb_range>> g_bal_pts;   // the last split passes, oldest first; under g_plan_mu
std::atomic<int64_t>            g_bal_pos0{-1};       // the first position of the pass about to run

// --moe share-adj=F (research: tune the balance on Qwen3.6's many passes): the other cards' share offset fixed at F for the whole run (above 0:
// the other cards get more than the equal dense time), to map the pass time against the share on one cell.
static bool dsplit_adj_forced(double & v) {
    const bool on = llama_live_opt([]() -> bool { return llama_moe_get_opt("share-adj") != nullptr; });
    static const double val = on ? atof(llama_moe_get_opt("share-adj")) : 0.0;
    v = val;
    return on;
}
bool                            g_bal_used = false;   // a graph builder takes its shares from here
int                             g_bal_last = -1;      // the bucket of the last step
long long                       g_bal_t_ms = 0;       // wall time (ms since the epoch) of the last step: run.py tells this cell's passes from an earlier cell's
dsplit_bal                      g_one_bal;            // the last prompt pass that ran on ONE card (pass statistics for single-GPU runs too), under g_plan_mu
long long                       g_one_t_ms = 0;       // wall time of that pass; /moe/stats reports whichever of the two reports is newer
std::vector<ggml_backend_dev_t> g_rng_dev;            // the cards of the last split graph, in range order (the cards with no range included)
std::vector<int64_t>            g_rng_tok;            // and their tokens
int64_t                         g_rng_seq = 0;        // split graphs built so far (one per pass whose size changed) and when the last was built: the pass running now
int64_t                         g_rng_t0  = 0;
long                            g_card_seen = 0;
const char * dsplit_bal_phase(int p) {
    return p == 0 ? "balancing the token shares" : p == 1 ? "experts on trial" : p == 2 ? "dense split alone" : p == 4 ? "one card" : p == 5 ? "reference pass of the expert trial" : "dense split with experts";
}
// f: the helpers' expert shares in force (a new pass-size bucket starts from them); exp_idle: each helper's wait for the other cards in the experts pass, as a
// share of that pass (ms now). wait 1: the first measured pass starts the trial (2 earlier: a session of two requests never saw the experts on the helpers; the
// start is capped at the even share, so a cold first pass's long idle time cannot overshoot it)
// extra, saved: the start's per-unit-share costs (dsplit_xshares_balance), kept for the verdict's step from the experts pass's idle.
struct dsplit_xtrial { int phase = 2; int wait = 1; double ref_v = 0.0, exp_v = 0.0, exp_cm = -1.0, ref_cm = -1.0, saved = 0.0; std::vector<double> exp_f, exp_idle, f, extra; dsplit_noise noise; dsplit_att att; };   // noise: the dense split alone, pass to pass (dsplit_noise_add)
static dsplit_xtrial g_xt;
// --moe split-experts-share=F (measurement): the helpers hold F of every layer's experts together (split evenly) on every split pass inside the
// force window, no trial and no reference pass; -1 (unset) leaves the trial in charge. Measures the dense split plus experts at a fixed share against
// split-experts=0 per pass size and context, the data the switch's rule is fitted on.
static double dsplit_xshare_fixed() {
    const double f = llama_live_opt([]() -> double { const char * e = llama_moe_get_opt("split-experts-share"); return e && atof(e) >= 0.0 ? std::min(atof(e), 0.95) : -1.0; });
    return f >= 0.0 && llama_force_window_now_fork() ? f : -1.0;
}
dsplit_bal & dsplit_bal_get(int b, const std::vector<ggml_backend_dev_t> & dev) {
    auto it = g_bal.find(b);
    if (it != g_bal.end() && it->second.dev == dev) { return it->second; }
    dsplit_bal & B = g_bal[b];
    B = dsplit_bal();   // new, or the cards changed (a card left out for memory): start over
    const size_t n = dev.size();
    B.dev = dev;
    B.s.assign(n, n ? 1.0 / (double) n : 0.0);
    if (dsplit_xshare_fixed() >= 0.0 && n >= 2) { g_xt.f.assign(n - 1, dsplit_xshare_fixed() / (double) (n - 1)); }
    B.f = llama_dsplit_f_fresh_fork(n, g_xt.f);   // the expert trial's shares in force: a pass of a size not seen before keeps them (a fresh bucket ran at 0% and restarted the trial)
    B.c.assign(n, 0.0); B.hop.assign(n, 0.0); B.k.assign(n, 0.0); B.d.assign(n, 0.0); B.m.assign(n, 0.0); B.wd.assign(n, 0.0); B.wm.assign(n, 0.0); B.wx.assign(n, 0.0); B.tok.assign(n, 0);
    B.s_run = B.s; B.f_run = B.f;
    B.phase = 2;   // the dense split alone: every expert on the expert card
    B.last = "nothing measured yet";
    (void) b;      // the first shares come from dsplit_zw, the same for every pass size; B keeps the measured times of the size's last pass
    return B;
}
// The expert shares of a pass of n_tokens, the one reader for every per-pass caller (under g_plan_mu): the bucket's own, else what a new bucket starts with
// (llama_dsplit_f_fresh_fork on the cards of the last measured bucket), so reads before and after the bucket exists agree. dev: the cards, in share order.
// Empty when no bucket was ever measured (nothing known: the dense split alone). tests/test-split-fork.cpp keeps per-pass lookups in here.
static std::vector<double> dsplit_f_of(int64_t n_tokens, std::vector<ggml_backend_dev_t> & dev) {
    const auto bt = g_bal.find(dsplit_bucket_of(n_tokens));
    if (bt != g_bal.end() && !bt->second.f.empty()) { dev = bt->second.dev; return bt->second.f; }
    const auto last = g_bal_last >= 0 ? g_bal.find(g_bal_last) : g_bal.end();
    dev = last != g_bal.end() ? last->second.dev : std::vector<ggml_backend_dev_t>();
    return llama_dsplit_f_fresh_fork(dev.size(), g_xt.f);
}
double dsplit_link(ggml_backend_dev_t d) {
    return d && ggml_backend_dev_is_gpu(d) ? dsplit_link_once(d) : 0.0;
}
// what a card's link adds, modelled from the planner's numbers (g_hop_bytes_tok, g_kv_layers) and the probed link rates: the stamps time compute, not copies
void dsplit_bal_costs(dsplit_bal & B) {
    const size_t n = B.dev.size();
    if (n == 0) { return; }
    const double bx = dsplit_link(B.dev[n - 1]);
    for (size_t i = 0; i < n; ++i) {
        const double bi = dsplit_link(B.dev[i]);
        B.hop[i] = i + 1 < n && bi > 0.0 && bx > 0.0 ? g_hop_bytes_tok / (std::min(bi, bx) * 1e3) : 0.0;
        B.k[i]   = 0.0;
        for (const auto & kl : g_kv_layers) {
            if (kl.first == B.dev[i] || bi <= 0.0) { continue; }
            double bl = dsplit_link(kl.first);
            if (bl <= 0.0) { bl = bi; }
            B.k[i] += kl.second / (std::min(bi, bl) * 1e3);
        }
    }
}
// --moe split-pass=1 (default: the expert card uses its whole micro-batch, not half): passes sized pass by pass with the expert card
// at its one-card limit (llama_context::decode), the other cards at what they finish in the expert card's time (dsplit_zw).
// 2: equal passes of at most that size; 0: the old pass of one card's limit split by the shares (A/B only)
int dsplit_split_pass_mode() {
    const int m = llama_live_opt([]() -> int { const char * e = llama_moe_get_opt("split-pass"); return e ? atoi(e) : 0; });   // default off (llama_context::decode)
    return m;
}
bool dsplit_split_pass_on() { return dsplit_split_pass_mode() != 0; }
// Two limits, not one: what ONE card holds (its micro-batch: the most tokens its range of a pass takes, the buffers allocated
// on it) and what a pass of ALL cards takes (the expert card's limit + what each other card keeps up with, llama_dsplit_pass_size_fork).
std::atomic<uint32_t> g_card_lim { 0 };   // the card limit of the decode call in progress (llama_dsplit_note_limit_fork), 0 = not known
// The context's card limit: the largest micro-batch one card holds (cparams.n_ubatch, what a pass may take before the pools' room cuts it). Every pass's share
// is reported against THIS one number (against each pass's own, cut limit showed 6176 and 4536 tokens both as 100%).
std::atomic<uint32_t> g_card_max { 0 };
std::atomic<uint32_t> g_pass_lim { 0 };   // the pass limit last sized from it, 0 = not sized

// ---- the token shares before any pass is measured (the rule for every split pass, the first one included) ----------------------------------
// The cards' dense parts end together, as after every measured pass (llama_dsplit_bal_shares_fork):  tokens_i = k_i x the expert card's tokens,
//   k_i = w_x / (d_i + h_i), per token:  w_x the expert card's dense time (with --moe split-pieces=1 its own range's experts),
//     d_i card i's dense time;  h_i its hand-offs over the slower of its and the expert card's link
// Every value comes from what the server measured at start, nothing assumed: the model's compute per token on the expert card (c_us, the pass planner's timed
// batches) split by the model's expert share of a token's weights (g_xf_avg), the cards' sustained compute ratio and link rates (probe), the hand-off bytes
// per token (g_hop_bytes_tok). Nothing is stored: coolers, clocks, power limits and cards change between starts.
// A fixed factor of 0.75 stood in front of k earlier and gave the second card 41-43% of the first pass where the balance then went to 48-51% (Qwen3.8 27B, Flash-Next,
// DeepSeek V4, NemoChonk Flash); a dense model's passes were never measured, so it kept 43% and stood still a third of every pass. k alone gives 48-50% there.
struct dsplit_zw {
    std::vector<ggml_backend_dev_t> dev;   // card order, the expert card last
    std::vector<double> k;                 // per card: its tokens per expert-card token (the expert card's own: 1)
    bool   measured = false;
    std::string src;                       // where k came from (the log)
};
dsplit_zw g_zw;
std::vector<ggml_backend_dev_t> g_found;   // the cards whose ratio was found before the first request (llama_dsplit_ratio_next_fork), under g_plan_mu
dsb_ratio_search g_search;           // under g_plan_mu
bool             g_searching = false;
bool             g_search_one = false;   // the search's last pass, on one card
bool dsplit_zw_pieces() {   // --moe split-pieces=1: each range's experts as their own op, the expert card's own range first
    const bool on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("split-pieces"); return e && atoi(e) != 0; });
    return on;
}
// a card's probed quantised-matmul rate (llama-gpu-probe-fork.cpp; the sustained one where measured), 0: not probed
static double dsplit_card_rate(ggml_backend_dev_t d) {
    const auto * p = llama_gpu_probe_find_fork(d);
    return p ? (p->compute_sust > 0.0 ? p->compute_sust : p->compute) : 0.0;
}
// k of every card from the start-of-server measurements (see above); without the compute per token (not timed yet) the hand-offs cannot be put in time and are
// left out (k too high by their share): the first measured pass takes that back
void dsplit_zw_prior(const std::vector<ggml_backend_dev_t> & dev, std::vector<double> & k, std::string & src) {
    const size_t n = dev.size(), x = n - 1;
    k.assign(n, 0.0);
    k[x] = 1.0;
    const double xf = g_xf_avg > 0.0 && g_xf_avg < 1.0 ? g_xf_avg : 0.5;
    const double wf = dsplit_zw_pieces() ? xf : 1.0 - xf;   // the expert card's window: its own experts (pieces) or its own dense part, as a share of its compute
    const double c_us = llama_moe_cache_compute_us_fork();
    const double sx = dsplit_card_rate(dev[x]), bx = dsplit_link(dev[x]);
    for (size_t i = 0; i < x; ++i) {
        const double si = dsplit_card_rate(dev[i]), bi = dsplit_link(dev[i]);
        const double slow = si > 0.0 && sx > 0.0 ? sx / si : 1.0;   // card i's dense time per token against the expert card's
        // the expert card's compute per token: the pass planner's timed batches, else the model's weight bytes a token reads over the expert card's probed
        // quantised-matmul rate (weight bytes x tokens per second, llama-gpu-probe-fork.cpp); the hand-offs need it to be put in time (left out
        // while the compute per token was not timed yet, the first pass gave the x4 card 0.69 x the x16's tokens where its measured k was 0.65 x 0.75)
        const double c_x = c_us > 0.0 ? c_us : (sx > 0.0 && g_w_bytes_tok > 0.0 ? g_w_bytes_tok / sx * 1e6 : 0.0);
        const double h_i = bi > 0.0 && bx > 0.0 ? g_hop_bytes_tok / (std::min(bi, bx) * 1e3) : 0.0;
        k[i] = c_x > 0.0 ? c_x * wf / (c_x * (1.0 - xf) * slow + h_i) : wf / ((1.0 - xf) * slow);
    }
    src = c_us > 0.0 ? format("start-of-server measurements: %.0f us/token compute, experts %.0f%% of it, hand-offs %.0f bytes/token", c_us, 100.0 * xf, g_hop_bytes_tok)
                     : format("start-of-server measurements: %.0f us/token compute from the probed matmul rate, experts %.0f%% of the weights, hand-offs %.0f bytes/token",
                              sx > 0.0 && g_w_bytes_tok > 0.0 ? g_w_bytes_tok / sx * 1e6 : 0.0, 100.0 * xf, g_hop_bytes_tok);
}
// the token shares of these cards for a pass (empty: the rule is off)
std::vector<double> dsplit_zw_shares(const std::vector<ggml_backend_dev_t> & dev) {
    if (dev.size() < 2) { return {}; }
    if (g_zw.dev != dev) {   // the first pass, or the cards changed
        g_zw = dsplit_zw();
        g_zw.dev = dev;
    }
    if (!g_zw.measured) { dsplit_zw_prior(dev, g_zw.k, g_zw.src); }   // again until a pass is measured: the compute per token may be timed by now
    std::vector<double> s = g_zw.k;
    const double sum = std::accumulate(s.begin(), s.end(), 0.0);
    for (double & v : s) { v /= sum; }
    return s;
}
// the next pass's shares from the measured one: layer by layer, else (--moe split-by-layer=0, or layers that do not match) from the totals
static std::vector<double> dsplit_shares_measured(const dsplit_bal & B) {
    const bool on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("split-by-layer"); return !e || atoi(e) != 0; });
    std::vector<double> s;
    if (on && B.seg.size() == B.c.size() && B.seg.size() >= 2) { s = dsb_shares_by_layer(B.seg, B.hop); }
    return s.empty() ? dsb_shares_after_pass(B.c, B.hop) : s;
}
// after a measured pass (B: its times per card, card order as g_zw.dev): k from the pass's own times, for the log and /moe/stats (the next pass takes its shares from the times themselves)
void dsplit_zw_step(const dsplit_bal & B, int64_t T) {
    const size_t n = B.dev.size();
    if (n < 2 || g_zw.dev != B.dev || T <= 0) { return; }
    const size_t x = n - 1;
    if (B.tok.size() != n || B.tok[x] <= 0) { return; }
    // the expert card's window per own token: its own range's experts (pieces; it computes every token's experts, the same time per token) or its own dense part
    const bool   pieces = dsplit_zw_pieces() && B.m[x] > 0.0;
    const double w_x = pieces ? B.m[x] * 1e3 / (double) T : B.c[x] + B.hop[x];
    std::vector<double> k = g_zw.k;
    std::string txt;
    for (size_t i = 0; i < x; ++i) {
        const double cost = B.c[i] + B.hop[i];
        if (B.tok[i] <= 0 || cost <= 0.0 || w_x <= 0.0) { continue; }   // no range this pass: its k stays
        k[i] = w_x / cost;
        txt += format("%s %s k %.2f (the expert card's %s %.0f us/token / its dense %.0f + hand-offs %.0f)", txt.empty() ? "" : ",", ggml_backend_dev_name(B.dev[i]),
                k[i], pieces ? "experts" : "dense part", w_x, B.c[i], B.hop[i]);
    }
    g_zw.k = k;
    g_zw.measured = true;
    g_zw.src = "the last pass's measured times";
    static const bool detail = getenv("GGML_SCHED_PASS_STATS") && atoi(getenv("GGML_SCHED_PASS_STATS")) == 1;   // the waits by cause are measured
    const double w = detail && x < B.xw.size() ? B.xw[x] : B.wd[x];
    LLAMA_LOG_WARN("split shares: %s; the expert card waited %.0f ms of %.0f (%.0f%%) for the other cards\n", txt.c_str(), w, B.span, B.span > 0.0 ? 100.0 * w / B.span : 0.0);
}

// Experts on the helpers (--moe split-experts=auto, the default). The dense split alone leaves the helper
// idle for most of the pass (Qwen3.6-35B at 35% VRAM, x16 + x4: the x4 card computed 199 ms of a 1136 ms pass); its experts cost it hand-offs of the other cards' tokens, its
// own expert compute and its own uploads over its link, so the helper may take only as many as fit its idle time. Everything comes from the last measured pass:
//   idle_i   the card's wait for the other cards (measured by cause)
//   extra_i  what ALL the experts would add to card i's chain: the larger of the expert card's expert time scaled by the dense time per token of the two cards and the
//            expert card's upload bytes over card i's link (compute and upload overlap), plus the other cards' tokens crossing to it
//   saved    what the expert card sheds per unit share given away: its expert kernels plus its waits for their uploads
//   f_i      the start: the shares at which every helper's chain ends with the expert card's (dsplit_xshares_balance), at most the even share; under one expert
//            of a layer the try is not made (earlier: half the idle over extra_i and a 2% floor, neither derived)
// Then the pass is the judge, as in the comment above dsplit_bal: faster per token than the dense split alone (ref_v): kept, f_i grows by the balanced step from
// the idle left in the experts pass; slower: f_i halves; below one expert of a layer together the experts are abandoned (dense split alone) and tried again
// after 8 passes. Helper experts that do not
// fit behind the copies are dropped by the veto below, which makes it wait 8 passes too.
// The expert trial's state is one per request, not one per pass-size bucket: a 64k prompt alternates pass sizes (7424 / 5888 / 10144 on GLM 3.0), each
// bucket saw every other pass, restarted its trial and the call's expert share stayed 0. The shares it sets go to every bucket's next pass.
static void dsplit_expert_trial_impl(dsplit_bal & B, int64_t T) {
    const size_t n = B.dev.size();
    if (dsplit_xshare_fixed() >= 0.0) { return; }   // a fixed share is measured: no trial
    if (dsplit_split_model_on() && llama_dsplit_experts_mode_fork() == -1) { return; }   // the planner picks "dense split + experts" per call (dsf_plan): no trial
    if (llama_dsplit_experts_mode_fork() != -1 || n < 2 || T <= 0 || B.f.size() != n || B.f_run.size() != n || B.xw.size() != n || B.v <= 0.0) { return; }
    const size_t x = n - 1;
    double fh = 0.0;
    for (size_t i = 0; i < x; ++i) { fh += B.f_run[i]; }   // the helpers' share of the experts in the pass just measured
    const auto set_f = [&](const std::vector<double> & fi) {   // every bucket of these cards: the next pass runs with the shares whatever its size
        g_xt.f.assign(fi.begin(), fi.begin() + x);
        for (auto & e : g_bal) {
            dsplit_bal & C = e.second;
            if (C.dev != B.dev || C.f.size() != n) { continue; }
            double sum = 0.0;
            for (size_t i = 0; i < x; ++i) { C.f[i] = fi[i]; sum += fi[i]; }
            C.f[x] = 1.0 - sum;
        }
    };
    // The shares that end the cards' expert chains together, from a pass of the dense split alone: the most a helper is given. A layer's experts start when every
    // card's dense part is done and the layer ends with the last card's chain, so past its even share a helper is the long pole. A card's time for every expert
    // of the pass: the measured expert time (the expert card's; under --moe staging=0 each card's home layers) at the card's probed matmul rate against the expert
    // card's (experts are quantised matmuls; the dense times per token where a card was not probed: they carry the ranges' attention, 0.77 between two equal
    // cards), or the expert uploads over the card's link when that is longer.
    // The idle rule below alone gave an idle helper on an equal card every expert (GLM 3.0 12k, 2 x 3090 on x16: idle 13.0 s, all experts would add 6.5 s: start
    // 100%, the roles swapped), where half each ran 12.6 s against 16.9 s.
    const auto even_shares = [&]() {
        double E = 0.0;
        for (size_t i = 0; i < n; ++i) { if (i == x || B.f_run[i] <= 0.0) { E += B.m[i]; } }
        const double rx = dsplit_card_rate(B.dev[x]);
        std::vector<double> ev(n, 0.0);
        double inv = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double link = dsplit_link_once(B.dev[i]), ri = dsplit_card_rate(B.dev[i]);
            // shortcut: under --moe staging=0 the stream's bytes are not in gb_up (0): compute alone decides; a helper on a much slower link needs them here
            const double upl  = link > 0.0 && x < B.gb_up.size() ? B.gb_up[x] / link * 1e3 : 0.0;
            const double slow = i == x ? 1.0 : ri > 0.0 && rx > 0.0 ? rx / ri : B.c[x] > 0.0 ? B.c[i] / B.c[x] : 0.0;
            ev[i] = std::max(E * slow, upl);   // ms for the experts
            if (ev[i] > 0.0) { inv += 1.0 / ev[i]; }
        }
        for (double & v : ev) { v = v > 0.0 && inv > 0.0 ? 1.0 / v / inv : 0.0; }
        return ev;
    };
    const auto idle_of = [&](size_t i) { return i < B.uw.size() ? dsplit_idle_ms(B.span, B.d[i] + B.m[i], B.uw[i]) : B.xw[i]; };   // llama-splitplan-fork.h
    std::string why;
    // The trial is paired (A B A B, fork/docs/planner-crossovers.md 4.3): a pass with experts on the helpers is judged against the dense-split-alone pass right
    // after it, not against a reference from earlier in the prompt. A long prompt's passes get slower per token as the context grows (GLM 3.0 64k:
    // 1173 against a 1197 reference "faster", 1205 against the same 1197 "slower", 1326 against 1415 "faster" - the reference aged, the verdict flipped every
    // pass and the share went 20 -> 9 -> 4 -> 2 -> 23 -> 12%). The reference pass costs half the trial's passes; it ends when the shares settle (phase 3).
    const auto judge = [&]() {   // the pair's verdict on g_xt.exp_v against g_xt.ref_v (already taken to the experts pass's context)
        std::vector<double> fi = g_xt.exp_f;
        fi.resize(x, 0.0);
        const dsplit_xverdict vd = dsplit_xtrial_verdict(g_xt.exp_v, g_xt.ref_v, fi, g_xt.exp_idle, g_xt.extra, g_xt.saved, dsplit_least_share(g_n_expert.load(std::memory_order_relaxed)), dsplit_noise_of(g_xt.noise), even_shares);   // llama-splitplan-fork.h
        g_xt.phase = vd.phase;
        if (vd.wait >= 0) { g_xt.wait = vd.wait; }
        why = format("pair: experts %.1f against the dense split alone %.1f us/token (noise %.1f%% over %d pairs), %s", g_xt.exp_v, g_xt.ref_v, 100.0 * std::max(0.0, dsplit_noise_of(g_xt.noise)), g_xt.noise.n, vd.better ? vd.more ? "faster: more" : "faster: settled" : "not faster: half");
        if (vd.abandoned) { why += ": abandoned (under one expert of a layer), the dense split alone, a new try in 8 passes"; }
        set_f(vd.f);
        LLAMA_LOG_WARN("split experts: %s; helpers now %.0f%% of the experts\n", why.c_str(), 100.0 * vd.tot);
    };
    // the attention cost per token and cell: the dense split's own passes (dsplit_att_of), else the moe-cache's prompt fit (0 until it is fitted)
    const double att_own = dsplit_att_of(g_xt.att), att = att_own >= 0.0 ? att_own : g_dsf_ps.att;
    if (fh <= 0.0) {   // every pass of the dense split alone: the noise against the slope known before it, then the slope
        const double cm = g_dsf_ps.pos0 >= 0 ? (double) g_dsf_ps.pos0 + 0.5 * (double) g_dsf_ps.T : -1.0;
        dsplit_noise_add(g_xt.noise, B.v, cm, att);
        dsplit_att_add(g_xt.att, B.v, cm, g_dsf_ps.T);
    }
    if (fh <= 0.0 && g_xt.phase == 5) {   // the reference pass of a pair: the verdict on the experts pass before it
        g_xt.ref_v = B.v;
        g_xt.ref_cm = (g_dsf_ps.pos0 >= 0 ? (double) g_dsf_ps.pos0 + 0.5 * (double) g_dsf_ps.T : -1.0);
        // the pair's second pass may sit elsewhere in the context (a new request starts at 0 cells: the experts pass at 6k cells lost to a reference at 0k, and the share halved although it was 4% faster):
        // the reference is taken to the experts pass's context with the attention cost per token and cell
        if (g_xt.exp_cm >= 0.0 && g_dsf_ps.pos0 >= 0) { g_xt.ref_v += att * (g_xt.exp_cm - ((double) g_dsf_ps.pos0 + 0.5 * (double) g_dsf_ps.T)); g_xt.ref_cm = g_xt.exp_cm; }
        judge();
        return;
    }
    if (fh <= 0.0) {   // measured: the dense split alone
        const bool avg = g_xt.ref_v > 0.0 && g_xt.phase == 2;
        const double cm = (g_dsf_ps.pos0 >= 0 ? (double) g_dsf_ps.pos0 + 0.5 * (double) g_dsf_ps.T : -1.0);
        g_xt.ref_v = avg ? 0.5 * (g_xt.ref_v + B.v) : B.v;
        g_xt.ref_cm = avg && g_xt.ref_cm >= 0.0 && cm >= 0.0 ? 0.5 * (g_xt.ref_cm + cm) : cm;
        g_xt.phase = 2;
        if (--g_xt.wait > 0) { return; }
        // The helpers can take experts over only where they idle: a helper that waits for the expert card has link and compute to spare, whatever the expert
        // card waits for (GLM 3.5 10400 tokens, rampool13: the x16 card was compute-bound, 3.7 s of experts with its 4.6 s upload hidden and 207 ms of
        // upload wait, so the old gate "the expert card waits over 5% for uploads" never opened while the x4 card waited 7.5 s of an 11.9 s pass; Qwen3.6-35B
        // at 35% VRAM, the case the old gate was written for, has the helper busy too and still fails here). Under 5% idle on every helper: nothing to try.
        // (earlier a gate "idle under 5% of the pass: nothing to try" stood here; the 5% was not derived. The start below gives a helper a share
        // only where its idle time pays for at least one expert of a layer, which is the derived form of that gate.)
        double idle_max = -1.0;
        for (size_t i = 0; i < x; ++i) { if (B.tok[i] > 0 && i < B.xw.size()) { idle_max = std::max(idle_max, idle_of(i)); } }
        if (idle_max < 0.0) {
            g_xt.wait = 8;
            LLAMA_LOG_WARN("split experts: the helpers' idle time is not measured in this pass (span %.0f ms): no trial on it\n", B.span);
            return;
        }
        const double least = dsplit_least_share(g_n_expert.load(std::memory_order_relaxed));
        if (least <= 0.0) {   // the least share and the abandon point are one expert of a layer: no trial without the expert count
            g_xt.wait = 8;
            LLAMA_LOG_WARN("split experts: the model's expert count is not known: no trial\n");
            return;
        }
        std::vector<double> fi(x, 0.0), idle(x, -1.0), extra(x, 0.0), comp(x, 0.0), upl(x, 0.0), hand(x, 0.0);
        const std::vector<double> ev = even_shares();
        // ms the expert card sheds per unit share given away: its expert kernels and its waits for their uploads
        const double saved = B.m[x] + (x < B.uw.size() ? B.uw[x] : 0.0);
        for (size_t i = 0; i < x; ++i) {
            const double link = dsplit_link_once(B.dev[i]);
            if (B.tok[i] <= 0 || link <= 0.0 || B.c[i] <= 0.0 || B.c[x] <= 0.0 || B.m[x] <= 0.0) { continue; }
            comp[i]  = B.m[x] * B.c[i] / B.c[x];                    // ms: all of the expert card's expert work, at card i's speed
            upl[i]   = B.gb_up[x] / link * 1e3;                     // ms: all of the expert card's expert uploads over card i's link
            hand[i]  = B.hop[i] * (double) (T - B.tok[i]) / 1e3;    // ms: the other cards' tokens crossing to card i
            extra[i] = std::max(comp[i], upl[i]) + hand[i];
            idle[i]  = idle_of(i);
        }
        const std::vector<double> fb = dsplit_xshares_balance(idle, extra, saved);   // llama-splitplan-fork.h
        bool any = false;
        std::string calc;
        for (size_t i = 0; i < x; ++i) {
            if (extra[i] <= 0.0) { continue; }
            bool capped = false;
            fi[i] = dsplit_xtrial_start(fb[i], ev[i], &capped);   // llama-splitplan-fork.h
            calc += format("%s%s idle %.0f ms, all experts would add %.0f ms (compute %.0f, upload %.0f, hand-offs %.0f) and take %.0f ms off the expert card: start %.0f%%%s",
                    calc.empty() ? "" : "; ", ggml_backend_dev_name(B.dev[i]), idle[i], extra[i], comp[i], upl[i], hand[i], saved, 100.0 * fi[i],
                    capped ? " (its even share: the cards' expert chains end together)" : "");
            any = any || fi[i] >= least;   // at least one expert of a layer (was 0.02, not derived)
        }
        g_xt.extra = extra; g_xt.saved = saved;
        if (!any) { g_xt.wait = 8; LLAMA_LOG_WARN("split experts: the helpers keep none (%s)\n", calc.empty() ? "nothing measured on them" : calc.c_str()); return; }
        set_f(fi);
        g_xt.phase = 1;
        LLAMA_LOG_WARN("split experts: trial, reference %.1f us/token: %s\n", g_xt.ref_v, calc.c_str());
        return;
    }
    // measured with experts on the helpers: settled shares (phase 3) stay; a trial pass is followed by its reference pass (phase 5), judged there
    if (g_xt.phase == 3 && --g_xt.wait > 0) { return; }   // settled: a reference pass every 8th pass keeps the verdict current as the context grows
    g_xt.exp_v = B.v;
    g_xt.exp_cm = g_dsf_ps.pos0 >= 0 ? (double) g_dsf_ps.pos0 + 0.5 * (double) g_dsf_ps.T : -1.0;
    g_xt.exp_f.assign(B.f_run.begin(), B.f_run.begin() + x);
    g_xt.exp_idle.assign(x, 0.0);
    for (size_t i = 0; i < x; ++i) { g_xt.exp_idle[i] = idle_of(i); }   // ms; -1 not measured: the verdict does not grow it
    if (g_xt.ref_cm >= 0.0 && g_xt.exp_cm >= 0.0) {   // the reference before it decides alone: no reference pass (dsplit_xtrial_ref_decides)
        const double corr = att * (g_xt.exp_cm - g_xt.ref_cm);
        if (dsplit_xtrial_ref_decides(g_xt.exp_v, g_xt.ref_v, corr, dsplit_noise_of(g_xt.noise))) {
            const double r0 = g_xt.ref_v;
            g_xt.ref_v += corr;
            g_xt.ref_cm = g_xt.exp_cm;   // the reference now stands at the experts pass's context
            LLAMA_LOG_WARN("split experts: pass with %.0f%% of the experts on the helpers took %.1f us/token; judged against the reference before it (%.1f us/token, %.1f for the cells between at %.5f us per cell from %s), no reference pass\n", 100.0 * fh, B.v, r0, corr, att, att_own >= 0.0 ? "the dense split's own passes" : "the prompt fit");
            judge();
            return;
        }
    }
    set_f(std::vector<double>(x, 0.0));
    g_xt.phase = 5;
    LLAMA_LOG_WARN("split experts: pass with %.0f%% of the experts on the helpers took %.1f us/token; the next pass runs the dense split alone as its reference\n", 100.0 * fh, B.v);
}
void dsplit_expert_trial(dsplit_bal & B, int64_t T) {
    dsplit_expert_trial_impl(B, T);
    for (auto & e : g_bal) { if (e.second.dev == B.dev) { e.second.phase = g_xt.phase; } }   // the balance line shows the trial's phase
}
// one measured split pass of bucket b: the step of the balance (under g_plan_mu)
void dsplit_bal_step(int b) {
    dsplit_card_stat st[16]; long gen = 0;
    const int nst = ggml_backend_sched_card_stats(st, 16, &gen);
    if (gen == g_card_seen) { return; }   // this pass was read already
    // a pass without its balance line hid where DeepSeek's 12k pass spent 18 of 30 s (no line in any DeepSeek log, three silent returns here): each one says why
    if (nst < 1 || g_rng_dev.empty() || g_rng_dev.size() != g_rng_tok.size()) {
        LLAMA_LOG_WARN("split balance: no line for this pass: %d cards with stats, %zu cards in the range, %zu token counts\n", nst, g_rng_dev.size(), g_rng_tok.size());
        return;
    }
    g_card_seen = gen;
    const size_t n = g_rng_dev.size();
    std::vector<const dsplit_card_stat *> cs(n, nullptr);
    for (int j = 0; j < nst; ++j) {
        const ggml_backend_dev_t d = ggml_backend_get_device(st[j].backend);
        for (size_t i = 0; i < n; ++i) { if (g_rng_dev[i] == d) { cs[i] = &st[j]; } }
    }
    int64_t T = 0;
    int64_t t_first = 0, t_last = 0;
    for (size_t i = 0; i < n; ++i) {
        if (g_rng_tok[i] <= 0) { continue; }
        if (!cs[i] || cs[i]->dense_us <= 0) {   // a card with tokens and no dense time: not this pass's measurement
            LLAMA_LOG_WARN("split balance: no line for this pass: card %zu of the range has %lld tokens and %s\n", i, (long long) g_rng_tok[i], cs[i] ? "no dense time" : "no stats");
            return;
        }
        T += g_rng_tok[i];
        t_first = t_first == 0 ? cs[i]->first_us : std::min(t_first, cs[i]->first_us);
        t_last  = std::max(t_last, cs[i]->last_us);
    }
    if (T <= 0 || t_last <= t_first) {
        LLAMA_LOG_WARN("split balance: no line for this pass: %lld tokens, first split at %lld us, last at %lld\n", (long long) T, (long long) t_first, (long long) t_last);
        return;
    }
    dsplit_bal & B = dsplit_bal_get(b, g_rng_dev);
    g_bal_last = b;
    g_bal_t_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    dsplit_bal_costs(B);
    B.n++;
    B.v     = (double) (t_last - t_first) / (double) T;   // the pass's span on the cards over its tokens
    B.s_run = B.s;
    B.f_run = B.f;
    if (const double fx = dsplit_xshare_fixed(); fx >= 0.0 && B.f_run.size() >= 2) {   // what ran, not what the balance would have picked: the next pass's shares come from ms / share
        B.f_run.assign(B.f_run.size(), fx / (double) (B.f_run.size() - 1)); B.f_run.back() = 1.0 - fx;
    }
    B.tok   = g_rng_tok;
    B.cap   = g_card_lim.load();
    B.plim  = g_pass_lim.load();
    double c_max = 0.0;
    B.up.assign(n, 0.0);
    B.uw.assign(n, 0.0); B.xw.assign(n, 0.0); B.st.assign(n, 0.0); B.ln.assign(n, 0.0);
    B.gb_up.assign(n, 0.0); B.gb_host.assign(n, 0.0); B.gb_in.assign(n, 0.0); B.gb_out.assign(n, 0.0);
    B.span = (double) (t_last - t_first) / 1e3;
    for (size_t i = 0; i < n; ++i) {
        // the card's uploads since the last pass step (staging fills and range uploads, counted by the scheduler), as time at its measured link rate
        const double gbs = dsplit_link_once(g_rng_dev[i]);
        const uint64_t ub = ggml_backend_sched_upload_bytes_fork(g_rng_dev[i]);
        B.up[i] = gbs > 0.0 ? (double) ub / (gbs * 1e6) : 0.0;
        {
            uint64_t hb = 0, ib = 0, ob = 0;
            ggml_backend_sched_link_bytes_fork(g_rng_dev[i], &hb, &ib, &ob);
            B.gb_up[i] = ub / 1e9; B.gb_host[i] = hb / 1e9; B.gb_in[i] = ib / 1e9; B.gb_out[i] = ob / 1e9;
        }
        B.d[i] = cs[i] ? cs[i]->dense_us / 1e3 : 0.0;
        B.m[i] = cs[i] ? cs[i]->moe_us / 1e3 : 0.0;
        B.wd[i] = cs[i] ? cs[i]->wait_dense_us / 1e3 : 0.0;
        B.wm[i] = cs[i] ? cs[i]->wait_moe_us / 1e3 : 0.0;
        B.wx[i] = cs[i] ? cs[i]->max_wait_us / 1e3 : 0.0;
        if (cs[i]) {
            B.uw[i] = cs[i]->up_wait_us / 1e3;
            B.xw[i] = cs[i]->xwait_us / 1e3;
            B.ln[i] = cs[i]->link_us / 1e3;
            // nothing queued between its splits, plus the pass before its first split and after its last (the other cards were working then)
            B.st[i] = (cs[i]->host_us + std::max<int64_t>(0, cs[i]->first_us - t_first) + std::max<int64_t>(0, t_last - cs[i]->last_us)) / 1e3;
        }
        if (g_rng_tok[i] > 0 && cs[i]) { B.c[i] = (double) cs[i]->dense_us / (double) g_rng_tok[i]; }
        c_max = std::max(c_max, B.c[i]);
    }
    (void) c_max;
    B.seg.clear();
    for (size_t i = 0; i < n; ++i) {
        if (g_rng_tok[i] <= 0 || !cs[i]) { B.seg.clear(); break; }
        std::vector<int64_t> us(1024);
        const int k = ggml_backend_sched_card_dense_fork(cs[i]->backend, us.data(), (int) us.size());
        if (k < 2 || k > (int) us.size() || (!B.seg.empty() && B.seg[0].size() != (size_t) k)) { B.seg.clear(); break; }
        B.seg.emplace_back();
        for (int l = 0; l < k; ++l) { B.seg.back().push_back((double) us[l] / (double) g_rng_tok[i]); }
    }
    if (B.seg.size() == n && n >= 2) {
        const std::vector<double> e = dsb_shares_after_pass(B.c, B.hop), l = dsb_shares_by_layer(B.seg, B.hop);
        if (!e.empty() && !l.empty()) {
            LLAMA_LOG_WARN("split shares by layer: %zu dense parts, the last card %.0f%% of the tokens (%.0f%% at equal totals), dense time %.1f us/token (%.1f at equal totals)\n",
                    B.seg[0].size(), 100.0 * l.back(), 100.0 * e.back(), dsb_layers_us(B.seg, B.hop, l), dsb_layers_us(B.seg, B.hop, e));
        }
    }
    {
        int64_t pos0 = -1;
        { std::lock_guard<llama_checked_mutex> dl(g_dsf_mu); if (g_dsf_ps.choice == 1 && g_dsf_ps.T == T) { pos0 = g_dsf_ps.pos0; } }
        for (size_t i = 0; i < n && pos0 >= 0; ++i) {
            const int64_t from = pos0;
            if (g_rng_tok[i] <= 0) { continue; }
            pos0 += g_rng_tok[i];
            if (!(B.c[i] > 0.0)) { continue; }
            auto & v = g_bal_pts[g_rng_dev[i]];
            v.push_back({ from, pos0, (int64_t) T, B.c[i] });
            if (v.size() > 32) { v.erase(v.begin()); }   // 0.7^32: the oldest weighs nothing any more
        }
    }
    if (g_searching) { return; }   // the search before the first request takes this pass's times itself; one repeated position teaches the planner nothing about a prompt
    {   // this split pass's per-card factors (dsf): dense us/token at its context; hand-off; and for the experts on a card (dense + experts on cards whose links can
        // stream them, x16 / PCIe 5): its expert compute per token of its expert share, and its measured upload rate
        std::lock_guard<llama_checked_mutex> dl(g_dsf_mu);
        dsf_load();
        if (g_dsf_ps.choice == 1 && g_dsf_ps.pos0 >= 0) {
            const int kb = (int) ((g_dsf_ps.pos0 + g_dsf_ps.T / 2) / DSF_CELLS);
            for (size_t i = 0; i < n && i < B.c.size(); ++i) {
                if (g_rng_tok[i] <= 0 || B.c[i] <= 0.0) { continue; }
                const std::string nm = ggml_backend_dev_name(g_rng_dev[i]);
                dsf_pt & dd = g_dsf_dense[nm][kb];
                dsf_upd(dd, B.c[i]);
                dsf_mark("dsf.dense." + nm + ".k" + std::to_string(kb), dd);
                if (i < B.hop.size() && B.hop[i] > 0.0) { dsf_upd(g_dsf_hop[nm], B.hop[i]); }   // in memory only: bytes per token / link rate, known at every start
                if (i < B.f_run.size() && B.f_run[i] > 0.0 && i < B.m.size() && B.m[i] > 0.0) {   // us per token of this card's share of a layer's experts
                    static std::map<std::string, dsf_pt> moe;
                    dsf_pt & m = moe[nm];
                    dsf_upd(m, B.m[i] * 1e3 / ((double) T * B.f_run[i]));   // in memory only (store only what is hard to get, like attention)
                }
                if (i < B.ln.size() && B.ln[i] > 0.0 && i < B.gb_up.size() && B.gb_up[i] > 0.01) {   // measured upload GB/s on this card's link (expert uploads)
                    static std::map<std::string, dsf_pt> up;
                    dsf_pt & u = up[nm];
                    dsf_upd(u, B.gb_up[i] / (B.ln[i] / 1e3));   // in memory only: the probe measures the links at every start
                }
            }
        }
    }
    // k from this pass's measured times (dsplit_zw); every expert stays on the expert card (the dense split alone)
    dsplit_zw_step(B, T);
    dsplit_expert_trial(B, T);
    const std::string msg = format("shares from %s", g_zw.src.c_str());
    B.last = msg;
    std::string cards;
    for (size_t i = 0; i < n; ++i) {
        cards += format("%s%s %lld tokens (%.0f%%) %.0f%% of the experts, dense %.0f ms (%.1f us/token + hand-offs %.1f) moe %.0f ms, waits %.0f ms before dense + %.0f ms before experts (longest %.1f ms)", i ? " | " : "",
                ggml_backend_dev_name(B.dev[i]), (long long) g_rng_tok[i], 100.0 * B.s_run[i], 100.0 * B.f_run[i], B.d[i], B.c[i], B.hop[i], B.m[i], B.wd[i], B.wm[i], B.wx[i]);
        if (B.cap > 0) { cards += format(", %.0f%% of its card limit %u", 100.0 * (double) g_rng_tok[i] / (double) B.cap, B.cap); }
        if (i < B.up.size()) { cards += format(", upload %.0f ms", B.up[i]); }
        if (i < B.uw.size()) {   // the pass on this card by cause (measured): the five add up to the pass
            cards += format("; pass %.0f ms = kernels %.0f + upload wait %.0f + wait for other cards %.0f + stall %.0f; link busy %.0f ms; link GB: experts %.2f, other host %.2f, from cards %.2f, to cards %.2f",
                    B.span, B.d[i] + B.m[i], B.uw[i], B.xw[i], B.st[i], B.ln[i], B.gb_up[i], B.gb_host[i], B.gb_in[i], B.gb_out[i]);
        }
    }
    LLAMA_LOG_WARN("split balance: %s | pass %.1f us/token | %s: %s\n", cards.c_str(), B.v, dsplit_bal_phase(B.phase), msg.c_str());
    g_tune_changed = true;   // the next pass is built with the new shares
}
void dsplit_pass_step_locked() {   // under g_plan_mu: the balance step of the split pass just run
    { std::lock_guard<llama_checked_mutex> dl(g_dsf_mu); if (g_dsf_ps.lm) { return; } }   // a layer-major step: a group's card times, not a pass's (dsf_lm_step)
    int64_t n = 0;
    for (int64_t t : g_rng_tok) { n += t; }
    if (n > 0) { dsplit_bal_step(dsplit_bucket_of(n)); }
    else { LLAMA_LOG_WARN("split balance: no line for this pass: no token counts for its cards (%zu cards in the range)\n", g_rng_tok.size()); }
}
}  // namespace

// the token share of every card (in the order of `dev`, the cards of llama_dsplit_cards_fork) for a split pass of n_tokens: the balancer's one answer, for the graph and the planner
bool llama_dsplit_in_pass_loop_fork();   // llama-context.cpp: the pass was sized for all cards by the forced pass loop
// the feedback of the shared pass planner: each card's speed against the expert card's from its measured dense time a token (the live balance), the start's probe before
static void dsplit_sched_rel(dsxn_in & in) {
    const auto it = g_bal.find(g_bal_last);
    if (g_bal_last < 0 || it == g_bal.end() || it->second.c.size() != in.rel.size()) { return; }
    const std::vector<double> & c = it->second.c;
    for (double v : c) { if (!(v > 0.0)) { return; } }
    for (size_t i = 0; i < c.size(); ++i) { in.rel[i] = c[in.x] / c[i]; }
}
std::vector<double> llama_dsplit_bal_shares_fork(int64_t n_tokens, const std::vector<ggml_backend_dev_t> & dev) {
    std::lock_guard<llama_checked_mutex> lk(g_plan_mu);
    g_bal_used = true;
    std::vector<double> s = dsplit_zw_shares(dev);
    // Equal DENSE time per card: each card's tokens are proportional to 1 / (its measured dense us per token + its hand-offs per token); the experts run after the dense ranges
    // anyway. Before any pass is measured the calculated shares stand (dsplit_zw_shares). In the forced pass loop too: the expert card keeps its whole card
    // limit and every other card gets the tokens it finishes in the same dense time, so the pass is limit / the expert card's share.
    if (dev.size() >= 2) {
        const dsplit_bal * Bp = &dsplit_bal_get(dsplit_bucket_of(n_tokens), dev);
        // A bucket is a pass size AND a context band (dsplit_bucket_of): the first pass in a new one has no measured costs and fell back to the first shares,
        // which an early wrong blame had starved (MiMo 200k: cuda0x4 got 12% and 10% of the tokens on every new bucket, 31-46% on the passes between;
        // the 46% pass ran 1758 us/token against 1966 and 2197 for its neighbours). The cards' cost ratio changes slowly with the context, so a new bucket
        // starts from the last measured one.
        const auto measured = [&](const dsplit_bal & x) {
            if (x.c.size() != dev.size() || x.dev != dev) { return false; }
            for (double c : x.c) { if (!(c > 0.0)) { return false; } }
            return true;
        };
        if (!measured(*Bp) && g_bal_last >= 0) {
            const auto last = g_bal.find(g_bal_last);
            if (last != g_bal.end() && measured(last->second)) { Bp = &last->second; }
        }
        dsplit_bal B = *Bp;
        // the costs of the tokens each card gets, at their own place in the prompt; the shares move the ranges and the ranges the costs: a few rounds
        const int64_t pos0 = g_bal_pos0.load();
        std::vector<double> at = pos0 >= 0 && measured(B) ? dsplit_shares_measured(B) : std::vector<double>();
        std::string txt;
        for (int round = 0; round < 4 && at.size() == dev.size(); ++round) {
            dsplit_bal N = *Bp;
            txt.clear();
            int64_t from = pos0;
            bool all = true;
            for (size_t i = 0; i < dev.size() && all; ++i) {
                const int64_t to = from + std::max<int64_t>(1, (int64_t) (at[i] * (double) n_tokens));
                const att_sums & A = g_att_sum[dev[i]];
                const auto one = [&](int64_t p) { return A.us(p, p + 1); };
                // suspect: 1 % counts as flat, less than two runs of the same pass differ by. The attention kind says it: a window or a selection is flat past its border,
                // everything else rises.
                const bool rises = one(to - 1) > 1.01 * one(pos0 + (to - pos0) / 2);   // else the price is flat here: what still grows is learned over the position
                const auto pt = [&](int64_t a, int64_t b, double c) {
                    return rises ? dsb_cost_pt{ A.us(a, b) / (double) (b - a), c, one(b - 1) - one(a) } : dsb_cost_pt{ 0.5 * (double) (a + b), c, (double) (b - a) };
                };
                std::vector<dsb_cost_pt> v;   // passes of about this length: a short one spreads its fixed part over few tokens
                for (const dsb_range & q : g_bal_pts[dev[i]]) { if (q.T <= 4 * n_tokens && 4 * q.T >= n_tokens) { v.push_back(pt(q.from, q.to, q.c)); } }
                all = !v.empty();
                if (!all) { break; }
                const double c = dsb_cost_at(v, pt(from, to, 0.0).x, rises ? 1.0 : 0.0), f = c / N.c[i];
                txt += format("%s %s %.0f us/token at %lld to %lld (last pass %.0f, %zu passes, attention by the probe %.0f)", i ? "," : "", ggml_backend_dev_name(dev[i]), c, (long long) from, (long long) to,
                              N.c[i], v.size(), A.us(from, to) / (double) (to - from));
                N.c[i] = c;
                if (i < N.seg.size()) { for (double & u : N.seg[i]) { u *= f; } }
                from = to;
            }
            if (!all) { txt.clear(); break; }
            B = N;
            at = dsplit_shares_measured(B);
        }
        static int64_t said = -1;   // once a pass
        if (!txt.empty() && said != pos0 * 1000003 + n_tokens) { said = pos0 * 1000003 + n_tokens; LLAMA_LOG_INFO("split shares: dense cost for %lld tokens:%s\n", (long long) n_tokens, txt.c_str()); }
        std::vector<double> r(dev.size(), 0.0);
        double sum = 0.0;
        bool ok = B.c.size() == dev.size();
        if (ok) {
            const std::vector<double> a = dsplit_shares_measured(B);
            ok = a.size() == dev.size();
            if (ok) { r = a; sum = 1.0; }
        }
        // --moe split-pieces=1: the other cards' dense chains run beside the expert card's own range's experts, not beside its
        // dense part, so equal dense time is the wrong target. Each other card gets the tokens its dense + hand-offs finish in the time the expert card computes
        // the experts of its own tokens: n_i / n_x = (expert card's expert us per token) / (card i's dense + hand-off us per token). Equal dense time overrode
        // this from the second pass on (q36 60k: pieces 3945 / 4164 prompt t/s against 3978 / 4191 without, cuda0x4 idle ~80% of the pass on both).
        int64_t T_b = 0;
        for (int64_t t : B.tok) { T_b += t; }
        const size_t x = dev.size() - 1;
        if (ok && sum > 0.0 && dsplit_zw_pieces() && B.m.size() == dev.size() && B.m[x] > 0.0 && T_b > 0) {
            const double mx = B.m[x] * 1e3 / (double) T_b;   // the expert card computes every token's experts: us per token
            sum = 1.0;
            r[x] = 1.0;
            for (size_t i = 0; i < x; ++i) {
                const double per = B.c[i] + (i < B.hop.size() ? B.hop[i] : 0.0);
                r[i] = per > 0.0 ? mx / per : 0.0;
                sum += r[i];
            }
        }
        if (ok && sum > 0.0) {
            for (size_t i = 0; i < dev.size(); ++i) { s[i] = r[i] / sum; }
            // the forced offset on the other cards' share (the expert card, last, takes the rest)
            double fv = 0.0;
            const double h = 1.0 - s.back(), d = dsplit_adj_forced(fv) ? fv : 0.0;
            const double e = std::min(0.5, (double) llama_split_step_fork() / (double) std::max<int64_t>(1, n_tokens)), h2 = std::min(1.0 - e, std::max(e, h + d));   // every card keeps a step of tokens
            for (size_t i = 0; i + 1 < dev.size(); ++i) { s[i] *= h > 0.0 ? h2 / h : 0.0; }
            s.back() = 1.0 - h2;
        }
    }
    if (s.size() != dev.size()) { s.assign(dev.size(), dev.empty() ? 0.0 : 1.0 / (double) dev.size()); }   // fewer than two cards: nothing to share
    dsplit_bal_get(dsplit_bucket_of(n_tokens), dev).s = s;   // the shares the pass report shows
    return s;
}
// The pass of a forced dense split (--moe split-pass=1, research). Until now a split pass was cut by the ONE-card pass limit (what one card's
// buffers hold), so with two cards each computed about half of what it holds, for every upload of the experts. Now the expert card (the fastest link,
// last of the cards) takes the whole limit and every other card limit x its share / the expert card's share (what it keeps up with in the same time: a card that keeps up with 90%
// of the fastest gets 0.9 x the limit), so a full pass is limit / largest share; a prompt runs as full passes and one remainder pass split by the balance.
// ponytail: one limit for every card (the one-card limit of the context); cards with different free VRAM would need a limit each.
// The most tokens one dense-split pass can hold: the expert card takes the card limit and every other card at most that (llama_dsplit_pass_size_fork starts
// from limit x cards). A sliding-window KV cache (MiMo: 39 of 48 layers) holds the window plus the cells of one pass, which it writes before it attends: made for
// one card's micro-batch (16384) it refused the split pass of 27623 tokens ("failed to find a memory slot for batch of size 27623", MiMo 60k prompt).
// Its extra cells (1.5 GiB per card on MiMo) come out of the expert cache: the KV zone lies over expert blocks of any class (no zero blocks between the classes).
// Only a FORCED dense split (--moe dense-split=1) runs passes beyond one card's micro-batch (llama_context::decode, split-pass); the automatic choice cuts the
// ubatch into token ranges inside it, so the window cache needs n_swa + n_ubatch cells there. Sized for the split pass always (spass29..32) it cost every MiMo
// start 1.5 GiB of expert cache per card for nothing: decode 29.4 -> 26.6 t/s on mimo-i.
// Cards with copies only; a model without a split gets n_ubatch.
uint32_t llama_dsplit_max_pass_fork(const llama_model * model, uint32_t n_ubatch) {
    const char * e = dsplit_opt();   // the one reader of the switch (--fork off: "0")
    const char * sp = llama_moe_get_opt("split-pass");   // 0 = the old one-card pass: no pass beyond the micro-batch, so the small ring (A/B of the pass size, ring included)
    if (!e || strcmp(e, "1") != 0 || !sp || strcmp(sp, "0") == 0) { return n_ubatch; }   // the loop is off unless --moe split-pass=1 (default off now)
    // Max pass by default, except for models with sliding-window layers (MiMo): their ring doubles with the pass, which costs ~1.5 GiB of expert cache per card
    // and attention over the bigger ring; 60k prompt, forced split: 16k pass 865-886 t/s vs 32k pass 684-758 (MiMo), while Qwen3.8 gained +7% from the 32k pass.
    const bool swa_big = llama_live_opt([]() -> bool { const char * v = llama_moe_get_opt("swa-big"); return v && atoi(v) != 0; });   // A/B: the big pass on SSD-bound MiMo
    for (uint32_t il = 0; il < model->hparams.n_layer() && !swa_big; ++il) { if (model->hparams.is_swa(il)) { return n_ubatch; } }
    std::lock_guard<std::mutex> lk(g_mu);
    const auto it = g_sets.find(model);
    if (it == g_sets.end() || it->second.failed || it->second.resident || it->second.mirror.size() < 2) { return n_ubatch; }
    return n_ubatch * (uint32_t) (it->second.mirror.size() - std::min(it->second.bad.size(), it->second.mirror.size() - 1));
}
void     llama_dsplit_note_limit_fork(uint32_t cap) { g_card_lim.store(cap); }
void     llama_dsplit_note_card_max_fork(uint32_t cap) { g_card_max.store(cap); }
uint32_t llama_dsplit_card_lim_fork() { return g_card_lim.load(); }
uint32_t llama_dsplit_pass_size_fork(uint32_t cap) {
    std::vector<ggml_backend_dev_t> devs;
    llama_dsplit_cards_fork(devs);
    if (devs.size() < 2 || cap == 0) { return cap; }
    // The shares are kept per pass size (bucket): the pass is sized with the shares of the size it comes out at, as ds_plan reads them. Each bucket
    // gives one size, so the walk ends at a size that maps to itself or at the first size seen twice (two buckets pointing at each other).
    int64_t T = (int64_t) cap * (int64_t) devs.size();
    std::vector<int64_t> seen;
    for (;;) {
        const std::vector<double> s = llama_dsplit_bal_shares_fork(T, devs);
        const double se = s.empty() ? 0.0 : s.back();   // the expert card (the fastest link, last of the cards): it takes the whole limit, every pass
        if (se <= 0.0) { return cap; }
        double w = 0.0;
        for (size_t i = 0; i < s.size(); ++i) { w += i + 1 == s.size() ? (double) cap : std::min((double) cap, std::floor((double) cap * s[i] / se + 0.5)); }
        const int64_t W = std::max<int64_t>(cap, (int64_t) w);
        if (W == T || std::find(seen.begin(), seen.end(), W) != seen.end()) { T = W; break; }
        seen.push_back(T);
        T = W;
    }
    g_pass_lim.store((uint32_t) T);
    return (uint32_t) T;
}
// the cards of the split graph just built and the tokens of each (0: no range this pass), in range order: the balance relates each card's time to its tokens
void llama_dsplit_note_ranges_fork(const std::vector<ggml_backend_dev_t> & dev, const std::vector<int64_t> & tok) {
    std::lock_guard<llama_checked_mutex> lk(g_plan_mu);
    g_rng_dev = dev;
    g_rng_tok = tok;
    g_rng_seq++;
    g_rng_t0 = ggml_time_us();
}

// One balance step per pass: the report below runs once per llama_decode call and saw only the last pass of it (a 30k prompt = 4 passes gave 2 steps).
// llama_context::process_ubatch asks before it builds the next pass: was the pass just run a split one, and if so take its card times now.
bool llama_dsplit_prev_split_fork() {
    return g_cur == 1;
}
void llama_dsplit_pass_done_fork() {
    std::lock_guard<llama_checked_mutex> pk(g_plan_mu);
    dsplit_pass_step_locked();
}

void llama_dsplit_rot_set_fork(int choice);   // below
int64_t llama_split_step_fork();              // llama-context.cpp: the step of a card's share of a pass
void llama_moe_preheat_timed_fork(bool on);   // llama-moecache-fork.cpp
// The cards' ratio before the first request: called before the first pass (first) and after each one; the tokens of the pass to run next, 0: done. n_max: the longest pass
// the context takes, min_tok: the shortest range of a card
int64_t llama_dsplit_ratio_next_fork(bool first, int64_t n_max, int64_t min_tok, bool failed) {
    std::vector<ggml_backend_dev_t> dev;
    llama_dsplit_cards_fork(dev);
    std::lock_guard<llama_checked_mutex> pk(g_plan_mu);
    const size_t n = dev.size();
    const auto stop = [&]() -> int64_t { g_searching = g_search_one = false; llama_moe_preheat_timed_fork(false); llama_dsplit_rot_set_fork(-1); g_tune_changed = true; return 0; };
    if (first) {
        if (n < 2 || n_max < (int64_t) n * min_tok) { return 0; }
        g_found  = {};
        g_search = {};
        g_search.T = (int64_t) n * min_tok; g_search.T_max = n_max; g_search.grain = llama_split_step_fork();
        g_searching = true;
        llama_moe_preheat_timed_fork(true);
        llama_dsplit_rot_set_fork(1);
        g_tune_changed = true;
        return g_search.T;
    }
    if (!g_searching) { return 0; }
    if (g_search_one) { return stop(); }   // the one-card pass ran: its time is in the planner's model
    dsplit_pass_step_locked();
    const dsplit_bal * B = g_bal_last >= 0 ? &g_bal[g_bal_last] : nullptr;
    int64_t T = 0;
    if (B) { for (int64_t t : B->tok) { T += t; } }
    if (!failed && B && T > 0) { g_search.ran(T); }
    if (failed || !B || B->dev != dev || T != g_search.T || B->xw.size() != n || dsb_shares_after_pass(B->c, B->hop).empty()) {
        LLAMA_LOG_WARN("DECISION card_ratio: not found before the first request: %s; the calculated shares stand until a pass is measured\n",
                failed ? "the pass failed" : "the pass left no times for every card (it did not run in token ranges)");
        return stop();
    }
    std::vector<double> ran(n);
    std::string txt;
    for (size_t i = 0; i < n; ++i) {   // stood still: without --moe pass-stats the waits for the other cards are counted under st
        ran[i] = (double) B->tok[i] / (double) T;
        txt += format("%s%s %lld tokens (%.1f%%), %.1f us a token, stood still %.1f ms", i ? " | " : "", ggml_backend_dev_name(dev[i]), (long long) B->tok[i], 100.0 * ran[i], B->c[i], B->xw[i] + B->st[i]);
    }
    const std::vector<double> next = dsplit_shares_measured(*B);
    LLAMA_LOG_WARN("card ratio: pass %d, %lld tokens: %.1f us a token: %s\n", g_search.passes + 1, (long long) T, B->v, txt.c_str());
    if (g_search.step(ran, next)) { g_tune_changed = true; return g_search.T; }
    txt.clear();
    for (size_t i = 0; i < n; ++i) { txt += format("%s%s %.1f%%", i ? ", " : "", ggml_backend_dev_name(dev[i]), 100.0 * next[i]); }
    g_found = dev;
    g_zw.dev = dev; g_zw.k = next; g_zw.measured = true; g_zw.src = "the passes before the first request";
    for (double & k : g_zw.k) { k /= next.back(); }
    LLAMA_LOG_WARN("DECISION card_ratio: %s of a prompt pass's tokens, found in %d passes of up to %lld tokens before the first request; corrected after every pass\n", txt.c_str(), g_search.passes, (long long) g_search.T);
    if (!dsplit_opt_auto()) { return stop(); }
    // the same length once on one card in turn with the others: request 1 weighs two measured times, not two estimates (GLM 5.4, 8188 tokens: the split was
    // predicted at 8.6 s and took 29.8, one card at 16.1 s and took 30.4)
    g_search_one = true;
    llama_dsplit_rot_set_fork(0);
    g_tune_changed = true;
    return g_search.T;
}

// a split pass with experts on the helpers did not fit (llama_context::process_ubatch): the experts go back to the expert card for passes of this size (the
// dense split alone) and the graph is built again, before the split itself is given up; true when there was something to drop
bool llama_dsplit_drop_experts_fork(int64_t n_tokens) {
    std::lock_guard<llama_checked_mutex> lk(g_plan_mu);
    std::vector<ggml_backend_dev_t> dev;
    if (dsplit_f_of(n_tokens, dev).empty()) { return false; }
    dsplit_bal & B = dsplit_bal_get(dsplit_bucket_of(n_tokens), dev);   // a bucket not stored yet is made with the shares its graph was built with
    double fh = 0.0;
    for (size_t i = 0; i + 1 < B.f.size(); ++i) { fh += B.f[i]; }
    if (fh <= 0.0) { return false; }
    std::fill(B.f.begin(), B.f.end(), 0.0);
    B.f.back() = 1.0;
    B.phase = 2;
    B.wait = 8;
    B.last = "the helpers' experts did not fit in memory: the dense split alone";
    LLAMA_LOG_WARN("split balance: a pass of %lld tokens with %.0f%% of the experts on the helpers does not fit: the experts stay on %s\n", (long long) n_tokens,
            100.0 * fh, ggml_backend_dev_name(B.dev.back()));
    g_tune_changed = true;
    return true;
}

// the helpers hold whole layers of experts in the pass running now; a fixed share is one of every layer
static bool dsplit_layers_on() {
    const bool opt = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("split-experts-layers"); return e && atoi(e) != 0; });
    return (opt || g_xl_on.load()) && dsplit_xshare_fixed() < 0.0;
}
// the share of layer il's experts that card dev computes in a split pass of n_tokens (llama-graph.cpp, the split controller's counts): the live balance's,
// 0 for a card it gives none; -1 when nothing sets it (the controller decides)
double llama_dsplit_card_f_fork(int il, int64_t n_tokens, ggml_backend_dev_t dev) {
    const int mode = llama_dsplit_experts_mode_fork();
    if (mode == 0) { return 0.0; }    // dense only
    if (mode == 1) { return -1.0; }   // the old start and controller
    {
        std::lock_guard<llama_checked_mutex> lk(g_plan_mu);
        // a fixed share: before the balance, which may hold no shares for this pass size
        if (const double fx = dsplit_xshare_fixed(); fx >= 0.0 && g_cards.size() >= 2) { return dev == g_cards.back() ? 1.0 - fx : fx / (double) (g_cards.size() - 1); }
        if (g_bal_used) {
            std::vector<ggml_backend_dev_t> cards;
            const std::vector<double> f = dsplit_f_of(n_tokens, cards);
            // --moe split-experts-layers=1: the helpers' shares as whole layers. The MoE layers in
            // g_layer_order (those the first helper's pool holds most of first) are dealt out in runs, round(f_i x layers) to helper i in card order, the rest to the
            // expert card: every layer's experts sit on one card, no layer combines experts from two cards
            const bool by_layers = dsplit_layers_on();
            if (by_layers && il >= 0 && il < (int) g_layer_rank.size() && cards.size() == f.size() && !cards.empty()) {
                const int r = g_layer_rank[il], nl = (int) g_layer_order.size();
                if (r < 0) { return cards.back() == dev ? 1.0 : 0.0; }
                int lo = 0;
                for (size_t i = 0; i + 1 < cards.size(); ++i) {
                    const int hi = std::min(nl, lo + (int) std::lround(f[i] * (double) nl));
                    if (r >= lo && r < hi) { return cards[i] == dev ? 1.0 : 0.0; }
                    lo = hi;
                }
                return cards.back() == dev ? 1.0 : 0.0;
            }
            for (size_t i = 0; i < cards.size() && i < f.size(); ++i) { if (cards[i] == dev) { return f[i]; } }
            return 0.0;
        }
    }
    if (const double f = dsplit_xshare_fixed(); f >= 0.0) { return f / (double) (std::max<size_t>(2, g_cards.size()) - 1); }   // a fixed token share: no live balance to hold it
    return llama_dsplit_plan_helper_f_fork(il, n_tokens);   // --moe split-balance=0: the layer tuner's
}

// whether a split pass of n_tokens gives a helper card experts (the live balance's shares, else the layer tuner's K): the two layouts a card's graph has
// (llama-moecache-fork.cpp keeps their sizes apart for the pass cap)
bool llama_dsplit_helpers_experts_fork(int64_t n_tokens) {
    const int mode = llama_dsplit_experts_mode_fork();
    if (mode >= 0) { return mode == 1; }
    std::lock_guard<llama_checked_mutex> lk(g_plan_mu);
    if (const double fx = dsplit_xshare_fixed(); fx >= 0.0) { return fx > 0.0; }   // as in llama_dsplit_card_f_fork
    if (g_bal_used) {
        std::vector<ggml_backend_dev_t> cards;
        const std::vector<double> f = dsplit_f_of(n_tokens, cards);
        for (size_t i = 0; i + 1 < f.size(); ++i) { if (f[i] > 0.0) { return true; } }   // the last card is the expert card
        return false;
    }
    auto tt = g_tune.find(dsplit_bucket_of(n_tokens));
    return tt != g_tune.end() && tt->second.K > 0;
}

double llama_dsplit_plan_helper_f_fork(int il, int64_t n_tokens) {
    const int mode = llama_dsplit_experts_mode_fork();
    if (mode == 0) { return 0.0; }    // dense only
    if (mode == 1) { return -1.0; }   // the old start and controller
    // auto: whole MoE layers, the first K of g_layer_order, give their experts to the helper (1: all of the layer's experts but the one the owner
    // keeps); every other layer none. K comes from the layer tuner (phase 0 of dsplit_tune_step) and starts at 0: the dense split alone.
    std::lock_guard<llama_checked_mutex> lk(g_plan_mu);
    if (g_bal_used) {   // the live balance: the first helper's share (llama_dsplit_card_f_fork gives every card's)
        std::vector<ggml_backend_dev_t> cards;
        const std::vector<double> f = dsplit_f_of(n_tokens, cards);
        return f.size() >= 2 ? f[0] : 0.0;
    }
    if (il < 0 || il >= (int) g_layer_rank.size() || g_layer_rank[il] < 0) { return 0.0; }
    auto tt = g_tune.find(dsplit_bucket_of(n_tokens));
    const int K = tt != g_tune.end() ? tt->second.K : 0;
    return g_layer_rank[il] < K ? 1.0 : 0.0;
}

// a split pass whose graph did not fit behind the copies (llama_context::process_ubatch): passes of this many tokens or more run on one card from now on
static int g_veto_tokens = INT32_MAX;
void llama_dsplit_veto_fork(int n_tokens) {
    g_veto_tokens = std::min(g_veto_tokens, n_tokens);
}

// ---- the passes of a prompt call that overlap over the cards (the pipeline): each card's kernels and the time it stands still, per pass ------------------------
// The reports above are of one pass at a time, and a dense model on two cards had none: its pass table was empty.
extern "C" {
    struct ggml_sched_pipe_pass { int64_t id, n_tokens, cells; int first, n_be; ggml_backend_t be[16]; int64_t t0[16], t1[16]; };   // must match ggml-backend.cpp
    GGML_API int ggml_backend_sched_pipe_passes_fork(struct ggml_sched_pipe_pass * out, int cap, int64_t from, int64_t * n_all);
}
struct pipe_pass_rep { long long t_ms = 0; int64_t id = 0, tok = 0, cells = 0, us = 0; bool first = false; std::vector<ggml_backend_dev_t> dev; std::vector<int64_t> busy, idle, t0, t1; };
static std::mutex                g_pipe_mu;
static std::deque<pipe_pass_rep> g_pipe_rep;       // the last 64 passes, for /moe/stats
static std::vector<pipe_pass_rep> g_pipe_call;     // the passes of the call that is not summed up yet
static int64_t                   g_pipe_seen = 0;  // passes taken from the scheduler
// one line a call: what each card did and what a pass of the call took. The tail is the time after a card's last pass: the others still compute it
static void pipe_call_say() {
    if (g_pipe_call.size() >= 2) {
        const auto & a = g_pipe_call.front();
        const auto & z = g_pipe_call.back();
        const size_t n = a.dev.size();
        int64_t tok = 0;
        std::vector<int64_t> steady;
        for (const auto & p : g_pipe_call) { tok += p.tok; if (!p.first && p.tok == a.tok) { steady.push_back(p.us); } }
        std::sort(steady.begin(), steady.end());
        std::string line;
        for (size_t i = 0; i < n; ++i) {
            int64_t b = 0, w = 0, most = 0;
            for (const auto & p : g_pipe_call) { if (p.busy.size() == n) { b += p.busy[i]; if (!p.first) { w += p.idle[i]; most = std::max(most, p.idle[i]); } } }
            line += format(" | %s works %.0f, waits %.0f between passes (longest %.0f), %.0f before its first, %.0f after its last", ggml_backend_dev_name(a.dev[i]), b / 1e3, w / 1e3, most / 1e3,
                    a.idle[i] / 1e3, (z.t1[n - 1] - z.t1[i]) / 1e3);
        }
        // every pass of the call, for the runs' database (run.py prompt_passes_save): cells before it, tokens, us, then each card's us at work and standing still before it
        std::string rows;
        for (const auto & p : g_pipe_call) {
            rows += format(" %lld:%lld:%lld", (long long) p.cells, (long long) p.tok, (long long) p.us);
            for (size_t i = 0; i < p.busy.size(); ++i) { rows += format(":%lld/%lld", (long long) p.busy[i], (long long) p.idle[i]); }
        }
        LLAMA_LOG_WARN("pass rows:%s\n", rows.c_str());
        LLAMA_LOG_WARN("pipeline passes: %lld tokens after %lld cells, %zu passes of %lld in %.0f ms, %.1f ms a pass%s\n", (long long) tok, (long long) a.cells, g_pipe_call.size(), (long long) a.tok,
                (z.t1[n - 1] - a.t0[0]) / 1e3, steady.empty() ? 0.0 : steady[steady.size() / 2] / 1e3, line.c_str());
    }
    g_pipe_call.clear();
}
// takes the passes that have ended since the last look; a new call follows (or the caller knows none is running): the finished one is summed up
void llama_pipe_passes_look_fork(bool idle) {
    std::lock_guard<std::mutex> lk(g_pipe_mu);
    static ggml_sched_pipe_pass buf[64];
    int64_t all = 0;
    for (int n; (n = ggml_backend_sched_pipe_passes_fork(buf, 64, g_pipe_seen, &all)) > 0; ) {
        for (int j = 0; j < n; ++j) {
            const ggml_sched_pipe_pass & p = buf[j];
            g_pipe_seen = p.id + 1;
            if (p.n_be < 1) { continue; }
            if (p.first || (!g_pipe_call.empty() && g_pipe_call.back().dev.size() != (size_t) p.n_be)) { pipe_call_say(); }
            pipe_pass_rep r;
            r.id = p.id; r.tok = p.n_tokens; r.cells = p.cells;
            for (int i = 0; i < p.n_be; ++i) { r.dev.push_back(ggml_backend_get_device(p.be[i])); }
            r.t0.assign(p.t0, p.t0 + p.n_be); r.t1.assign(p.t1, p.t1 + p.n_be);
            r.first = g_pipe_call.empty();
            r.us = llama_pipe_pass_us(r.t0, r.t1, r.first ? std::vector<int64_t>() : g_pipe_call.back().t1, r.busy, r.idle);
            r.t_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count() - (ggml_time_us() - r.t1.back()) / 1000;
            g_pipe_call.push_back(r);
            g_pipe_rep.push_back(std::move(r));
            if (g_pipe_rep.size() > 64) { g_pipe_rep.pop_front(); }
        }
    }
    if (idle && g_pipe_seen == all) { pipe_call_say(); }
}
// the same shape as "bal" below, one entry a pass, with "pipe": every card computes all tokens of the pass, for its own layers. A card's wait is for the card before it, the first card's for
// the host (stall); compute + wait + stall is the card's time from its end of the pass before to its end of this one
static std::string pipe_passes_json() {
    llama_pipe_passes_look_fork(false);
    std::lock_guard<std::mutex> lk(g_pipe_mu);
    if (g_pipe_rep.empty()) { return ""; }
    std::string out = ",\"bals\":[";
    for (size_t k = 0; k < g_pipe_rep.size(); ++k) {
        const auto & r = g_pipe_rep[k];
        out += format("%s{\"pipe\":1,\"t_ms\":%lld,\"phase\":\"passes overlap\",\"n\":%lld,\"us_tok\":%.2f,\"span_ms\":%.1f,\"detail\":1,\"last\":\"\",\"cards\":[", k ? "," : "", r.t_ms, (long long) r.id,
                (double) r.us / (double) std::max<int64_t>(1, r.tok), r.us / 1e3);
        for (size_t i = 0; i < r.dev.size(); ++i) {
            out += format("%s{\"dev\":\"%s\",\"experts\":%s,\"tok\":%lld,\"dense_ms\":%.1f,\"xw_ms\":%.1f,\"stall_ms\":%.1f}", i ? "," : "", ggml_backend_dev_name(r.dev[i]), i ? "false" : "true",
                    (long long) r.tok, r.busy[i] / 1e3, i ? r.idle[i] / 1e3 : 0.0, i ? 0.0 : r.idle[i] / 1e3);
        }
        out += "]}";
    }
    return out + "]";
}

// GET /moe/stats: the dense split of the last prompt pass ("prefill": 1 split over all cards, 0 one card, -1 not managed), the cards, the reason
std::string llama_dsplit_state_json_fork() {
    std::lock_guard<std::mutex> lk(g_mu);
    std::string why = g_pf_why;
    for (char & c : why) { if (c == '"' || c == '\\' || c < ' ') { c = ' '; } }
    std::lock_guard<llama_checked_mutex> pk(g_plan_mu);
    int n_rng = 0;   // the cards that computed a range of the last split pass
    for (int64_t t : g_rng_tok) { n_rng += t > 0; }
    std::string out = format("\"split\":{\"gpus\":%d,\"devs\":\"%s\",\"prefill\":%d,\"prefill_gpus\":%d,\"why\":\"%s\"", g_ngpus, g_dev_all.c_str(), g_pf_choice,
             g_pf_choice == 1 ? (n_rng > 0 ? n_rng : g_ngpus) : g_pf_choice == 0 ? 1 : 0, why.c_str());
    out += format(",\"plan_picks\":%ld,\"plan_hits\":%ld,\"plan_regret_s\":%.2f", g_plan_picks.load(), g_plan_hits.load(), g_plan_regret_s.load());   // the learned planner's picks
    // the live balance of the last measured split pass: every card's shares, dense and MoE times, the phase, what the last step did
    auto bt = g_bal_last >= 0 ? g_bal.find(g_bal_last) : g_bal.end();
    const bool one_newer = !g_one_bal.dev.empty() && g_one_t_ms > g_bal_t_ms;   // the last measured pass ran on one card: its statistics, same shape as a split pass's
    if (one_newer || (bt != g_bal.end() && !bt->second.dev.empty())) {
        const dsplit_bal & B = one_newer ? g_one_bal : bt->second;
        std::string last = B.last;
        for (char & c : last) { if (c == '"' || c == '\\' || c < ' ') { c = ' '; } }
        static const bool detail = getenv("GGML_SCHED_PASS_STATS") && atoi(getenv("GGML_SCHED_PASS_STATS")) == 1;   // --moe pass-stats: the breakdown below is measured
        std::string zsrc = g_zw.src;
        for (char & c : zsrc) { if (c == '"' || c == '\\' || c < ' ') { c = ' '; } }
        out += format(",\"bal\":{\"t_ms\":%lld,\"phase\":\"%s\",\"n\":%d,\"us_tok\":%.2f,\"ref_us_tok\":%.2f,\"span_ms\":%.1f,\"cap\":%u,\"plim\":%u,\"detail\":%d,\"last\":\"%s\",\"zw_src\":\"%s\",\"cards\":[",
                one_newer ? g_one_t_ms : g_bal_t_ms, dsplit_bal_phase(B.phase), B.n, B.v, B.ref_v, B.span, B.cap, B.plim, detail ? 1 : 0, last.c_str(), zsrc.c_str());
        const auto at = [](const std::vector<double> & v, size_t i) { return i < v.size() ? v[i] : 0.0; };
        // The cards' measured speeds against the best card's: compute from the
        // probe's sustained matmul burst (power-capped clocks included), upload from the probed host-to-card rate; both measured once at server start, 1.00 = the best card
        std::vector<double> sc_c(B.dev.size(), 0.0), sc_u(B.dev.size(), 0.0);
        double mc = 0.0, mu = 0.0;
        for (size_t i = 0; i < B.dev.size(); ++i) {
            const auto * pr = llama_gpu_probe_find_fork(B.dev[i]);
            sc_c[i] = pr ? (pr->compute_sust > 0.0 ? pr->compute_sust : pr->compute) : 0.0;
            sc_u[i] = dsplit_link_once(B.dev[i]);
            mc = std::max(mc, sc_c[i]); mu = std::max(mu, sc_u[i]);
        }
        for (size_t i = 0; i < B.dev.size(); ++i) { sc_c[i] = mc > 0.0 ? sc_c[i] / mc : 0.0; sc_u[i] = mu > 0.0 ? sc_u[i] / mu : 0.0; }
        for (size_t i = 0; i < B.dev.size(); ++i) {
            out += format("%s{\"dev\":\"%s\",\"experts\":%s,\"tok\":%lld,\"s\":%.4f,\"s_next\":%.4f,\"f\":%.4f,\"f_next\":%.4f,\"dense_ms\":%.1f,\"dense_us_tok\":%.2f,"
                    "\"hop_us_tok\":%.2f,\"kv_ms\":%.1f,\"moe_ms\":%.1f,\"wait_dense_ms\":%.1f,\"wait_moe_ms\":%.1f,\"wait_max_ms\":%.2f,\"link_gbs\":%.2f,\"lim_pct\":%.1f,\"up_ms\":%.1f,"
                    "\"upw_ms\":%.1f,\"xw_ms\":%.1f,\"stall_ms\":%.1f,\"link_ms\":%.1f,\"gb_up\":%.3f,\"gb_host\":%.3f,\"gb_in\":%.3f,\"gb_out\":%.3f,\"sc_compute\":%.3f,\"sc_upload\":%.3f,\"zw_k\":%.3f}", i ? "," : "", ggml_backend_dev_name(B.dev[i]), i + 1 == B.dev.size() ? "true" : "false",
                    (long long) (i < B.tok.size() ? B.tok[i] : 0), B.s_run[i], B.s[i], B.f_run[i], B.f[i], B.d[i], B.c[i], B.hop[i], B.k[i] / 1e3, B.m[i], B.wd[i], B.wm[i], B.wx[i], dsplit_link_once(B.dev[i]),
                    g_card_max.load() > 0 && i < B.tok.size() ? 100.0 * (double) B.tok[i] / (double) g_card_max.load() : 0.0, at(B.up, i),   // lim_pct: of the context's card limit   // link_gbs: this start's probe (a swapped or upgraded card is measured again)
                    at(B.uw, i), at(B.xw, i), at(B.st, i), at(B.ln, i), at(B.gb_up, i), at(B.gb_host, i), at(B.gb_in, i), at(B.gb_out, i), sc_c[i], sc_u[i], g_zw.dev == B.dev && i < g_zw.k.size() ? g_zw.k[i] : 0.0);
        }
        out += "]}";
    }
    if (g_pf_choice != 1) { out += pipe_passes_json(); }   // the passes overlap over the cards: nothing was cut
    // the pass running now (the ranges of the split graph built last), before it is measured: run.py shows every pass as it starts
    if (!g_rng_dev.empty() && g_rng_dev.size() == g_rng_tok.size()) {
        out += format(",\"cur\":{\"seq\":%lld,\"age_ms\":%.0f,\"cap\":%u,\"cap_max\":%u,\"pass_lim\":%u,\"cards\":[", (long long) g_rng_seq, (ggml_time_us() - g_rng_t0) / 1e3, g_card_lim.load(), g_card_max.load(), g_pass_lim.load());
        for (size_t i = 0; i < g_rng_dev.size(); ++i) {
            out += format("%s{\"dev\":\"%s\",\"tok\":%lld}", i ? "," : "", ggml_backend_dev_name(g_rng_dev[i]), (long long) g_rng_tok[i]);
        }
        out += "]}";
    }
    return out + "}";
}

// Every split decision looks at the cards' identity and links again (vendor, device, slot, PCIe generation x width: sysfs reads, nothing touches the cards). A
// card swapped or upgraded between runs is a new key at load, so the stored shares of the old hardware are never used (dsplit_state_key); this catches a change
// while the server runs (a link retrained to another width, a card gone): the link rates, the card order, the plans, the balance and the tuner are recalculated
// from the cards as they are now.
static void dsplit_hw_check(const llama_model & model) {
    if (g_hw_key.empty()) { return; }
    static std::string base;   // the key without the generation, as of the first decision
    const std::string k = dsplit_hw_key(model, false, false);
    if (base.empty()) { base = k; }
    if (k == base) { return; }
    LLAMA_LOG_WARN("split planner: the cards or their links changed (%s -> %s): link rates, card order, plans and balance are recalculated\n", base.c_str(), k.c_str());
    base = k;
    g_hw_key = dsplit_hw_key(model);
    dsplit_link_forget();
    g_card_order.clear();
    std::lock_guard<llama_checked_mutex> pk(g_plan_mu);
    g_plans.clear(); g_bal.clear(); g_bal_pts.clear(); g_tune.clear();
}

// A curve of us/token over the context, fitted to the buckets' medians:
// one line a + b c, or two lines with a break at c0 - the sparse-attention gate makes
// a token's cost drop there (GLM 3.0: 1302 us/token at 24-33k cells, 924 at 33-42k). The break is kept only when it beats the single line by AIC (n ln(SSE/n)
// + 2k, k the parameters: 2 for a line, 5 for two lines and the break), so noise between buckets does not make one; at least 3 buckets on each side.
struct dsf_fit {
    bool   ok = false;
    double a = 0.0, b = 0.0, c0 = -1.0, a2 = 0.0, b2 = 0.0;
    double A = 0.0;   // the fixed part of a pass (us): its first-token time; 0 for the cards' dense curves
    double at(double c) const { return c0 >= 0.0 && c >= c0 ? a2 + b2 * c : a + b * c; }   // us per token at context c, the fixed part not included
    double pass(double T, double c) const { return T * at(c) + A; }
};
static void dsf_line(const std::vector<std::pair<double, double>> & p, size_t i0, size_t i1, double & a, double & b, double & sse) {
    const double n = (double) (i1 - i0);
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (size_t i = i0; i < i1; ++i) { sx += p[i].first; sy += p[i].second; sxx += p[i].first * p[i].first; sxy += p[i].first * p[i].second; }
    const double den = n * sxx - sx * sx;
    b = den > 0.0 ? (n * sxy - sx * sy) / den : 0.0;
    a = (sy - b * sx) / n;
    sse = 0.0;
    for (size_t i = i0; i < i1; ++i) { const double r = p[i].second - (a + b * p[i].first); sse += r * r; }
}
static dsf_fit dsf_fit_curve(const std::map<int, dsf_pt> & m) {
    std::vector<std::pair<double, double>> p;   // (the context at the bucket's middle, its median us/token), in context order
    for (const auto & e : m) { if (e.second.n > 0) { p.push_back({ ((double) e.first + 0.5) * (double) DSF_CELLS, e.second.us }); } }
    dsf_fit f;
    if (p.empty()) { return f; }
    f.ok = true;
    if (p.size() == 1) { f.a = p[0].second; return f; }
    double sse = 0.0;
    dsf_line(p, 0, p.size(), f.a, f.b, sse);
    const double n = (double) p.size();
    auto aic = [&](double e, int k) { return n * std::log(std::max(e, 1e-9) / n) + 2.0 * k; };
    double best = aic(sse, 2);
    for (size_t k = 3; k + 3 <= p.size(); ++k) {
        double a1, b1, s1, a2, b2, s2;
        dsf_line(p, 0, k, a1, b1, s1);
        dsf_line(p, k, p.size(), a2, b2, s2);
        const double v = aic(s1 + s2, 5);
        if (v < best) { best = v; f.a = a1; f.b = b1; f.c0 = 0.5 * (p[k - 1].first + p[k].first); f.a2 = a2; f.b2 = b2; }
    }
    return f;
}
// One configuration's passes: time = A + T x c(context) - a fixed part per pass (its first-token time: graph, launches, hand-off latencies, the range
// set-up) and a part per token that grows with the context. Fitted
// to every kept sample (its context, its pass size, its us per token y = c(ctx) + A / T): least squares in (1, ctx, 1/T), then the break search of
// dsf_fit_curve on y - A / T. Without the fixed part a 4496-token GLM split pass was predicted from 8192-token passes at 4.5 s and took ~7 s (pre12).
// A is fitted only when the pass sizes differ by 1.5x or more, and never below 0.
static dsf_fit dsf_fit_pass(const std::map<int, dsf_pt> & m) {
    struct smp { double c, t, y; };
    std::vector<smp> v;
    for (const auto & e : m) {
        const double c = ((double) e.first + 0.5) * (double) DSF_CELLS;
        for (size_t i = 0; i < e.second.s.size(); ++i) { const double t = i < e.second.tk.size() ? e.second.tk[i] : 0.0; v.push_back({ c, t, e.second.s[i] }); }
    }
    double A = 0.0;
    {
        double tmin = 1e30, tmax = 0.0;
        int nt = 0;
        for (const auto & x : v) { if (x.t > 0.0) { tmin = std::min(tmin, x.t); tmax = std::max(tmax, x.t); nt++; } }
        // every sample at one context: the context column repeats the constant one, the system below is singular and A came out 0 (Qwen3.6, prompts of 200 to 2000 tokens, all in
        // the first bucket: 524 us per token, no fixed part, against 215 ms per pass + 125 us per token; one card looked twice its time at 2000 tokens and the split won on it)
        double c_first = -1.0;
        bool   one_c = true;
        for (const auto & x : v) { if (x.t > 0.0) { one_c = one_c && (c_first < 0.0 || x.c == c_first); c_first = x.c; } }
        // suspect: lengths have to lie 1.5 times apart for a fit; chosen. The error of the fitted slope says whether it can be used.
        if (nt >= 3 && tmax >= 1.5 * tmin && one_c) {
            double n = 0.0, s1 = 0.0, s2 = 0.0, ry = 0.0, ryt = 0.0;   // y = p0 + A / t
            for (const auto & x : v) { if (x.t > 0.0) { n += 1.0; s1 += 1.0 / x.t; s2 += 1.0 / (x.t * x.t); ry += x.y; ryt += x.y / x.t; } }
            const double den = n * s2 - s1 * s1;
            if (den > 0.0) { A = std::max(0.0, (n * ryt - s1 * ry) / den); }
        } else if (nt >= 3 && tmax >= 1.5 * tmin) {
            // normal equations of y = p0 + p1 ctx + A / t over the samples with a pass size
            double M[3][3] = {}, r[3] = {};
            for (const auto & x : v) {
                if (x.t <= 0.0) { continue; }
                const double f[3] = { 1.0, x.c, 1.0 / x.t };
                for (int i = 0; i < 3; ++i) { r[i] += f[i] * x.y; for (int j = 0; j < 3; ++j) { M[i][j] += f[i] * f[j]; } }
            }
            // Cramer's rule
            auto det3 = [](const double a[3][3]) { return a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]); };
            const double d = det3(M);
            if (std::fabs(d) > 1e-12) {
                double Mz[3][3];
                for (int i = 0; i < 3; ++i) { for (int j = 0; j < 3; ++j) { Mz[i][j] = M[i][j]; } Mz[i][2] = r[i]; }
                A = std::max(0.0, det3(Mz) / d);
            }
        }
    }
    // the per-token part: the samples less A / t, as medians per bucket, through the context curve
    std::map<int, dsf_pt> mm;
    for (const auto & e : m) {
        dsf_pt q;
        for (size_t i = 0; i < e.second.s.size(); ++i) { const double t = i < e.second.tk.size() ? e.second.tk[i] : 0.0; dsf_upd(q, e.second.s[i] - (t > 0.0 ? A / t : 0.0)); }
        if (!q.s.empty()) { mm[e.first] = q; }
    }
    dsf_fit f = dsf_fit_curve(mm);
    f.A = A;
    return f;
}
static std::string dsf_fit_str(const dsf_fit & f) {
    if (!f.ok) { return "-"; }
    const std::string fixed = f.A > 0.0 ? format("%.0f ms per pass + ", f.A / 1e3) : "";
    if (f.c0 < 0.0) { return fixed + format("%.1f + %.5f c", f.a, f.b); }
    return fixed + format("%.1f + %.5f c below %.0fk cells, %.1f + %.5f c above", f.a, f.b, f.c0 / 1024.0, f.a2, f.b2);
}
// the choice for a pass from the learned factors (-1: not enough measured); under g_mu
static int dsf_decide(const llama_model & model, int64_t n_tokens) {
    std::lock_guard<llama_checked_mutex> dl(g_dsf_mu);
    dsf_load();
    if (g_cards.size() < 2 || g_dsf_next_pos0 < 0) { return -1; }
    if (g_dsf_next_pos0 < g_dsf_seen_pos0) { g_dsf_ban = false; }   // a position lower than the last pass's: a new request
    g_dsf_seen_pos0 = g_dsf_next_pos0;
    if (g_dsf_ban) { return 0; }   // a measured split pass was slower than one card: one card for the rest of the request
    const dsf_fit f1 = dsf_fit_pass(g_dsf_one), f2 = dsf_fit_pass(g_dsf_split);
    std::map<std::string, dsf_fit> fd;   // every card's dense curve (split passes)
    for (const auto & e : g_dsf_dense) { fd[e.first] = dsf_fit_curve(e.second); }
    const std::string xdev = ggml_backend_dev_name(g_cards.back());
    // the dense us a split saves per token at context c: equal dense time on every card (see dsf)
    auto sigma = [&](double c) -> double {
        auto ix = fd.find(xdev);
        if (ix == fd.end() || !ix->second.ok) { return -1.0; }
        const double dx = ix->second.at(c);
        if (dx <= 0.0) { return -1.0; }
        double inv = 1.0 / dx;
        int others = 0;
        for (const auto & e : fd) {
            if (e.first == xdev || !e.second.ok) { continue; }
            const double d = e.second.at(c);
            if (d <= 0.0) { continue; }
            auto h = g_dsf_hop.find(e.first);
            inv += 1.0 / (d + (h != g_dsf_hop.end() ? h->second.us : 0.0));
            others++;
        }
        return others ? dx - 1.0 / inv : -1.0;
    };
    if (!f1.ok && !f2.ok) { return -1; }
    // the dense curves' saving against what was measured: where both configurations ran at the same context, (one card - split) over the predicted saving
    // (median over those contexts) scales sigma wherever one side has to be derived (MiMo 60k: 240 us/token predicted, 353 measured: one card also loses
    // the overlap the split has, which the dense times alone do not show). 1 until both ran somewhere.
    double k_sig = 1.0;
    {
        std::vector<double> r;
        for (const auto & e : g_dsf_one) {
            auto it = g_dsf_split.find(e.first);
            if (e.second.n == 0 || it == g_dsf_split.end() || it->second.n == 0) { continue; }
            const double cb = ((double) e.first + 0.5) * (double) DSF_CELLS, sg = sigma(cb);
            if (sg > 0.0) { r.push_back((f1.at(cb) - f2.at(cb)) / sg); }   // per-token parts (the fixed parts are kept apart)
        }
        if (!r.empty()) { std::sort(r.begin(), r.end()); k_sig = std::min(3.0, std::max(0.5, r[r.size() / 2])); }
    }
    auto sigma_k = [&](double c) { const double v = sigma(c); return v >= 0.0 ? k_sig * v : v; };
    const char * src = f1.ok && f2.ok ? "both fitted" : f1.ok ? "split from the cards' dense curves" : "one card from the cards' dense curves";
    if ((!f1.ok || !f2.ok) && sigma_k((double) g_dsf_next_pos0) < 0.0) { return -1; }
    // A curve is trusted near the contexts it was measured at (within one bucket); further out the other configuration's curve plus the cards' dense
    // difference stands in where that one was measured (MiMo 60k, pre9: one card measured at 0-16k only, extrapolated to 45k it said 17.9 s for a pass that
    // took 24.4 s, while the split had been measured there: the pass ran on one card at 670 against 945 prompt t/s split)
    auto span = [](const std::map<int, dsf_pt> & m, double & lo, double & hi) {
        lo = 1e30; hi = -1.0;
        for (const auto & e : m) { if (e.second.n > 0) { const double c = ((double) e.first + 0.5) * (double) DSF_CELLS; lo = std::min(lo, c); hi = std::max(hi, c); } }
    };
    double lo1, hi1, lo2, hi2;
    span(g_dsf_one, lo1, hi1);
    span(g_dsf_split, lo2, hi2);
    auto covered = [](double c, double lo, double hi) { return hi >= 0.0 && c >= lo - (double) DSF_CELLS && c <= hi + (double) DSF_CELLS; };
    // a pass of T tokens at context c on each configuration (compute side: the expert upload is added below as max(upload, compute)); a side derived
    // from the other one takes the other's fixed part
    auto one_pass = [&](double T, double c) {
        if (f1.ok && (covered(c, lo1, hi1) || !f2.ok)) { return f1.pass(T, c); }
        const double sg = sigma_k(c);
        if (f2.ok && sg >= 0.0 && (covered(c, lo2, hi2) || !f1.ok)) { return f2.pass(T, c) + T * sg; }
        return f1.ok ? f1.pass(T, c) : f2.pass(T, c) + T * std::max(0.0, sg);
    };
    auto split_pass = [&](double T, double c) {
        if (f2.ok && (covered(c, lo2, hi2) || !f1.ok)) { return f2.pass(T, c); }
        const double sg = sigma_k(c);
        if (f1.ok && sg >= 0.0 && (covered(c, lo1, hi1) || !f2.ok)) { return f1.pass(T, c) - T * sg; }
        return f2.ok ? f2.pass(T, c) : f1.pass(T, c) - T * std::max(0.0, sg);
    };
    // the passes left in this call (passes of n_tokens, the last one what remains), each max(its expert upload, its compute): the dense split shortens the
    // compute only, so it gains nothing on a pass whose upload is longer (upload against compute decides; Qwen3.8 2k: split -40%, 60k: +28%)
    const int64_t end = std::max<int64_t>((int64_t) llama_moe_cache_pp_cells_get_fork(), g_dsf_next_pos0 + n_tokens);
    const int64_t R = end - g_dsf_next_pos0;
    const uint32_t k_used = std::max<uint32_t>(1, model.hparams.n_expert_used_max()), n_exp = std::max<uint32_t>(1, model.hparams.n_expert);
    double t_one = 0.0, t_split = 0.0, u_first = -1.0;
    for (int64_t c = g_dsf_next_pos0; c < end; c += n_tokens) {
        const int64_t T = std::min<int64_t>(n_tokens, end - c);
        const double cm = (double) c + 0.5 * (double) T;
        const double U = std::max(0.0, llama_moe_cache_pass_upload_ms_fork((uint32_t) T, k_used, n_exp)) * 1e3 * g_dsf_urat;   // us, corrected (g_dsf_urat)
        if (u_first < 0.0) { u_first = U; }
        t_one   += std::max(U, one_pass((double) T, cm));
        t_split += std::max(U, split_pass((double) T, cm));
    }
    const double fill_us = dsf_fill_owed_us();   // copies to fill first (0: valid)
    const double gain = t_one - t_split;
    // the margin the split has to win by: the measured noise of the samples behind the two curves (their relative half range, per bucket with two or more
    // samples, averaged; one card's and the split's combined), so a steady measurement decides on a small difference and a noisy one needs a clear one.
    // No bucket with two samples yet: split_min_gain (8%; it was the margin for the per-size verdicts, which flapped on noise).
    auto spread = [](const std::map<int, dsf_pt> & m) {
        double sum = 0.0; int nb = 0;
        for (const auto & e : m) {
            if (e.second.s.size() < 2 || e.second.us <= 0.0) { continue; }
            const auto mm = std::minmax_element(e.second.s.begin(), e.second.s.end());
            sum += 0.5 * (*mm.second - *mm.first) / e.second.us; nb++;
        }
        return nb ? sum / nb : -1.0;
    };
    const double s1 = spread(g_dsf_one), s2 = spread(g_dsf_split);
    const double margin = std::max(llama_moe_live_get("split_min_win"), s1 >= 0.0 && s2 >= 0.0 ? std::sqrt(s1 * s1 + s2 * s2) : llama_moe_live_get("split_min_gain"));
    const int c = gain - fill_us > margin * t_one ? 1 : 0;
    static int logged = 0;
    if (logged++ < 64) {
        LLAMA_LOG_WARN("split factors: pass of %lld tokens from %lldk cells, %lld tokens left (%s): compute per token one card %s; split %s; expert upload %.0f ms "
                       "per pass; over the passes left one card %.0f ms, split %.0f ms + copy fill %.0f ms (margin %.1f%%, dense-curve factor %.2f): %s\n", (long long) n_tokens,
                (long long) (g_dsf_next_pos0 / 1024), (long long) R, src, dsf_fit_str(f1).c_str(), dsf_fit_str(f2).c_str(), u_first / 1e3,
                t_one / 1e3, t_split / 1e3, fill_us / 1e3, 100.0 * margin, k_sig, c ? "split" : "one card");
    }
    return c;
}
// The learned plan for a prompt pass (fork/docs/rampool.md "Robust planner design", step 5): the one decision of one card against the split, by one predictor
// per path and one pick. For every pass left in this call: one_k = the moe-cache's lowest drawn one-card time (the path it would take), split_k = the split's
// drawn time; g_k = one_k - split_k. The copy fill is paid once if any pass splits (0 while the copies are in place): this pass splits when g_this > 0 and the
// positive gains of the passes left beat the drawn fill. The draws are kept for the request (a seed per request, redrawn after a surprising pass), so the
// probability of the slower pick is the posterior probability that it is faster: no margin, no veto, no exploration switch. -1: no one-card candidate
// never happens since C18 (g_rls_one stands in); kept for a model the split cannot see two cards of. Under g_mu; takes g_dsf_mu, then g_pp_mu inside one_draw (the order dsf_decide had).
static ppw_price_fn dsplit_prices_now() {   // the one price with what the cache knows now, for the decision
    std::vector<ppx_att_kind> llama_moe_cache_pass_att_get_fork(); double llama_moe_cache_pass_ram_us_fork();   // llama-moecache-fork.cpp (no header edit)
    return llama_dsplit_prices_fork(llama_moe_cache_pass_att_get_fork(), llama_moe_cache_pass_ram_us_fork());
}
static int64_t dsplit_request_end(int64_t pos0, int64_t n) { return std::max<int64_t>({ (int64_t) llama_moe_cache_pp_cells_get_fork(), pos0 + n, g_request_cells_fork.load() }); }
static int dsf_plan(const llama_model & model, int64_t n_tokens, std::string & why) {
    // before g_dsf_mu (takes g_plan_mu and g_pp_mu; the order one_draw has too)
    const att_sums att_sum = dsplit_att_grow(model, std::max<int64_t>({ (int64_t) llama_moe_cache_pp_cells_get_fork(), g_bal_pos0.load() + n_tokens, g_request_cells_fork.load() }));
    const double att_fit = llama_moe_cache_att_us_cell_fork();
    // the prior's split time per token, before g_dsf_mu (the plan takes g_plan_mu, which is never taken under g_dsf_mu)
    // (planner-rules.md C4: t_raw_ms, the modelled pass alone; t_split_ms carries the fill and the refill, which g_rls_fill models apart - counted twice)
    double c_prior = -1.0, c_one = -1.0;
    static double ratio_bench = -1.0;   // the plan's split / one-card compute ratio (matmul bench, link probe): trusted for the ratio, never for the size (rule 41b)
    double c_one_bench = 0.0;   // the bench's one-card compute per token for this size: the cap of an unmeasured one-card prior (below)
    bool ranges = false;        // token-range copies exist (mirror archs): else the split runs no dense part off the expert card (dsf_prior_ratio)
    { auto it = g_sets.find(&model); ranges = it != g_sets.end() && !it->second.copies.empty(); }   // the caller holds g_mu (std::mutex: a second lock here deadlocks)
    double rx = -1.0, rl = -1.0; // "dense split + experts" (a fraction of every layer / whole layers) against the dense split alone: the plan's ratios (-1: not modelled)
    int    xl_K = 0;             // the whole-layer mode's K
    bool   home = false;         // the dense split alone: which card computes a layer's experts
    double calc_us = 0.0;        // the dense split alone, calculated and calibrated, a token (us)
    std::vector<double> fx;      // the fraction mode's expert shares per card
    {
        const llama_dsplit_plan_fork plan = llama_dsplit_plan_get_fork(model, n_tokens);
        home = plan.valid && plan.home;
        calc_us = plan.valid ? std::max(0.0, plan.t_split_ms - plan.t_add_ms) * 1e3 / (double) n_tokens : 0.0;
        if (plan.valid && plan.t_raw_ms > 0.0 && plan.t_rawx_ms > 0.0) { rx = plan.t_rawx_ms / plan.t_raw_ms; fx = plan.fx; }
        if (plan.valid && plan.t_raw_ms > 0.0 && plan.t_rawl_ms > 0.0) { rl = plan.t_rawl_ms / plan.t_raw_ms; xl_K = plan.xl_K; }
        c_one_bench = plan.valid && plan.t_one_ms > 0.0 ? plan.t_one_ms * 1e3 / (double) n_tokens : 0.0;
        if (g_rls_split.k == 0 || g_rls_one.k == 0) {
            c_prior = plan.valid && plan.t_raw_ms > 0.0 ? plan.t_raw_ms * 1e3 / (double) n_tokens : 0.0;
            c_one   = c_one_bench;
            if ((c_prior > 0.0 && c_one > 0.0) || !ranges) { ratio_bench = dsf_prior_ratio(c_prior, c_one, g_xb_a > 0.0 || g_xb_b > 0.0, ranges); }
        }
    }
    // the passes left, every way, by the one price (llama_dsplit_prices_fork). --moe pass-price=0: the fitted total-time models below decide, as before; they stay for the log
    std::vector<ppw_times> price, bare;
    const int64_t price_pos0 = g_bal_pos0.load();
    if (price_pos0 >= 0 && llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("pass-price"); return !e || atoi(e) != 0; })) {
        if (const ppw_price_fn at = dsplit_prices_now()) {
            const int64_t e = dsplit_request_end(price_pos0, n_tokens);
            for (int64_t c = price_pos0; c < e; c += n_tokens) {
                ppw_times b;
                price.push_back(at({ (double) c, (uint32_t) std::min<int64_t>(n_tokens, e - c), (double) e }, &b, nullptr));
                bare.push_back(b);
            }
        }
    }
    const int cut = price.empty() ? -1 : ppw_cut(price[0]);   // the fastest cut; -1: none can run, or the fitted models decide
    std::lock_guard<llama_checked_mutex> dl(g_dsf_mu);
    dsf_load();
    if (g_cards.size() < 2 || g_dsf_next_pos0 < 0) { return -1; }
    const int64_t pos0 = g_dsf_next_pos0;
    const bool priced = cut > 0 && pos0 == price_pos0 && price[0][PPW_ONE] > 0.0;
    double fit_one = -1.0, fit_cut = -1.0;
    if (pos0 < g_dsf_seen_pos0 || g_dsf_redraw || g_dsf_seed == 0) { g_dsf_seed = rls_mix((uint64_t) ggml_time_us() ^ 0x5d1u); g_dsf_redraw = false; }   // a new request (the dsf rule), or a surprise
    g_dsf_seen_pos0 = pos0;
    const uint32_t k_used = std::max<uint32_t>(1, model.hparams.n_expert_used_max()), n_exp = std::max<uint32_t>(1, model.hparams.n_expert);
    if (g_rls_split.k == 0) {
        // prior: the split planner's calculated split time per token (matmul bench, link probe), uncertain by its own size; fixed part one 64-token pass
        const double c = std::max(0.0, c_prior);
        const double th0[4] = { 0.0, c, 1.0, 1.0 }, fl[4] = { 64.0 * c, 0.0, 0.0, 0.0 };   // attention: its feature is the measured attention time, coefficient 1 +- 1
        rls_init(g_rls_split, 4, th0, fl);
        LLAMA_LOG_WARN("split planner: split prior %.1f us per token (the plan's modelled pass, no fill: t_raw_ms / n)\n", c);
    }
    if (g_rls_one.k == 0) {   // the one-card model of a call the moe-cache does not plan (no cache, chain off, a fixed pass size): the plan's one-card time
        const double c = std::max(0.0, c_one);
        const double th0[4] = { 0.0, c, 1.0, 1.0 }, fl[4] = { 64.0 * c, 0.0, 0.0, 0.0 };
        rls_init(g_rls_one, 4, th0, fl);
    }
    const double fill_est = g_mirror_fill_us.load();   // the planner's fill estimate (us); 0: the copies are in place
    if (g_rls_fill.k == 0) { const double one = 1.0; rls_init(g_rls_fill, 1, &one, nullptr); }   // fill = 1 x the estimate, +- itself
    // the horizon is the rest of the request, not of this call: the server cuts a prompt into calls (two halves, a last pass), and a fill stays valid over all of them, so a call of one
    // pass charged with the whole fill never split (GLM 3.0 12.4k, two 6206-token calls: one card on 5 of 6 passes, 726-763 t/s against 821-844 split)
    const int64_t end = dsplit_request_end(pos0, n_tokens);
    // planner-simple: two arms for the passes left, one card (the moe-cache's pick, or g_rls_one) and the split plus the fill owed, by their
    // posterior means; a tie within the spread goes to the better known arm, a trial of the other only where it pays over the calls of this size so far
    // (rls_voi_pick). The split's prior before it ever ran on this build is the one-card mean x the measured split/one ratio (RLS_SPLIT_ONE_RATIO).
    // the passes left priced and the pick: dsf_pick (llama-rls-fork.h), the one code the replay gate runs too
    int path0 = -1;
    const bool split_prior = g_rls_split.n == 0 && !g_rls_split_loaded && g_rls_splitx.n == 0;
    // "dense split + experts" (a strategy of its own beside the dense split, picked per call from its estimate, no trial and no reference pass):
    // auto only (split-experts=0 or 1, or a fixed split-experts-share, keep their own rule), the plan must have modelled it and give the helpers a share
    double fxh = 0.0;
    for (size_t i = 0; i + 1 < fx.size(); ++i) { fxh += fx[i]; }
    const bool auto_x = llama_dsplit_experts_mode_fork() == -1 && !llama_moe_get_opt("split-experts-share") && !llama_moe_get_opt("split-experts-layers");
    const bool xmode_ok = auto_x && rx > 0.0 && fxh * (double) n_exp >= 1.0,   // the helpers must hold at least one expert of a layer, else the mode is the dense split
               lmode_ok = auto_x && rl > 0.0 && xl_K > 0;
    if (auto_x && rx > 0.0) {   // the derived gate beside the constant it replaced (0.02), logged whenever their verdicts or the derived one change
        static std::atomic<int> last{-1};
        const int code = (xmode_ok ? 2 : 0) | (fxh >= 0.02 ? 1 : 0);
        if (last.exchange(code) != code) {
            LLAMA_LOG_INFO("dense split + experts: helpers hold %.4f of a layer's experts = %.2f experts (derived gate: at least 1 of %u, share %.4f): %s; the old constant 0.02 %s\n",
                    fxh, fxh * (double) n_exp, n_exp, 1.0 / (double) n_exp, xmode_ok ? "taken" : "not taken", fxh >= 0.02 ? "would take it" : "would not");
        }
    }
    const auto prior_of = [&](dsf_rls & R, double r) {   // a mode's prior: the split's prior times the plan's ratio
        if (R.k != 0 || r <= 0.0) { return; }
        const double c = std::max(0.0, c_prior) * r;
        const double th0[4] = { 0.0, c, 1.0, 1.0 }, fl[4] = { 64.0 * c, 0.0, 0.0, 0.0 };
        rls_init(R, 4, th0, fl);
    };
    prior_of(g_rls_splitx, rx);
    prior_of(g_rls_splitl, rl);
    int xmode = 0;   // the split mode of this call: 0 the dense split alone, 1 + experts as a fraction of every layer, 2 + experts as whole layers
    std::vector<double> xmu;
    const double ratio = ratio_bench > 0.0 ? ratio_bench : RLS_SPLIT_ONE_RATIO;   // the split prior's compute ratio
    std::vector<dsf_arm_pass> passes;
    for (int64_t c = pos0; c < end; c += n_tokens) {
        const int64_t T = std::min<int64_t>(n_tokens, end - c);
        const double cm = (double) c + 0.5 * (double) T;
        dsf_arm_pass q;
        q.T = (double) T;
        q.U = std::max(0.0, llama_moe_cache_pass_upload_ms_fork((uint32_t) T, k_used, n_exp)) * 1e3;
        int pth = -1;
        const double phi[4] = { 1.0, (double) T, (double) T * dsplit_att_rate(att_sum, att_fit, c, T) * cm, q.U };
        // n1: the one-card arm's samples: the bench cap is for an arm never measured, not one measured once (rls_known wants more)
        if (llama_moe_cache_pp_one_draw_fork(T, (int64_t) cm, &q.mu1, &q.v1, &pth, &q.kn1, &q.n1) < 0.0) { q.mu1 = rls_pred(g_rls_one, phi, &q.v1); q.kn1 = rls_known(g_rls_one, q.mu1, q.v1); q.n1 = g_rls_one.n; }   // C18
        else if (g_rls_one.n > 0) {   // one sample at this size is already narrow (about +-6%: s2 0.045^2, q ~ 1 there); at another size it stays wide and vo < v1 keeps the cache's
            // the moe-cache's path model spans short prompts to 12k: far from most of its samples its spread exceeds the time itself (MiMo 12k b14965: one card
            // 11.84 +- 18.68 s against 12.6 s measured, a one-card trial on every server start, 990 against 1241 t/s split). The split planner's own one-card
            // model of the passes it weighed (stored, so it holds across restarts) is taken where it is the narrower one
            double vo = 0.0;
            const double mo = rls_pred(g_rls_one, phi, &vo);
            if (rls_own_one_card(mo, vo, q.v1, (double) T, g_one_T_seen)) { q.mu1 = mo; q.v1 = vo; q.kn1 = rls_known(g_rls_one, mo, vo); q.n1 = g_rls_one.n; }
        }
        { q.mu1 = rls_untaught_floor(q.mu1, llama_moe_cache_pp_comp_us_fork(T), (double) T, g_one_T_seen); }
        {   // a one-card pass of a model that prunes its prompt (DeepSeek 4.1, llama-dsv41-prune-fork.h) runs its upper layers only on the rows near the
            // output, a split pass keeps every row: the one-card time is the full pass's compute times the work share, never below its upload.
            // shortcut: assumes one sequence whose output is the request's last cell, add the slot count when -np > 1 prompts are planned together
            int pl = -1, nl = 0; int64_t kw = 0;
            const bool graph_said = llama_dsv41_prune_get_fork(&pl, &nl, &kw) || nl > 0;   // nl 0: no whole-model graph built yet
            if (!graph_said && model.arch == LLM_ARCH_DEEPSEEK41) {
                // the first prompt is planned before any whole-model graph set the pruning (DeepSeek 12k: never priced, split 900 against one card
                // 1217 t/s): the model's own layers decide; a graph built later (a draft reading the upper layers: no pruning) overrides it
                nl = (int) model.hparams.n_layer();
                const int p = dsv41_prune_layer_fork(model.hparams.dsv41_kv_src.data(), nl);
                std::vector<bool> ple(nl);
                for (int il = 0; il < nl; ++il) { ple[il] = model.hparams.is_ple(il); }
                if (dsv41_prune_allowed_fork(p, nl, model.hparams.dsv41_cand_src, ple)) { pl = p; kw = dsv41_keep_window_fork(p, nl, model.hparams.n_swa, 0); }
            }
            if (c == pos0 && model.arch == LLM_ARCH_DEEPSEEK41) {
                LLAMA_LOG_WARN("split planner: prompt pruning %s (prune layer %d of %d, keep window %lld)\n", graph_said ? "as the graph set it" : "from the model's layers", pl, nl, (long long) kw);
            }
            if (q.mu1 > 0.0 && pl >= 0) {
                const double f = dsv41_pass_work_share_fork(pl, nl, c, T, end - 1, kw);
                if (f < 1.0) {
                    const double m = std::max(q.U, q.mu1 * f);
                    if (c == pos0) {
                        LLAMA_LOG_INFO("split planner: one-card pass of %lld tokens at %lld prunes its upper layers: work share %.3f, one card %.2f s -> %.2f s (upload %.2f s)\n",
                                (long long) T, (long long) c, f, q.mu1 / 1e6, m / 1e6, q.U / 1e6);
                    }
                    q.v1 *= (m / q.mu1) * (m / q.mu1);
                    q.mu1 = m;
                }
            }
        }
        {   // the split arm: whichever split mode this call picked at its first pass (dsf_split_mode over the combinations)
            double v0 = 0.0, v1 = 0.0, v2 = 0.0;
            const auto   fl = [&](double m, int mode, double r) { return rls_untaught_floor(m, calc_us * (double) T * std::max(0.0, r), (double) T, g_split_T_seen[mode]); };
            const double m0 = g_rls_split.n > 0 || g_rls_split_loaded ? rls_pred(g_rls_split, phi, &v0) : -1.0;
            const double m1 = g_rls_splitx.n > 0 ? rls_pred(g_rls_splitx, phi, &v1) : -1.0;
            const double m2 = g_rls_splitl.n > 0 ? rls_pred(g_rls_splitl, phi, &v2) : -1.0;
            const dsf_xmode xm = dsf_split_mode({ fl(m0, 0, 1.0), fl(m1, 1, rx), fl(m2, 2, rl) }, { v0, v1, v2 }, { 1.0, rx, rl }, { true, xmode_ok, lmode_ok });
            if (c == pos0) { xmode = xm.mode; xmu = xm.mu; }
            if (!split_prior && xm.mu[xmode] > 0.0) { q.mu2 = xm.mu[xmode]; q.v2 = xm.v[xmode]; }
        }
        {   // the passes this process measured at this size (g_buckets, live samples only, the caller holds g_mu): dsf_pick prices from them where both arms ran twice here
            const auto bi = g_buckets.find(dsplit_bucket_of(T));
            if (bi != g_buckets.end()) {
                const dsplit_bucket & B = bi->second;
                if (!B.prior[0]) { q.m1 = B.us_tok[0] * (double) T; q.nm1 = B.n[0]; }
                if (!B.prior[1]) { q.m2 = B.us_tok[1] * (double) T; q.nm2 = B.n[1]; }
            }
        }
        if (c == pos0) {
            path0 = pth; fit_one = q.mu1; fit_cut = q.mu2;
            if (cut > 0 && pos0 == price_pos0) { xmode = cut == PPW_SHARED ? 1 : cut == PPW_LAYERS ? 2 : 0; }
        }
        if (priced && passes.size() < price.size()) {
            const ppw_times & t = price[passes.size()];
            q.mu1 = t[PPW_ONE] > 0.0 ? t[PPW_ONE] : q.mu1; q.mu2 = t[cut] > 0.0 ? t[cut] : q.mu1; q.v1 = q.v2 = 0.0;
        }
        passes.push_back(q);
    }
    double f_mu = 0.0, f_v = 0.0;
    if (fill_est > 0.0) { f_mu = rls_pred(g_rls_fill, &fill_est, &f_v); }
    // the copies are in place after this call's fill, and more passes follow: a one-card pass now overwrites them (moe_mirror_offsets) and the next split pass
    // fills again; that refill belongs to the one-card side (I2). The fill's size is the one this call paid (its estimate kept at the decision that filled)
    static double fill_est_paid = 0.0;
    if (fill_est > 0.0) { fill_est_paid = fill_est; }
    double r_mu = 0.0, r_v = 0.0;
    if (fill_est <= 0.0 && g_dsf_call_fill_ms > 0.0 && fill_est_paid > 0.0 && passes.size() > 1) { r_mu = rls_pred(g_rls_fill, &fill_est_paid, &r_v); }
    // calls of one pass in this size class (a quarter octave of the pass size) decided in this process: how often this pick recurs (the trial's R for a one-pass call)
    static std::map<int, int> seen;
    static int64_t seen_pos0 = -2;
    const int size_class = dsf_size_class(n_tokens);
    int seen_before = 0;
    if (pos0 != seen_pos0) { seen_pos0 = pos0; seen_before = seen[size_class]++; } else { seen_before = seen[size_class] - 1; }
    dsf_call call;
    call.blocks = g_xb_a > 0.0 || g_xb_b > 0.0; call.ranges = ranges;
    // the split pass's floor: the share of its expert upload that stays on the expert card's link (dsf_pick). shortcut: whole layers on the helpers get no
    // floor (their share is K of the MoE layers the plan orders), add it when that mode's model is seen below its upload
    call.u_share = (xmode == 0 ? 1.0 : xmode == 1 ? std::max(0.0, 1.0 - fxh) : 0.0) * g_dsf_urat;
    call.c_one_bench = c_one_bench; call.ratio = split_prior ? ratio * (xmode == 1 ? rx : xmode == 2 ? rl : 1.0) : ratio; call.split_prior = split_prior; call.split = xmode == 1 ? &g_rls_splitx : xmode == 2 ? &g_rls_splitl : &g_rls_split; call.f_mu = f_mu; call.f_v = f_v; call.r_mu = r_mu; call.r_v = r_v; call.seen_before = seen_before;
    call.min_win = llama_moe_live_get("split_min_win"); call.priced = priced;
    const dsf_pick_out pk = dsf_pick(passes, call);
    // the split mode stands whatever the arm (a forced dense split runs it too); it is applied only to a split pass
    g_dsf_fx = xmode == 1 ? fx : std::vector<double>();
    g_dsf_xl_K.store(xmode == 2 ? xl_K : 0);
    g_dsf_home.store(home);
    const int choice = pk.choice, np = pk.np;
    const bool trial = pk.trial, upload_bound = pk.upload_bound;
    const double * am = pk.am, * av = pk.av;
    const double stake = pk.stake, mu1_0 = pk.mu1_0, v1_0 = pk.v1_0, mu2_0 = pk.mu2_0, v2_0 = pk.v2_0, u_link0 = pk.u0;
    // p_split, for the log only: the posterior probability that splitting this call beats one card
    const double p_split = rls_phi_cdf((am[0] - am[1]) / std::max(1e-9, std::sqrt(av[0] + av[1])));
    const double g_pos = am[0] - (am[1] - f_mu), d1_0 = mu1_0, d2_0 = mu2_0, f_d = f_mu;
    g_dsf_plan_last = dsf_pass();
    g_dsf_plan_last.mu = choice ? mu2_0 : mu1_0;
    g_dsf_plan_last.sd = std::sqrt(std::max(0.0, choice ? v2_0 : v1_0));
    g_dsf_plan_last.lo = std::min(mu1_0, mu2_0);
    if (!price.empty()) { g_dsf_plan_last.t = price[0]; g_dsf_plan_last.bare = bare[0]; }
    g_dsf_plan_last.fit = choice ? fit_cut : fit_one;
    g_dsf_split_mu_pass.store(mu2_0); g_dsf_split_mu_pos0.store(pos0);   // the split's mean for this pass: the one-card side books its regret against it (C17)
    // INV fill twice (planner-rules.md I2): a fill charged to a call that already paid one
    static int64_t refill_paid_pos0 = -2;   // a one-card pick in this call that paid the refill (r_mu) took the copies knowingly: their refill is no second charge
    if (fill_est > 0.0 && g_dsf_call_fill_ms > 0.0 && refill_paid_pos0 != (int64_t) g_dsf_call_id) { dsplit_inv("fill-twice", format("a fill %.2f s charged to a call that filled %.0f ms already", f_mu / 1e6, g_dsf_call_fill_ms)); }
    // INV overrule (I1): the pick's mean is above the other's by both sigmas and it is no trial (a worse known)
    if (!trial && am[choice] * (choice == 0 ? 1.0 - call.min_win : 1.0) > am[1 - choice] + std::sqrt(av[0]) + std::sqrt(av[1])) { dsplit_inv("overrule", format("picked %s at %.2f s against %.2f s", choice ? "split" : "one card", am[choice] / 1e6, am[1 - choice] / 1e6)); }
    if (choice == 0 && r_mu > 0.0) { refill_paid_pos0 = (int64_t) g_dsf_call_id; }
    const std::string pick_s = trial ? std::string("trial of the ") + (choice ? "split" : "one card") : std::string(choice ? "split" : "one card");
    why = format("plan: pass of %lld tokens at %lldk cells, %d passes left, stake %.0f: one card [%s] %.2f +- %.2f s, split %.2f +- %.2f s (n=%d, nis %.2f) + fill %.2f +- %.2f s (%s, n=%d); "
                 "means one %.2f, split %.2f, fill %.2f, gain this pass %.2f, call %.2f%s: %s (p_split %.2f; ratio %.2f vs r 1.83, logged only)",
            (long long) n_tokens, (long long) (pos0 / 1024), np, stake, llama_moe_cache_pp_path_name_fork(path0).c_str(), mu1_0 / 1e6, std::sqrt(std::max(0.0, v1_0)) / 1e6,
            mu2_0 / 1e6, std::sqrt(std::max(0.0, v2_0)) / 1e6, g_rls_split.n, g_rls_split.nis, f_mu / 1e6, std::sqrt(std::max(0.0, f_v)) / 1e6,
            fill_est > 0.0 ? "owed" : "copies in place", g_rls_fill.n, d1_0 / 1e6, d2_0 / 1e6, f_d / 1e6, (mu1_0 - mu2_0) / 1e6, g_pos / 1e6,
            split_prior ? format(", split prior = max(upload %.2f s, one x %.2f) (never ran%s)", u_link0 / 1e6, ratio, upload_bound ? ", upload-bound: no trial here" : "").c_str() : "", pick_s.c_str(), p_split, u_link0 > 0.0 ? std::max(u_link0, mu1_0) / u_link0 : 0.0);
    if (!price.empty()) {
        why += "; one price, s (calculated):";
        for (int w = 0; w < PPW_WAYS; ++w) { if (price[0][w] > 0.0) { why += format(" %s %.2f (%.2f)%s", ppw_name(w), price[0][w] / 1e6, bare[0][w] / 1e6, w + 1 < PPW_WAYS ? "," : ""); } }
        why += format(" the fitted models: %.2f, %.2f%s", fit_one / 1e6, fit_cut / 1e6, priced ? "" : " (they decide)");
    }
    if (rx > 0.0 || rl > 0.0) {
        static const char * nm[3] = { "dense split alone", "dense split + experts (a fraction of every layer)", "dense split + experts (whole layers)" };
        why += format("; split mode: %s (alone %.2f s, fraction %.2f s at %.0f%% of the experts, whole layers %.2f s at K=%d; plan ratios %.2f / %.2f%s)", nm[xmode],
                xmu.size() > 0 ? xmu[0] / 1e6 : -1.0, xmu.size() > 1 ? xmu[1] / 1e6 : -1.0, 100.0 * fxh, xmu.size() > 2 ? xmu[2] / 1e6 : -1.0, xl_K, rx, rl,
                auto_x ? "" : ", modes off: split-experts, split-experts-share or split-experts-layers set");
    }
    return choice;
}
// every prompt pass is timed: the pass decided last ends at the synchronize before the next prompt pass and at the end of its call (llama_context)
void llama_dsplit_note_pass_fork(int64_t pos0) { g_bal_pos0.store(pos0); std::lock_guard<llama_checked_mutex> dl(g_dsf_mu); g_dsf_next_pos0 = pos0; }
bool llama_dsplit_pass_open_fork() { std::lock_guard<llama_checked_mutex> dl(g_dsf_mu); return g_dsf_ps.choice >= 0; }
// a pass that ran out of CUDA memory (llama_context::decode takes its call back and runs it again) is no sample: its open timing would end at the next
// pass and count the failure, the recovery and the retry as that pass's time (the scheduler drops its card times itself)
void llama_dsplit_pass_abandon_fork() { std::lock_guard<llama_checked_mutex> dl(g_dsf_mu); g_dsf_ps = dsf_pass(); }
// The clock of a pass starts where its compute starts. The host work before it (graph, buffers, inputs, the copies' fill) costs the same whichever way the pass runs, is large the
// first time a length comes and small after it, and was booked as the time of the way that happened to run first
void llama_dsplit_pass_compute_fork() {
    std::lock_guard<llama_checked_mutex> dl(g_dsf_mu);
    if (g_dsf_ps.t0 > 0) { g_dsf_ps.t0 = ggml_time_us(); g_dsf_ps.fill_ms = 0.0; }   // a fill done before this point is no longer inside the clock
    g_dsf_ps.fill_before_ms = g_dsf_ps.fill_wall_ms;
}
static double dsplit_pass_end_locked();
static void dsplit_one_report(const dsf_pass & p);
static void dsplit_book_pass(const dsf_pass & p, double us);
bool llama_moe_preheat_quiet_get_fork();   // llama-moecache-fork.cpp: the preheat's calls run (token 0 everywhere: their times say nothing of a prompt)
void llama_dsplit_pass_end_fork() {
    dsf_pass p0;
    { std::lock_guard<llama_checked_mutex> dl(g_dsf_mu); p0 = g_dsf_ps; }
    if (p0.choice == 1) {   // how it ran: the shares its graph was built with stand until the next pass is planned
        const int w = ppw_ran(true, llama_dsplit_helpers_experts_fork(p0.T), dsplit_layers_on());
        p0.xm = w == PPW_SHARED ? 1 : w == PPW_LAYERS ? 2 : 0; p0.fx.clear();
        std::vector<ggml_backend_dev_t> cards;
        { std::lock_guard<llama_checked_mutex> pk(g_plan_mu); cards = g_cards; }
        for (size_t i = 0; w == PPW_SHARED && i + 1 < cards.size(); ++i) { p0.fx.push_back(std::max(0.0, llama_dsplit_card_f_fork(-1, p0.T, cards[i]))); }
        std::lock_guard<llama_checked_mutex> dl(g_dsf_mu);
        g_dsf_ps.xm = p0.xm; g_dsf_ps.fx = p0.fx;
    }
    if (llama_moe_preheat_quiet_get_fork()) {
        std::lock_guard<llama_checked_mutex> dl(g_dsf_mu);
        g_dsf_ps = dsf_pass();
        return;
    }
    if (const double us = dsplit_pass_end_locked(); us > 0.0) { dsplit_book_pass(p0, us); }
    if (p0.choice == 0 && !p0.lm) { dsplit_one_report(p0); }   // after the dsf lock is released: the report takes g_plan_mu, the balance step takes them the other way round
}
static double dsplit_pass_end_locked() {   // the pass's time (us) without the copy fill; -1: no sample
    std::lock_guard<llama_checked_mutex> dl(g_dsf_mu);
    const dsf_pass p = g_dsf_ps;
    g_dsf_ps = dsf_pass();
    if (p.choice < 0 || p.T < 64 || p.pos0 < 0 || p.t0 <= 0 || p.lm) { return -1.0; }
    // a pass on the prompt chain says nothing about the path the split is weighed against: its uploads wait for the router (5000 forced chain tokens: 525 us per token, streamed 240);
    // the decode chain neither (Qwen3.8-Flash-Next 15.5k: 35.0 s on the decode chain, 10.1 s streamed)
    if (llama_moe_cache_pp_chain_pass_fork() || llama_moe_cache_pp_dec_pass_fork()) { return -1.0; }
    const bool learned = dsplit_split_model_on();
    // the learned planner: a one-card pass learns in the moe-cache's model of the path that ran (llama_moe_cache_prefill_report_fork), and here too: that
    // model spans every pass size of the path, while g_rls_one (stored with the split's posterior) sees only the passes the split was weighed for (below)
    const bool mc_planned = learned && p.choice != 1 && llama_moe_cache_pp_planned_fork();
    // A pass under a quarter of the card limit (the micro-batch the pools allow now) is no sample: the server's short tail calls (1024-2144 tokens at the
    // end of a long prompt) are mostly the pass's fixed part and its upload, and their pass sizes are too close together to separate the two - recorded,
    // GLM's one-card curve became 4395 us per token from them and the 4k request picked the split it lost (pre13). Small requests are predicted from the
    // full passes' fit (fixed part + per token) instead.
    // (the learned model has the fixed part and the upload as features: small and upload-bound passes are samples like any other)
    if (const uint32_t lim = g_card_lim.load(); !learned && lim > 0 && (uint64_t) p.T * 4 < (uint64_t) lim) { return -1.0; }
    dsf_load();
    // The pass's time without the copy fill: the learned planner takes the fill's whole wall out, pins included (fault G: the pins and the fill are a
    // request's cost, modelled apart; a pass that kept them looked 3 s slower and lost the next warm call); the old rules took out the fill less its pins.
    double us = (double) (ggml_time_us() - p.t0) - (learned ? p.fill_wall_ms - p.fill_before_ms : p.fill_ms) * 1e3;
    // Only a compute-bound pass tells its compute: one that took no longer than its expert upload is upload-bound, its time per token is the upload's, not
    // the compute's (Qwen3.8 2k: 2441 tokens in 2.2 s against a 2.8 s upload estimate; recorded as compute it made one card look 988 us per token at the
    // start of the context, where big passes measure 450-650, and the split won the 4k request it lost by 20%). The decision adds the upload as max(U, T c).
    if (!learned && p.U_us > 0.0) {
        g_dsf_urat = std::min(g_dsf_urat, std::max(0.2, us / p.U_us));
        if (us <= p.U_us * g_dsf_urat) { return -1.0; }
    }
    // the compute side of the pass: less the time the expert card's stream waited for expert uploads (stream stamps of this pass, when it was measured).
    // An upload-bound pass then still tells its compute; the decision adds the upload back as max(upload, compute) for the pass size it plans.
    // The old rules only: the learned model has the upload as a feature and predicts the whole pass, and one card's samples are whole passes. With the wait taken out
    // here too (MiMo 3k: 2.4 s samples of a 5.5 s pass, 2.1 s of it upload wait) the split looked twice as fast as it is and won every call against one card's 4.0 s.
    {
        dsplit_card_stat st[16]; long gen = 0;
        static long last_gen = -1;
        const int nst = ggml_backend_sched_card_stats(st, 16, &gen);
        if (!learned && gen != last_gen && p.xdev) {
            for (int j = 0; j < nst; ++j) { if (st[j].backend && ggml_backend_get_device(st[j].backend) == p.xdev) { us -= (double) st[j].up_wait_us; } }
        }
        last_gen = gen;
    }
    if (us <= 0.0) { return -1.0; }
    if (learned && p.choice != 1) {   // one card with no moe-cache candidate (C18): its own model, the same features
        const double cm = (double) p.pos0 + 0.5 * (double) p.T;
        const double phi[4] = { 1.0, (double) p.T, (double) p.T * p.att * cm, std::max(0.0, p.U_us) };
        g_one_T_seen = std::max(g_one_T_seen, phi[1]);
        if (rls_update(g_rls_one, phi, us) > 1.0) { g_dsf_redraw = true; }
        g_rls_dirty = true;
        if (p.mu >= 0.0 && !mc_planned) { llama_dsplit_plan_book_fork(p.lo < 0.0 || p.mu <= p.lo ? 0.0 : std::max(0.0, us - p.lo), us <= p.lo + p.sd); }
        return us;
    }
    if (learned) {
        const double cm = (double) p.pos0 + 0.5 * (double) p.T;
        const double phi[4] = { 1.0, (double) p.T, (double) p.T * p.att * cm, std::max(0.0, p.U_us) };
        if (std::fabs(phi[1] - (double) p.T) > 32.0) { dsplit_inv("phi", "a split sample with other features than its pass"); }
        double v = 0.0;
        dsf_rls & R = p.xm == 1 ? g_rls_splitx : p.xm == 2 ? g_rls_splitl : g_rls_split;   // each split mode learns its own model
        const double mu = p.mu >= 0.0 ? p.mu : rls_pred(R, phi, &v);
        const double sd = p.mu >= 0.0 ? p.sd : std::sqrt(std::max(0.0, v));
        { double & seen = g_split_T_seen[p.xm == 1 || p.xm == 2 ? p.xm : 0]; seen = std::max(seen, phi[1]); }
        const double nis = rls_update(R, phi, us);
        if (nis > 1.0) { g_dsf_redraw = true; }   // the posterior moved more than it expected: the next pass draws again
        if (p.xm == 0 && p.U_us > 0.0) { g_dsf_urat = std::min(g_dsf_urat, std::max(0.2, us / p.U_us)); }   // the floor's calibration (dsf_pick u_share)
        g_rls_dirty = true;
        const double regret = p.lo < 0.0 || mu <= p.lo ? 0.0 : std::max(0.0, us - p.lo);
        if (p.mu >= 0.0) { llama_dsplit_plan_book_fork(regret, us <= p.lo + sd); }
        const std::string d = format("%s pass of %lld tokens at %lldk cells: predicted %.2f +- %.2f s, took %.2f (fill wall %.2f s out), nis %.2f, regret %.2f s; model %s",
                p.xm == 1 ? "split + experts (fraction)" : p.xm == 2 ? "split + experts (whole layers)" : "split", (long long) p.T, (long long) (p.pos0 / 1024), mu / 1e6, sd / 1e6, us / 1e6, p.fill_wall_ms / 1e3, nis, regret / 1e6, rls_str(R).c_str());
        LLAMA_LOG_WARN("split planner: %s\n", d.c_str());
        llama_moe_stats_log_fork("DON", d.c_str());
        return us;
    }
    const int k = (int) ((p.pos0 + p.T / 2) / DSF_CELLS);
    dsf_pt & d = (p.choice == 1 ? g_dsf_split : g_dsf_one)[k];
    dsf_upd(d, us / (double) p.T, (double) p.T);
    dsf_mark(std::string(p.choice == 1 ? "dsf.split.k" : "dsf.one.k") + std::to_string(k), d);
    if (p.choice == 1 && !g_dsf_ban) {   // measured fallback (see g_dsf_ban): this split pass against what one card's curve says at its context
        const dsf_fit f1 = dsf_fit_pass(g_dsf_one);
        const double one_us = f1.ok ? f1.pass((double) p.T, (double) p.pos0 + 0.5 * (double) p.T) : 0.0;
        if (one_us > 0.0 && us > one_us) {
            g_dsf_ban = true;
            LLAMA_LOG_WARN("split factors: the split pass of %lld tokens at %lldk cells took %.0f ms, one card's curve says %.0f ms: one card for the rest of this request\n",
                    (long long) p.T, (long long) (p.pos0 / 1024), us / 1e3, one_us / 1e3);
        }
    }
    return us;
}
void llama_moe_span_fork(const char * what, double t0, double t1, uint64_t bytes, const char * where);   // llama-moestate-fork.cpp: one line of stats.log for one big operation
double llama_moe_span_now_fork();   // seconds since the start of the process, the time base of the spans
void llama_dsplit_note_fill_fork(double ms, double pin_ms) {
    { const double t1 = llama_moe_span_now_fork(); llama_moe_span_fork("dense-split copy fill (dense weights of the other card into the expert pool)", t1 - ms / 1e3, t1, 0, ""); }   // llama_context::moe_mirror_fill: the copies of this prompt were filled (part of the split pass decided last)
    std::lock_guard<llama_checked_mutex> dl(g_dsf_mu);
    dsf_load();
    // one place, one definition each: ms is moe_mirror_fill's whole wall, pin_ms its staging-block pins (once per process). The split pass is timed without
    // the wall; the fill's cost (old: dsf.fill, learned: g_rls_fill) is the wall less the pins, against the planner's estimate at the decision.
    const double copy_ms = std::max(0.0, ms - pin_ms);
    g_dsf_ps.fill_ms += copy_ms;
    g_dsf_ps.fill_wall_ms += ms;
    g_dsf_call_fill_ms += ms;
    dsf_upd(g_dsf_fill, copy_ms);   // in memory only: before the first fill of a run the planner's estimate (copy bytes / link rate) stands
    const double est = g_dsf_ps.fill_est_us > 0.0 ? g_dsf_ps.fill_est_us : g_mirror_fill_us.load();
    if (dsplit_split_model_on() && est > 0.0) {
        if (g_rls_fill.k == 0) { const double one = 1.0; rls_init(g_rls_fill, 1, &one, nullptr); }
        double v = 0.0;
        const double mu = rls_pred(g_rls_fill, &est, &v);
        const double nis = rls_update(g_rls_fill, &est, copy_ms * 1e3);
        g_rls_dirty = true;
        LLAMA_LOG_WARN("split planner: copy fill predicted %.2f +- %.2f s, took %.2f s (%.2f s of pins left out), nis %.2f; model %s\n", mu / 1e6, std::sqrt(v) / 1e6,
                copy_ms / 1e3, pin_ms / 1e3, nis, rls_str(g_rls_fill).c_str());
    }
}

// A prompt pass that ran on one card, for /moe/stats and run.py's pass table (the split balance only reports split passes). The scheduler stamps every pass of
// the card (compute, upload wait, link), so the same columns exist; nothing is balanced or learned from it. The pass is the card's alone: no wait for other cards.
static void dsplit_one_report(const dsf_pass & p) {
    if (!p.xdev || p.T < 2) { return; }
    dsplit_card_stat st[16]; long gen = 0;
    const int nst = ggml_backend_sched_card_stats(st, 16, &gen);
    const dsplit_card_stat * c = nullptr;
    for (int j = 0; j < nst; ++j) { if (st[j].backend && ggml_backend_get_device(st[j].backend) == p.xdev) { c = &st[j]; } }
    if (!c || c->dense_us + c->moe_us <= 0 || c->last_us <= c->first_us) { return; }
    std::lock_guard<llama_checked_mutex> pk(g_plan_mu);
    static long seen = -1;
    if (gen == seen) { return; }   // the same stamps as the last report: this pass was not measured
    seen = gen;
    // where a card's time goes (the x16 card shall not wait on the x4, the x4 shall not slack off, is the link or the compute the limit): kernels, waiting for its uploads,
    // waiting for the other card's result, nothing queued; link: the upload stream's busy time, it overlaps the compute
    if (llama_moe_get_opt("log") || getenv("GGML_PF_STATS")) {
        std::string line;
        int64_t t0 = 0, t1 = 0;
        for (int j = 0; j < nst; ++j) { if (st[j].backend && st[j].last_us > st[j].first_us) { t0 = t0 ? std::min(t0, st[j].first_us) : st[j].first_us; t1 = std::max(t1, st[j].last_us); } }
        for (int j = 0; j < nst; ++j) {
            if (!st[j].backend || st[j].last_us <= st[j].first_us) { continue; }
            const dsplit_card_stat & q = st[j];
            line += format(" | %s dense %.0f moe %.0f up-wait %.0f other-card %.0f idle %.0f link %.0f, span %.0f", ggml_backend_dev_name(ggml_backend_get_device(q.backend)), q.dense_us / 1e3, q.moe_us / 1e3,
                    q.up_wait_us / 1e3, q.xwait_us / 1e3, q.host_us / 1e3, q.link_us / 1e3, (q.last_us - q.first_us) / 1e3);
        }
        LLAMA_LOG_WARN("pass cards: %lld tokens in %.0f ms%s\n", (long long) p.T, (t1 - t0) / 1e3, line.c_str());
    }
    dsplit_bal B;
    const std::vector<ggml_backend_dev_t> dev = { p.xdev };
    B.dev = dev; B.s = { 1.0 }; B.f = { 1.0 }; B.s_run = B.s; B.f_run = B.f;
    B.hop = { 0.0 }; B.k = { 0.0 }; B.wd = { c->wait_dense_us / 1e3 }; B.wm = { c->wait_moe_us / 1e3 }; B.wx = { c->max_wait_us / 1e3 };
    B.d = { c->dense_us / 1e3 }; B.m = { c->moe_us / 1e3 };
    B.c = { (double) c->dense_us / (double) p.T };
    B.tok = { p.T };
    B.span = (double) (c->last_us - c->first_us) / 1e3;
    B.v = B.span * 1e3 / (double) p.T;
    B.uw = { c->up_wait_us / 1e3 }; B.xw = { 0.0 }; B.ln = { c->link_us / 1e3 };
    B.st = { std::max(0.0, B.span - (c->dense_us + c->moe_us + c->up_wait_us) / 1e3) };   // nothing queued: the rest of the pass
    uint64_t hb = 0, ib = 0, ob = 0;
    const uint64_t ub = ggml_backend_sched_upload_bytes_fork(p.xdev);
    ggml_backend_sched_link_bytes_fork(p.xdev, &hb, &ib, &ob);
    B.gb_up = { ub / 1e9 }; B.gb_host = { hb / 1e9 }; B.gb_in = { ib / 1e9 }; B.gb_out = { ob / 1e9 };
    const double gbs = dsplit_link_once(p.xdev);
    B.up = { gbs > 0.0 ? (double) ub / (gbs * 1e6) : 0.0 };
    B.cap = g_card_lim.load(); B.plim = g_pass_lim.load();
    B.phase = 4; B.n = g_one_bal.n + 1; B.last = "one card";
    g_one_bal = B;
    g_one_t_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// The share of the last stamped pass's span the cards spent in kernels (every card's dense + expert kernel time over the span from its first stamp to its
// last; at most 1) and that pass's generation; 0 when no pass was stamped. The time of a pass that waits for its reads is not compute (llama-moecache-fork.cpp
// reads a stream call's compute per token from it: Kimi K3.1's SSD-bound pass of 81 s gave 61 ms a token as compute, the kernels took about 1.6 s of it)
double llama_dsplit_kernel_share_fork(long * gen) {
    dsplit_card_stat st[16]; long g = 0;
    const int nst = ggml_backend_sched_card_stats(st, 16, &g);
    if (gen) { *gen = g; }
    int64_t k = 0, t0 = 0, t1 = 0;
    for (int j = 0; j < nst; ++j) {
        if (!st[j].backend || st[j].last_us <= st[j].first_us) { continue; }
        k += st[j].dense_us + st[j].moe_us;
        t0 = t0 ? std::min(t0, st[j].first_us) : st[j].first_us;
        t1 = std::max(t1, st[j].last_us);
    }
    return t1 > t0 && k > 0 ? std::min(1.0, (double) k / (double) (t1 - t0)) : 0.0;
}

// How long the cards stood without a kernel in the pass that just ended after wall_us (ppx_card_wait_us), together: they worked side by side; < 0: this pass has no stamps of its own
static double dsplit_card_wait_us(double wall_us, bool together, std::vector<dsplit_card_stat> & ran) {
    dsplit_card_stat st[16]; long g = 0;
    const int nst = ggml_backend_sched_card_stats(st, 16, &g);
    static long seen = -1;
    if (g == seen) { return -1.0; }
    seen = g;
    double k[16]; int n = 0;
    for (int j = 0; j < nst; ++j) { if (st[j].backend && st[j].last_us > st[j].first_us) { k[n++] = (double) (st[j].dense_us + st[j].moe_us); ran.push_back(st[j]); } }
    return n > 0 ? ppx_card_wait_us(wall_us, k, n, together) : -1.0;
}
// The pass that ran goes into the book under the way it ran, and the log says what it was priced at, what the calculation alone said and what it took. The rest is what the
// calculation does not know yet
static void dsplit_book_pass(const dsf_pass & p, double us) {
    const int w = ppw_ran(p.choice == 1, p.xm != 0, p.xm == 2);
    ppw_pass q;
    q.c0 = (double) p.pos0; q.n = (uint32_t) p.T; q.end = p.end; q.us = us; q.up_us = p.up_us; std::vector<dsplit_card_stat> ran;
    q.wait_us = dsplit_card_wait_us(us, p.choice == 1, ran);
    int before = 0;
    std::string parts;
    { std::lock_guard<llama_checked_mutex> pk(g_plan_mu); before = g_pass_book.count(w); g_pass_book.add((ppw_way) w, q);
      std::vector<ppx_att_kind> llama_moe_cache_pass_att_get_fork(); double llama_moe_cache_pass_ram_us_fork();   // llama-moecache-fork.cpp (no header edit)
      dsplit_calc calc;
      if (!ran.empty() && dsplit_calc_now(llama_moe_cache_pass_att_get_fork(), llama_moe_cache_pass_ram_us_fork(), calc)) {   // what each card did beside what the calculation gives it with the shares that ran
          const dsxn_in in = calc.at(q);
          std::vector<double> sh, fx, own;
          if (p.choice == 1) {
              sh.assign(g_cards.size(), 0.0);
              for (size_t i = 0; i < g_cards.size(); ++i) { for (size_t j = 0; j < g_rng_dev.size() && j < g_rng_tok.size(); ++j) { if (g_rng_dev[j] == g_cards[i]) { sh[i] = (double) g_rng_tok[j] / (double) p.T; } } }
              if (w != PPW_DENSE) { fx = p.fx; fx.resize(g_cards.size(), 0.0); fx[in.x] = std::max(0.0, 1.0 - std::accumulate(p.fx.begin(), p.fx.end(), 0.0)); }
              (void) calc(q, &own);
          }
          const std::vector<dsxn_part> c = dsxn_parts(in, sh, fx);
          for (size_t i = 0; i < c.size(); ++i) {
              for (const auto & r : ran) {
                  if (ggml_backend_get_device(r.backend) != g_cards[i]) { continue; }
                  parts += format("%s %s", parts.empty() ? "" : ";", ggml_backend_dev_name(g_cards[i]));
                  if (!sh.empty()) { parts += format(" %.0f%% of the tokens (its own pick %.0f%%), %.0f%% of the experts", 100.0 * sh[i], i < own.size() ? 100.0 * own[i] : 0.0, 100.0 * c[i].fx); }
                  parts += format(" dense %.0f / %.0f, experts %.0f / %.0f, upload %.0f, speed %.2f", c[i].dense / 1e3, (double) r.dense_us / 1e3, c[i].experts / 1e3, (double) r.moe_us / 1e3, c[i].up / 1e3, in.rel[i]);
              }
          }
          if (!sh.empty()) { parts += format("; the pass with these shares %.0f", (calc.fixed + dsxn_cut_us(in, sh, fx)) / 1e3); }
          parts += format("; every pass %.0f, waited %.0f of %.0f", calc.fixed / 1e3, q.wait_us / 1e3, us / 1e3);
          static const bool record = llama_moe_get_opt("token-debug") != nullptr;   // everything the calculation reads, to run it again without the cards
          if (record) {
              passcalc_ran r;
              r.p = calc.in(q); r.way = w; r.us = us; r.wait_us = q.wait_us; r.up_us = q.up_us; r.calc_us = p.bare[w];
              for (size_t i = 0; i < c.size(); ++i) {
                  dsplit_card_stat z {};
                  for (const auto & x : ran) { if (ggml_backend_get_device(x.backend) == g_cards[i]) { z = x; } }
                  r.cards.push_back({ i < sh.size() ? sh[i] : 0.0, c[i].fx, (double) z.dense_us, (double) z.moe_us, (double) z.up_wait_us, (double) z.xwait_us, (double) z.host_us, (double) z.link_us, (double) (z.last_us - z.first_us) });
              }
              LLAMA_LOG_WARN("PASSIN %s\n", passcalc_save(r).c_str());
          }
      } }
    std::string all;
    for (int o = 0; o < PPW_WAYS; ++o) { if (p.t[o] > 0.0) { all += format("%s %s %.2f (%.2f)", all.empty() ? "" : ",", ppw_name(o), p.t[o] / 1e6, p.bare[o] / 1e6); } }
    LLAMA_LOG_WARN("PASSPRICE %s: %lld tokens at %lld of %.0f cells took %.3f s, priced %.3f (%d passes ran this way before), calculated %.3f, rest %+.3f; waited %.3f, upload alone %.3f; every way priced (calculated):%s; fitted %.3f\n",
            ppw_name(w), (long long) p.T, (long long) p.pos0, p.end, us / 1e6, p.t[w] / 1e6, before, p.bare[w] / 1e6, (us - p.bare[w]) / 1e6, q.wait_us / 1e6, q.up_us / 1e6, all.c_str(), p.fit / 1e6);
    if (!parts.empty()) { LLAMA_LOG_WARN("PASSPARTS %s, %lld tokens at %lld, ms calculated / ran:%s\n", ppw_name(w), (long long) p.T, (long long) p.pos0, parts.c_str()); }
    if (!(p.t[w] > 0.0) && !all.empty()) { dsplit_inv("way-not-priced", format("a pass of %lld tokens at %lld cells ran as %s, which had no price; priced:%s", (long long) p.T, (long long) p.pos0, ppw_name(w), all.c_str())); }
    // INV same-mistake: the pick took longer than another way was priced, and so did the pick before it with the same way and length. The first one taught the book, so the second
    // says that a correction does not carry over: a term of the calculation (attention by position, uploads) is wrong
    static int bad_way = -1; static int64_t bad_n = 0;
    int o = -1;
    for (int k = 0; k < PPW_WAYS; ++k) { if (k != w && p.t[k] > 0.0 && p.t[w] > 0.0 && p.t[w] <= p.t[k] && us > p.t[k] && (o < 0 || p.t[k] < p.t[o])) { o = k; } }
    if (o >= 0 && bad_way == w && bad_n == p.T) { dsplit_inv("same-mistake", format("%s took %.2f s for %lld tokens at %lld cells, priced %.2f; %s was priced %.2f, the second time in a row", ppw_name(w), us / 1e6, (long long) p.T, (long long) p.pos0, p.t[w] / 1e6, ppw_name(o), p.t[o] / 1e6)); }
    bad_way = o >= 0 ? w : -1; bad_n = p.T;
}

// Every card's parts of the last stamped pass in ms (scheduler stamps: dense and expert kernels, waits for uploads and for the other card, idle, link busy, span),
// for the planner's trace (PPPARTS, llama-moestate-fork.cpp). "" when no pass was stamped since the last call. Reads nothing destructively.
std::string llama_dsplit_card_parts_fork() {
    dsplit_card_stat st[16]; long g = 0;
    const int nst = ggml_backend_sched_card_stats(st, 16, &g);
    static long seen = -1;
    if (g == seen) { return ""; }
    seen = g;
    std::string s;
    for (int j = 0; j < nst; ++j) {
        const dsplit_card_stat & q = st[j];
        if (!q.backend || q.last_us <= q.first_us) { continue; }
        s += format(" %s: dense %.2f moe %.2f upwait %.2f xwait %.2f idle %.2f link %.2f span %.2f;", ggml_backend_dev_name(ggml_backend_get_device(q.backend)),
                q.dense_us / 1e3, q.moe_us / 1e3, q.up_wait_us / 1e3, q.xwait_us / 1e3, q.host_us / 1e3, q.link_us / 1e3, (q.last_us - q.first_us) / 1e3);
    }
    return s;
}

// the context of the pass being decided, set by it before every decision (llama_context::process_ubatch): what llama_dsplit_ctx_refusal_fork needs of it
static std::atomic<uint32_t> g_ctx_rs_seq{0};
static std::atomic<size_t>   g_ctx_loras{0};
bool llama_kv_parts_on_fork();   // llama-kv-cache.cpp
static const char * dsplit_ctx_refusal_now() {
    return llama_dsplit_ctx_refusal_fork(g_ctx_rs_seq.load(std::memory_order_relaxed), g_ctx_loras.load(std::memory_order_relaxed), llama_kv_parts_on_fork());
}
static std::atomic<int> g_ds_rot{-1};
// The ways a prompt pass can run now, bit w: ppw_way w. Facts only: a fixed option, a check's turn, this context's graph, experts that all lie where their layer runs. The planner that
// cuts the prompt asked none of them and planned passes for a cut that never ran
static unsigned dsplit_ways_now() {
    const unsigned one = 1u << PPW_ONE, dense = 1u << PPW_DENSE;
    if (g_cards.size() < 2 || !dsplit_opt_on() || dsplit_opt_one() || dsplit_ctx_refusal_now()) { return one; }
    const unsigned cut = llama_dsplit_experts_mode_set_fork() == 0 ? dense : dense | 1u << PPW_SHARED | (moe_no_staging() ? 0u : 1u << PPW_LAYERS);
    switch (g_ds_rot.load(std::memory_order_relaxed)) {
        case 0: return one;
        case 1: return cut;
        case 2: return dense;
        case 3: return 1u << PPW_SHARED;
        default: break;
    }
    if (llama_moe_cache_home_holds_all_fork()) { return one; }
    return dsplit_opt_auto() ? one | cut : cut;
}
void llama_dsplit_ctx_set_fork(uint32_t n_rs_seq, size_t n_loras) { g_ctx_rs_seq.store(n_rs_seq, std::memory_order_relaxed); g_ctx_loras.store(n_loras, std::memory_order_relaxed); }
void llama_dsplit_rot_set_fork(int choice) { g_ds_rot.store(choice, std::memory_order_relaxed); }

bool llama_dsplit_decide_fork(const llama_model & model, int64_t n_tokens) {
    const int64_t t_lk0 = ggml_time_us();
    std::lock_guard<std::mutex> lk(g_mu);
    const int64_t t_lk1 = ggml_time_us();
    if (n_tokens >= 64) {   // the load-time timing's lines, once (they were written while the parameter fit muted the log)
        std::lock_guard<llama_checked_mutex> pk(g_plan_mu);
        {   // fork: q35 one card, first request: 0.86 s between the pass plan and this function's first line (b17509: 17 ms); which lock waited
            static bool said = false;
            const int64_t t_lk2 = ggml_time_us();
            if (!said && t_lk2 - t_lk0 > 50000) { said = true; LLAMA_LOG_WARN("split planner: the first decision waited %.0f ms for the plan lock and %.0f ms for the bench lock\n", (t_lk1 - t_lk0) / 1e3, (t_lk2 - t_lk1) / 1e3); }
        }
        if (!g_bench_logged && !g_bench_log.empty()) { g_bench_logged = true; LLAMA_LOG_WARN("%s", g_bench_log.c_str()); }
    }
    {   // the look at the cards (sysfs reads, a device query) is 67 to 80 us: a decode token takes it at most once a second, a prompt pass always
        // (LLAMA_STEP_TIME "split decide", Qwen3.8). A link that retrains during an answer is seen within that second.
        static int64_t t_hw = 0;
        const int64_t t_now = ggml_time_us();
        if (dsplit_hw_due(n_tokens, t_now, t_hw)) { t_hw = t_now; dsplit_hw_check(model); }
    }
    auto it = g_sets.find(&model);
    {
        static bool verified = false;
        if (!verified && n_tokens >= 64 && it != g_sets.end() && getenv("LLAMA_DS_VERIFY")) { verified = true; dsplit_verify(it->second); }
    }
    if (g_dev_all.empty() && model.dev_offload < model.devices.size()) {
        for (const auto & d : model.devices) {
            if (!dsplit_card(model, d.dev)) { continue; }
            const std::string nm = ggml_backend_dev_name(d.dev);
            g_dev_all += (g_dev_all.empty() ? "" : "+") + nm;
            if (d.dev != model.devices[model.dev_offload].dev) { g_dev_rest += (g_dev_rest.empty() ? "" : "+") + nm; }
        }
        g_dev_off = ggml_backend_dev_name(model.devices[model.dev_offload].dev);
    }
    int choice = -1;
    const char * why = "";
    if (it != g_sets.end()) { dsplit_cards_update(model, it->second); }   // the cards that can take a range now (copies with memory)
    // two or more cards that can take a range, every card's copies placed or left out (mirror-pool places them at the first decode)
    const bool managed = it != g_sets.end() && dsplit_n_gpus(model) >= 2 && !it->second.mirror.empty() && dsplit_copies_ready(it->second) && g_cards.size() >= 2;
    if (managed && n_tokens >= 64) {
        std::lock_guard<llama_checked_mutex> pk(g_plan_mu);
        dsplit_link_model(model, n_tokens);   // the balance's hand-off and KV numbers, in auto and forced mode alike
    }
    if (managed && n_tokens >= DSF_LEAST_SPLIT_T) {
        {   // the state file's section and hardware key for the split factors, also in forced runs (they teach the factors too)
            std::lock_guard<llama_checked_mutex> pk(g_plan_mu);
            dsplit_calib_load(model);
        }
        if (const int r = g_ds_rot.load(std::memory_order_relaxed); r >= 0 &&
                   !llama_dsplit_ctx_refusal_fork(g_ctx_rs_seq.load(std::memory_order_relaxed), g_ctx_loras.load(std::memory_order_relaxed), llama_kv_parts_on_fork())) {
            choice = r > 0;   // --moe ds-check=2 or 3: this call's option in turn
            if (g_searching || r > 1) {   // the call's plan, for the experts' shares: the ratio is found on the passes a request runs. The learned plan sets its models up: without it the times of
                // these passes went into models with no coefficients and were gone at the first request, which then planned from an estimate
                if (dsplit_split_model_on()) { (void) dsf_plan(model, n_tokens, g_plan_why); } else { (void) dsf_decide(model, n_tokens); }
            }
            if (r > 1) {   // where the experts run is forced too: 2 all on the expert card, 3 the plan's shares
                const llama_dsplit_plan_fork plan = llama_dsplit_plan_get_fork(model, n_tokens);
                std::lock_guard<llama_checked_mutex> dl(g_dsf_mu);
                g_dsf_fx = r == 3 ? plan.fx : std::vector<double>();
                g_dsf_xl_K.store(0);
            }
            why = g_searching ? "the card ratio's search before the first request" : r == 0 ? "ds-check rotation: one card" : r == 1 ? "ds-check rotation: split" :
                  r == 2 ? "ds-check rotation: split, experts on one card" : "ds-check rotation: split, experts on all cards";
            // as the planner's split takes a call: layer parallel off, or every layer's experts run on its home card and the dense split alone is timed as something the planner never runs
            // (DeepSeek V4, ERNIE 5.5: both cards computed experts in it). A call the split may not take (the prompt chain): one card, and the line says so
            if (choice == 1 && !llama_moe_cache_pp_yield_fork(why) && !g_searching) { choice = 0; why = "ds-check rotation: the call's path keeps the pass, no split"; }
        } else if (dsplit_opt_one()) {
            choice = 0;   // forced to one card (tests)
            why = "forced: dense-split=one";
        } else if (!dsplit_opt_auto() && llama_force_window_now_fork()) {
            choice = 1;   // forced on (the graph builder still applies dense-split-min); outside --moe force-from/force-len the planner decides
            why = "forced: dense-split=1";
            // forcing the dense split fixes only the dense work: which experts go with it (alone / a fraction / whole layers) is still the planner's pick
            // (every "auto" cell of the split A/B forced dense-split=1, dsf_plan never ran and the modes never engaged: auto equal to off)
            if (dsplit_split_model_on() && llama_dsplit_experts_mode_fork() == -1) { (void) dsf_plan(model, n_tokens, g_plan_why); g_plan_why = "forced: dense-split=1 (the planner's pick ignored, its split mode kept); " + g_plan_why; why = g_plan_why.c_str(); }
        } else if (const char * w = llama_dsplit_ctx_refusal_fork(g_ctx_rs_seq.load(std::memory_order_relaxed), g_ctx_loras.load(std::memory_order_relaxed), llama_kv_parts_on_fork())) {
            choice = 0;   // this context's graph takes no ranges: no split to weigh, no fill, no call taken from its one-card path
            why = w;
        } else if (llama_moe_cache_shared_stream_call_fork()) {   // the call left the prompt chain for this split: on one card its stream would be the slowest of the three
            (void) dsf_plan(model, n_tokens, g_plan_why);   // teaches and prices as on every call
            const llama_dsplit_plan_fork plan = llama_dsplit_plan_get_fork(model, n_tokens);
            { std::lock_guard<llama_checked_mutex> dl(g_dsf_mu); g_dsf_fx = plan.fx; g_dsf_xl_K.store(0); }
            choice = llama_moe_cache_pp_yield_fork("the experts load over every card's link at once") ? 1 : 0;
            why = "the experts load over every card's link at once: faster than the prompt chain";
        } else if (dsplit_split_model_on() && (choice = dsf_plan(model, n_tokens, g_plan_why)) >= 0) {
            // the learned plan (one predictor per path, one pick): the only preference; what follows are facts (a path the user forced, the graph did not fit)
            (void) llama_dsplit_plan_get_fork(model, n_tokens);   // the balance's shares (not a decision input)
            why = g_plan_why.c_str();
            if (choice == 1 && llama_moe_cache_home_holds_all_fork()) {   // its token ranges would copy every layer's experts to the other card
                choice = 0;
                why = "every card holds every expert of its own layers: each layer runs where it sits, as the layer split does";
            }
            if (choice == 1 && llama_moe_cache_pp_chain_takes_fork(n_tokens) && !llama_moe_cache_pp_yield_fork(why)) {
                choice = 0;
                why = "the call's path keeps the pass (set by --moe pp-path / pp-k, or --moe staging=0 and a call that does not stream into the cache's blocks)";
            }
            // logged once per pass (decode re-decides a pass after an out-of-memory retry with the same draws: the same pick)
            static int64_t logged_pos0 = -2; static int logged_choice = -1;
            if (g_dsf_seen_pos0 != logged_pos0 || choice != logged_choice) {
                logged_pos0 = g_dsf_seen_pos0; logged_choice = choice;
                LLAMA_LOG_WARN("DECISION split_plan: split planner: %s\n", g_plan_why.c_str());
                llama_moe_stats_log_fork("PLN", g_plan_why.c_str());
            }
        } else {
            choice = -1;   // the old rules (--moe split-model=0; dsf_plan answers -1 only when it sees fewer than two cards or no pass position)
            const int b = dsplit_bucket_of(n_tokens);
            dsplit_bucket & B = g_buckets[b];
            // the split planner first (see above): sure when it puts the two more than 15% apart; then nothing is tried against it
            llama_dsplit_plan_fork plan = llama_dsplit_plan_get_fork(model, n_tokens);
            dsplit_bucket_load(b);   // what an earlier run measured on these cards in this size bucket
            dsplit_bucket_load_all();   // and in every other size, for the nearest-size fallback below
            // one card measured at this size: the split is weighed against that, not against the model's one-card time (Qwen3.8-Flash-Next 3k:
            // the model said 3346 / 3369 ms, the pass just measured took 2457 / 2573 ms; the inflated one-card time made a slower split look 11-19% ahead)
            // The split's estimate is scaled by the same correction (measured over modelled one-card time): the model is trusted for the ratio of the two, not
            // their size. Replacing the one-card time alone compared a measured time against a modelled one that is off the same way (GLM 3.0 60k, 10368 tokens:
            // model one card 24022 / split 19790 ms, one card measured 18100 ms: split "slower", one card chosen; the split measured 677 against 570 prompt t/s).
            if (plan.valid && B.n[0] > 0) {
                const double t_one = B.us_tok[0] * (double) n_tokens / 1e3;
                if (plan.t_one_ms > 0.0) { plan.t_split_ms *= t_one / plan.t_one_ms; }
                plan.t_one_ms = t_one;
            }
            // suspect: 15 % between two prices counts as sure; chosen. Only the old plan reads it (--moe split-model=0), it goes with it.
            const bool plan_sure = plan.valid && std::fabs(plan.t_split_ms - plan.t_one_ms) >= 0.15 * plan.t_one_ms;
            // No trials by default: a pass is never run in the configuration the model expects to be slower just to find out. The planner decides; the split must be
            // predicted clearly ahead (8%) to be used, a close call stays on one card. --moe split-explore=1 brings the old trial-and-error back (the other
            // configuration once per size bucket, the slower one again every 16th pass).
            const bool explore = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("split-explore"); return e && atoi(e) != 0; });
            if (B.n[0] > 0 && B.n[1] > 0) {
                // the split must win by split_min_gain on the passes measured, a tie or a close call stays on one card (never on while slower); the
                // copy fill this request still owes goes on the split's side (the per-token samples exclude it, see dsplit_update)
                const double fill_ms = [] { std::lock_guard<llama_checked_mutex> dl(g_dsf_mu); dsf_load(); return dsf_fill_owed_us() / 1e3; }();
                const double nt = (double) n_tokens;
                const int best = B.us_tok[1] * nt / 1e3 + fill_ms <= (1.0 - llama_moe_live_get("split_min_gain")) * B.us_tok[0] * nt / 1e3 ? 1 : 0;
                choice = (explore && B.passes % 16 == 15) ? 1 - best : best;
                why = choice == best ? "measured: faster at this size" : "measured: the slower one again (every 16th pass of a size)";
            } else if (plan_sure) {
                choice = plan.split ? 1 : 0;
                why = "planner: more than 15% apart";
            } else if (explore && (B.n[0] > 0 || B.n[1] > 0)) {
                choice = B.n[0] > 0 ? 1 : 0;
                why = "measuring: the other one once";
            } else if (plan.valid) {
                choice = (plan.t_split_ms <= (1.0 - llama_moe_live_get("split_min_gain")) * plan.t_one_ms) ? 1 : 0;   // live: POST /moe/params
                why = choice ? "planner: split predicted clearly ahead (split_min_gain)" : "planner: close call, one card (no trial)";
            } else {
                int found = -1, dist = 1 << 20;
                for (const auto & kv : g_buckets) {
                    if (kv.second.n[0] > 0 && kv.second.n[1] > 0 && std::abs(kv.first - b) < dist) {
                        dist = std::abs(kv.first - b);
                        found = kv.second.us_tok[1] < kv.second.us_tok[0] ? 1 : 0;
                    }
                }
                choice = found >= 0 ? found : 0;   // nothing measured and no plan yet: one card first (it measures the compute the planner needs)
                why = found >= 0 ? "measured: the nearest size" : "no plan or measurement yet: one card first";
            }
            // the factors learned from earlier requests decide where this size bucket lacks a measured pair (see dsf). A measured pair is what the factors
            // are calibrated from, so a curve never overrules it (rampool7 warm: the bucket said split 828 against one card 581 t/s, the factors with an
            // inflated fill picked one card, 1.45x slower). dsf_decide still runs for its request bookkeeping (g_dsf_ban, g_dsf_seen_pos0) and its log.
            {
                const int fc = dsf_decide(model, n_tokens);
                if (fc >= 0 && !(B.n[0] > 0 && B.n[1] > 0)) {
                    choice = fc;
                    why = fc ? "factors: the split is faster at this context over the tokens left" : "factors: one card is faster at this context over the tokens left";
                }
            }
            // The call's one-card path (decode chain, prompt chain, a prediction: llama_moe_cache_pp_decide_fork) against the split, both whole passes.
            // Until now any such path took the pass from the split, whatever either was expected to take: Qwen3.8-Flash-Next 15.5k, the planner had the split 2.4x
            // ahead (one card 7752 ms, split 3251) and a first try of a prediction took the pass (1537 prompt t/s; the split ran at 1873-2008 on b14244), logged as
            // "measured: one card at this size" with nothing measured. Now: the path measured at this size where it ran, else the planner's one-card time less what
            // the path is calculated to save over the stream (uploads: the compute is the same on one card); the split measured at this size, else planned. A split
            // ahead by split_min_gain takes the pass (the stream runs under it); a split measured slower than a one-card path at this size never does.
            if (choice == 1 && llama_moe_cache_pp_chain_takes_fork(n_tokens)) {
                static char wb[320];
                const double t_path = llama_moe_cache_pp_path_us_fork(n_tokens) / 1e3;   // ms, 0 = this path never ran at this size
                const double save   = llama_moe_cache_pp_saving_us_fork() / 1e3;
                const double t_one  = t_path > 0.0 ? t_path : (plan.valid ? std::max(0.0, plan.t_one_ms - save) : 0.0);
                const double t_sp   = B.n[1] > 0 ? B.us_tok[1] * (double) n_tokens / 1e3 : (plan.valid ? plan.t_split_ms : 0.0);
                const bool by_factors = strncmp(why, "factors", 7) == 0;   // the factors chose the split over the tokens left: no times here
                const char * src = t_path > 0.0 ? "measured" : "planned one card less the path's saving";
                if (llama_moe_cache_pp_no_dense_fork()) {
                    choice = 0;
                    why = "measured: a one-card path was faster than the split at this size";
                } else if (t_sp > 0.0 && t_one > 0.0 ? t_sp < (1.0 - llama_moe_live_get("split_min_gain")) * t_one : by_factors && t_path <= 0.0) {
                    snprintf(wb, sizeof wb, "the split %.0f ms against the call's one-card path %.0f ms (%s, saving %.0f ms): the split takes the pass", t_sp, t_one, src, save);
                    if (llama_moe_cache_pp_yield_fork(wb)) {
                        why = wb;
                    } else {
                        choice = 0;
                        why = "the call's path keeps the pass (set by --moe pp-path / pp-k, or --moe staging=0 and a call that does not stream into the cache's blocks)";
                    }
                } else {
                    snprintf(wb, sizeof wb, "the call's one-card path %.0f ms (%s, saving %.0f ms) against the split %.0f ms: one card", t_one, src, save, t_sp);
                    choice = 0;
                    why = wb;
                }
            }
            B.passes++;
        }
    }
    // (Earlier a size needed a measured one-card pass before the split was tried: "never split on a prediction alone", after the model was 2.2 s per
    // pass off on Qwen Next. User: the first pass takes the calculated split. The prediction is now the compute calculated from the probe until a pass
    // is timed, and once one card is measured the split's estimate is scaled by the same correction (the ratio is trusted, not the size), so a first pass
    // the model misjudges is corrected by the measured passes after it.)
    if (choice == 1 && n_tokens >= g_veto_tokens) {
        choice = 0;   // the split graph of this size did not fit behind the mirror copies once: one card
        why    = "one card: the split pass did not fit behind the copies";
    }
    g_cur = choice;
    g_ngpus = dsplit_n_gpus(model);
    double up_share = 1.0;   // the largest card's share of the pass's expert uploads
    std::vector<double> ran_fx;   // the helpers' shares of the experts
    int xp = 0;   // the split mode for this pass (dsf_plan): its expert shares go to every bucket of these cards before the pass is built
    if (choice == 1 && llama_dsplit_experts_mode_fork() == -1 && !llama_moe_get_opt("split-experts-share") && !llama_moe_get_opt("split-experts-layers") && dsplit_split_model_on()) {
        std::vector<double> fx;
        { std::lock_guard<llama_checked_mutex> dl(g_dsf_mu); fx = g_dsf_fx; }
        const int K = g_dsf_xl_K.load();
        std::lock_guard<llama_checked_mutex> pk(g_plan_mu);
        const size_t n = g_cards.size();
        std::vector<double> fh(n >= 1 ? n - 1 : 0, 0.0);
        if (fx.size() == n) { for (size_t i = 0; i + 1 < n; ++i) { fh[i] = fx[i]; if (fx[i] > 0.0) { xp = 1; } } }
        // The plan's shares are an estimate (Flash-Next: 52:48 took the cards 1567 and 1245 ms). A measured pass gives the shares with the earliest end, compute and
        // uploads of each card weighed. --moe experts-live=0: the plan's shares stay
        const bool live = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("experts-live"); return !e || atoi(e) != 0; });
        if (const auto it = g_bal.find(g_bal_last); xp == 1 && live && it != g_bal.end() && it->second.dev == g_cards && it->second.uw.size() == n) {
            const dsplit_bal & B = it->second;
            std::vector<double> up_all(n, 0.0);   // ms: every expert the card does not hold, over its own link (the plan's bytes and rates)
            for (size_t i = 0; i < n && g_sched_in.B.size() == n && g_sched_in.held.size() == n; ++i) {
                for (int il = 0; il < g_sched_in.L; ++il) { up_all[i] += g_sched_in.E[il] * (1.0 - g_sched_in.held[i][il]) / (g_sched_in.B[i] * 1e6); }
            }
            // the measured pass's times are taken to this pass's tokens: its uploads do not grow with them, the compute does
            int64_t T_b = 0;
            for (int64_t k : B.tok) { T_b += k; }
            const double grow = T_b > 0 ? (double) n_tokens / (double) T_b : 1.0;
            std::vector<double> m = B.m;
            for (double & v : m) { v *= grow; }
            const std::vector<double> t = dsb_expert_shares_after_pass(B.f_run, m, up_all, B.d.empty() ? 0.0 : grow * *std::max_element(B.d.begin(), B.d.end()));
            if (t.size() == n) { for (size_t i = 0; i + 1 < n; ++i) { fh[i] = t[i]; } }
        }
        if (K > 0 && n == 2 && !g_layer_order.empty()) { fh[0] = std::min(1.0, (double) K / (double) g_layer_order.size()); xp = 2; }   // K whole layers (llama_dsplit_card_f_fork)
        g_xl_on.store(xp == 2);
        g_xt.f = fh;
        if (xp == 1) { ran_fx = fh; up_share = std::max(fh.empty() ? 0.0 : *std::max_element(fh.begin(), fh.end()), 1.0 - std::accumulate(fh.begin(), fh.end(), 0.0)); }
        for (auto & e : g_bal) {
            dsplit_bal & C = e.second;
            if (C.f.size() != n) { continue; }
            double sum = 0.0;
            for (size_t i = 0; i + 1 < n; ++i) { C.f[i] = fh[i]; sum += fh[i]; }
            C.f[n - 1] = 1.0 - sum;
        }
    }
    if (choice >= 0 && n_tokens >= 64) {   // the prompt pass about to run: timed until the synchronize after it (dsf)
        // its expert upload, computed before the factors' lock (it reads the cache under the cache's own lock)
        const int64_t att_pos = std::max<int64_t>(0, g_bal_pos0.load());
        const double att_cell = dsplit_att_rate(dsplit_att_grow(model, att_pos + n_tokens), llama_moe_cache_att_us_cell_fork(), att_pos, n_tokens);
        const double U_us = llama_moe_cache_pass_upload_ms_fork((uint32_t) n_tokens, std::max<uint32_t>(1, model.hparams.n_expert_used_max()),
                                                                std::max<uint32_t>(1, model.hparams.n_expert)) * 1e3;
        ppw_times t {}, bare {};
        const double end = (double) dsplit_request_end(att_pos, n_tokens);
        if (ppw_price_fn at; !(g_dsf_plan_last.t[choice ? (int) PPW_DENSE : (int) PPW_ONE] > 0.0) && (at = dsplit_prices_now())) { t = at({ (double) att_pos, (uint32_t) n_tokens, end }, &bare, nullptr); }   // a forced pass, which no plan priced
        std::lock_guard<llama_checked_mutex> dl(g_dsf_mu);
        g_dsf_ps = dsf_pass();
        g_dsf_ps.t = g_dsf_plan_last.t; g_dsf_ps.bare = g_dsf_plan_last.bare; g_dsf_ps.fit = g_dsf_plan_last.fit; g_dsf_ps.up_us = std::max(0.0, U_us) * up_share; g_dsf_ps.end = end; g_dsf_ps.fx = ran_fx;
        for (int w = 0; w < PPW_WAYS; ++w) { if (t[w] > 0.0) { g_dsf_ps.t[w] = t[w]; g_dsf_ps.bare[w] = bare[w]; } }
        g_dsf_ps.choice = choice; g_dsf_ps.T = n_tokens; g_dsf_ps.pos0 = g_dsf_next_pos0; g_dsf_ps.t0 = ggml_time_us();
        g_dsf_ps.xdev = g_cards.empty() ? nullptr : g_cards.back();
        g_dsf_ps.xm = xp;
        g_dsf_ps.U_us = U_us;   // this pass's expert upload (<0: not known)
        g_dsf_ps.att = att_cell;   // the attention rate the pass is learned with (the feature its plan used)
        { int lo = 0, hi = 0; llama_lm_window_fork(INT_MAX, lo, hi); g_dsf_ps.lm = dsf_lm_step(lo, hi, INT_MAX, llama_lm_phase_fork()); }   // read at the start: the call's end resets the window
        g_dsf_ps.fill_est_us = g_mirror_fill_us.load();   // the fill estimate this pass was planned with (the fill model's feature)
        if (dsplit_split_model_on() && g_dsf_plan_last.mu >= 0.0) { g_dsf_ps.mu = g_dsf_plan_last.mu; g_dsf_ps.sd = g_dsf_plan_last.sd; g_dsf_ps.lo = g_dsf_plan_last.lo; }
        g_dsf_plan_last = dsf_pass();
        g_dsf_next_pos0 = -1;
    }
    if (choice >= 0) { g_pf_choice = choice; g_pf_why = why; }
    if (choice >= 0) {
        g_pending  = g_pending == -1 || g_pending == choice ? choice : -2;
        g_pend_max = std::max(g_pend_max, n_tokens);
        g_why      = why;
    }
    bool tuned = false;
    {
        std::lock_guard<llama_checked_mutex> pk(g_plan_mu);
        tuned = g_tune_changed && choice == 1;
        if (choice == 1) { g_tune_changed = false; }
    }
    const bool changed = choice != g_built || tuned;
    g_built = choice;
    return changed;
}

int llama_dsplit_cur_fork() {
    return g_cur;
}

void llama_dsplit_reserve_fork(const llama_model & model) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_sets.find(&model);
    if (it != g_sets.end()) { dsplit_cards_update(model, it->second); }
    // --moe split-reserve=1 (research): reserve the compute buffers for the SPLIT graph at load although the copies are not placed yet (they are placed after the
    // context exists). Both cards get compute buffers; a split pass gives each card only its range's dense part, so the graph that fits at a micro-batch may
    // be bigger than the one-card graph (GLM-5.3-Flash on 2x RTX 3090: the one-card reserve at 16384 asks 29.4 GiB of the expert card and fails, 8192 is kept).
    const bool early = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("split-reserve"); return e && atoi(e) != 0; });
    const bool ready = it != g_sets.end() && !it->second.mirror.empty() && (dsplit_copies_ready(it->second) || early) && g_cards.size() >= 2;
    g_cur = ready && dsplit_n_gpus(model) >= 2 ? 1 : -1;
}

// one measured split pass of size bucket b, us per token: the tuner's step (see dsplit_tune)
// a settled size (layer count and token share) per model, cards and build (dsplit_state_key): the next start uses it at once instead of measuring again
static void dsplit_tune_save(int b, const dsplit_tune & T) {
    if (!dsplit_state_on()) { return; }
    char v[64]; snprintf(v, sizeof v, "%d %.4f", T.K, T.s);
    moe_state_set(g_calib_section, { { dsplit_state_key("dsplit_tune2_b" + std::to_string(b)), v } });
}
static void dsplit_tune_load(int b) {
    if (!dsplit_state_on() || g_tune.count(b)) { return; }
    std::string v;
    if (!moe_state_get(g_calib_section, dsplit_state_key("dsplit_tune2_b" + std::to_string(b)), v)) { return; }
    int K = 0; double sh = -1.0;
    if (sscanf(v.c_str(), "%d %lf", &K, &sh) == 2 && K >= 0 && sh > 0.0 && sh < 1.0) {
        dsplit_tune & T = g_tune[b];
        T.K = T.best_K = K; T.s = T.best_s = sh; T.phase = 2;
        LLAMA_LOG_WARN("split tuner: passes of size bucket %d from the state file: the experts of %d MoE layers on the helper, %.0f%% of the tokens\n", b, K, 100.0 * sh);
    }
}

static void dsplit_drift_step(int b, dsplit_tune & T, double v, int kmax) {
    const bool drift_on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("split-drift"); return !e || atoi(e) != 0; });   // --moe split-drift=0: settled stays settled
    if (!drift_on) { return; }
    if (!T.dr_init) { T.dr_init = true; T.dr_base_s = T.s; T.dr_base_K = T.K; T.dr_probe = false; T.dr_nb = 0; }
    if (!T.dr_probe) {   // a pass of the base setting
        T.dr_bt = T.dr_nb == 0 ? v : 0.5 * (T.dr_bt + v); T.dr_nb++;
        if (T.dr_nb < (T.dr_ds <= 0.005 ? 8 : 2)) { return; }   // a step at its floor probes rarely: it costs a (slightly) worse pass each time
        for (int tries = 0; tries < 2; ++tries) {
            if (T.dr_lever == 0) {
                double ns = T.dr_base_s + T.dr_dir[0] * T.dr_ds;
                // suspect: the shares stop at 10 and 90 %; chosen: a card that should have 5 % gets 10. Only the old tuner reads it (--moe split-balance=0), it goes with it.
                if (ns < 0.10 || ns > 0.90) { T.dr_dir[0] = -T.dr_dir[0]; ns = T.dr_base_s + T.dr_dir[0] * T.dr_ds; }
                T.s = std::max(0.10, std::min(0.90, ns)); T.K = T.dr_base_K;
            } else {
                int nk = T.dr_base_K + T.dr_dir[1];
                if (nk < 0 || nk > kmax) { T.dr_dir[1] = -T.dr_dir[1]; nk = T.dr_base_K + T.dr_dir[1]; }
                if (nk < 0 || nk > kmax) { T.dr_lever = 0; continue; }   // no layer lever (fixed experts or none)
                T.K = nk; T.s = T.dr_base_s;
            }
            break;
        }
        T.dr_probe = true; T.dr_np = 0; g_tune_changed = true;
        return;
    }
    T.dr_pt = T.dr_np == 0 ? v : 0.5 * (T.dr_pt + v); T.dr_np++;
    if (T.dr_np < 2) { return; }
    const int lv = T.dr_lever;
    if (T.dr_pt < T.dr_bt * 0.99) {   // taken: the new base, same direction again
        LLAMA_LOG_INFO("split drift: %s %.0f%% -> %.0f%% of the tokens, %d -> %d layers: %.1f -> %.1f prompt tokens/s\n", lv == 0 ? "share" : "layers", 100.0 * T.dr_base_s, 100.0 * T.s,
                T.dr_base_K, T.K, 1e6 / T.dr_bt, 1e6 / T.dr_pt);
        T.dr_base_s = T.s; T.dr_base_K = T.K; T.dr_bt = T.dr_pt; T.dr_nb = 2; T.dr_fail[lv] = 0;
        dsplit_tune_save(b, T);
    } else {   // not better: the other way next time on this lever; two misses in a row: a smaller step
        T.dr_dir[lv] = -T.dr_dir[lv];
        if (++T.dr_fail[lv] >= 2 && lv == 0) { T.dr_ds = std::max(0.005, T.dr_ds * 0.5); T.dr_fail[lv] = 0; }
        T.s = T.dr_base_s; T.K = T.dr_base_K; T.dr_nb = 1;
    }
    T.dr_probe = false; T.dr_lever = 1 - T.dr_lever; g_tune_changed = true;
}

static void dsplit_tune_step(int b, double v) {
    std::lock_guard<llama_checked_mutex> pk(g_plan_mu);
    auto pit = g_plans.find(b);
    if (pit == g_plans.end() || !pit->second.plan.valid) {
        return;
    }
    dsplit_tune & T = g_tune[b];
    if (T.phase >= 2) {
        dsplit_drift_step(b, T, v, llama_dsplit_experts_mode_fork() >= 0 ? 0 : (int) g_layer_order.size());
        return;
    }
    if (T.s < 0.0) { T.s = pit->second.plan.share; T.best_s = T.s; }
    T.n++;
    const bool better = T.best_t == 0.0 || v < T.best_t;
    if (better) { T.best_t = v; T.best_gx = T.gx; T.best_s = T.s; T.best_K = T.K; }
    const double gx0 = T.gx, s0 = T.s;
    const int    K0  = T.K;
    auto next_phase = [&]() {
        T.gx = T.best_gx; T.s = T.best_s; T.K = T.best_K;
        T.phase++; T.dir = -1; T.step = T.phase == 1 ? 0.08 : 0.0;
        if (T.phase == 1) { T.s = std::max(0.10, std::min(0.90, T.best_s - T.step)); }
    };
    if (T.phase == 0 && (llama_dsplit_experts_mode_fork() >= 0 || g_layer_order.empty())) {
        next_phase();   // split-experts fixes the helper's experts, or the model has no MoE layers: nothing to count
    } else if (T.phase == 0) {
        // the layer count: K just measured. Growing (no slower count yet): 1, 2, 4 ... more layers while the pass gets faster. Then bisect between the best
        // count and the first slower one, until they are neighbours.
        const int kmax = (int) g_layer_order.size();
        int next = -1;
        if (T.k_hi < 0) {
            if (better && T.K < kmax) { next = std::min(kmax, T.K + T.k_step); T.k_step *= 2; }
            else if (!better)         { T.k_hi = T.K; }
        }
        if (T.k_hi >= 0) {
            if (!better && T.K < T.k_hi) { T.k_hi = T.K; }
            const int mid = (T.best_K + T.k_hi) / 2;
            next = (mid > T.best_K && mid < T.k_hi) ? mid : -1;
        }
        if (next < 0) { next_phase(); } else { T.K = next; }
    } else if (T.phase == 1) {
        if (!better) { T.dir = -T.dir; T.step *= 0.5; }
        if (T.step < 0.02) { next_phase(); }
        else { T.s = std::max(0.10, std::min(0.90, T.best_s + T.dir * T.step)); }
    }
    if (T.n >= 16 && T.phase < 2) { T.gx = T.best_gx; T.s = T.best_s; T.K = T.best_K; T.phase = 2; }
    if (T.phase >= 2) {
        LLAMA_LOG_WARN("split tuner: passes of up to %lld tokens settled after %d measurements: helper %.0f%% of the tokens, the experts of %d of %zu MoE layers on it, %.1f prompt tokens/s\n",
                (long long) pit->second.n_tokens, T.n, 100.0 * T.s, T.K, g_layer_order.size(), 1e6 / T.best_t);
        dsplit_tune_save(b, T);
    }
    if (T.gx != gx0 || T.s != s0 || T.K != K0) { g_tune_changed = true; }
}

void llama_dsplit_report_fork(int64_t n_tokens, int64_t us) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_pending == 1 && n_tokens > 0 && us > 0) {   // the live balance (and the cards' times for /moe/stats)
        std::lock_guard<llama_checked_mutex> pk(g_plan_mu);
        dsplit_pass_step_locked();   // (the last pass of the call; the passes before it were taken by llama_dsplit_pass_done_fork)
    }
    llama_dsplit_pass_end_fork();   // the call's last prompt pass ends here (synchronized): its time per token for the split factors
    { std::lock_guard<llama_checked_mutex> dl(g_dsf_mu); dsf_flush(); }   // and the call's new samples go to the state file, once
    // a pass on the prompt chain is no one-card sample (see dsplit_pass_end_locked): stored as one, a chain that lost to streaming made the split win at this size (Qwen3.6, 441 tokens: "one card"
    // 764 t/s against 1036 streamed, the split ran at 531). Keys dsplit_arm4 and dsplit_calib7: the older ones hold such samples.:
    // one card is the fastest one-card path measured at this size, whichever ran (a prediction, the chain, the stream, the mix): the split is weighed
    // against what one card does best. Leaving the chain and the predictions out left one card at the planner's calculated time when they took every large call
    // (5x short on Qwen3.8-Flash-Next: 150.8 us per token calculated, about 650 measured), and the split was never planned ahead. A chain or prediction pass counts
    // next to a measured path takes the faster of the two, alone it is the measurement; a decode-chain pass never (35.0 s against 10.1 s streamed at 15.5k).
    const bool dec_pass = llama_moe_cache_pp_dec_pass_fork();
    const double best_one = g_pending == 0 && g_pend_max > 0 ? llama_moe_cache_pp_best_one_us_fork(g_pend_max) / (double) g_pend_max : 0.0;   // per token
    if (g_pending >= 0 && n_tokens > 0 && us > 0 && dsplit_opt_auto() && !dec_pass) {   // a chain or prediction pass with no other path measured yet is itself the one measurement of one card (qni4 14k pass 1 was dropped, pass 2 planned on 150 us per token and kept one card)
        dsplit_bucket & B = g_buckets[dsplit_bucket_of(g_pend_max)];
        const int c = g_pending;
        // fault G: the call time holds the copy fill's wall; the size's split arm is the call without it (one definition: llama_dsplit_note_fill_fork)
        const double fw_us = c == 1 ? [] { std::lock_guard<llama_checked_mutex> dl(g_dsf_mu); return g_dsf_call_fill_ms * 1e3; }() : 0.0;
        const double v = c == 0 && best_one > 0.0 ? std::min((double) us / (double) n_tokens, best_one) : std::max(1.0, (double) us - fw_us) / (double) n_tokens;
        const bool learned = dsplit_split_model_on();   // the learned planner reads none of the below: the arms stay as the log's display, nothing is calibrated or stored
        if (learned) {
        } else if (c == 1) {
            // the split planner's calibration: this measurement against the plan it ran with (both per token)
            std::lock_guard<llama_checked_mutex> pk(g_plan_mu);
            auto pit = g_plans.find(dsplit_bucket_of(g_pend_max));
            if (pit != g_plans.end() && pit->second.plan.valid && pit->second.plan.t_split_ms > 0.0 && pit->second.n_tokens > 0) {
                // the factor scales the modelled pass only: the one-off copy and refill terms are taken out of the measurement first (they were counted twice before:
                // GLM at 3.2k learned 1.68, applied to 12k where the true factor is about 1.3 it made the planner choose one card and lose 17%)
                const double model_us_tok = pit->second.plan.t_raw_ms * 1e3 / (double) pit->second.n_tokens;
                const double add_us_tok   = pit->second.plan.t_add_ms * 1e3 / (double) pit->second.n_tokens;
                const double r = std::max(0.5, std::min(3.0, std::max(0.0, v - add_us_tok) / std::max(1e-9, model_us_tok)));
                // the first measurement sets the factor, later ones average in half and half
                const double nc = g_calib_n.fetch_add(1) == 0 ? r : 0.5 * g_split_calib.load() + 0.5 * r;
                g_split_calib.store(nc);
                dsplit_calib_save(nc);
                const int bk = dsplit_bucket_of(g_pend_max);   // and this size's own factor
                auto ct = g_calib_split_b.find(bk);
                g_calib_split_b[bk] = ct == g_calib_split_b.end() ? r : 0.5 * ct->second + 0.5 * r;
                dsplit_calib_b_save("dsplit_calib5_b", bk, g_calib_split_b[bk]);
                pit->second.c_us = -1.0;   // recompute the plan of this size with the new calibration
            }
        } else {
            // one card: this size's measured over the model's one-card time
            std::lock_guard<llama_checked_mutex> pk(g_plan_mu);
            const int bk = dsplit_bucket_of(g_pend_max);
            auto rt = g_one_raw_b.find(bk);
            if (rt != g_one_raw_b.end() && rt->second > 0.0) {
                // suspect: a correction outside 0.3 to 3 is cut, so a calculation that is wrong by more stays wrong without a word. It should be a fault line. Only the fitted
                // models read it (--moe pass-price=0).
                const double r1 = std::max(0.3, std::min(3.0, v / rt->second));
                auto ct = g_calib_one_b.find(bk);
                g_calib_one_b[bk] = ct == g_calib_one_b.end() ? r1 : 0.5 * ct->second + 0.5 * r1;
                dsplit_calib_b_save("dsplit_calib7_b", bk, g_calib_one_b[bk]);
                auto pit = g_plans.find(bk);
                if (pit != g_plans.end()) { pit->second.c_us = -1.0; }   // recompute the plan of this size with it
            }
        }
        B.us_tok[c] = (B.n[c] == 0 || B.prior[c]) ? v : 0.5 * (B.us_tok[c] + v);   // the newer measurement weighs half; a stored value is only a prior and is replaced
        if (B.prior[c]) { B.prior[c] = false; B.n[c] = 0; }
        B.n[c]++;
        if (!learned) { dsplit_bucket_save(dsplit_bucket_of(g_pend_max)); }
        static int logged = 0;
        if (logged++ < 64) {
            LLAMA_LOG_WARN("dense split: %lld prompt tokens (largest pass %lld) %s: %.1f tokens/s; this size: one card %s, split %s\n", (long long) n_tokens,
                    (long long) g_pend_max, c ? "split" : "one card", 1e6 / v,
                    B.n[0] ? std::to_string((int) (1e6 / B.us_tok[0])).c_str() : "-", B.n[1] ? std::to_string((int) (1e6 / B.us_tok[1])).c_str() : "-");
        }
    }
    if (n_tokens >= 64 && us > 0) {
        // One line per decode call with prompt passes, always (a warning-level line: libllama info lines are hidden at the default -lv 3): which cards the prompt ran on, how it was split and why. fork/run.py records the fields
        // (run-history.csv, runs.db), so a choice that goes against what was measured before shows up (a second card skipped where the split was faster).
        //   mode     one-card: the experts of every layer on the card with the fastest link (the other cards only run the dense part of their own layers);
        //            dense-split / dense+expert-split: the dense part of every layer on all cards by token ranges, the experts on the fastest card only / on
        //            all; expert-split: the experts by link ratio (decided at load); mixed: passes of both kinds in one call
        //   helper_token_share  the other cards' share of the tokens; helper_expert_share  their mean share of a layer's experts (-1: the per-layer controller)
        uint32_t passes = 0, pass = 0;
        int slots = -1;
        if (!llama_moe_cache_pass_plan_fork((uint32_t) n_tokens, passes, pass, slots)) {
            pass   = (uint32_t) (g_pend_max > 0 ? g_pend_max : n_tokens);
            passes = (uint32_t) ((n_tokens + pass - 1) / std::max<uint32_t>(1, pass));
        }
        std::string mode = "one-card", gpus = g_dev_off.empty() ? "?" : g_dev_off, skipped = g_dev_rest.empty() ? "-" : g_dev_rest, by = g_why, cards = "-";
        double tok_share = 0.0, exp_share = 0.0;
        if (g_pending == 1 || g_pending == -2) {
            const int b = dsplit_bucket_of(g_pend_max);
            std::lock_guard<llama_checked_mutex> pk(g_plan_mu);
            const auto pit = g_plans.find(b);
            const auto tt  = g_tune.find(b);
            const auto bt  = g_bal_used && !g_rng_dev.empty() ? g_bal.find(dsplit_bucket_of([&] { int64_t s = 0; for (int64_t t : g_rng_tok) { s += t; } return s; }())) : g_bal.end();
            const bool have_plan = pit != g_plans.end() && pit->second.plan.valid;
            const double gx = tt != g_tune.end() ? tt->second.gx : 1.0;
            const int em = llama_dsplit_experts_mode_fork();
            if (bt != g_bal.end() && !bt->second.dev.empty()) {
                // the live balance's shares of the last pass: the helpers' (every card but the expert card) together, and every card's own
                const dsplit_bal & B = bt->second;
                tok_share = 1.0 - B.s_run.back();
                exp_share = em == 1 ? -1.0 : 1.0 - B.f_run.back();
                cards.clear();
                for (size_t i = 0; i < B.dev.size(); ++i) {
                    cards += format("%s%s:%.2f:%.2f", i ? "," : "", ggml_backend_dev_name(B.dev[i]), B.s_run[i], B.f_run[i]);
                }
            } else {
                tok_share = tt != g_tune.end() && tt->second.s > 0.0 ? tt->second.s : have_plan ? pit->second.plan.share : 0.55;
                if (em == 0) {
                    exp_share = 0.0;
                } else if (em == 1 || !have_plan || pit->second.f_help.empty()) {
                    exp_share = -1.0;
                } else {
                    double s = 0.0;
                    for (double f : pit->second.f_help) { s += std::min(1.0, f * gx); }
                    exp_share = s / (double) pit->second.f_help.size();
                }
            }
            mode    = g_pending == -2 ? "mixed" : exp_share == 0.0 ? "dense-split" : "dense+expert-split";
            gpus    = g_dev_all.empty() ? "?" : g_dev_all;
            skipped = "-";
            if (bt != g_bal.end()) { by += format(", balance: %s", dsplit_bal_phase(bt->second.phase)); }
            else if (tt != g_tune.end() && tt->second.phase >= 2) { by += ", tuner settled"; } else if (tt != g_tune.end() && tt->second.n > 0) { by += ", tuner measuring"; }
        } else if (g_pending == -1) {
            double sp = 0.0;
            const bool es = llama_moe_cache_expert_split_fork(&sp);
            if (es && !g_dev_rest.empty()) { mode = "expert-split"; gpus = g_dev_all.empty() ? "?" : g_dev_all; skipped = "-"; }
            const char * off = g_ngpus < 2 ? "fewer than two GPUs"
                : g_resident_n.load() > 0 ? "the micro-batch pipeline runs: every expert is on its layer's card and the cards overlap the passes"
                : "dense split not set up (--moe dense-split=0, no room for the copies, or the model's graph file has no token ranges, see the load warning)";
            by = format("%s; expert split %s at load (transfer speedup %.2fx)", off, es ? "reserved" : "not reserved", sp);
        }
        std::string one = "-", spl = "-";
        if (g_pend_max > 0) {
            const auto bit = g_buckets.find(dsplit_bucket_of(g_pend_max));
            if (bit != g_buckets.end()) {
                if (bit->second.n[0]) { one = std::to_string((int) (1e6 / bit->second.us_tok[0])); }
                if (bit->second.n[1]) { spl = std::to_string((int) (1e6 / bit->second.us_tok[1])); }
            }
        }
        // cards=NAME:token share:expert share,... (every card of the last split pass, in range order, the expert card last)
        const std::string line = format("prompt_tokens=%lld passes=%u pass_tokens=%u staging_slots=%d mode=%s gpus=%s skipped=%s helper_token_share=%.2f "
                "helper_expert_share=%.2f cards=%s prompt_tps=%.1f one_card_tps=%s split_tps=%s chosen_by=\"%s\"", (long long) n_tokens, passes, pass, slots, mode.c_str(),
                gpus.c_str(), skipped.c_str(), tok_share, exp_share, cards.c_str(), (double) n_tokens * 1e6 / (double) us, one.c_str(), spl.c_str(), by.c_str());
        LLAMA_LOG_WARN("DECISION prefill: prefill decision: %s\n", line.c_str());
        llama_xo_rec_fork("prefill_mode", n_tokens, mode, by.find("forced") != std::string::npos || by.find("rotation") != std::string::npos, (double) us);
        llama_moe_stats_log_fork("PRE", line.c_str());
    }
    g_pending  = -1;
    g_pend_max = 0;
    g_why      = "";
    { std::lock_guard<llama_checked_mutex> dl(g_dsf_mu); g_dsf_call_fill_ms = 0.0; g_dsf_call_id++; }   // the next call's fill walls
}

llama_layer llama_dsplit_layer_fork(const llama_model & model, const llama_layer & l, ggml_backend_dev_t dev) {
    static_assert(sizeof(llama_layer) % sizeof(ggml_tensor *) == 0, "llama_layer is expected to hold tensor pointers only");
    llama_layer m = l;
    ggml_tensor ** p = reinterpret_cast<ggml_tensor **>(&m);
    // LLAMA_DS_ORIG=a,b (debug): weights whose name contains one of these pieces are read from the layer's own card instead of the copy
    static const std::vector<std::string> keep = [] {
        std::vector<std::string> v;
        const char * e = getenv("LLAMA_DS_ORIG");
        for (const char * q = e; q && *q; ) {
            const char * c = strchr(q, ',');
            v.push_back(c ? std::string(q, c - q) : std::string(q));
            q = c ? c + 1 : nullptr;
        }
        return v;
    }();
    for (size_t i = 0; i < sizeof(llama_layer) / sizeof(ggml_tensor *); ++i) {
        if (!p[i]) { continue; }
        bool orig = false;
        for (const auto & k : keep) { orig = orig || strstr(p[i]->name, k.c_str()) != nullptr; }
        if (!orig) { p[i] = llama_dsplit_mirror_fork(model, p[i], dev); }
    }
    return m;
}

// --moe one-range=1: the card of the graph being built when it is one token range (ds_plan): one card, but it reads its copies of the other cards' layers, so unlike
// other one-card graphs it is placed behind them and they are filled (placed at the pool start it overwrote them: NaN logits on GLM 3.0-bit, bug-log entry 0)
static ggml_backend_dev_t g_single_dev = nullptr;
void llama_dsplit_single_dev_fork(ggml_backend_dev_t dev) { g_single_dev = dev; }

// --moe one-range: is this pass worth one token range on the expert card? It saves the hand-offs of the layers the other cards own (the activations cross each such card's link in and
// out, per token and layer) and pays the fill of this card's copies when they are not in place: worth it when the tokens' saving covers the fill. From link rates and bytes, no size
// constant (GLM 3.0: 112 us per token against 650 ms: about 5.8k tokens; a 4k prompt lost 8-17%, 12k-60k gained 3-19%).
bool llama_dsplit_single_pays_fork(const llama_model & model, int64_t n_tokens) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_sets.find(&model);
    if (it == g_sets.end() || g_cards.size() < 2) { return false; }
    ggml_backend_dev_t x = g_cards.back();
    auto ct = it->second.copies.find(x);
    if (ct == it->second.copies.end()) { return false; }
    if (!ct->second.pooled || ct->second.valid) { return true; }   // nothing owed: the hand-offs are saved for free
    const double act = (double) model.hparams.n_embd * sizeof(float);
    double saved_us = 0.0, fill_us = 0.0;
    for (ggml_backend_dev_t d : g_cards) {
        if (d == x) { continue; }
        const double g = dsplit_link_once(d);
        if (g <= 0.0) { return false; }
        int layers = 0;
        for (int il = 0; il < (int) model.hparams.n_layer(); ++il) { if (model.dev_layer(il) == d) { ++layers; } }
        saved_us += 2.0 * act * layers / (g * 1e3);
        double b = 0.0;
        for (const auto & pr : ct->second.pairs) { if (pr.first->buffer && ggml_backend_buft_get_device(ggml_backend_buffer_get_type(pr.first->buffer)) == d) { b += (double) ggml_nbytes(pr.first); } }
        fill_us += b / (g * 1e3);
    }
    return (double) n_tokens * saved_us >= fill_us;
}

// (after g_cur) the copies' bytes the graph being built keeps in front of it (see llama-dsplit-fork.h)
size_t llama_dsplit_mirror_offset_fork(const llama_model & model, ggml_backend_dev_t dev, bool reserve) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_sets.find(&model);
    if (it == g_sets.end() || (!reserve && g_cur != 1 && dev != g_single_dev)) {
        return 0;
    }
    auto ct = it->second.copies.find(dev);
    return ct != it->second.copies.end() && ct->second.pooled ? ct->second.bytes : 0;
}

bool llama_ds_conv_apart_fork() {
    return llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("conv-tiles"); return e == nullptr || atoi(e) == 2; });
}

ggml_tensor * llama_ds_conv_tail_fork(ggml_context * ctx, ggml_tensor * x, ggml_tensor * joined, int64_t cols) {
    const int64_t channels = x->ne[0], n = x->ne[1], seqs = x->ne[2];
    if (n < cols || !llama_ds_conv_apart_fork()) {   // a range shorter than the window: its window reaches into the one before
        return ggml_cont(ctx, ggml_view_3d(ctx, joined, cols, channels, seqs, joined->nb[1], joined->nb[2], n * joined->nb[0]));
    }
    return ggml_cont_3d(ctx, ggml_transpose(ctx, ggml_view_3d(ctx, x, channels, cols, seqs, x->nb[1], x->nb[2], (n - cols) * x->nb[1])), cols, channels, seqs);
}
