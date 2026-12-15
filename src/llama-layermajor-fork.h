// Layer-major prompt (fork/docs/layer-major-prompt.md, --moe layer-major): a prompt call's tokens in k equal chunks run group by group, every chunk through a group
// of consecutive layers before the next group starts, so the experts come from the drives once per call instead of once per pass. The plan (the groups, the chunk
// count) and its time, priced beside today's equal passes with their own formulas (llama-passplan-fork.h); the (group, pass) run order the prompt loop walks
// (lm_run_order). Pure functions: tests/test-layermajor-fork.cpp.
#pragma once
#include "llama-passplan-fork.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct lm_layer {           // one layer, in compute order
    int    card    = 0;     // the card that computes it; its link uploads the layer's experts
    double S       = 0.0;   // expert bytes the call uploads for it (no block holds them when the call starts); 0: no experts, or all of them on the card
    double M       = 0.0;   // of S, the bytes only the drives have (not in the RAM pool)
    double state_b = 0.0;   // bytes per token of the hidden state a group starting here reads (residual stream, hyper-connection copies, residual checkpoints)
    double D       = 0.0;   // its non-expert weights in host memory (a dense spill): every graph that runs the layer uploads them
    double Df      = 0.0;   // of D, the bytes its file serves (no RAM copy): a pass reads them from the drives, a walk once (the walking layer's RAM cache)
};
struct lm_card {            // one card's pool at the call's end cells
    double free_b   = 0.0;  // bytes the lend and the ring share once the KV zone and the fixed reserves are out
    double lend_a   = 0.0;  // a graph of t tokens lends lend_a + lend_b x t (ppx_lend_line)
    double lend_b   = 0.0;
    double link_gbs = 0.0;  // host to card; 0: not known, its uploads count nothing
};
struct lm_in {
    uint32_t n = 0;               // tokens of the call
    uint32_t cap = 0;             // the most tokens a graph may have whatever the pools (micro-batch, mask budget); 0: none
    int      max_entries = 1;     // the most entries the stream cuts a layer into (cs_chunks_max)
    std::vector<lm_layer> layers;
    std::vector<lm_card>  cards;
    double ssd_gbs      = 0.0;    // the drives' rate; 0: not known, the reads count nothing
    double tok_us       = 0.0;    // one token's compute over all layers at the call's cells, every layer in one entry
    double entry_us_tok = 0.0;    // what one further entry in every layer adds to a token (ppx_pick_chunks' entry_us_tok)
    double graph_us     = 0.0;    // one graph's host cost: build, lend, inputs (an attention layer's mask), launch
    double hold_b       = 0.0;    // RAM the stream may keep its drive reads in (the RAM pool's free and probation blocks)
    double churn_fix    = 1.0;    // measured later-pass drive bytes over lm_passes_later_b's, from earlier passes calls (lm_churn_feed)
};
// LM_HELD2: the group stays in the ring for all chunks (uploaded once) and the next group's uploads fit beside it (they overlap this group's compute);
// LM_HELD: it stays, the next group's uploads wait for its last chunk; LM_STREAMED: larger than the ring, every chunk streams it again in entries
enum { LM_STREAMED = 0, LM_HELD = 1, LM_HELD2 = 2 };
struct lm_group {
    uint32_t a = 0, b = 0;      // layers [a, b), all on one card
    int  card    = 0;
    int  kind    = LM_HELD2;
    int  entries = 1;           // the most entries a layer of it is streamed in
    bool reread  = false;       // streamed, and its drive bytes cannot stay in RAM until its last chunk: every chunk reads them again
};
struct lm_plan {
    uint32_t k = 0, chunk = 0;  // chunks of the call and their size
    std::vector<lm_group> groups;
    double us = -1.0;           // the call; < 0: it cannot run
    double ssd_us = 0.0, link_us = 0.0, comp_us = 0.0, fixed_us = 0.0;   // the parts over all groups (a group takes the longest of its parts) and the graphs' host cost
};

// what a card's ring holds beside a graph of `chunk` tokens (<= 0: the graph does not fit)
static inline double lm_ring_b(const lm_card & c, uint32_t chunk) { return c.free_b - (c.lend_a + c.lend_b * (double) chunk); }

// The largest chunk at which every layer stays on its card for all chunks with the next layer's uploads beside it (LM_HELD2 for one layer): per card
// (free_b - lend_a - 2 x its largest layer) / lend_b, the least over the cards, at most the cap and the call. Each layer then streams once a call whatever the
// chunk count. 0: some card cannot hold a layer and the next at any chunk. layers = 1: a layer alone (LM_HELD: the next layer's uploads wait for its last chunk,
// still once a call), the fallback when a layer and the next fit at no chunk.
static inline uint32_t lm_chunk_max(const lm_in & in, int layers = 2) {
    double best = in.cap > 0 ? (double) in.cap : (double) in.n;
    if (in.n > 0) { best = std::min(best, (double) in.n); }
    for (size_t k = 0; k < in.cards.size(); ++k) {
        double S = 0.0;
        for (const auto & x : in.layers) { if (x.card == (int) k) { S = std::max(S, x.S); } }
        if (S <= 0.0) { continue; }
        const lm_card & c = in.cards[k];
        const double room = c.free_b - c.lend_a - (double) layers * S;
        if (room < 0.0) { return 0; }
        if (c.lend_b > 0.0) { best = std::min(best, std::floor(room / c.lend_b)); }
    }
    return best < 1.0 ? 0u : (uint32_t) best;
}

// The groups at chunk size `chunk`, consecutive layers of one card; a layer without bytes to stream joins the group it falls in. The first layer with experts
// decides the kind: held while the group fits the ring (HELD2 while twice it does, so the next group's uploads fit beside it), streamed when one layer is larger
// than the ring; a streamed group grows while twice its drive bytes fit the hold (its own reads stay to its last chunk, the next group's are read ahead beside them),
// and one whose drive bytes alone do not is read again by every chunk. False: a card cannot hold a graph of that size, or a layer needs more entries than the
// stream cuts.
static inline bool lm_groups(const lm_in & in, uint32_t chunk, std::vector<lm_group> & out) {
    out.clear();
    const uint32_t L = (uint32_t) in.layers.size();
    for (uint32_t i = 0; i < L; ) {
        const int card = in.layers[i].card;
        if (card < 0 || (size_t) card >= in.cards.size()) { return false; }
        const double R = lm_ring_b(in.cards[(size_t) card], chunk);
        if (R <= 0.0) { return false; }
        uint32_t j = i;
        while (j < L && in.layers[j].card == card && in.layers[j].S <= 0.0) { ++j; }   // the layers in front of the first one with experts
        lm_group g;
        g.a = i; g.card = card;
        if (j < L && in.layers[j].card == card) {
            const lm_layer & f = in.layers[j];
            g.kind = f.S <= 0.5 * R ? LM_HELD2 : f.S <= R ? LM_HELD : LM_STREAMED;
            if (g.kind == LM_STREAMED) {
                g.entries = (int) std::ceil(f.S / R);
                g.reread  = 2.0 * f.M > in.hold_b;
                if (g.entries > in.max_entries) { return false; }
            }
            double S = f.S, M = f.M;
            for (++j; j < L && in.layers[j].card == card; ++j) {
                const lm_layer & x = in.layers[j];
                if (x.S <= 0.0) { continue; }
                if (g.kind == LM_HELD2 && 2.0 * (S + x.S) > R) { break; }
                if (g.kind == LM_HELD && S + x.S > R) { break; }
                if (g.kind == LM_STREAMED) {
                    if (x.S <= R || g.reread || 2.0 * (M + x.M) > in.hold_b) { break; }
                    const int e = (int) std::ceil(x.S / R);
                    if (e > in.max_entries) { return false; }
                    g.entries = std::max(g.entries, e);
                }
                S += x.S; M += x.M;
            }
        }
        g.b = j;
        out.push_back(g);
        i = j;
    }
    return true;
}

// The call's time (us) as layer-major with k equal chunks; *plan: the groups and the parts. Per group the longest of its drive reads (once, or once per chunk when
// reread), its uploads (once when held, once per chunk when streamed; the chunks' hidden state in beside them) and its compute (a streamed layer's further entries
// cost as in the passes), its uploads and compute added up for LM_HELD; then every graph's host cost. < 0: a chunk past the cap or too big for a card.
// shortcut: no weight-read floor for small chunks (a chunk with fewer tokens than a layer has experts per pick still reads every expert); add max(chunk x token,
// layer bytes / VRAM rate) per layer if the planner picks such chunks.
static inline double estimate_layermajor_time(const lm_in & in, uint32_t k, lm_plan * plan = nullptr) {
    lm_plan p;
    if (in.n == 0 || k == 0 || k > in.n || in.layers.empty()) { if (plan) { *plan = p; } return -1.0; }
    p.k = k;
    p.chunk = (in.n + k - 1) / k;
    if ((in.cap > 0 && p.chunk > in.cap) || !lm_groups(in, p.chunk, p.groups)) { p.us = -1.0; if (plan) { *plan = p; } return -1.0; }
    const double n = (double) in.n, L = (double) in.layers.size();
    double t = 0.0;
    for (const auto & g : p.groups) {
        const lm_card & c = in.cards[(size_t) g.card];
        const double link = c.link_gbs * 1e3, ssd = in.ssd_gbs * 1e3, R = lm_ring_b(c, p.chunk);   // bytes per us
        double S = 0.0, M = 0.0, extra = 0.0;
        for (uint32_t l = g.a; l < g.b; ++l) {
            const lm_layer & x = in.layers[l];
            S += x.S; M += x.M;
            if (g.kind == LM_STREAMED && x.S > 0.0) { extra += std::ceil(x.S / R) - 1.0; }
        }
        double D = 0.0, Df = 0.0;
        for (uint32_t l = g.a; l < g.b; ++l) { D += in.layers[l].D; Df += in.layers[l].Df; }
        // a spilled layer's dense goes up with every chunk's graph (Ergo 8g p1t: 55 chunks of 288 tokens x 0.3 GiB, ~38 s a layer against ~3.5 for its experts)
        const double t_ssd  = ssd > 0.0 ? ((g.reread ? (double) k : 1.0) * M + Df) / ssd : 0.0;
        const double t_link = link > 0.0 ? ((g.kind == LM_STREAMED ? (double) k : 1.0) * S + (double) k * D + n * in.layers[g.a].state_b) / link : 0.0;
        const double t_comp = n * (in.tok_us * (double) (g.b - g.a) + in.entry_us_tok * extra) / L;
        t += g.kind == LM_HELD ? std::max(t_ssd, t_link + t_comp) : std::max({ t_ssd, t_link, t_comp });
        p.ssd_us += t_ssd; p.link_us += t_link; p.comp_us += t_comp;
    }
    p.fixed_us = (double) k * (double) p.groups.size() * in.graph_us;
    p.us = t + p.fixed_us;
    if (plan) { *plan = p; }
    return p.us;
}

// The chunk count of a layer-major call: from the fewest chunks the cap allows to one per `granule` tokens (the smallest pass the context cuts), the fewest whose
// time is within 1% of the lowest (as ppx_pick_chunks: fewer chunks, fewer graphs). us < 0: none can run.
static inline lm_plan lm_pick(const lm_in & in, uint32_t granule) {
    lm_plan best;
    if (in.n == 0) { return best; }
    const uint32_t k0 = in.cap > 0 ? (in.n + in.cap - 1) / in.cap : 1;
    const uint32_t k1 = std::max(k0, in.n / std::max<uint32_t>(1, granule));
    std::vector<double> us;
    double t_min = -1.0;
    for (uint32_t k = k0; k <= k1; ++k) {
        us.push_back(estimate_layermajor_time(in, k));
        if (us.back() >= 0.0 && (t_min < 0.0 || us.back() < t_min)) { t_min = us.back(); }
    }
    for (uint32_t k = k0; t_min >= 0.0 && k <= k1; ++k) {
        if (us[k - k0] >= 0.0 && us[k - k0] <= 1.01 * t_min) { estimate_layermajor_time(in, k, &best); break; }
    }
    return best;
}

// Today's equal passes of the same call from the same inputs: passes of at most cap tokens, a layer in 1 + extra entries (the stream's pick, ppx_pick_chunks),
// each pass uploading every expert over its layer's link beside the drives' bytes (ppx_stream_pass_us), the longer of that and its compute (ppx_stream_us).
// The drive bytes a pass reads, on average over the call's k passes. The first pass reads the drive-only bytes M; the RAM pool keeps `hold` of them, every read past
// that evicts a RAM resident the passes also use (R: the call's expert bytes the RAM pool holds, uploaded from it). A pass walks every layer in order, so the evicted
// ones are read again by the next pass and evict others in turn (a cyclic walk over more than the cache): every later pass reads M + min(R, M - hold).
// `fix` (> 0): measured later-pass bytes over this model's (lm_churn_feed). W10 Qwen3.8 13782 tokens, 3 passes, M 35.8 GB, R 15 GB, hold 1.38 GB: M alone
// estimated 2.06 ms a token against 2.16 layer by layer, measured 7.4 against 3.3.
static inline double lm_passes_later_b(double M, double R, double hold) { return M + std::min(std::max(0.0, R), std::max(0.0, M - std::max(0.0, hold))); }
static inline double lm_passes_drive_b(double M, double R, double hold, uint32_t n, uint32_t cap, double fix = 1.0) {
    if (M <= 0.0 || n == 0 || cap == 0) { return std::max(0.0, M); }
    const uint32_t k = (n + cap - 1) / cap;
    if (k < 2 || M <= hold) { return M; }
    return (M + (double) (k - 1) * lm_passes_later_b(M, R, hold) * (fix > 0.0 ? fix : 1.0)) / (double) k;
}
// The correction after a passes call of k passes that read `all` bytes from the drive, against the model's later-pass bytes `later`: (all - M) / (k - 1) / later,
// within [0.25, 4], halfway from the last value. A call of one pass or with under 1 GB of later-pass bytes teaches nothing.
static inline double lm_churn_feed(double prev, double all, double M, double later, uint32_t k) {
    if (k < 2 || later < 1e9 || all < M) { return prev; }
    const double r = std::min(4.0, std::max(0.25, (all - M) / (double) (k - 1) / later));
    return 0.5 * prev + 0.5 * r;
}
static inline double lm_passes_time(const lm_in & in, uint32_t cap, int extra) {
    // each card's link uploads its own layers' experts beside the others': a pass's upload is the slowest card's sum, not all cards' (PC1 2x3090 Qwen3.8 14k at
    // 8 GB / 24 GB: the sum gave 4.79 ms a token, measured 2.48, and the default took layer-major at 4.4)
    std::vector<double> up_card(std::max<size_t>(1, in.cards.size()), 0.0);
    double M = 0.0, R = 0.0, Df = 0.0;
    std::vector<double> links;   // a card whose link has no measured rate uploads at the slowest measured one, never for free (ppx_rate_known, bughotspots.md)
    for (const auto & c : in.cards) { links.push_back(c.link_gbs); }
    for (const auto & x : in.layers) {
        const bool ok = x.card >= 0 && (size_t) x.card < in.cards.size();
        const double link = ok ? ppx_rate_known(in.cards[(size_t) x.card].link_gbs, links) * 1e3 : 0.0;
        if (link > 0.0) { up_card[(size_t) x.card] += (x.S + x.D) / link; }   // every pass uploads a spilled layer's dense as well
        M += x.M; R += std::max(0.0, x.S - x.M); Df += x.Df;
    }
    const double up = *std::max_element(up_card.begin(), up_card.end());
    return ppx_stream_us(in.n, cap, ppx_stream_pass_us(up, lm_passes_drive_b(M, R, in.hold_b, in.n, cap, in.churn_fix) + Df, in.ssd_gbs), in.tok_us + in.entry_us_tok * (double) extra);
}

// ---- the memory's replay of a chunk: the groups after the first go back to a chunk without applying it again ----
// A memory context's view of every ubatch it applied, from that first apply (the KV context: the cells its graph reads, n_kv and n_kv_rows, which apply() works out
// from the cells in use at the time; applying chunk 0 again after the call's last chunk would read all of the call's cells). Applies come in order: a view goes in
// only for the next ubatch. at(i): ubatch i's view, nullptr when it was not applied (no replay).
template <class V> struct lm_views {
    std::vector<V> v;
    const V * at(size_t i) const { return i < v.size() ? &v[i] : nullptr; }
    bool put(size_t i, const V & x) { if (i != v.size()) { return false; } v.push_back(x); return true; }
};
// apply() of ubatch i: the view of its first apply when there was one (the memory holds the ubatch already), else apply_now() applies it and its view is kept
template <class V, class F> static inline V lm_view_apply(lm_views<V> & vs, size_t i, F apply_now) {
    if (const V * w = vs.at(i)) { return *w; }
    const V x = apply_now();
    vs.put(i, x);
    return x;
}
// The rows a cache written by position holds (DeepSeek V4's compressed caches: row pos / ratio, no cell marked used), from the furthest position of the
// sliding window (p_window) and of the memory part a replay leaves alone (p_all). A replay puts the window's cells back to an earlier chunk for its mask, so
// p_window goes back while the rows the later chunks wrote stay; the kv-tail pool zeroes every row past this count and moves only the rows under it (from the
// window alone it zeroed the compressed rows of chunks 1+ before the layers after their source read them: DeepSeek V4.1 layer-major). < 0: no position.
static inline size_t lm_pos_rows(int32_t p_window, int32_t p_all, uint32_t ratio) {
    const int32_t p = std::max(p_window, p_all);
    return p < 0 || ratio == 0 ? 0 : (size_t) (p + 1) / ratio;
}

// ---- the FFN half of a layer held on its card: its experts stay in their size class for all its super-chunks, uploaded once a call ----
// The end (bytes from the pool's start) the FFN half's lend may reach with the layer held: its class (blocks of B bytes from gbase, ring_hi of them in front of the
// tail area, where the stream writes) keeps E + slack blocks past the lend and the KV zone (zone_b bytes). Both cover every class block they reach; the zone lies
// behind the lend or wherever an earlier, larger lend left it, the same blocks either way. <= 0: the class has fewer than E + slack blocks in front of the tail
// area (Kimi K3.1 on PC1: CUDA1's 6.15 MiB class 721 against 896 experts), no lend holds the layer.
static inline double lm_hold_lend_end(double gbase, double B, int32_t ring_hi, int32_t E, int32_t slack, double zone_b) {
    slack = std::max(0, slack);
    if (B <= 0.0 || E <= 0 || ring_hi < E + slack) { return -1.0; }
    return gbase + (double) (ring_hi - E - slack) * B - zone_b;
}
// The super-chunk of a held layer's FFN half: one sub-chunk each (the layer is several ring entries; sub-chunks would hook every entry again in one pass and
// could read blocks a later entry took), equal, the fewest the room allows. room_b: the lend left for the graph; per token b_tok of state rows and b_sub of the
// experts' rows; n: the call's tokens. 0: the room holds fewer than min(n, s_min) tokens (not held).
static inline uint32_t lm_hold_super(uint32_t n, double room_b, double b_tok, double b_sub, uint32_t s_min) {
    if (n == 0 || room_b <= 0.0 || b_tok + b_sub <= 0.0) { return 0; }
    const double s_max = std::floor(room_b / (b_tok + b_sub));
    if (s_max < (double) std::min(n, s_min)) { return 0; }
    const uint32_t S1 = (uint32_t) std::min<double>((double) n, s_max), k = (n + S1 - 1) / S1;
    return (n + k - 1) / k;
}

// The default's pick (--moe layer-major unset): layer by layer when the prompt takes more than one pass and the experts on the drives only (drive_b: no card
// block and no RAM pool block holds them) are more than the RAM pool can still keep (hold_b); the passes read those bytes again every pass, a layer walk once.
// Else passes: a model that fits RAM gains nothing and pays the layer walk (Qwen3.8 on PC1 forced on: 289 vs 393 i/s, 2026-12-03).
// t_layer_us / t_passes_us: both estimators' time for the call (estimate_layermajor_time, lm_passes_time; <= 0: not known): with both known the passes stay when
// they are estimated faster (PC1 2x3090 Qwen3.8 14k at 8 GB / 24 GB: two passes over both cards' links 2.48 ms a token, layer by layer 4.4; the bytes alone took it)
// The faster estimate wins: the passes' estimate holds the RAM pool's churn (lm_passes_drive_b), so no margin (the 1.3 margin that stood in for it took the layer
// walk on PC1 Ergo where it measured slower: estimated 4.80 against 3.77 ms a token, measured 44-59 against 60-72 i/s, 2026-12-05)
static inline bool lm_default_take(double drive_b, double hold_b, uint32_t passes, double t_layer_us = 0.0, double t_passes_us = 0.0) {
    if (passes <= 1 || drive_b <= hold_b) { return false; }
    // a tie keeps the passes (no layer walk for nothing; Qwen4 32k rel_q5f 12-05: estimates 0.565 = 0.565 ms a token took the walk, 1186 i/s against the
    // passes' 2084 the call before)
    return !(t_layer_us > 0.0 && t_passes_us > 0.0 && t_passes_us <= t_layer_us);
}

// ---- the run order of a call: the (group, pass) steps the prompt loop walks, and the hidden-state rows each step reads and writes ----
// Groups of `size` consecutive layers (the last one shorter), cut where `card` changes: a group never spans two cards (card: each layer's card, empty: one card).
// Empty: size 0, no layers, or card does not give every layer one.
static inline std::vector<lm_group> lm_fixed_groups(uint32_t n_layer, uint32_t size, const std::vector<int> & card = {}) {
    std::vector<lm_group> out;
    if (size == 0 || n_layer == 0 || (!card.empty() && card.size() != n_layer)) { return out; }
    auto card_of = [&](uint32_t l) { return card.empty() ? 0 : card[l]; };
    for (uint32_t a = 0; a < n_layer; ) {
        uint32_t b = a + 1;
        while (b < n_layer && b - a < size && card_of(b) == card_of(a)) { ++b; }
        lm_group g;
        g.a = a; g.b = b; g.card = card_of(a);
        out.push_back(g);
        a = b;
    }
    return out;
}

struct lm_step {
    uint32_t g = 0, c = 0;      // group, pass
    uint32_t a = 0, b = 0;      // its layers [a, b)
    uint32_t t0 = 0, n = 0;     // the pass's tokens [t0, t0 + n) of the call: the rows of the hidden state it reads (state_in) and writes (state_out)
    bool replay    = false;     // the memory goes back to the pass's view of its first apply (replay_fork): the first pass of every group after the first
    bool state_in  = false;     // input: its rows of the residual stream, written by the group before; else the token embeddings
    bool state_out = false;     // output: the residual stream after layer b - 1 into its rows; else the logits (the head runs in the last group only)
    uint32_t n_out = 0;         // the last group: the pass's tokens with logits, the only rows the head computes; 0 in every group before it
};
// The steps of a call: group by group, every pass of a group before the next group starts, the passes in token order within a group (a layer's KV and recurrent
// state take its passes in order). groups: consecutive from layer 0 (lm_fixed_groups, lm_groups); passes: the tokens of each pass, outputs: the tokens with logits
// in each pass. One pass, or one group: today's order, one step per pass through every layer, no hidden state between steps. Empty: groups not consecutive from 0,
// no pass, a pass without tokens or with more outputs than tokens, or not one output count per pass.
static inline std::vector<lm_step> lm_run_order(const std::vector<lm_group> & groups, const std::vector<uint32_t> & passes, const std::vector<uint32_t> & outputs) {
    std::vector<lm_step> out;
    if (groups.empty() || groups[0].a != 0 || passes.empty() || outputs.size() != passes.size()) { return out; }
    for (size_t i = 0; i < groups.size(); ++i) { if (groups[i].a >= groups[i].b || (i > 0 && groups[i].a != groups[i - 1].b)) { return out; } }
    for (size_t c = 0; c < passes.size(); ++c) { if (passes[c] == 0 || outputs[c] > passes[c]) { return out; } }
    const size_t G = passes.size() == 1 ? 1 : groups.size();   // one pass: one graph of every layer, as today (more graphs and the state's copies would only cost)
    for (size_t g = 0; g < G; ++g) {
        uint32_t t0 = 0;
        for (size_t c = 0; c < passes.size(); ++c) {
            lm_step s;
            s.g = (uint32_t) g; s.c = (uint32_t) c;
            s.a = G == 1 ? 0 : groups[g].a; s.b = G == 1 ? groups.back().b : groups[g].b;
            s.t0 = t0; s.n = passes[c];
            s.replay    = g > 0 && c == 0;
            s.state_in  = g > 0;
            s.state_out = g + 1 < G;
            s.n_out     = g + 1 == G ? outputs[c] : 0;
            out.push_back(s);
            t0 += passes[c];
        }
    }
    return out;
}

// ---- re-planning at layer boundaries (user 2026-12-05: "implement it from the start properly") ----------------------------------------------------------------
// A layer-major walk re-decides at the start of every layer's attention half: all tokens of the call sit at that layer, so the remaining layers can change mode
// with no read lost (cutting the call would read every expert again). The choice for the next layer and the rest, from measurements:
//   LM_NEXT_LM     layer-major, the FFN half on the layer's card
//   LM_NEXT_SPLIT  layer-major with the FFN half's dense parts over the cards (--moe lm-split)
//   LM_NEXT_PASSES the remaining layers as passes (token-major) in one group
// Split or not: measured per-layer times of both kinds (each weighed by its layer's work w, so a dense-lead layer compares with an expert layer); the kind not
// measured yet is probed once, and the losing kind again every `probe_every` layers (a card or drive that changed shows within that many layers). Passes for
// the rest: when the passes estimate of the remaining layers, corrected by the walk's measured over estimated time so far, is below the measured layer-major
// time of the remaining layers (no margin: both sides are the same call's measures).
enum lm_next_mode { LM_NEXT_LM = 0, LM_NEXT_SPLIT = 1, LM_NEXT_PASSES = 2 };
struct lm_layer_meas { double us = 0.0, w = 1.0; bool split = false; };   // a walked layer: wall time (attention + FFN half), its work weight, its FFN kind
struct lm_next_in {
    std::vector<lm_layer_meas> done;   // the walked layers, in order
    double w_rest        = 0.0;        // the remaining layers' work, same unit as w
    double est_lm_done   = 0.0;        // the estimator's layer-major time of the walked layers (us), 0: not known
    double est_pass_rest = 0.0;        // the estimator's passes time of the remaining layers (us), 0: not known
    bool   split_ok      = false;      // the split can run (two cards with copies, the model's builder has it)
    uint32_t probe_every = 8;
};
// us per unit of work of the walked layers of one kind; -1: none of that kind (the last n of them: the newest show a change first)
static inline double lm_rate_of(const std::vector<lm_layer_meas> & d, bool split, size_t n = 4) {
    double us = 0.0, w = 0.0; size_t k = 0;
    for (size_t i = d.size(); i-- > 0 && k < n;) { if (d[i].split == split && d[i].w > 0.0) { us += d[i].us; w += d[i].w; ++k; } }
    return k > 0 && w > 0.0 ? us / w : -1.0;
}
static inline lm_next_mode lm_next_pick(const lm_next_in & in) {
    const double r_lm = lm_rate_of(in.done, false), r_sp = lm_rate_of(in.done, true);
    // the FFN kind for the next layer: probe the kind not measured yet, then the faster one, the slower probed again every probe_every layers
    lm_next_mode kind = LM_NEXT_LM;
    if (in.split_ok && !in.done.empty()) {
        if (r_sp < 0.0)      { kind = LM_NEXT_SPLIT; }
        else if (r_lm < 0.0) { kind = LM_NEXT_LM; }
        else {
            const bool sp_wins = r_sp < r_lm;
            kind = sp_wins ? LM_NEXT_SPLIT : LM_NEXT_LM;
            if (in.probe_every > 0 && in.done.size() % in.probe_every == 0) { kind = sp_wins ? LM_NEXT_LM : LM_NEXT_SPLIT; }
        }
    }
    // passes for the rest: the measured walk rate (the better kind) against the passes estimate corrected by the walk's measured / estimated ratio
    if (in.est_pass_rest > 0.0 && in.est_lm_done > 0.0 && in.w_rest > 0.0 && !in.done.empty()) {
        double us_done = 0.0;
        for (const auto & m : in.done) { us_done += m.us; }
        const double corr = us_done / in.est_lm_done;
        double r = r_lm;
        if (r_sp >= 0.0 && (r < 0.0 || r_sp < r)) { r = r_sp; }
        if (r > 0.0 && in.est_pass_rest * corr < r * in.w_rest) { return LM_NEXT_PASSES; }
    }
    return kind;
}

// ---- fewest passes the resources allow (user 2026-12-05: "write robust unit case measuring we are not wasting time on unnecessary passes given vram ubatch space,
// lm or not"). Outside layer-major every pass re-reads and re-uploads the experts, so a pass smaller than the resources allow is waste. A pass of u tokens needs:
//   VRAM: the graph at u tokens (vram_fixed + vram_per_tok x u) within vram_room (the card's room beside its pool's floor);
//   RAM:  the host buffer at u tokens (host_fixed + host_per_tok x u) within ram_room + pool_lend (the RAM pool lends before a pass is cut, rp_give).
// Layer-major counts its chunks the same way: it reads the experts once, but each chunk costs an attention half, a graph and an entry per layer (user
// 2026-12-05: "less passes with lm is faster too"), so its chunks are as large as the same resources allow.
struct pass_room {
    uint32_t n_tokens = 0, granule = 256, ub_max = 0;   // the call's tokens, the pass granule, the context's n_ubatch (0: none)
    double vram_room = 0.0, vram_fixed = 0.0, vram_per_tok = 0.0;
    double ram_room = 0.0, pool_lend = 0.0, host_fixed = 0.0, host_per_tok = 0.0;
};
static inline uint32_t pass_tokens_max(const pass_room & r) {
    double u = r.ub_max > 0 ? (double) r.ub_max : (double) r.n_tokens;
    if (r.vram_per_tok > 0.0) { u = std::min(u, (r.vram_room - r.vram_fixed) / r.vram_per_tok); }
    if (r.host_per_tok > 0.0) { u = std::min(u, (r.ram_room + r.pool_lend - r.host_fixed) / r.host_per_tok); }
    const uint32_t g = std::max<uint32_t>(1, r.granule);
    if (u >= (double) r.n_tokens) { return std::max<uint32_t>(1, r.n_tokens); }   // the whole call fits: no rounding below it
    const uint32_t ut = (uint32_t) std::max(0.0, u) / g * g;
    return std::max(g, ut);
}
static inline uint32_t passes_min(const pass_room & r) {
    if (r.n_tokens == 0) { return 0; }
    const uint32_t u = pass_tokens_max(r);
    return (r.n_tokens + u - 1) / u;
}
// The walk under an expert split (--moe prefill-split; reserved at load, g_split_enabled): every card holds and uploads its share of each layer's experts
// (one entry a card, llama_moe_cache_lm_one_entry_fork). The plan's inputs as one card does it: the card with the least room, the slowest link, a layer's
// upload bytes at its share; the drive bytes stay whole (one drive feeds every card). Plain inputs priced a K3.1 layer (5.9 GB) against a card's 4.7 GB:
// "cannot run", passes taken, while each card's half fits (user 2026-12-07: "planner shall consider it if normal lm doesnt fit").
// n_split <= 1 or no card: the inputs as they are.
static inline lm_in lm_in_split(const lm_in & in, int n_split) {
    if (n_split <= 1 || in.cards.empty()) { return in; }
    lm_in o = in;
    size_t lo = 0;
    double link = 0.0;
    for (size_t c = 0; c < in.cards.size(); ++c) {
        if (in.cards[c].free_b - in.cards[c].lend_a < in.cards[lo].free_b - in.cards[lo].lend_a) { lo = c; }
        if (in.cards[c].link_gbs > 0.0) { link = link > 0.0 ? std::min(link, in.cards[c].link_gbs) : in.cards[c].link_gbs; }
    }
    o.cards.assign(1, in.cards[lo]);
    o.cards[0].link_gbs = link;
    for (auto & x : o.layers) { x.card = 0; x.S /= (double) n_split; }
    return o;
}
// The expert split chosen at the cache's start (user 2026-12-07, "yes add fix B"): on when a layer cannot stay on any card even alone (no chunk at which it
// fits beside the graph: the walk would stream it again every chunk) while its share over n_split cards can. A model whose layers fit one card keeps one card
// (MiMo: the split measured 17-24% slower there, 2026-10-23). The split is reserved at the cache's reserve, so this runs once, before it.
static inline bool lm_split_needed(const lm_in & in, int n_split) {
    return n_split > 1 && lm_chunk_max(in, 1) == 0 && lm_chunk_max(lm_in_split(in, n_split), 1) > 0;
}
