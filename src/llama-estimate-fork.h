#pragma once
// The prompt planner's strategy estimators. Pure functions: no globals, no locks, no logging, so each one is unit tested alone (tests/test-estimate-fork.cpp).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "llama-layerneed-fork.h"   // layer_need: what a pass waits for the layers in RAM
#include "llama-misssplit-fork.h"   // moe_no_fetch_override_fork (pp_after_overrides)
#include "llama-waypick-fork.h"   // way_pick: the lowest claim wins
#include "llama-rls-fork.h"   // rls_voi_pick: the pick among the prompt paths (pp_pick)

// the dense split's look at the cards (sysfs reads, a device query: 67 to 80 us): a prompt pass takes it every time, a decode-sized call (a token, or a
// draft's verify call of a few tokens) at most once a second. The rule was n_tokens > 1: a verify call of 2 or 3 tokens took it on every call (Qwen3.8 MTP
// depth 1: "split decide" 104 us a call, LLAMA_STEP_TIME). 64 tokens is where the split decision itself starts to look at a pass (dsplit_decide)
inline bool dsplit_hw_due(int64_t n_tokens, int64_t t_now_us, int64_t t_last_us) {
    return n_tokens >= 64 || t_last_us == 0 || t_now_us - t_last_us > 1000000;
}

// The file the SSD read benchmarks open for a model at `path`: a split model's largest shard (its first can be metadata only, under the benchmarks' 1 GiB),
// any other file itself; the path given when no shard is found. size(file) < 0: no such file
static inline std::string ppx_bench_file(const std::string & path, const std::function<long long(const std::string &)> & size) {
    int no = 0, of = 0, end = 0;
    const size_t at = path.size() < 20 ? 0 : path.size() - 20;   // -00001-of-00003.gguf
    if (at == 0 || std::sscanf(path.c_str() + at, "-%5d-of-%5d.gguf%n", &no, &of, &end) != 2 || end != 20) { return path; }
    std::string best = path; long long most = -1;
    for (int i = 1; i <= of; ++i) {
        char tail[32]; std::snprintf(tail, sizeof tail, "-%05d-of-%05d.gguf", i, of);
        const std::string f = path.substr(0, at) + tail;
        const long long n = size(f);
        if (n > most) { most = n; best = f; }
    }
    return best;
}

// A call that runs prompt passes (sized, planned, reported, learned from) against a decode call of a few tokens (the verify call of a draft window, a draft
// context's catch-up). A prompt is the prompt call of llama_context::decode: several tokens, at most one with logits, on the context that owns the cache.
// Every other call of several tokens is a pass only above the smallest pass a prompt is cut into (granule). The rule was n_tokens > 1: every verify call of
// 2 tokens was booked as a prompt pass: a planner sample and the state file written, the cards' prompt counters read, the VRAM looked at, the pass limits
// read from /proc and two log lines (Qwen3.8 with its MTP draft, depth 1: about 1.2 ms of a 24 ms round with the card idle, perf + spans)
// round_max: the longest round of drafts of all users together (17 tokens each). Two users' round of 34 tokens was booked as a prompt pass (Gemma 4 31B)
inline bool call_is_pass(int64_t n_tokens, int64_t n_out, bool ctx_other, int64_t granule, int64_t round_max = 0) {
    if (n_tokens <= 1) { return false; }
    if (!ctx_other && n_out <= 1) { return true; }
    if ((ctx_other || n_out == n_tokens) && n_tokens <= round_max) { return false; }
    return n_tokens > granule;
}

// Whether a prompt call's last pass waits for the cards before its time is read. The wait makes the pass's time real for the expert cache's learned prompt-path
// means (unsynced, OLMoE 549 tokens read 11 ms of host time against 124 ms of prompt eval). Without the expert cache nothing learns from that time, and the
// wait only stalls the host: Qwen3.8-27B 2k prompt 247.6 against 270.0 i/s (bisect, cc00de0ff4).
inline bool last_pass_waits(bool pass_call, bool last_pass, bool moe_cache) { return pass_call && last_pass && moe_cache; }

// ---- strategy estimators
// ----
// One function per strategy. In: the measured rates and the byte counts of the call being planned (pp_metrics, filled once in llama_moe_cache_pp_decide_fork). Out: us per prompt
// token, or us per call where the name says time. Nothing here decides or stores: the planner compares them, teaches its models with the upload part, and may run two side by side.
// What a model's experts add up to for a pass of n tokens. Filled one expert at a time by pp_sums_add: from the loaded model (llama_moe_cache_pp_decide_fork) and from a
// machine made of numbers (pp_metrics_for), the same code for both.
struct pp_miss { double l1p, us, cu, sm; };   // an expert no card holds: log(1 - its share of one token's picks), its upload over its layer's link (us), the CPU's time for one token routed to it (us), its bytes only the SSD has
struct pp_sums {
    double U = 0.0, M = 0.0;     // every expert the fastest card does not hold: upload over that link (us), bytes only the SSD has
    double Um = 0.0, Mm = 0.0;   // the same for the experts no card holds
    std::vector<double> Uk, Mk;  // the same for a prediction of 2^i x the picks, per i: what the pass's tokens rank that high
    std::vector<double> Ul, Ml, Lb;   // layer parallel, per card: what its layers' card does not hold, over that card's link (us); of it the bytes only the SSD has; all its layers' expert bytes
    std::vector<pp_miss> miss;
    int64_t n_off = 0;           // experts the fastest card does not hold, counted whether or not a link's rate is known
    int64_t n_all = 0, n_off_home = 0;   // every expert counted; of them the ones their layer's card does not hold
    explicit pp_sums(size_t n_predictions = 0, size_t n_cards = 0) : Uk(n_predictions, 0.0), Mk(n_predictions, 0.0), Ul(n_cards, 0.0), Ml(n_cards, 0.0), Lb(n_cards, 0.0) {}
};
// One expert: S its bytes, Sm the part only the SSD has, on_card whether its layer's card holds it, fastest whether that card has the fastest link, p1 its share of one token's
// picks; r0, rl, rc the fastest link's, its layer's link's and the CPU's rate in bytes per us (0: not known, the term is left out); card its layer's card (index of its link).
// rl prices the misses (one expert at a time), rb the layer's link in bulk (layer parallel streams a card's layers like the stream: its probed rate; the per-expert
// average of decode's uploads is 2 against 22 GB/s on Vulkan, and layer parallel was priced at 39.6 s for an 11.07 s pass)
// runs: how often a pass runs the layer. A stream gives a repeated layer's blocks back after its first run and uploads every expert again for each later one, also what the
// card held before (GLM 5.4: 28 of 102 runs, 7.1 s calculated for 10.2 s of uploads).
static inline void pp_sums_add(pp_sums & s, double n, double S, double Sm, bool on_card, bool fastest, double p1, double r0, double rl, double rb, double rc, size_t card, int runs = 1) {
    const double again = (double) (std::max(1, runs) - 1) * S;
    if (r0 > 0.0) { s.U += again / r0; s.Um += again / r0; }
    if (card < s.Ul.size() && rb > 0.0) { s.Ul[card] += again / rb; }
    if (card < s.Lb.size()) {
        s.Lb[card] += S;
        if (!on_card && rb > 0.0) { s.Ul[card] += S / rb; s.Ml[card] += Sm; }
    }
    if (!(on_card && fastest)) { ++s.n_off; }
    ++s.n_all;
    if (!on_card) { ++s.n_off_home; }
    if (r0 > 0.0 && !(on_card && fastest)) {   // the fastest link's card holds it: copied there, else it streams
        s.U += S / r0; s.M += Sm;
        for (size_t i = 0; i < s.Uk.size(); ++i) {
            const double hit = 1.0 - std::exp(n * std::log1p(-std::min(1.0, p1 * (double) (1 << i))));
            s.Uk[i] += hit * (S + again) / r0; s.Mk[i] += hit * Sm;
        }
    }
    if (r0 > 0.0 && !on_card) { s.Um += S / r0; s.Mm += Sm; }   // the mix: computed on its home card if a card holds it
    if (!on_card && rl > 0.0) { s.miss.push_back({ std::log1p(-std::min(1.0, p1)), S / rl, rc > 0.0 ? S / rc : 0.0, Sm }); }
}
// The predictions' k arms rank the experts a pass will ask for and upload those ahead of it. Where the fastest card holds every expert there is nothing to upload, and
// the ranking and its ids read back are all they add (Qwen3.6 one card, every expert on it: k x1 and k x2 trials on the second request's calls).
static inline bool pp_k_arms_apply(const pp_sums & s) { return s.n_off > 0; }
// A prediction shortens the upload and nothing else: with its calculated upload no shorter than the whole layers' it cannot win, and is no trial. A long call touches every
// expert (Hy 4.1, 9216 tokens: 1.99 of 2.00 s, x 1.3 for the late fixes): the trials took 1.2 times the stream. Of 32 such passes in the stored logs 31 lost, one won by 4%.
static inline bool pp_k_arm_pays(double up_k, double up_stream) { return up_k < up_stream; }
// Layers on two or more cards (`layers_on_cards`), each card holding every expert of its own layers: the stream, the mix and the predictions copy the other cards'
// layers to the fastest card for nothing, the dense split copies them to its helpers. Layer parallel computes each layer where it sits, as the plain layer split does
// (Qwen3.6 -ts 1,1, every expert in VRAM: the stream and the mix copied CUDA1's layers to CUDA0, 3888 MiB a request, 4602 against 6132 prompt i/s off).
static inline bool pp_home_holds_all(const pp_sums & s, bool layers_on_cards) { return layers_on_cards && s.n_all > 0 && s.n_off_home == 0; }
// The misses of a pass of n tokens: uploaded (once per expert the pass touches, us), on the CPU (once per token routed to them, us), and their bytes only the SSD has
static inline void pp_sums_misses(const pp_sums & s, double n, double & up, double & cpu, double & ssd_bytes) {
    up = 0.0; cpu = 0.0; ssd_bytes = 0.0;
    for (const auto & x : s.miss) {
        const double touched = 1.0 - std::exp(n * x.l1p);
        up += touched * x.us;
        cpu -= std::expm1(x.l1p) * n * x.cu;
        ssd_bytes += touched * x.sm;
    }
}

struct pp_metrics {
    double n           = 0.0;   // tokens of one pass
    double comp_us_tok = 0.0;   // one token's compute on the card, all layers, measured (0: no pass measured it yet)
    double ssd_gbs     = 0.0;   // the SSD's rate for expert reads (pp_ssd_rate_gbs)
    double U = 0.0,  M  = 0.0;  // every expert the fastest card does not hold: its upload over that link (us), and the bytes of it only the SSD has
    double Um = 0.0, Mm = 0.0;  // the same for the experts no card holds (the mix computes the others where they are)
    double up       = 0.0;      // the experts this pass is expected to touch and no card holds: uploaded over their layer's link (us)
    double cpu      = 0.0;      // the same misses computed on the CPU, once per token routed to them (us)
    double ssd_miss = 0.0;      // the same misses' bytes only the SSD has, at its rate (us)
    double wait_us  = 0.0;      // what a router pass of this size waited for its ids, measured (0: none yet)
    double chunk_us = 0.0;      // decode chain: the weight reads of its 4-token chunks at this size (us)
    double dec_f = 0.0, dec_r = 1.0, dec_kc = 1.0;   // decode chain, learned: fixed part (us), misses ratio, chunks ratio
    const double * Uk = nullptr, * Mk = nullptr;      // prediction of 2^i x the picks: upload (us) and SSD bytes, per i
    std::vector<double> Ul, Ml, share;                // layer parallel, per card: upload over its own link (us), bytes only the SSD has, its layers' share of the compute
};
// the per-card part of the sums into the metrics (both pp_metrics_for and the planner)
static inline void pp_metrics_cards(pp_metrics & m, const pp_sums & s) {
    double all = 0.0;
    for (const double b : s.Lb) { all += b; }
    m.Ul = s.Ul; m.Ml = s.Ml; m.share.assign(s.Lb.size(), 0.0);
    for (size_t c = 0; c < s.Lb.size(); ++c) { m.share[c] = all > 0.0 ? s.Lb[c] / all : 0.0; }
}
static inline double pp_ssd_us(const pp_metrics & m, double bytes) { return m.ssd_gbs > 0.0 ? bytes / (m.ssd_gbs * 1e3) : 0.0; }
// The misses of one pass on the card (us): the link and the SSD deliver side by side, the slower one is the time.
static inline double estimate_moe_miss_ongpu_time(const pp_metrics & m) { return std::max(m.up, m.ssd_miss); }
// The misses of one pass on the CPU (us): each token routed to a missing expert reads it once.
static inline double estimate_moe_miss_oncpu_time(const pp_metrics & m) { return m.cpu; }
// Full stream: every expert uploaded while the pass computes, no router wait. The upload part, then the pass.
static inline double estimate_fullstream_upload_time(const pp_metrics & m)    { return std::max(m.U, pp_ssd_us(m, m.M)); }
static inline double estimate_fullstream_time_per_token(const pp_metrics & m) { return std::max(estimate_fullstream_upload_time(m), m.comp_us_tok * m.n) / m.n; }
// The mix: as the full stream, less the experts a slower card holds and computes itself.
static inline double estimate_mix_upload_time(const pp_metrics & m)           { return std::max(m.Um, pp_ssd_us(m, m.Mm)); }
static inline double estimate_mix_time_per_token(const pp_metrics & m)        { return std::max(estimate_mix_upload_time(m), m.comp_us_tok * m.n) / m.n; }
// Router path (prompt chain): each layer waits for its router's ids, uploads only the misses among the picks, then computes: the three add up.
static inline double estimate_router_time_per_token(const pp_metrics & m)     { return (estimate_moe_miss_ongpu_time(m) + m.wait_us + m.comp_us_tok * m.n) / m.n; }
// Router or full stream: which of the two the planner strikes out for a call of m.n tokens. A path measured at this size counts with its real time
// (ran_r the router path, ran_s the stream: us a pass, 0 never ran here), the other with its estimate; the stream as soon as it costs the same or less. measured: an
// input the estimates rest on was measured in this process (a pass timed the compute, a router pass its waits). Two estimates from calculated inputs alone strike
// nothing: the calculated compute is a lower bound and an unknown router wait counts 0, so the router always looked faster (Qwen3.8 IQ3_S, 2442 tokens, first
// request: compute calculated 78 us a token against about 560 measured, the router 339 ms against the stream's 1334; the chain took 2449 ms, the
// release's stream and mix 1767). Then the planner's older rules pick (R1: no chain past the crossover before it ran).
enum { PP_SWITCH_NONE = 0, PP_SWITCH_ROUTER_OUT = 1, PP_SWITCH_STREAM_OUT = 2 };
static inline int pp_switch_pick(const pp_metrics & m, double ran_r, double ran_s, bool measured) {
    if (ran_r <= 0.0 && ran_s <= 0.0 && !measured) { return PP_SWITCH_NONE; }
    const double t_r = ran_r > 0.0 ? ran_r : estimate_router_time_per_token(m) * m.n;
    const double t_s = ran_s > 0.0 ? ran_s : estimate_fullstream_time_per_token(m) * m.n;
    return t_s <= t_r ? PP_SWITCH_ROUTER_OUT : PP_SWITCH_STREAM_OUT;
}
// Decode chain: the misses go to the CPU and to the uploads side by side (a x b / (a + b)), the GPU work runs in 4-token chunks that read every token's experts again.
static inline double estimate_decodechain_time(const pp_metrics & m) {
    const double both = m.up + m.cpu > 0.0 ? m.up * m.cpu / (m.up + m.cpu) : 0.0;
    return m.dec_f + both * m.dec_r + std::max(m.chunk_us * m.dec_kc, m.comp_us_tok * m.n) + m.ssd_miss;
}
static inline double estimate_decodechain_time_per_token(const pp_metrics & m) { return estimate_decodechain_time(m) / m.n; }
// Predictor: 2^i x the picks uploaded ahead of the routers, what the tokens rank that high; late_factor is what the late fixes and the ranking nodes cost on top (PP_K_LATE).
static inline double estimate_predictor_upload_time(const pp_metrics & m, int i, double late_factor) { return late_factor * std::max(m.Uk[i], pp_ssd_us(m, m.Mk[i])); }
static inline double estimate_predictor_time_per_token(const pp_metrics & m, int i, double late_factor) { return std::max(estimate_predictor_upload_time(m, i, late_factor), m.comp_us_tok * m.n) / m.n; }
// Layer parallel (the old staging=0 layout, --moe moe-split=home): each card computes its own layers' experts, the ones it holds where they sit, the others over its own link.
// The cards take turns, so a pass is each card's turn in a row, a turn as long as its uploads (link or SSD) or its compute, whichever is longer.
// shortcut: no head start counted (a card's ring fills its first layers during the other card's turn), so this is the upper bound; count the ring's depth if picks show it too high.
static inline double estimate_layerparallel_upload_time(const pp_metrics & m) {
    double t = 0.0;
    for (size_t c = 0; c < m.Ul.size(); ++c) { t += std::max(m.Ul[c], pp_ssd_us(m, c < m.Ml.size() ? m.Ml[c] : 0.0)); }
    return t;
}
static inline double estimate_layerparallel_time(const pp_metrics & m) {
    double t = 0.0;
    for (size_t c = 0; c < m.Ul.size(); ++c) {
        t += std::max({ m.Ul[c], pp_ssd_us(m, c < m.Ml.size() ? m.Ml[c] : 0.0), m.comp_us_tok * m.n * (c < m.share.size() ? m.share[c] : 0.0) });
    }
    return t;
}
static inline double estimate_layerparallel_time_per_token(const pp_metrics & m) { return estimate_layerparallel_time(m) / m.n; }
// What a path's copies cost later (a path that evicts resident experts is faster now and slower on decode and the next request; no estimator
// priced it, so a stream on a full card looked free: Qwen4 full card, short prompt, forced stream 20 i/s with 6776 uploads against 141 i/s).
// copy_bytes: what the path copies onto cards this pass; free_bytes: the free and empty blocks there (copies land there first); reuse: the share of the evicted
// experts the next calls ask for again (measured: the evicted experts' share of the picks, 0 until measured); refetch_us_per_byte: their way back (link or SSD).
// The evicted bytes come back at that cost x how often they are needed again.
static inline double estimate_eviction_cost(double copy_bytes, double free_bytes, double reuse, double refetch_us_per_byte) {
    const double evicted = std::max(0.0, copy_bytes - std::max(0.0, free_bytes));
    return evicted * std::min(1.0, std::max(0.0, reuse)) * std::max(0.0, refetch_us_per_byte);
}

// A pass the pool refused (its graph and the KV did not fit a card's pool). Kimi K3.1, 4588 tokens: layer parallel (never measured, picked on its prior,
// 45.7 s against the one card's 46.6) wanted a 5329.6 MiB graph on CUDA1 beside the KV in a 6206.6 MiB pool; the refusal became an out-of-memory ceiling for
// every path, so the call and the next ran 2304 + 2436-token passes at 31-33 t/s where one card had run 3936-4190-token passes at 57-63 t/s.
// A path with another path to fall back on (layer parallel, the mix, the k arms: the stream on one card takes their call) keeps the ceiling as its own, and the
// call runs again at the same pass size on the others; a refusal of the last resort halves the passes of every path, as before.
struct pp_refusal { uint64_t tc; bool path_only; uint32_t retry_pass; };
static inline pp_refusal pp_refusal_of(bool has_fallback, uint32_t n_tokens, uint64_t cells, double share, uint32_t smaller_pass) {
    // suspect: one step of 10 % down when the pool did not say how much is missing: the next pass can be refused again, or be far too short. The pool knows the missing bytes:
    // calculate the pass from them.
    const uint64_t tc = (uint64_t) ((double) n_tokens * (double) std::max<uint64_t>(cells, 1) * std::min(share, 0.9));   // tokens x cells this path may ask for
    return has_fallback ? pp_refusal{ tc, true, n_tokens } : pp_refusal{ tc, false, smaller_pass };
}
// a path's ceiling (0: none) admits a pass of n tokens that ends at `cells`
static inline bool pp_pass_under(uint64_t tc, double n, double cells) { return tc == 0 || n * std::max(1.0, cells) <= (double) tc; }
// The record of graph sizes every path's pass cap reads (llama-moecache-fork.cpp need_tok: per pass size the most a graph of that size borrowed on a card) took the
// refused graph's size before the pool refused it. A path-only refusal takes it back out: that graph never ran and its layout is the refused path's (layer parallel
// computes layers 47-92's experts on CUDA1: 5329.6 MiB for 4588 tokens, the stream's graph there 0.953 MiB a token). Kept, it was CUDA1's only real size, the start-up
// sizes left the fit, and the stream's cap read 1.16 MiB a token: 4512 tokens, the call ran as 2304 + 2284 in 151.4 s where its plan before the refusal was one pass
// (Kimi K3.1). The last resort's refusal keeps it: its next pass is that same layout, smaller.
template <class M> static inline void pp_refusal_drop(const pp_refusal & r, uint32_t n_tokens, M & sizes) { if (r.path_only) { sizes.erase((int32_t) n_tokens); } }

// ---- a machine and a model as numbers (tune on unit tests without a model: simulated SSD, memory and PCIe rates, card count, card memory, compute speed) ----
// pp_metrics_for builds a pass's metrics from them through the same sums llama_moe_cache_pp_decide_fork fills from the loaded model (pp_sums_add): the layers go to the cards,
// each card holds the hottest experts of its layers, the RAM the hottest of the rest, what is left stays on the SSD. tests/test-estimate-fork.cpp sweeps machines with it.
struct pp_machine {
    double ssd_gbs = 0.0;                 // SSD read rate
    double cpu_gbs = 0.0;                 // the CPU's read rate over expert weights
    double ram_gb  = 0.0;                 // RAM that holds expert slices (the pinned pool)
    std::vector<double> link_gbs;         // per card, the fastest first: PCIe upload rate
    std::vector<double> vram_gb;          // per card: memory left for experts
    std::vector<double> comp_us_tok;      // per card: one token's compute, all layers
    double router_wait_us_layer = 0.0;    // what one layer's router ids cost a router pass
};
struct pp_model {
    int    layers = 0, experts = 0, used = 0;   // experts per layer, picked per token
    double expert_bytes = 0.0;
    double heat_skew = 0.0;                     // how unevenly the picks fall on a layer's experts: expert of rank r gets 1 / (r + 1)^skew of them (0: all equal)
};
static inline pp_metrics pp_metrics_for(const pp_machine & hw, const pp_model & md, double n, pp_sums * sums_out = nullptr) {
    pp_metrics m;
    const size_t n_cards = std::max<size_t>(1, hw.vram_gb.size());
    pp_sums s(6, n_cards);
    const double layer_bytes = (double) md.experts * md.expert_bytes, total = (double) md.layers * layer_bytes;
    double vram_all = 0.0, held = 0.0;
    for (const double v : hw.vram_gb) { vram_all += v * 1e9; held += std::min(v * 1e9, total / (double) n_cards); }
    const double ram_share = total > held ? std::min(1.0, hw.ram_gb * 1e9 / (total - held)) : 1.0;   // of what no card holds, the hottest part the RAM takes
    std::vector<double> w((size_t) md.experts);
    double w_all = 0.0;
    for (int e = 0; e < md.experts; ++e) { w[e] = std::pow((double) e + 1.0, -md.heat_skew); w_all += w[e]; }
    const double r0 = hw.link_gbs.empty() ? 0.0 : hw.link_gbs[0] * 1e3, rc = hw.cpu_gbs * 1e3;
    for (int l = 0; l < md.layers; ++l) {
        // the layers go to the cards by their expert memory, the fastest link's card first; each card holds the hottest experts of its layers
        size_t card = 0;
        for (double acc = 0.0; card + 1 < n_cards; ++card) { acc += hw.vram_gb[card] * 1e9; if ((double) l / md.layers < acc / std::max(1.0, vram_all)) { break; } }
        const double layers_here = std::max(1.0, md.layers * (vram_all > 0.0 ? hw.vram_gb[card] * 1e9 / vram_all : 1.0));
        const double card_share  = hw.vram_gb.empty() ? 0.0 : std::min(1.0, hw.vram_gb[card] * 1e9 / (layers_here * layer_bytes));
        const int n_on_card = (int) std::floor(card_share * md.experts + 0.5);
        const int n_in_ram  = (int) std::floor(ram_share * (md.experts - n_on_card) + 0.5);
        const double rl = card < hw.link_gbs.size() ? hw.link_gbs[card] * 1e3 : r0;
        for (int e = 0; e < md.experts; ++e) {
            const bool on_card = e < n_on_card, in_ram = !on_card && e < n_on_card + n_in_ram;
            pp_sums_add(s, n, md.expert_bytes, on_card || in_ram ? 0.0 : md.expert_bytes, on_card, card == 0, (double) md.used * w[e] / w_all, r0, rl, rl, rc, card);
        }
    }
    double ssd_bytes = 0.0;
    pp_sums_misses(s, n, m.up, m.cpu, ssd_bytes);
    m.n = n;
    m.comp_us_tok = hw.comp_us_tok.empty() ? 0.0 : hw.comp_us_tok[0];
    m.ssd_gbs = hw.ssd_gbs;
    m.U = s.U; m.M = s.M; m.Um = s.Um; m.Mm = s.Mm;
    pp_metrics_cards(m, s);
    m.ssd_miss = pp_ssd_us(m, ssd_bytes);
    m.wait_us = hw.router_wait_us_layer * md.layers;
    if (sums_out) { *sums_out = s; m.Uk = sums_out->Uk.data(); m.Mk = sums_out->Mk.data(); }
    return m;
}
// The pass size from which the full stream costs no more per token than the router path: the crossover the planner switches at. 0: the stream from the first token, limit + 1: never.
static inline double pp_crossover_tokens(const pp_machine & hw, const pp_model & md, double limit) {
    for (double n = 1.0; n <= limit; n = std::floor(n * 1.25) + 1.0) {
        const pp_metrics m = pp_metrics_for(hw, md, n);
        if (estimate_fullstream_time_per_token(m) <= estimate_router_time_per_token(m)) { return n == 1.0 ? 0.0 : n; }
    }
    return limit + 1.0;
}

// ---- paired A/B of one multiplier on token times ----
// The CPU/GPU split of a layer's misses (llama_moe_cache_jit_fork) weighs the CPU side by this multiplier: 2 counts the CPU twice as dear (more uploads), 0.5 half (more on the
// CPU). The token times decide it, as the decode thread search does: tokens run base and candidate in turn, b c b c b, every c against the mean of its two b neighbours (a
// warming cache cancels); the candidate wins only when it was faster in every one of 3 pairs by the batch thread search's noise-scaled bar (0.5% to 3% from the b tokens'
// spread: with the decode search's looser rule, a mixed result then more wins than losses, +-5% noise alone walked the multiplier 1 -> 8 in 2000 tokens). A comparison in
// which the candidate split no layer differently is a loss. As in the batch thread search, two won comparisons in a row replace the base (one alone: flat +-5% noise moved
// the multiplier in 79 of 200 runs of 1000 tokens). Candidates base*2 first, then base/2; a won step goes on in its direction until it loses or reaches a bound.
// Settled, the search runs again after `every` tokens; the first one starts at once.
// shortcut: steps of x2 only, bisect between two steps when the measured optimum sits between them
struct ab_tune {
    double base = 1.0, cand = 1.0, lo = 1.0 / 16, hi = 16.0;
    int every = 100, since = 100;   // tokens between two searches; since the last one
    int st = 0, dir = 0;            // 0 settled, 1 sampling; the direction tried (+1 base*2, -1 base/2)
    bool won = false, pending = false;   // a step of this search won: no turn to the other direction; the candidate won once, the next comparison confirms it
    int pairs = 3, k = 0, diff = 0; // pairs sampled, tokens into the sequence, tokens on which the two values split some layer differently
    std::vector<double> sb, sc;
    double last_b = 0.0, last_c = 0.0, last_base = 1.0, last_cand = 0.0; int last_wins = 0, last_pairs = 0, last_diff = 0;   // the last comparison, for the caller's log
    double now() const { return st == 1 && (k % 2) == 1 ? cand : base; }
    double other() const { return st == 1 ? ((k % 2) == 1 ? base : cand) : base; }   // the value the token is compared against
    bool plan(int d) {
        const double c = base * (d > 0 ? 2.0 : 0.5);
        if (c > hi * (1.0 + 1e-9) || c < lo * (1.0 - 1e-9)) { return false; }
        cand = c; dir = d; k = 0; pairs = 3; diff = 0; sb.clear(); sc.clear(); st = 1;
        return true;
    }
    void settle() { st = 0; since = 0; }
    void abort() { if (st == 1) { st = 0; since = every; } }   // the samples are void (the thread count changed under them): the search starts again
    // t: the time of the token that ran at now(); differs: on that token some layer's split under other() would have differed. True when a comparison finished (last_* set).
    bool feed(double t, bool differs) {
        if (st == 0) {
            if (++since < every) { return false; }
            won = false;
            if (!plan(+1) && !plan(-1)) { since = 0; }
            return false;   // this token ran before the search: not a sample
        }
        (k % 2 == 0 ? sb : sc).push_back(t);
        diff += differs;
        if (k < 2 * pairs) { ++k; return false; }
        const double bmin = *std::min_element(sb.begin(), sb.end()), bmax = *std::max_element(sb.begin(), sb.end());
        const double bar = std::min(0.03, std::max(0.005, 0.5 * (bmax / std::max(bmin, 1e-9) - 1.0)));
        int wins = 0;
        for (int i = 0; i < pairs; ++i) { wins += sc[i] < (1.0 - bar) * 0.5 * (sb[i] + sb[i + 1]); }
        double mb = 0.0, mc = 0.0;
        for (double x : sb) { mb += x; }
        for (double x : sc) { mc += x; }
        last_b = mb / (double) sb.size(); last_c = mc / (double) sc.size(); last_base = base; last_cand = cand; last_wins = wins; last_pairs = pairs; last_diff = diff;
        if (diff > 0 && wins == pairs && !pending) {
            pending = true; plan(dir);   // the same candidate again
        } else if (diff > 0 && wins == pairs) {
            base = cand; won = true; pending = false;
            if (!plan(dir)) { settle(); }
        } else {
            pending = false;
            if (!(!won && dir > 0 && plan(-1))) { settle(); }
        }
        return true;
    }
};

// ---- decode thread search (alternate the count in use with one lower candidate, token by token) ----
// (answers of 64-100 tokens): the search starts at the computed count, not on every hardware thread: with GPUs the
// true cores (decode reads expert weights and SMT siblings add no bandwidth: on the two-card machine's 3975WX 32 threads ran within 1% of the best on CUDA, 64 22-30% slower), CPU only
// all threads (common_thread_start_fork), or the count an earlier server stored. Tokens run b c b c ...; the only candidate is b's half (64 -> 32 -> 16). An answer
// samples 2 warm-up tokens and at most per_request pairs (12 tokens); an undecided comparison goes on with its samples in the next answer, up to max_pairs. A clear win
// (the half z standard errors faster) adopts it, and the next answer compares it with its own half (won); a clear loss, or max_pairs undecided, keeps b and ends the walk.
// The sign of an undecided comparison never picks (MiMo: 64 against 32 undecided at +0.88 +- 0.51 ms over 64 pairs kept 64 by its sign, then 48 took over).
// A comparison fits token time = a + arm + CPU MiB + upload MiB + trend by least squares and decides on the arm's coefficient (the candidate's ms per token over b's at
// the same work): most of a token's scatter is its own work, the bytes of experts it computes on the CPU and the bytes it uploads explain 84-94% of the variance of
// 10-token windows (TOK lines; before that, 2 pairs decided by majority settled DeepSeek on 63 threads where 30 ran 8% faster).
// Least squares of y on the columns of X (row-major, n rows, p columns), a tiny ridge on columns from 2 on (a covariate without variance gets 0). Returns false when singular;
// beta: the coefficients, se1: the standard error of coefficient 1.
static inline bool small_ols(const std::vector<double> & X, const std::vector<double> & y, int n, int p, std::vector<double> & beta, double & se1) {
    std::vector<double> A((size_t) p * p, 0.0), r((size_t) p, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < p; ++j) { r[j] += X[(size_t) i * p + j] * y[i]; for (int l = 0; l < p; ++l) { A[(size_t) j * p + l] += X[(size_t) i * p + j] * X[(size_t) i * p + l]; } }
    }
    for (int j = 2; j < p; ++j) { A[(size_t) j * p + j] += 1e-9 * (double) n + 1e-12; }
    // solve A [beta | e1] by Gauss-Jordan with partial pivoting
    std::vector<double> M((size_t) p * (p + 2));
    for (int j = 0; j < p; ++j) { for (int l = 0; l < p; ++l) { M[(size_t) j * (p + 2) + l] = A[(size_t) j * p + l]; } M[(size_t) j * (p + 2) + p] = r[j]; M[(size_t) j * (p + 2) + p + 1] = j == 1 ? 1.0 : 0.0; }
    for (int c = 0; c < p; ++c) {
        int piv = c;
        for (int j = c + 1; j < p; ++j) { if (std::fabs(M[(size_t) j * (p + 2) + c]) > std::fabs(M[(size_t) piv * (p + 2) + c])) { piv = j; } }
        if (std::fabs(M[(size_t) piv * (p + 2) + c]) < 1e-300) { return false; }
        if (piv != c) { for (int l = 0; l < p + 2; ++l) { std::swap(M[(size_t) c * (p + 2) + l], M[(size_t) piv * (p + 2) + l]); } }
        const double d = M[(size_t) c * (p + 2) + c];
        for (int l = 0; l < p + 2; ++l) { M[(size_t) c * (p + 2) + l] /= d; }
        for (int j = 0; j < p; ++j) {
            if (j == c) { continue; }
            const double f = M[(size_t) j * (p + 2) + c];
            if (f != 0.0) { for (int l = 0; l < p + 2; ++l) { M[(size_t) j * (p + 2) + l] -= f * M[(size_t) c * (p + 2) + l]; } }
        }
    }
    beta.assign((size_t) p, 0.0);
    for (int j = 0; j < p; ++j) { beta[j] = M[(size_t) j * (p + 2) + p]; }
    double rss = 0.0;
    for (int i = 0; i < n; ++i) { double f = 0.0; for (int j = 0; j < p; ++j) { f += X[(size_t) i * p + j] * beta[j]; } rss += (y[i] - f) * (y[i] - f); }
    se1 = n > p ? std::sqrt(std::max(0.0, rss / (n - p) * M[(size_t) 1 * (p + 2) + p + 1])) : 0.0;
    return true;
}
struct thread_search {
    int st = 0, b = 0, c = 0, k = 0, warm = 0, left = 0;   // st 0 idle, 1 comparing, 3 settled; k: this comparison's samples (odd: the next runs on c); left: pairs this answer may still sample
    int lead = 0;                     // the count the tokens between samples run on: the faster one by the comparison so far (no decision: the samples go on)
    int min_pairs = 5, max_pairs = 64, per_request = 5; double z = 2.5;
    bool won = false;                 // the last comparison adopted the half: the next answer compares it with its own half
    std::vector<double> tt, tx, tu;   // this comparison's tokens: time, CPU MiB, upload MiB
    double last_b = 0.0, last_c = 0.0, last_d = 0.0, last_se = 0.0; int last_nb = 0, last_nc = 0, last_pairs = 0;   // the last comparison, for the caller's log
    bool sampling() const { return st == 1 && left > 0; }
    int now() const { return st != 1 ? b : !sampling() || warm > 0 ? lead : (k % 2) == 1 ? c : b; }
    bool settled() const { return st == 3; }
    // compare n with its half (nothing above n can run: the pool's size); 1 has no half
    void start(int n) { start(n, n / 2); }
    // compare n with another count (thread_plan picks it: the half, the count between, a count above)
    void start(int n, int cand) { b = lead = n; c = cand; won = false; k = 0; tt.clear(); tx.clear(); tu.clear(); st = c >= 1 && c != n ? 1 : 3; resume(); }
    void settle(int n) { b = lead = n; won = false; st = 3; }   // a count an earlier server settled on: no comparison
    // an answer's first token: 2 warm-up tokens (the cache refills after the prompt), then at most per_request pairs; a pair the last answer left half done is dropped
    void resume() {
        if (st != 1) { return; }
        if (k % 2 == 1) { tt.pop_back(); tx.pop_back(); tu.pop_back(); --k; }
        warm = 2; left = per_request;
    }
    // the candidate's ms per token over b's at the same CPU and upload work (and trend), with its standard error
    void effect(double & d, double & se) const {
        const int n = (int) tt.size(), p = 5;
        double mx = 0.0, mu = 0.0;
        for (int i = 0; i < n; ++i) { mx += tx[i]; mu += tu[i]; }
        mx /= n; mu /= n;
        std::vector<double> X((size_t) n * p), beta;
        for (int i = 0; i < n; ++i) {
            double * row = &X[(size_t) i * p];
            row[0] = 1.0; row[1] = i % 2 == 1 ? 1.0 : 0.0; row[2] = tx[i] - mx; row[3] = tu[i] - mu; row[4] = i - 0.5 * (n - 1);
        }
        d = 0.0; se = 1e30;
        if (small_ols(X, tt, n, p, beta, se)) { d = beta[1]; }
    }
    // t: the time of the token that ran on now(); x, u: its CPU and upload MiB. True when the comparison finished (last_* set, won says how)
    bool feed(double t, double x = 0.0, double u = 0.0) {
        if (!sampling()) { return false; }
        if (warm > 0) { --warm; return false; }
        tt.push_back(t); tx.push_back(x); tu.push_back(u);
        if (k++ % 2 == 0) { return false; }   // the pair's token on b
        --left;
        const int n = k / 2;
        if (n < min_pairs) { return false; }
        double d = 0.0, se = 0.0;
        effect(d, se);
        const bool decided = std::fabs(d) > z * se;
        lead = d < -se ? c : b;   // one standard error: the sign alone ran the noisier half too often (no byte counters, flat tops)
        if (!decided && n < max_pairs) { return false; }
        double mb = 0.0, mc = 0.0;
        for (size_t i = 0; i < tt.size(); ++i) { (i % 2 == 1 ? mc : mb) += tt[i]; }
        last_b = mb / n; last_c = mc / n; last_d = d; last_se = se; last_nb = b; last_nc = c; last_pairs = n;
        won = decided && d < 0.0;
        if (won) { b = c; }
        st = 3; left = 0;
        return true;
    }
};

// The lookup-table kernels' A/B inside decode: the start's pick times single calls and misses what a token pays around them (the copies beside the weights in RAM
// and cache, the copies' worker running beside decode: the two-card machine OLMoE iq1_s, tables picked by 6-25% a call, the model 7% slower). Decode tokens alternate the dots and
// the picked tables (thread_search's rule: pairs, the difference at the same trend against its standard error); the tables stay only when decidedly quicker a
// token, as at the start's pick (the stock path needs no proof). Nothing starts before a token computed rows from tables, and a tables token without such rows
// voids the comparison (it would compare the dots with themselves).
// shortcut: one verdict for every type and shape of the process, and it holds for the process (a loss while the copies were still made is not judged again);
// upgrade to a comparison per shape, repeated like ab_tune's, when a model mixes winning and losing shapes.
struct kernel_ab {
    thread_search ts;
    int  verdict = 0;       // 0 open, 1 the tables stay, -1 the dots: the tables lost, -2 the dots: undecided after max_pairs
    bool started = false;
    bool sampling() const { return started && verdict == 0; }
    bool dots() const { return verdict < 0 || (sampling() && ts.now() == 1); }   // the next token's arm: true = the dots whatever the pick says
    void abort() { if (verdict == 0) { started = false; } }                      // the samples are void (the thread count changed under them)
    void resume() { if (sampling()) { ts.resume(); } }                           // a prompt call passed: an answer's first tokens are no samples
    // t: the time of the token that ran on dots()'s arm; table_rows: the rows it computed from tables; x, u: its CPU and upload MiB (the expert cache's
    // counters, as the thread search's). True when the verdict fell now (ts.last_* for the log)
    bool feed(double t, uint64_t table_rows, double x = 0.0, double u = 0.0) {
        if (verdict != 0) { return false; }
        if (!started) {
            if (table_rows == 0) { return false; }
            started = true;
            ts = thread_search();
            ts.per_request = ts.max_pairs;   // both arms are sound kernels: a whole answer may sample
            ts.start(1, 2);                  // 1: the dots (kept unless beaten), 2: the tables
            return false;
        }
        if (ts.warm == 0 && ts.now() == 2 && table_rows == 0) { started = false; return false; }
        if (!ts.feed(t, x, u)) { return false; }
        verdict = ts.won ? 1 : std::fabs(ts.last_d) > ts.z * ts.last_se ? -1 : -2;
        return true;
    }
};

// The watch beside a settled thread search: windows of 64 decode tokens; the box changed (other load) when a window runs 10% above the best window at comparable work, twice
// in a row. Work = CPU + upload MiB a token (the expert cache's byte counters); a window with over 25% more work than the best is no evidence either way (MiMo's
// uploads come and go in ~320-token phases at +12% token time and restarted the search from 64 threads once a cell). reset() at a new request: its context and expert mix
// make its own baseline. shortcut: a load change between two requests is not seen; upgrade to a best per context band if that matters (tests/test-estimate-fork.cpp).
// Tokens while the expert cache refills after a prompt (refilling: its background uploads queued or in flight) are no sample and restart the baseline: GLM two-card
// Vulkan, every slow run 2 restarted the search from 64 threads during the refill ("64 tokens at 90.58 ms/token against 73.83 settled", 11-14 t/s against 17-18).
// The walk around the comparisons: which count the count in use is compared with next (thread_search runs one comparison). From the computed start it halves while
// the half wins (h). When the half loses or stays undecided: the count between, 3/4 (q), where a win ends the walk; then 3/2 of the count (u) when that lies under
// the count the walk came down from (never tested: 24 between a 16 that won and the 32 it beat) or, the walk never having gone down, under all the threads the pool
// holds; from there a win tries all of them (a). The old search, from all threads down, settled 32 on three servers, 40 on one and 48 on two (logs):
// halving alone reaches neither 24 nor 48 from 32. Each comparison still costs an answer at most 12 tokens.
struct thread_plan {
    int  b = 0, n_max = 0;   // the count in use; all the threads the pool holds
    int  hi = 0;             // the count above b that lost to a lower one (nothing at or above it is tried); n_max + 1: none did
    char ph = 'h';           // h halving, q the count between, u above, a all threads, s settled
    int cand() const {
        int c = 0;
        if (ph == 'h')      { c = b / 2; }
        else if (ph == 'q') { c = (3 * b + 2) / 4; if (c >= b || c <= b / 2) { c = 0; } }
        else if (ph == 'u') { c = std::min(n_max, (3 * b + 1) / 2); if (c <= b || c >= hi) { c = 0; } }
        else if (ph == 'a') { c = n_max > b && hi > n_max ? n_max : 0; }
        return c >= 1 ? c : 0;
    }
    bool settled() const { return ph == 's'; }
    void pass() { ph = ph == 'h' ? 'q' : ph == 'q' ? 'u' : 's'; }   // the phase after one whose candidate did not win
    void skip() { while (ph != 's' && cand() == 0) { pass(); } }   // phases with nothing to try: 1 thread has no half, 2 no count between, all threads nothing above
    void start(int n, int all) { b = n; n_max = std::max(n, all); hi = n_max + 1; ph = 'h'; skip(); }
    // a stored walk: its count, its phase, and the computed start it came from (a count under the start came down from it)
    void resume(int n, int all, char phase, int from) { b = n; n_max = std::max(n, all); hi = n < from ? from : n_max + 1; ph = phase; skip(); }
    // the comparison of b with cand() ended; won: the candidate was clearly faster
    void step(bool won) {
        const int c = cand();
        if (!won)           { pass(); }
        else if (ph == 'h') { hi = b; b = c; }           // its own half next
        else if (ph == 'q') { hi = b; b = c; ph = 's'; }
        else if (ph == 'u') { b = c; ph = 'a'; }
        else                { b = c; ph = 's'; }
        skip();
    }
};

struct drift_watch {
    // suspect: 64 tokens, two windows, 10 % slower, 25 % alike were chosen: a machine with noisier tokens drifts for no reason, a quiet one notices late. The window's own
    // spread should set them.
    int n = 64, need = 2; double slow = 1.10, comparable = 0.25;
    int wn = 0, drift = 0; double wsum = 0.0, wwork = 0.0, best = 0.0, best_work = 0.0;
    double last_m = 0.0, last_best = 0.0;   // the window and the best when it last fired (for the log line)
    void reset() { wn = 0; drift = 0; wsum = 0.0; wwork = 0.0; best = 0.0; best_work = 0.0; }
    bool feed(double t, double work, bool refilling = false) {   // one token's time and work; true: search again
        if (refilling) { reset(); return false; }   // paid whatever the box: no sample, the baseline starts after the refill
        wsum += t; wwork += work;
        if (++wn < n) { return false; }
        const double m = wsum / n, w = wwork / n;
        wn = 0; wsum = 0.0; wwork = 0.0;
        if (best <= 0.0) { best = m; best_work = w; drift = 0; return false; }
        if (w > best_work * (1.0 + comparable)) { return false; }   // more work: slower for that alone
        if (m < best) { best = 0.7 * best + 0.3 * m; best_work = 0.7 * best_work + 0.3 * w; drift = 0; return false; }
        drift = m > slow * best ? drift + 1 : 0;
        if (drift >= need) { last_m = m; last_best = best; reset(); return true; }
        return false;
    }
};

// The self-tuner's knob order (src/llama-moecache-fork.cpp self_tune): it tries one knob at a time, so the transient knobs (36-token slices, decided in
// 72-216 decode tokens) go before the state-carrying ones (320-token slices, 640-1920 tokens), each group in its listed order. GLM two-card Vulkan:
// with SWAP_LEAD first, UPLOAD_WAIT (gate 0 53.6-55.0 against gate 3 63.8-71.3 ms/token) was never tried in 3 of 6 cells over two 1k
// answers, and their decode stayed at 11-14 t/s against 18 (tests/test-estimate-fork.cpp).
template <class K> void tune_order(std::vector<K> & knobs) {
    std::stable_partition(knobs.begin(), knobs.end(), [](const K & k) { return !k.slow; });
}

// The self-tuner's slice order: a knob's values in turn from the one in use, then back (A B B A A B B A for two), so a token time that falls or rises over
// the trial (the cache warming after a prompt, the context growing) costs every value the same. In plain rotation the value in use always ran first: in 13
// UPLOAD_WAIT trials (both backends, 36-token slices right after the prompt) the alternative had the lower mean 13 times, by 0.8-23%.
// done: slices finished so far on this knob; inc: the value in use when its turn began.
static inline size_t tune_slice_value(size_t done, size_t inc, size_t nv) {
    const size_t p = done % (2 * nv);
    return (inc + (p < nv ? p : 2 * nv - 1 - p)) % nv;
}

// The self-tuner's verdict on one knob from its slices (mean ms per token of each slice, one list per value; inc: the value in use when the knob's turn
// began). An alternative 6% slower than the incumbent after one slice each is dropped at once (exploring costs tokens on the worse setting). From min_s
// slices each, the incumbent keeps the knob unless an alternative beats it by more than 2 standard errors of both AND by at least 1%. The verdict is final
// when sure or at max_s slices each; unsure, the value in use stays.
struct tune_verdict { bool done = false, sure = false; size_t pick = 0, n_min = 0; std::vector<double> mean; };
static inline tune_verdict tune_decide(const std::vector<std::vector<double>> & s, size_t inc, size_t min_s, size_t max_s) {
    tune_verdict r;
    r.pick = inc;
    const size_t nv = s.size();
    auto avg = [](const std::vector<double> & v) { double m = 0; for (double x : v) { m += x; } return m / (double) v.size(); };
    size_t n_min = SIZE_MAX;
    for (const auto & v : s) { n_min = std::min(n_min, v.size()); }
    if (n_min >= 1 && n_min < min_s) {
        const double mi = avg(s[inc]);
        bool worse = true;
        for (size_t c = 0; c < nv; ++c) {
            // suspect: one sample each and 6 % between them end the trial: one disturbed token can do that. The spread of the tokens measured so far should decide.
            if (c != inc && !(avg(s[c]) > 1.06 * mi)) { worse = false; }
        }
        if (worse) { n_min = max_s; }   // falls into the verdict below with the incumbent
    }
    r.n_min = n_min;
    if (n_min < min_s) { return r; }
    std::vector<double> se(nv);
    r.mean.assign(nv, 0.0);
    for (size_t c = 0; c < nv; ++c) {
        const auto & v = s[c];
        const double m = avg(v);
        double q = 0;
        for (double x : v) { q += (x - m) * (x - m); }
        r.mean[c] = m; se[c] = v.size() > 1 ? std::sqrt(q / (v.size() - 1) / v.size()) : 1e300;
    }
    size_t b = inc;
    for (size_t c = 0; c < nv; ++c) { if (c != inc && r.mean[c] < r.mean[b]) { b = c; } }
    bool sure = true;
    for (size_t c = 0; c < nv; ++c) {
        if (c != b && r.mean[c] - 2 * se[c] <= r.mean[b] + 2 * se[b]) { sure = false; }
    }
    if (b != inc && (!sure || r.mean[b] > 0.99 * r.mean[inc])) { b = inc; }
    r.pick = b; r.sure = sure; r.done = sure || n_min >= max_s;
    return r;
}

// The two decode tuners take turns. The thread search (the decode thread count, llama_context::thread_tune_feed) and the self-tuner (the expert cache's
// knobs, one at a time, src/llama-moecache-fork.cpp self_tune) both read token times, and each one's changes read as the other's signal: a self-tune slice
// counts a token only while the thread search is not sampling, and the drift watch does not restart the thread search while a self-tune cycle is open (its
// arms change token times by design). MiMo CUDA 12k/4k (b15807 37.9/38.5 t/s, upload_wait_tuned_first 34.5/33.6): UPLOAD_WAIT's 36-token slices
// ran inside the first thread search, then a drift restart (28.2 against 25.3 ms/token) ran inside SWAP_LEAD's slices; SWAP_LEAD -2, a clear 10% win on
// b15807, ended unsure after 8 slices each and stayed 0. The CPU/GPU split's A/B already runs on settled thread counts only (llama_moe_cache_split_feed_fork).
static inline bool tune_slice_counts(bool cycle_open, bool prefill, bool threads_quiet) { return cycle_open && !prefill && threads_quiet; }
static inline bool tune_drift_held(bool refilling, bool cycle_open) { return refilling || cycle_open; }

// The refill after a prompt is a phase of its own. The DDR gate (UPLOAD_WAIT: 3 the budget with its chunks, 2 or 1 the CPU phase; the upload
// worker in src/llama-moecache-fork.cpp) holds an upload while the CPU computes uncached experts, so a swap does not slow that phase. A refill upload pays a
// debt instead: each expert it puts back removes a CPU miss from every later token, so it goes at the link's rate, ungated; steady swaps keep the gate.
// refill_gated: --moe refill-gate=1 keeps the gate on refill uploads too, as before (the A/B arm: Vulkan refill gated vs ungated)
static inline int upload_gate_for(int gate, bool refill, bool refill_gated = false) { return refill && !refill_gated ? 0 : gate; }

// The self-tuner's stored verdicts for one knob (resume where the last server left off): its last `keep` clear verdicts, comma-separated, newest
// last. A server starts the knob at the most frequent of them, the newest on a tie; an unsure verdict is not kept (the value in use stays).
static inline void tune_history_push(std::string & h, double v, size_t keep = 8) {
    char b[32];
    snprintf(b, sizeof b, "%g", v);
    h += (h.empty() ? "" : ",") + std::string(b);
    while ((size_t) std::count(h.begin(), h.end(), ',') >= keep) { h.erase(0, h.find(',') + 1); }
}
static inline bool tune_history_pick(const std::string & h, double & v) {
    std::vector<double> xs;
    for (size_t a = 0; a <= h.size();) {
        size_t e = h.find(',', a);
        if (e == std::string::npos) { e = h.size(); }
        const std::string tok = h.substr(a, e - a);
        char * end = nullptr;
        const double x = strtod(tok.c_str(), &end);
        if (tok.empty() || end != tok.c_str() + tok.size()) { return false; }   // a damaged entry: no pick
        xs.push_back(x);
        a = e + 1;
    }
    int best = -1;
    for (size_t i = xs.size(); i-- > 0;) {   // newest first: a tie keeps the newest
        const int n = (int) std::count(xs.begin(), xs.end(), xs[i]);
        if (n > best) { best = n; v = xs[i]; }
    }
    return true;
}

// A model whose weights plus the reserve fit one card's free VRAM runs on that card: of the cards with the room the fastest (rate: their compute rates,
// measured at this start), and of cards within 3 % of it the one with the most free VRAM; or -1 (one card only, or no card holds it). By free VRAM alone
// (before) Qwen3.6 35B ran on a card limited to 100 W with 80 MB more free beside an unlimited one: 2958 i/s, 83 o/s against 6931 i/s, 165 o/s. A layer split runs the layers one card after the other at decode, so it only adds the copies between the cards (Inkling 2 Mini, two 3090s,
// 12k chat: 1074 i/s, 33.9 o/s split against 1372 i/s, 56.9 o/s on one card). The caller still probes the pass and the context on that card.
static inline int fits_one_card_pick(size_t model, size_t reserve, const size_t * free, int n, const double * rate = nullptr) {
    if (n < 2) { return -1; }
    for (int i = 0; rate && i < n; ++i) { if (!(rate[i] > 0.0)) { rate = nullptr; } }   // a card not measured: by free VRAM
    double top = 0.0;
    for (int i = 0; rate && i < n; ++i) { if (model + reserve <= free[i]) { top = std::max(top, rate[i]); } }
    int best = -1;
    for (int i = 0; i < n; ++i) {
        if (model + reserve > free[i] || (rate && rate[i] * 1.03 < top)) { continue; }
        if (best < 0 || free[i] > free[best]) { best = i; }
    }
    return best;
}

// The expert cache holds layers with gate, up and down expert tensors (llama_moe_cache_init_fork); a model file has them where a tensor name holds
// ffn_gate_exps, or the merged ffn_gate_up_exps of Inkling 2 (the cache splits it in place into gate and up halves at its start), not ffn_gate_chexps.
// an expert tensor the cache holds: the gate, a merged gate_up, or the up of a gateless FFN (Ergo, ReLU^2: up and down only; without it Ergo counted as not
// cacheable and the dense spill never ran on the 8 GB laptop's 8 GB card)
static inline bool moe_cache_holds_tensor(const char * name) { return strstr(name, "ffn_gate_exps") != nullptr || strstr(name, "ffn_gate_up_exps") != nullptr || strstr(name, "ffn_up_exps") != nullptr; }
// --moe mode=cache is forced only on a model the cache can hold (cacheable_bytes: its gate expert bytes). Without one the cache placement left every expert
// in RAM with 0 cache slots: Inkling 2 Mini on one card before the split, --moe on, decode 31.5 o/s against 79 without it.
static inline bool moe_mode_cache_forced(const char * mode, size_t cacheable_bytes) { return mode && std::string(mode) == "cache" && cacheable_bytes > 0; }

// Arm A or arm B of a measured choice (p, g: ms per prompt / answer token of each arm's last long request): an arm without a record is tried
// first (A before B); with both, the smaller total time for n_p prompt plus n_g answer tokens wins. True: A.
static inline bool measured_ab_pick(bool have_a, double pa, double ga, bool have_b, double pb, double gb, double n_p, double n_g) {
    if (!have_a) { return true; }
    if (!have_b) { return false; }
    return n_p * pa + n_g * ga <= n_p * pb + n_g * gb;
}

// Prompt pass hill-climb (llama_moe_ubadapt_next_fork): tps = measured prompt tokens/s per pass size, base = the size the climb stands on (updated here).
// A measured size replaces the base only when > 5% faster than it. An untried neighbour is tried only when this call can measure it: a call counts for a
// size only at 2+ of its passes. Qwen3.6 split: calls of 6912 tokens never measured 4096, so 4096 stayed "untried" and ran every call
// (1458-1588 i/s against 2048's 1597-1617). Returns the size this call runs.
// The micro-batch pipeline's share of one card's time: P passes of a call over n cards take (P + n - 1) / n pass times against P.
static inline double pipe_fill(double P, int n) { return n > 1 ? (P + n - 1) / (n * std::max(1.0, P)) : 1.0; }
// stages: the cards the micro-batch pipeline runs a call's passes over (1: none). An untried double is tried only when the estimate from the base's
// measured call says it does not lose: a pass's tokens cost the same at both sizes, so the call's time follows pipe_fill of the equal passes each runs
// (Qwen3.6 12k two 3090s, rows 37338-41: 7 passes of 1963 at 8831 t/s, the tried 4 passes of 3435 ran 7653 t/s; estimated 8074). skip_ub,
// skip_tps: the size left untried and its estimate (0 when none).
// shortcut: no fixed cost per pass (a pass of 2048+ tokens is compute bound), so under the pipeline a bigger pass never wins on the estimate; add the
// per-pass weight read when two measured sizes show a bigger pass winning there.
static inline uint32_t ub_climb_step(const std::map<uint32_t, double> & tps, uint32_t & base, uint32_t n_tokens, uint32_t ceil, bool more, int stages = 1,
                                     uint32_t * skip_ub = nullptr, double * skip_tps = nullptr) {
    if (skip_ub) { *skip_ub = 0; }
    if (skip_tps) { *skip_tps = 0.0; }
    double bt = tps.count(base) ? tps.at(base) : 0.0;
    if (bt <= 0.0) { return base; }   // the base is measured first
    // suspect: a size has to be 5 % faster than the one before: three sizes, each 4 % faster, are never taken. It should be the measured spread.
    for (const auto & kv : tps) { if (kv.first <= ceil && kv.second > bt * 1.05) { base = kv.first; bt = kv.second; } }
    if (base * 2 <= ceil && n_tokens >= 4 * base && !tps.count(base * 2)) {
        const double pb = std::ceil((double) n_tokens / base), pn = std::ceil((double) n_tokens / (base * 2));
        const double est = bt * pipe_fill(pb, stages) / pipe_fill(pn, stages);
        if (est >= bt) { return base * 2; }
        if (skip_ub) { *skip_ub = base * 2; }
        if (skip_tps) { *skip_tps = est; }
    }
    if (more && base / 2 >= 512 && !tps.count(base / 2)) { return base / 2; }
    return base;
}

// One request updates its placement's record (common_place_record): the prompt time from 1024 prompt tokens, the answer time from 128 answer tokens
// (short ones are noise). An untimed phase stays -1.
static inline void place_record_update(double & p, double & g, double & np, double & ng, double p_ms, int n_p, double g_ms, int n_g) {
    if (n_p >= 1024 && p_ms > 0) { p = p_ms; np = n_p; }
    if (n_g >= 128 && g_ms > 0)  { g = g_ms; ng = n_g; }
}

// A stored record (place_read) counts as that arm's measurement when either phase was timed. Earlier both had to be: a chat server's prompts
// stay under 1024 tokens, so its arm never counted and every start ran the same first pick again.
static inline bool place_record_counts(double p, double g) { return p > 0 || g > 0; }

// The totals (ms) one card (t1) and the layer split (t2) are compared on for n_p prompt plus n_g answer tokens (p, g: ms per prompt / answer token,
// 0 or less = not timed): a phase counts only when both arms timed it.
static inline void place_totals(double p1, double g1, double p2, double g2, double n_p, double n_g, double & t1, double & t2) {
    const double wp = p1 > 0 && p2 > 0 ? n_p : 0, wg = g1 > 0 && g2 > 0 ? n_g : 0;
    t1 = wp * p1 + wg * g1;
    t2 = wp * p2 + wg * g2;
}

// One card or the layer split for a model that fits one card is measured, not guessed: the split runs prompt passes pipelined over both cards and on
// power-capped cards each card decodes its half faster (Qwen3.6 two 3090s 12k/1k: split 8400 i/s 160 o/s, one card 6200 i/s 151 o/s), while
// Inkling 2 Mini loses on the split (above). One start runs one placement, so a cold state (every -cs gate cell, a new user's first start) cannot time
// both: it runs the stock layer split, the release's default, and the next start tries one card once (one card first lost the gate: relgate1k
// Qwen3.6 13744/1024 cold on one card 5810 i/s 152.5 o/s against the release's split 8133 i/s 159.7 o/s). With both, the smaller total (place_totals)
// wins and a tie keeps the split. True: one card.
// est_one: the estimator's pick (place_estimate_pick), which a cold state runs first now (before: always the split, and Inkling 2 Mini lost
// 40% decode on its first start).
static inline bool place_one_card_pick(bool have_one, double p1, double g1, bool have_split, double p2, double g2, double n_p, double n_g, bool est_one) {
    if (!have_one && !have_split) { return est_one; }   // nothing measured: the estimate's pick runs first
    if (!have_split) { return false; }   // one card measured only: the split's one try
    if (!have_one) { return true; }      // the split measured, one card not: one card's one try
    double t1 = 0, t2 = 0;
    place_totals(p1, g1, p2, g2, n_p, n_g, t1, t2);
    return t1 < t2;
}

// The estimate behind a cold start's placement (place_one_card_pick's est_one), from what is known before the model loads. What the layer split costs or
// saves against one card, found from the server logs (two 3090s):
//   - Inkling 2 Mini 12k/1k: the split's arm was not a clean split. The fitter left 6.2 GiB of expert weights in RAM (rule=ts 11/37, tensor overrides 1,
//     host weights read 6.7 GiB against 0.5 on one card), so every prompt pass uploaded them (+0.15 ms a prompt token) and every answer token read the
//     used experts of those layers on the CPU (+11.2 ms a token, 25.5 against 14.3). CUDA graphs ran in both arms (graphs reused 1021 each).
//   - Qwen3.6 35B-A3B: nothing in RAM, so the stock pipeline runs the prompt passes of a call on both cards at once (8195 against 5810 i/s at 13744
//     tokens); one hop of a token's activations between the cards is a few KB, not weighed; decode within 5% either way.
// in.host_bytes: weight bytes the fitter leaves in RAM for the split (0: every weight on the cards; one card's arm fits by the fits_one_card_pick check).
// in.used_share: share of those bytes one answer token reads (experts used / experts, 1 for a dense model). in.ram_gbs, in.link_gbs: the machine probes
// (RAM read, slowest card's upload). in.pass_tokens, in.passes_per_call: the split's micro-batch and n_batch / n_ubatch. p1, g1, p2, g2: measured ms a
// token of an arm, -1 when not measured; the other arm is derived from it.
struct place_est_in {
    double host_bytes = 0, used_share = 1, ram_gbs = 0, link_gbs = 0, pass_tokens = 512, passes_per_call = 1;
    int    n_cards = 2;
    double p1 = -1, g1 = -1, p2 = -1, g2 = -1;
};
// The estimate: split prompt = one card's * f + sp, split decode = one card's + sg (ms a token). f: the pipeline's share of the time, P passes of a call
// over n cards take (P + n - 1) / n pass times against P; the stock pipeline is off when weights stay in RAM (tensor overrides), so f = 1 then.
// sp: each pass uploads the RAM weights once. sg: each answer token reads its share of them at RAM speed (a floor: the CPU's own compute and the
// per-layer hand-off are left out, Inkling measured 11.2 ms against 3.7 estimated). p1/g1 unknown (-1) when neither arm was measured.
struct place_est { double f = 1, sp = 0, sg = 0, p1 = -1, g1 = -1, p2 = -1, g2 = -1; };
static inline place_est place_estimate(const place_est_in & in, double n_p) {
    place_est e;
    const bool pipe = in.host_bytes <= 0 && in.n_cards > 1;
    const double P = std::max(1.0, std::min(in.passes_per_call, std::ceil(std::max(1.0, n_p) / std::max(1.0, in.pass_tokens))));
    e.f  = pipe ? pipe_fill(P, in.n_cards) : 1.0;
    e.sp = in.host_bytes > 0 && in.link_gbs > 0 ? in.host_bytes / (in.link_gbs * 1e6) / std::max(1.0, in.pass_tokens) : 0.0;
    e.sg = in.host_bytes > 0 && in.ram_gbs > 0 ? in.host_bytes * in.used_share / (in.ram_gbs * 1e6) : 0.0;
    e.p1 = in.p1 > 0 ? in.p1 : in.p2 > 0 ? (in.p2 - e.sp) / e.f : -1;
    e.g1 = in.g1 > 0 ? in.g1 : in.g2 > 0 ? in.g2 - e.sg : -1;
    e.p2 = in.p2 > 0 ? in.p2 : e.p1 > 0 ? e.p1 * e.f + e.sp : -1;
    e.g2 = in.g2 > 0 ? in.g2 : e.g1 > 0 ? e.g1 + e.sg : -1;
    return e;
}
// The split's estimated total minus one card's (ms) for n_p prompt and n_g answer tokens. An unknown base prompt time counts only the RAM uploads: the
// pipeline's saving is then left out, it only ever favours the split, which a tie keeps.
static inline double place_estimate_gap(const place_est & e, double n_p, double n_g) {
    return n_p * ((e.p1 > 0 ? e.p1 * (e.f - 1) : 0.0) + e.sp) + n_g * e.sg;
}
// True: the estimate picks one card (the split is slower); a tie keeps the stock layer split.
static inline bool place_estimate_pick(const place_est & e, double n_p, double n_g) { return place_estimate_gap(e, n_p, n_g) > 0; }

// The estimate's reason in plain words: both arms' estimated ms a token (one card's unknown before a run: then the split's as one card's plus the cost).
static inline std::string place_estimate_why(const place_est & e, double n_p, double n_g) {
    char b[400];
    const double gap = place_estimate_gap(e, n_p, n_g);
    if (e.p1 > 0 && e.g1 > 0) {
        snprintf(b, sizeof b, "estimated for %.0f prompt + %.0f answer tokens: one card %.3f ms a prompt token, %.2f ms an answer token (%.1f s), layer split "
            "%.3f / %.2f ms (%.1f s)", n_p, n_g, e.p1, e.g1, (n_p * e.p1 + n_g * e.g1) / 1000, e.p2, e.g2, (n_p * e.p2 + n_g * e.g2) / 1000);
    } else {
        snprintf(b, sizeof b, "estimated for %.0f prompt + %.0f answer tokens: layer split = one card's prompt x %.3f + %.4f ms a token (weights in RAM "
            "uploaded per pass), decode + %.2f ms a token (their used share read from RAM): split %+.1f s against one card%s", n_p, n_g, e.f, e.sp, e.sg,
            gap / 1000, gap > 0 ? "" : " (a tie keeps the stock split)");
    }
    return b;
}

// The estimate was wrong when the measured totals (t1 one card, t2 split, ms) pick the other arm by more than the noise: 5%, the floor the moe placement's
// measured pick uses (moe_auto_pick), since one record per arm gives no spread.
static inline bool place_estimate_wrong(bool est_one, double t1, double t2) {
    const double bar = 0.05 * std::max(1e-9, std::min(t1, t2));
    return est_one ? t2 + bar < t1 : t1 + bar < t2;
}
// The plain line for a wrong estimate, with every input, so the case becomes a unit test (tests/test-estimate-fork.cpp, "place estimate").
static inline std::string place_estimate_wrong_line(const place_est_in & in, const place_est & e, double n_p, double n_g, double t1, double t2) {
    char b[640];
    snprintf(b, sizeof b, "placement estimate was wrong: it picked %s, predicted split minus one card %+.2f s for %.0f prompt + %.0f answer tokens "
        "(split prompt = one card x %.3f + %.4f ms, decode + %.2f ms), measured one card %.2f s, split %.2f s; inputs: host_bytes %.0f used_share %.5f "
        "ram_gbs %.2f link_gbs %.2f pass_tokens %.0f passes_per_call %.0f n_cards %d", place_estimate_pick(e, n_p, n_g) ? "one card" : "the layer split",
        place_estimate_gap(e, n_p, n_g) / 1000, n_p, n_g, e.f, e.sp, e.sg, t1 / 1000, t2 / 1000, in.host_bytes, in.used_share, in.ram_gbs, in.link_gbs,
        in.pass_tokens, in.passes_per_call, in.n_cards);
    return b;
}

// The placement decision line (decide_fork "placement") for pick `one` on these records. It says "measured" only when both arms have a record; one arm's
// record is "timed", and a phase it lacks is "not timed". The cold start's line in the relgate1k miss said "one card vs layer split is
// measured" with nothing timed. common.cpp puts the card and the model's fit in front of a one-card reason.
struct place_line { std::string label, why; };
// est_why: the estimate's reason (place_estimate_why), the reason of a cold start.
static inline place_line place_pick_line(bool one, bool have_one, double p1, double g1, bool have_split, double p2, double g2, double n_p, double n_g, const std::string & est_why) {
    auto rates = [](double p, double g) {
        char b[48];
        std::string s = "prompt not timed";
        if (p > 0) { snprintf(b, sizeof b, "%.0f i/s", 1000 / p); s = b; }
        if (g > 0) { snprintf(b, sizeof b, ", %.1f o/s", 1000 / g); s += b; } else { s += ", answer not timed"; }
        return s;
    };
    place_line r;
    r.label = std::string(one ? "one card" : "layer split") + (have_one && have_split ? " (measured)" : have_one || have_split ? " (tried once)" : " (estimated)");
    if (!have_one && !have_split) {
        r.why = "nothing timed yet: " + est_why + "; the other placement is tried on the next start";
    } else if (!have_one) {
        r.why = "layer split timed (" + rates(p2, g2) + "), one card not yet: tried once";
    } else if (!have_split) {
        r.why = "one card timed (" + rates(p1, g1) + "), the layer split not yet: tried once";
    } else {
        double t1 = 0, t2 = 0;
        place_totals(p1, g1, p2, g2, n_p, n_g, t1, t2);
        char b[160];
        snprintf(b, sizeof b, "for %.0f prompt + %.0f answer tokens (a phase counts when both timed it): one card %.1f s", n_p, n_g, t1 / 1000);
        r.why = b + (" (" + rates(p1, g1) + "), layer split ");
        snprintf(b, sizeof b, "%.1f s", t2 / 1000);
        r.why += b + (" (" + rates(p2, g2) + ")");
    }
    return r;
}

// The stream variant (ring, mix, layer parallel) a dense split pass runs inside: a split pass teaches only the split planner, so the one-card arms' draws
// never learn which variant the split runs best with (GLM 3.5: mix and layer parallel both n=0, drawn every call). took[i] = the split pass
// time measured with variant i at this size (0 = never ran), ok[i] = allowed this call. An untried allowed variant first (in order), else the fastest; -1 none.
// shortcut: one sample per variant decides (the last pass of the size); upgrade to the posterior per variant if split passes prove noisy.
// est[i] (may be null): the variant's one-card estimate. With it an untried variant is tried only where its estimate is not above the best measured
// variant's (the lowest estimate first when none ran): Qwen3.8 12k q8_0 KV, layer parallel tried untried, 6.01 s against the stream's 5.10 s.
// The dense split's time per token by call size and stream variant (0 stream, 1 mix, 2 layer parallel), read back as one row of 3 for split_variant_pick. Was a
// [variant][size] table read as [size]: the row of a size past 2 lay beyond the table and every split call saw "0 = not run yet", so mix and layer
// parallel under the split were drawn on every call and never measured (Qwen-Next, Qwen3.8, GLM 30k logs). Per token, not per pass (until):
// a size class spans 2x, and a variant last measured on the smaller call of the class won by its size (Hy4 12k: layer parallel at 467
// tokens in 2.7 s lost to the stream at 300 tokens in 2.0 s, 5.8 against 6.7 ms a token). put takes the call's time and tokens.
struct pp_split_took {
    double us[32][3] = {};
    static int bucket(double n) { int b = 0; while (b < 31 && n >= (double) (2ull << b)) { ++b; } return b; }
    void put(double n, int variant, double call_us) { if (variant >= 0 && variant < 3 && n > 0.0) { us[bucket(n)][variant] = call_us / n; } }
    const double * at(double n) const { return us[bucket(n)]; }
};
// A path's measured pass time at a pass of n tokens, through its measured points (one per size class in size order: tokens and us of a pass; n <= 0 unset):
// linear between two points; past the last one on through the last two (a pass has a fixed part), with one point in proportion; below the first one in
// proportion, as pp_scaled_us does from a smaller size. Earlier a call below the first point got that point's whole time: a chain measured at
// 300 tokens stood at its 300-token time for a 260-token call, 15% over a stream measured at 260, in the sizes where the switch between them falls.
struct pp_took_pt { double n = 0.0, us = 0.0; };
static inline double pp_took_interp(const pp_took_pt * pts, int npts, double n) {
    double n0 = 0.0, u0 = 0.0, n1 = 0.0, u1 = 0.0;
    for (int i = 0; i < npts; ++i) {
        const pp_took_pt & p = pts[i];
        if (p.n <= 0.0) { continue; }
        if (n <= p.n) { return n0 > 0.0 ? u0 + (p.us - u0) * (n - n0) / (p.n - n0) : p.us * n / p.n; }
        n1 = n0; u1 = u0;
        n0 = p.n; u0 = p.us;
    }
    // above the last point: on through the last two, a pass has a fixed part (Qwen3.6: 281 ms at 606 tokens scaled from zero said 407 ms at 902, it took 340, and the mix lost a size it won)
    return n1 > 0.0 && u0 > u1 ? u0 + (u0 - u1) * (n - n0) / (n0 - n1) : n0 > 0.0 ? u0 * n / n0 : 0.0;
}
// The compute floor of a prompt call of n tokens (no path beats the compute itself). A pass takes no less time with more tokens, and a token costs no less
// in a shorter pass (fewer tokens per expert leave the matmuls emptier), so a measured pass of s tokens at c us a token bounds any call of n tokens from
// below by c x min(n, s), however the call is cut into passes (the sum of min(s_i, s) is at least min(n, s)); the floor is the largest such bound. Each
// size class keeps its pass with the least compute per token (pts[i].us: us a token; noise errs low, a slower night pass never raises it). Until
// the floor was the last calls' blended compute per token times n: after three 157-token calls at 5.3-5.8 ms a token, Qwen-Next IQ4_XS
// priced a 303-token call at no less than 1747 ms (planner_guardpass, prompt path rotation), above the measured mix (1250), layer parallel (1286),
// decode chain (1447) and prompt chain (1497): five arms tied at the floor, and the trial went to the widest, k x1 (2280 ms).
static inline double pp_compute_floor(const pp_took_pt * pts, int npts, double n) {
    double f = 0.0;
    for (int i = 0; i < npts; ++i) { if (pts[i].n > 0.0 && pts[i].us > 0.0) { f = std::max(f, pts[i].us * std::min(n, pts[i].n)); } }
    return f;
}
static inline void pp_compute_floor_add(pp_took_pt & slot, double s, double c) {
    if (s > 0.0 && c > 0.0 && (slot.n <= 0.0 || c < slot.us)) { slot.n = s; slot.us = c; }
}
static inline int split_variant_pick(const double * took, const bool * ok, int n, const double * est = nullptr) {
    int best = -1;
    for (int i = 0; i < n; ++i) {
        if (!ok[i]) { continue; }
        if (took[i] <= 0.0) { if (!est) { return i; } continue; }
        if (best < 0 || took[i] < took[best]) { best = i; }
    }
    if (!est) { return best; }
    int tr = -1;   // the untried variant with the lowest estimate, not above the best measured one's
    for (int i = 0; i < n; ++i) {
        if (!ok[i] || took[i] > 0.0) { continue; }
        if ((best < 0 || est[i] < est[best]) && (tr < 0 || est[i] < est[tr])) { tr = i; }
    }
    return tr >= 0 ? tr : best;
}

// The prompt paths of the moe-cache planner (llama_moe_cache_pp_decide_fork), here so its rules and its pick are pure functions (tests/test-crossover-fork.cpp).
// PP_RING: the stream, every expert staged on the fastest link's card. PP_MIX: the stream with the prompt mix. PP_DEC: the decode chain. PP_K + i: the stream with predicted staging, q2 up to 2^i x a token's picks.
// PP_LP: the stream layer parallel, each card its own layers' experts (staging=0 only).
enum { PP_RING = 0, PP_MIX = 1, PP_CHAIN = 2, PP_DENSE = 3, PP_DEC = 4, PP_K = 5, PP_KN = 8, PP_LP = PP_K + PP_KN, PP_PATHS = PP_LP + 1 };
// A path's share of that floor: the mix and layer parallel compute on two cards, so one card's compute bounds them by half (Qwen-Next IQ4_XS 303 tokens:
// the mix took 1250 ms against 1348 ms of one card's measured compute at that size). shortcut: two cards assumed (both paths need a slower card); with
// three cards the bound is a third: count the cards the path runs on when a third card joins these paths.
// suspect: a half holds for two equal cards. Beside a card at a lower power limit the floor is too low and a path is tried that cannot win. It should be the fastest card's
// speed over the sum of the speeds.
static inline double pp_compute_floor_of(int path, double floor_us) { return path == PP_MIX || path == PP_LP ? 0.5 * floor_us : floor_us; }
static constexpr double PP_MIX_COLD = 4096.0;   // below it the prompt mix competes on its mean from the first request, above it only a trial (shortcut: a fixed size, the data has wins to 4.5k and losses at 12k; compute it from the cross-card traffic when 5-10k is measured)
static constexpr double PP_MIN_BATCH = 32.0;   // GGML_OP_OFFLOAD_MIN_BATCH's default: under it a pass's experts run on the CPU, whichever path was planned
// whether a prompt call of n1 tokens a pass teaches its path's model. A call under PP_MIN_BATCH ran a chain by rule (pp_path_rules), not by the posterior, and its
// time is the fixed cost of one small call: the prompt chain learned from the 4-token call after a 13k prompt (Qwen4, 8 GB limits, rc3c) and
// priced the next 13k prompt at 4.2 s against 6.0 s for the stream that had run it in 5.4 s; the prompt chain took 10.8 s (1273 against 2565 i/s)
static inline bool pp_call_teaches(double n1) { return n1 >= PP_MIN_BATCH; }

// The planner's rules over the paths of a prompt call of n tokens, before the engine's own strike-outs (staging=0, the pool's refusals, the router switch).
// ok: the candidates in, the paths left out. mu: the means; kn: rls_known per path; runs: the passes each path's model learned from; xo: R1's crossover (the measured
// max-batch, the calculated chain crossover up to 256 tokens above it); chain_sw: the router switch decides the prompt chain (pp_switch_pick); busy: uploads
// under way. Out: known (ran at comparable features: the arms a trial is weighed against) and tonly (a trial only, never a mean pick), rls_voi_pick's inputs.
static inline void pp_path_rules(double n, double xo, bool chain_sw, bool busy, const double * mu, const int * runs, const bool * kn, bool * ok, bool * known, bool * tonly) {
    // a call under the GPU's smallest expert batch (GGML_OP_OFFLOAD_MIN_BATCH, 32 tokens) streams nothing: its expert matmuls run on the CPU, each expert read from the pool or the SSD. The prompt's
    // 4-token tail took 1.1 s on GLM 3.5 and 1.7 s on DeepSeek that way, 0.5 and 0.3 s on the decode chain: about 10% of a 3k prompt. A chain whenever one can run.
    if (n < PP_MIN_BATCH && (ok[PP_CHAIN] || ok[PP_DEC])) {
        for (int p = 0; p < PP_PATHS; ++p) { if (p != PP_CHAIN && p != PP_DEC) { ok[p] = false; } }
    }
    for (int p = 0; p < PP_PATHS; ++p) { known[p] = ok[p] && kn[p]; }
    // R1 (fork/docs/planner-crossovers.md): above the MEASURED CPU crossover g_mb_auto (the release's max-batch, experts / picks) the chains are no
    // cold pick - no logged class on Qwen3.6/3.8, GLM, MiMo has a chain win there (-97% to -308%), DeepSeek only below 3k. There they are a trial
    // against an arm known here, and a chain measured here (known) competes on its mean. (a448602c58 had dropped this as a ballpark; the
    // ballpark was the calculated dec_max, this is the measured one.)
    for (const int p : { PP_CHAIN, PP_DEC }) {
        // the router path has no CPU side to run away with (the 1170 s below was the decode chain): with the switch on, time per token decides it at any size
        // (Qwen3.8-Flash-Next IQ4_XS, 512-token passes: router 2.9-3.0 ms per token against the stream's 3.6-3.8, never tried past 256 under this rule)
        if (p == PP_CHAIN && chain_sw) { continue; }
        if (ok[p] && n > xo && !known[p]) { ok[p] = false; }   // no trial past the crossover: MiMo 64k warm, a 16384-token decode chain trial calculated 8.6 s took 1170 s (the stream known, so the old test let it run)
    }
    // R1's mirror: at or below that crossover the chains are the cold pick, so an arm that streams and never ran here is no trial there, while a chain can
    // run. DeepSeek 117 tokens (third start of two builds): two decode chain samples of 3.7 s left a mean of 14.2 s (the first sample's error
    // went to the coefficient of the calculated time, which then read 4.4 s instead of 1.1), an unknown stream, k x1 drew 3.5 s and took 29.5 s (49 GB
    // read from the SSD). A stream measured here competes on its mean at any size.
    if (ok[PP_DEC] || ok[PP_CHAIN]) {
        for (int p = 0; p < PP_PATHS; ++p) { if (p != PP_CHAIN && p != PP_DEC && ok[p] && !known[p] && n <= xo) { ok[p] = false; } }
    }
    // The predictions compete on their calculated upload, the lowest k first: it stages the least,
    // a higher k only after it ran. The mix competes on its mean up to PP_MIX_COLD (auto rows: MiMo 418 tokens 3018 ms against the stream's 3834, 1016 tokens 3187
    // against 3907; Qwen3.8 IQ3 1.5-4.5k +18-47%, GLM 3.5 2.3k +10%); past it a mix that never ran here is a trial only, never a mean pick: its prior is the stream's (means
    // equal to noise, rampool12 rows 23784-23789) and the cross-card traffic grows with the tokens (MiMo 12k 495 against 933 t/s, DS 12k 304 against 530)
    for (int p = 0; p < PP_PATHS; ++p) { tonly[p] = p == PP_MIX && runs[p] == 0 && n > PP_MIX_COLD; }
    // The mix's freeze drops the uploads not started yet (llama_moe_cache_pp_freeze_fork, pp_settle), as the prompt chain's graph does: right after a start that is the hot set on its
    // way, and the fast card stays cold for the session (forced mix cells, Qwen3.8: 24% of the asked experts found on it against 44%, every pass slower than the stream).
    // So no try of a mix not known here while uploads run; a known one keeps its mean.
    if (busy && ok[PP_MIX] && !known[PP_MIX]) { ok[PP_MIX] = false; }
    // a higher k only after the one below ran, and held up: a never-run rung above a rung whose mean is over the best known here is no better bet (its
    // price is the stream's posterior with the stream's spread, so each rung stayed a wide unknown and paid its trial as the calls of the size grew: the
    // Qwen3.8 IQ4_XS 13782 closed loop ran k x1, x2, x4, x8, x16 in five requests, each 14% slower than the stream). A rung that ran keeps its mean.
    double best = -1.0;
    for (int p = 0; p < PP_PATHS; ++p) { if (ok[p] && known[p] && (best < 0.0 || mu[p] < best)) { best = mu[p]; } }
    for (int p = PP_K + 1; p < PP_K + PP_KN; ++p) {
        if (ok[p] && (runs[p - 1] == 0 || (runs[p] == 0 && best >= 0.0 && mu[p - 1] > best))) { ok[p] = false; }
    }
}

// The pick among the paths left: deterministic, the lowest mean among the paths known here, a trial only where its stake pays over the R calls of this
// size so far (rls_voi_pick over the means mu and variances var; planner-simple/learned, replacing the Thompson draws that lost rows 23768/23769).
// split_took: the dense split's passes of this size per stream variant (ring, mix, layer parallel), nullptr while the split did not run this size.
// drawn: the path the split's own passes replaced (-1: none); why: the decision line's reason.
struct pp_pick_out { int pick = -1; bool trial = false; int best_mu = -1; int drawn = -1; const char * why = ""; };
// The one-card path of a call (what it runs when the dense split does not take it, and the one-card side the split planner weighs it against):
// the path the means picked, not the split's stream variant put in its place. The split planner priced Hy4's 470-token call against that variant (the
// stream, 2.75 s on its model) where layer parallel had taken 2536 ms and the mix 2562 at this size, so the split took the call and ran 2889 ms
// (planner_guardpass, prompt path rotation; the same at 468-475 tokens, 0.3 s a call).
static inline int pp_one_card_pick(const pp_pick_out & o) { return o.drawn >= 0 ? o.drawn : o.pick; }
static inline pp_pick_out pp_pick(const double * mu, const double * var, const bool * ok, const bool * known, const bool * tonly, double R, const double * split_took) {
    pp_pick_out o;
    o.pick    = rls_voi_pick(mu, var, ok, PP_PATHS, R, &o.trial, known, tonly);
    o.best_mu = rls_argmin(mu, ok, PP_PATHS);
    // a stream whose mean is no lower than the prompt chain's saves nothing and still copies whole layers: the chain (Inkling-2-Mini, every expert on the
    // card, first call of 47 tokens: every mean 0, the tie went to the stream by its index, 1173 ms against the chain's 434)
    if (!o.trial && o.pick == PP_RING && ok[PP_CHAIN] && mu[PP_CHAIN] <= mu[PP_RING]) { o.pick = PP_CHAIN; }
    if (o.best_mu == PP_RING && ok[PP_CHAIN] && mu[PP_CHAIN] <= mu[PP_RING]) { o.best_mu = PP_CHAIN; }
    // the dense split ran this size: its pass teaches no one-card arm, so a stream variant drawn here is never answered (GLM 3.5: mix and layer
    // parallel drawn at n=0 on every call, layer parallel 61.6 s against mix 59.9). The variant comes from the split passes measured per variant instead.
    if (split_took && (o.pick == PP_RING || o.pick == PP_MIX || o.pick == PP_LP)) {
        const int vp[3] = { PP_RING, PP_MIX, PP_LP };
        const bool vok[3] = { ok[PP_RING], ok[PP_MIX], ok[PP_LP] };
        const double vest[3] = { mu[PP_RING], mu[PP_MIX], mu[PP_LP] };
        const int v = split_variant_pick(split_took, vok, 3, vest);
        if (v >= 0) {   // the split's own passes decide, not the means: the reason said "lowest mean among the paths known here" (Qwen3.6 1280), also when they pick the drawn path
            if (vp[v] != o.pick) { o.drawn = o.pick; o.pick = vp[v]; }
            o.trial = false;
            o.why = split_took[v] <= 0.0 ? "the dense split's stream variant not run at this size yet, tried first" : "the dense split's fastest stream variant at this size";
            return o;
        }
    }
    // with no path known here the pick is the lowest mean outside the trial-only paths (rls_voi_pick), and the lower mean a trial-only one's: the
    // reason said "among the paths known here" (Qwen3.8 IQ4_XS 13782 cold: layer parallel 22640 ms, the mix 22639, nothing ran)
    bool any_known = false;
    for (int p = 0; p < PP_PATHS; ++p) { any_known = any_known || (ok[p] && known[p]); }
    o.why = o.trial ? "trial: its expected gain over the calls of this size beats its expected loss" : o.pick == o.best_mu ? "lowest mean"
          : any_known ? "lowest mean among the paths known here" : "lowest mean outside the trial-only paths: no path is known at this size yet";
    return o;
}

// R1's crossover: past it a chain that never ran at this size is no trial (pp_path_rules). mb_auto: the measured CPU crossover (experts / picks); dec_max:
// the largest pass the chains are calculated to win. Capped at 256 tokens (the forced sweep's crossover on MiMo and GLM) while no pass has
// measured the compute: dec_max then rests on the calculated compute, a lower bound, and said thousands where a chain lost.
static inline double pp_r1_crossover(double mb_auto, double dec_max, bool compute_measured) {
    return std::max(mb_auto, std::min(dec_max, 256.0));   // the cap stays with a measured compute too: Qwen3.6 16k at 4 GB, the stream calculated 7064 ms against 3428 measured put dec_max at the whole 8032-token pass, the chain then ran it at 2277 i/s against the stream's 2988 (rows 48194-48200)
}
// --moe pp-check=2: the option of the next prompt call (the planner's own, then each path forced in turn: stream, prompt chain, decode chain, mix, layer
// parallel, the predictor at 1, 2 and 4 x the picks). call: the calls so far, advanced here. The mix and layer parallel exist only with a slower card beside
// the fastest (a forced layer parallel on one card crashed the server, Qwen3.8 / Qwen3-Next / ERNIE / Qwen4 at 8 GB); a predictor rung only
// below k_max (the largest 2^i x picks short of all experts, 0: no k arm, every expert on the card). nullptr: the planner decides.
// --moe pp-check=2: which prompt calls take the next option. A grow turn of n tokens is followed by a tail call of a few tokens; when the tail took a
// slot too, a 9-option rotation gave the big calls only every second option (the 8 GB laptop Inkling: no planner time at 201-5118 tokens, k1/k2/k4 never on a
// big call). Calls under 8 tokens run the planner's pick and leave the rotation where it is.
// What the prompt chain's pass costs beyond its own time when uploads are queued: it drops the ones not started (pp_settle), and the experts they were
// bringing are uploaded again when a later call asks for them. Refills after a prompt are left out: they are queued again after the call anyway. Their bytes over their links' rates. Was a rule: any upload under way kept the chain out
// of every call, so the calls of 34-471 tokens went to the decode chain or a stream (Qwen3.8 303 tokens: chain 1400 ms, the planner's stream, k x1 1792;
// Qwen-Next 471: 1839 against 2180; Qwen4 67: 164 against 236).
static inline double pp_dropped_upload_us(const double * bytes, const double * bytes_per_us, size_t n) {
    double us = 0.0;
    for (size_t i = 0; i < n; ++i) { if (bytes_per_us[i] > 0.0) { us += bytes[i] / bytes_per_us[i]; } }
    return us;
}
// The share of a layer's experts a prompt call touched, measured on every call (the router's picks: distinct experts / experts, the mean over the call's
// layers). No prediction: the smallest call that touched at
// least the share sets the size from which calls stream; under it they take a chain. Until a call reaches it the planner decides alone.
struct pp_touch_obs { double sum = 0.0, layers = 0.0, tokens = 0.0, n_at = 0.0; };
static inline void pp_touch_layer(pp_touch_obs & o, double tokens, double used, double experts) {
    if (experts <= 0.0) { return; }
    o.sum += used / experts; o.layers += 1.0; o.tokens = std::max(o.tokens, tokens);
}
// the call ended: its mean share against the trigger; returns the size from which calls stream (0: none yet)
static inline double pp_touch_call_end(pp_touch_obs & o, double share) {
    if (o.layers > 0.0 && o.tokens >= 2.0 && o.sum / o.layers >= share) { o.n_at = o.n_at > 0.0 ? std::min(o.n_at, o.tokens) : o.tokens; }
    o.sum = 0.0; o.layers = 0.0; o.tokens = 0.0;
    return o.n_at;
}
// the path by that size: at or past it a stream (the planner's stream variant stays: plain, mix, layer parallel, a predictor rung), under it a chain (the
// planner's chain stays: prompt or decode chain). n_at 0: the planner's pick as it is. took (us per path at this call size, 0: never ran here; nullptr: none):
// a replacement that ran slower here than the planner's pick does not replace it. Hy4 1k: a 555-token call touched 80% of the experts, so every
// 258-263-token call was turned from mix (1661-1704 ms measured) to a chain (1890-2136 ms measured), about 0.4 s lost per call.
static inline int pp_touch_pick(int pick, double n, double n_at, const bool * ok, const double * took = nullptr) {
    if (n_at <= 0.0 || pick < 0) { return pick; }
    auto slower = [&](int r) { return took && took[r] > 0.0 && took[pick] > 0.0 && took[r] > took[pick]; };
    const bool streams = pick == PP_RING || pick == PP_MIX || pick == PP_LP || (pick >= PP_K && pick < PP_K + PP_KN);
    if (n >= n_at) { return !streams && ok[PP_RING] && !slower(PP_RING) ? PP_RING : pick; }
    if (streams) {
        const int r = ok[PP_CHAIN] ? PP_CHAIN : ok[PP_DEC] ? PP_DEC : -1;
        if (r >= 0 && !slower(r)) { return r; }
    }
    return pick;
}
static inline bool pp_rot_takes_call(uint32_t n_tokens) { return n_tokens >= 8; }
static inline const char * pp_rot_option(int & call, bool has_slower, int k_max) {
    static const char * const opts[] = { nullptr, "stream", "chain", "dec", "mix", "lp", "k1", "k2", "k4" };
    constexpr int n = 9;
    for (int i = 0; i < n; ++i) {
        const char * o = opts[call++ % n];
        if (!has_slower && o && (strcmp(o, "mix") == 0 || strcmp(o, "lp") == 0)) { continue; }
        if (o && o[0] == 'k' && atoi(o + 1) > k_max) { continue; }
        return o;
    }
    return nullptr;
}
// a forced option the stream into the cache's blocks would run (stream, mix, layer parallel, a predictor rung) when the lend left a layer's class fewer blocks than
// one ring entry (cs_short): the decode chain instead, the path with no stream (Qwen3.6 16k at 4 GB: the predictor's late fix aborted with 202
// takeable blocks of 2275, 1111 lent to the pass's graph). Other options, and every option without cs_short, stay.
static inline const char * pp_force_when_cs_short(const char * force, bool cs_short) {
    if (!force || !cs_short) { return force; }
    const bool streams = strcmp(force, "stream") == 0 || strcmp(force, "cstream") == 0 || strcmp(force, "mix") == 0 || strcmp(force, "lp") == 0 || force[0] == 'k';
    return streams ? "dec" : force;
}
// One prompt call's compute per token for the fit (c_new) when the call read the SSD: its passes waited for experts coming from the drive, and the cards'
// kernel span counts those waits as kernel time (Qwen3.6 16k at 4 GB VRAM / 8 GB RAM: kernel share 0.9-0.99, "measured" 2219 us a token
// against 151 with the model in RAM; the layer walk was priced at that compute plus its own drive reads and lost its first call, 18.5 s passes vs 13.3 s
// layer measured). Such a call may lower the fit, never raise it: capped at the fit, else at the load-time matmul rate. A call without SSD reads is taken as is.
// shortcut: with neither a fit nor a matmul rate the SSD call's sample is taken; a drive-free pass later halves the error each call (the fit's 0.5 mean).
static inline double pp_compute_sample(double c_new, bool ssd_read, double fit_us, double calc_us) {
    if (!ssd_read || c_new < 0.0) { return c_new; }
    const double cap = fit_us > 0.0 ? fit_us : calc_us;
    return cap > 0.0 ? std::min(c_new, cap) : c_new;
}
// --moe lm-check=2: the layer-major mode of the next prompt call that takes more than one pass, in turn: the planner's (-2), passes (0), layer by layer (1)
static inline int pp_lm_rot_option(int & call) { static const int opts[] = { -2, 0, 1 }; return opts[call++ % 3]; }
// Does a prompt call stream into the cache's blocks (cstream)? Forced: --moe pp-path=cstream, or under staging=0 a forced stream, mix, layer parallel or k arm (their
// own pick streams the same way, below). Forced layer parallel was missing: it ran without the stream into the blocks, so its graph was built as a plain stream
// (OLMoE two cards: 267 forced lp calls, none built as layer parallel). Not forced: staging=0 and neither chain.
// A path's time has a floor its own calculation gives: what it uploads or reads (phi[3], U) at the smallest ratio of measured time to that
// calculation this path has shown so far (r, 0 = no sample yet: no floor). The learned fit over (1, n, n x cells, U) went far below it with
// few samples: OLMoE 176 tokens, the stream 178 ms predicted, 1854 calculated, 1843 taken, so it beat k x1 (1161 taken) on every call.
// Only a pass that waited for its uploads says something about them: comp_us, its compute as known so far (0: not known, no sample). GLM 5.4: three passes of 4096
// tokens, 44.9 s of compute beside 7.1 s of uploads, lifted a 2048-token stream from 26.1 to 44.5 s, so it was struck out and the chain took 32.3 (512 tokens: 18.6 for 12.9)
static inline void pp_lo_ratio_add(double & r, double took_us, double U_us, double comp_us) {
    if (took_us <= 0.0 || U_us <= 0.0 || comp_us <= 0.0 || comp_us > U_us) { return; }
    const double q = took_us / U_us;
    r = r > 0.0 ? std::min(r, q) : q;
}
static inline double pp_floor_time(double mu_us, double r, double U_us) {
    return r > 0.0 && U_us > 0.0 ? std::max(mu_us, r * U_us) : mu_us;
}
// The dense split may take a prompt call from its one-card path only when nobody forced that path: not --moe pp-path, not this call's
// --moe pp-check=2 option (a rotated k arm ran as the split, so the k arms were never measured: GLM 3.0bit, 140 tokens, "k1" ran dense),
// and not a predictor multiplier the user set with --moe pp-k.
static inline bool pp_split_may_take(bool path_flag, bool call_forced, bool k_flag, double k_mult) {
    return !(path_flag || call_forced || (k_flag && k_mult > 0.0));
}
static inline bool pp_call_streams_into_blocks(const char * force, bool no_staging, bool chain, bool dec) {
    // a forced chain the pass refused runs as the stream (decided again without the chain): it streams as the planner's own stream does. Taken as a forced
    // chain it ran as plain graph inputs, the scheduler copying whole expert tensors from host memory the cache does not keep there (the 8 GB laptop Qwen3.8 83 tokens:
    // tensor_set of blk.0.ffn_down_exps, 450 MiB, crashed in the driver)
    if (force && ((strcmp(force, "chain") == 0 && !chain) || (strcmp(force, "dec") == 0 && !dec))) { force = nullptr; }
    if (force) {
        return strcmp(force, "cstream") == 0 ||
               (no_staging && (strcmp(force, "stream") == 0 || strcmp(force, "mix") == 0 || strcmp(force, "lp") == 0 || force[0] == 'k'));
    }
    return no_staging && !chain && !dec;
}
// --moe ds-check=2: the dense split choice of the next prompt call, in turn: the planner's (-1), the split (1), one card (0)
static inline int pp_ds_rot_option(int & call) { static const int opts[] = { -1, 1, 0 }; return opts[call++ % 3]; }

// ---- the whole prompt-path decision of the learned planner, pure (crossover unit tests with synthetic inputs, part of the unit tests) ----
// llama_moe_cache_pp_decide_fork fills the inputs from the cache and its learned state and runs exactly this; tests/test-pp-decide-fork.cpp runs it over synthetic
// machines and models and checks every pick against the estimators and every switch against the crossover. Order: the candidates, the planner's rules
// (pp_path_rules), the staging=0 strike-outs, the pool's refusals, the pipeline, the router/stream switch, the pick (pp_pick), then the two overrides that
// replace the picked path: pool-v2 (no prompt chain, mix, layer parallel or k arm on its heap) and the no-fetch override (every expert resident: one batched graph).
struct pp_decide_in {
    pp_metrics pm;                      // the call's metrics (n tokens, compute, uploads, misses)
    bool   cand[PP_PATHS] = {};         // the path is a candidate (its features were built)
    double mu[PP_PATHS] = {}, var[PP_PATHS] = {};   // posterior mean and variance per path (us a pass)
    bool   kn[PP_PATHS] = {};           // rls_known per path
    int    runs[PP_PATHS] = {};         // passes each path's model learned from
    double R = 1.0;                     // calls of this size so far, this one included
    double xo = 256.0;                  // R1's crossover
    bool   sw_decides = false;          // the router switch decides the chain (pp_switch_r1 and a measured input)
    bool   switch_on = true, sw_in = false;   // --moe pp-switch; an input of the estimates was measured
    double ran_r = 0.0, ran_s = 0.0;    // the router path's and the stream's pass measured at this size (us, 0: not run)
    bool   busy = false, chain_short = false;  // uploads under way; the lend left a chain layer too few blocks
    bool   no_staging = false, cs_fits = true, home_all = false, pipe_on = false;
    int    split_mode = 2;              // --moe moe-split: 0 expert, 1 home, 2 auto
    uint64_t tc[PP_PATHS] = {};         // the pool's refused tokens x cells per path (0: none)
    double cells = 0.0;
    const double * split_took = nullptr;   // the dense split's passes of this size per stream variant
    bool   v2 = false, all_resident = false, no_fetch_override = true;
};
struct pp_decide_out {
    pp_pick_out pk;                     // the pick before the overrides
    int  path = PP_RING;                // the path the call runs, after the overrides
    bool ok[PP_PATHS] = {}, known[PP_PATHS] = {}, refused[PP_PATHS] = {};
    bool pipe_only = false;             // the pipeline left only layer parallel
    int  sw = PP_SWITCH_NONE;
    const char * why = "";
};
// the overrides after the pick, on the path that ran it (shared by the learned planner and the old rules)
static inline int pp_after_overrides(int path, bool v2, bool all_resident, bool no_fetch_override, const char ** why) {
    if (v2 && (path == PP_CHAIN || path == PP_MIX || path == PP_LP || (path >= PP_K && path < PP_K + PP_KN))) { path = PP_RING; }
    if (no_fetch_override && moe_no_fetch_override_fork(all_resident, path == PP_LP)) {
        path = PP_CHAIN;
        if (why) { *why = "every expert is on the card: nothing to fetch, one batched graph"; }
    }
    return path;
}
// the path a pass ran, for its trace label and the arm it teaches: the graphs that were built say it, except that a chain call whose layers held every expert builds no
// chain graph (nothing to fetch) and runs the plain batched graph. That is the chain with no misses, not a stream (Qwen4 16k: 19 such passes taught
// the stream arm 73 ms at 67 tokens, a real stream there takes 320-710 ms; the planner then picked the stream and lost 280 ms against the decode chain's 46)
static inline int pp_ran_path(int built, bool stream_graph, int decided) {
    return built == PP_RING && !stream_graph && (decided == PP_CHAIN || decided == PP_DEC) ? decided : built;
}
static inline pp_decide_out pp_decide(const pp_decide_in & in) {
    pp_decide_out o;
    bool tonly[PP_PATHS];
    for (int p = 0; p < PP_PATHS; ++p) { o.ok[p] = in.cand[p]; }
    if (in.chain_short) { o.ok[PP_CHAIN] = false; }
    pp_path_rules(in.pm.n, in.xo, in.sw_decides, in.busy, in.mu, in.runs, in.kn, o.ok, o.known, tonly);
    if (in.no_staging) {
        if (!in.cs_fits) { o.ok[PP_RING] = false; o.ok[PP_MIX] = false; for (int p = PP_K; p < PP_PATHS; ++p) { o.ok[p] = false; } }
        if (in.split_mode == 1 && o.ok[PP_LP]) { o.ok[PP_RING] = false; }
        if (in.home_all && o.ok[PP_LP]) { o.ok[PP_RING] = false; o.ok[PP_MIX] = false; for (int p = PP_K; p < PP_K + PP_KN; ++p) { o.ok[p] = false; } }
    }
    for (int p = 0; p < PP_PATHS; ++p) {
        if (o.ok[p] && !pp_pass_under(in.tc[p], in.pm.n, in.cells)) { o.ok[p] = false; o.refused[p] = true; }
    }
    if (in.pipe_on && o.ok[PP_LP]) {   // llama_pipe_lp_only: no host step per layer under the pipeline
        o.pipe_only = true;
        for (int p = 0; p < PP_PATHS; ++p) { o.ok[p] = o.ok[p] && p == PP_LP; }
    }
    if (in.switch_on && o.ok[PP_RING] && o.ok[PP_CHAIN]) {
        // a path whose model learned from passes counts with its mean, never with the calculated time alone (rls_voi_pick: a learned estimate is never
        // overruled): Ergo 8444 tokens (rc_1220) had the stream learned at 95.7 s, the SSD measured at 0.22 GB/s priced it at 133 s against the
        // router's calculated 123 s, the stream was struck, and k x2 (never run, 209 s) took 127.6 s where the release's stream took 113.6
        const double ran_r = in.ran_r > 0.0 ? in.ran_r : in.runs[PP_CHAIN] > 0 ? in.mu[PP_CHAIN] : 0.0;
        const double ran_s = in.ran_s > 0.0 ? in.ran_s : in.runs[PP_RING]  > 0 ? in.mu[PP_RING]  : 0.0;
        o.sw = pp_switch_pick(in.pm, ran_r, ran_s, in.sw_in);
        if (o.sw != PP_SWITCH_NONE) { o.ok[o.sw == PP_SWITCH_ROUTER_OUT ? PP_CHAIN : PP_RING] = false; }
    }
    o.pk = pp_pick(in.mu, in.var, o.ok, o.known, tonly, in.R, in.split_took);
    o.why = o.pk.why;
    o.path = o.pk.pick < 0 ? PP_RING : pp_after_overrides(o.pk.pick, in.v2, in.all_resident, in.no_fetch_override, &o.why);
    return o;
}

// The pool of a dense model takes no more of a card than the model can ever use there:
// its KV at the whole context in q8_0 ("calc max kv in q8 size"; f16 up to half of it), the largest pass's graph and that pass's mask over the whole context (f16, one row a token).
// and draft_b: a draft's weights and graphs and the two-card split's weight copies ("take just what draft needs no need for all. some gpus are 80g vram"). whole: layers that come and go use whatever there is.
// none_b: of a model that keeps no state at all (Kokoro's text encoder), the smallest pool: it holds the graphs alone. 0: the model has a state
static inline size_t dense_pool_cap(size_t room, bool whole, size_t kv_q8_b, size_t graph_b, size_t cells, size_t pass, size_t draft_b, size_t none_b = 0) {
    if (!whole && none_b > 0 && graph_b > 0) { return std::min(room, std::max(none_b, graph_b + draft_b)); }
    return whole || kv_q8_b == 0 || graph_b == 0 ? room : std::min(room, kv_q8_b + graph_b + cells * pass * 2 + draft_b);
}

// suspect: the pool of a model without a state: the graphs of the network behind it (Kokoro's sound decoder) are not known when it is laid, and take 24 MiB a second of speech.
// Its longest text, 510 letters of sound, is some 40 s: 1 GiB. Beside other models it speaks short confirmations: 5 s
static inline size_t stateless_pool_b(bool beside_others) { return (size_t) (beside_others ? 128 : 1024) << 20; }

// Whether a layer's K and V take RAM for every token of the context: a layer with rows of its own, computed by the CPU. A sliding-window layer keeps a ring, a recurrent layer
// a state of fixed size: neither grows with the context
static inline bool kv_layer_grows_in_ram(bool has_kv, bool sliding_window, bool recurrent, bool on_gpu) {
    return has_kv && !sliding_window && !recurrent && !on_gpu;
}

// The context a cache with layers in RAM may have: their K and V are allocated and cleared for all of it at the start (row_ram bytes a token), whatever a request uses. Half of the
// RAM over the system's floor: the other half is the prompt's host buffers and the file cache. Bonsai 27B, 30 of 64 layers on a 4 GB card: 262144 tokens took 8 GiB of RAM
static inline uint32_t kv_ram_ctx_cap(uint32_t n_ctx, uint64_t row_ram, uint64_t avail, uint64_t margin) {
    if (row_ram == 0) { return n_ctx; }
    const uint64_t room = avail > margin ? (avail - margin) / 2 : 0;
    return (uint32_t) std::min<uint64_t>(n_ctx, std::max<uint64_t>(4096, room / row_ram / 256 * 256));
}

// ---- A model without experts in the pool: how many layers stay on the card for a request's prompt, and its pass size ----
// A layer in RAM is sent over the link once per prompt pass and computed by the CPU for every answer token; a layer on the card takes the room of the pass's graph.
struct dense_req_fork {
    double  n_in = 0, n_out = 0;          // the prompt's new tokens, the answer's expected tokens
    int32_t n_layer = 0;
    double  layer_b = 0;                  // bytes of one layer's weights
    int32_t n_card = INT32_MAX;           // the most layers the card may hold (the others are the CPU's, their KV is in RAM)
    double  pass_max = 1e18;              // the largest pass the context was made for
    double  room_b = 0;                   // the card's bytes for layers and the pass's graph (the KV is taken off)
    double  graph_tok_b = 0;              // graph bytes per token of a pass
    double  link_bps = 0;                 // RAM -> card
    double  in_tok_s = 0;                 // the card's time per prompt token, all layers
    double  out_gpu_s = 0, out_cpu_s = 0; // the time of one layer per answer token, on the card and on the CPU
};
struct dense_plan_fork { int32_t n_in_layers = 0, n_out_layers = 0; double pass = 0, in_s = 0, move_s = 0, out_s = 0; double total() const { return in_s + move_s + out_s; } };
static inline double dense_in_s_fork(const dense_req_fork & r, int32_t on_card, double pass) {
    const double n = std::max(1.0, pass), full = std::floor(r.n_in / n), rest = r.n_in - full * n;   // the last pass computes less, so it hides less
    const layer_need need = { r.layer_b, r.n_layer };
    return full * need.waits(on_card, n * r.in_tok_s, r.link_bps) + (rest > 0 ? need.waits(on_card, rest * r.in_tok_s, r.link_bps) : 0.0) + r.n_in * r.in_tok_s;
}
static inline double dense_out_s_fork(const dense_req_fork & r, int32_t on_card) {
    return r.n_out * (on_card * r.out_gpu_s + (r.n_layer - on_card) * r.out_cpu_s);
}
// moves: the layers that left for the prompt come back for the answer (their transfer is in the sum); false: one placement for both, as at a model's load, or no answer (an encoder).
// Two counts of the same time: the fewer layers, the room serves others
static inline dense_plan_fork dense_plan_calc_fork(const dense_req_fork & r, bool moves, double pass_min = 512) {
    const int32_t most = (int32_t) std::min<double>(std::min(r.n_layer, r.n_card), std::max(0.0, std::floor((r.room_b - r.graph_tok_b) / r.layer_b)));   // beside a one-token graph
    dense_plan_fork best;
    for (int32_t k = most; k >= 0; --k) {
        const double pass = std::min({ r.n_in, r.pass_max, std::floor((r.room_b - k * r.layer_b) / r.graph_tok_b) });
        if (pass < std::min(pass_min, r.n_in) && k > 0) { continue; }
        dense_plan_fork p;
        p.n_in_layers = k; p.n_out_layers = moves ? most : k; p.pass = pass;
        p.in_s   = dense_in_s_fork(r, k, pass);
        p.move_s = (p.n_out_layers - k) * r.layer_b / r.link_bps;
        p.out_s  = dense_out_s_fork(r, p.n_out_layers);
        if (best.pass <= 0 || p.total() <= best.total() * (1 + 1e-9)) { best = p; }
    }
    return best;
}

// ---- A model without experts whose weights do not all fit the cards: where a token of the answer meets the weights that lie in RAM
// (the planner compares what they claim) ----
// One function per way, us a token, all from what this PC measured at this start: which of link, RAM and card is the slow one differs from PC to PC. INFINITY: this way cannot run
// here, or a number it rests on was not measured. Nothing here decides: dense_way_pick compares the claims, the start then times the way it took (llama_split_time_fork)
struct dense_way_in {
    int32_t n_layer = 0;
    double  layer_b = 0;             // bytes of one layer's weights
    double  n_fit = 0;               // the layers the cards hold together, beside their own KV and the graphs, while the other layers' KV lies in RAM
    double  kv_layer_b = 0;          // a layer's KV for the request expected: the ways that compute every layer on a card have all of it there
    std::vector<double> card_us;     // one layer for one token, whole on each card
    std::vector<double> link_bps;    // RAM -> each card
    double  cut_us = 0;              // the same layer with its matrices cut over all cards, sums included; 0: not measured
    double  cpu_us = 0;              // the same layer on the CPU, from RAM
};
enum dense_way { DENSE_CPU, DENSE_SENT, DENSE_CUT, DENSE_N_WAYS };
static inline const char * dense_way_name(int w) { static const char * const n[DENSE_N_WAYS] = { "cpu", "sent", "cut" }; return w >= 0 && w < DENSE_N_WAYS ? n[w] : "?"; }
static inline double dense_card_us(const dense_way_in & in) {   // a layer on a card: the cards hold about as many each
    double sum = 0;
    for (double v : in.card_us) { if (!(v > 0)) { return INFINITY; } sum += v; }
    return in.card_us.empty() ? INFINITY : sum / in.card_us.size();
}
// the layers the cards still hold when the KV of the layers in RAM lies there too: each of those takes kv_layer_b from the weights
static inline double dense_fit_with_kv(const dense_way_in & in) {
    const double room = in.n_fit * in.layer_b - (in.n_layer - in.n_fit) * in.kv_layer_b;
    return std::min<double>(in.n_layer, std::max(0.0, std::floor(room / in.layer_b)));
}
// the CPU computes the layers in RAM, the cards the others
static inline double estimate_dense_cpu_time_per_token(const dense_way_in & in) {
    return in.cpu_us > 0 ? in.n_fit * dense_card_us(in) + (in.n_layer - in.n_fit) * in.cpu_us : INFINITY;
}
// every layer is computed on its card; those in RAM are sent whole, over each card's link while layers are computed, on this card and on the others. The longer of the two is the
// token's time, and the first of them is waited for. One RTX 3090 of 8 GB, Qwen3.8 27B: claimed 370 ms, took 375; two: 43 and 44
static inline double estimate_dense_sent_time_per_token(const dense_way_in & in) {
    const size_t N = in.card_us.size();
    double send = 0;
    if (N == 0 || in.link_bps.size() != N) { return INFINITY; }
    for (double v : in.link_bps) { if (!(v > 0)) { return INFINITY; } send = std::max(send, in.layer_b / v * 1e6); }
    const double miss = in.n_layer - dense_fit_with_kv(in);
    return std::max(in.n_layer * dense_card_us(in), miss / N * send) + (miss > 0 ? send : 0.0);
}
// every matrix is cut over the cards: each is sent its part of the layers in RAM over its own link, all at the same time, while they compute. The first part is waited for.
// Two RTX 3090 of 8 GB, Qwen3.8 27B: claimed 38 ms, took 38
static inline double estimate_dense_cut_time_per_token(const dense_way_in & in) {
    const size_t N = in.card_us.size();
    if (N < 2 || in.link_bps.size() != N || !(in.cut_us > 0)) { return INFINITY; }
    double send = 0;
    for (double v : in.link_bps) { if (!(v > 0)) { return INFINITY; } send = std::max(send, in.layer_b / N / v * 1e6); }
    const double miss = in.n_layer - dense_fit_with_kv(in);
    return std::max(in.n_layer * in.cut_us, miss * send) + (miss > 0 ? send : 0.0);
}
struct dense_way_bids { double us[DENSE_N_WAYS]; int pick = DENSE_CPU; };
// The planner's part: ask all, take the lowest claim (way_pick). The CPU's way needs the least of the cards and is the one to beat. can: the ways
// this start may take (the architecture has a cut, the user's own split, ...)
static inline dense_way_bids dense_way_pick(const dense_way_in & in, const bool can[DENSE_N_WAYS]) {
    double (* const ask[DENSE_N_WAYS])(const dense_way_in &) = { estimate_dense_cpu_time_per_token, estimate_dense_sent_time_per_token, estimate_dense_cut_time_per_token };
    dense_way_bids r;
    for (int w = 0; w < DENSE_N_WAYS; ++w) { r.us[w] = can[w] && in.n_layer > 0 && in.layer_b > 0 ? ask[w](in) : INFINITY; }
    r.pick = way_pick({ r.us, r.us + DENSE_N_WAYS });
    return r;
}
