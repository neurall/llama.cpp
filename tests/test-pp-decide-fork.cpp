// Crossover tests of the prompt planner.
// Synthetic machines and models go through the real metrics builder (pp_metrics_for), every path is priced by the real estimators
// (llama-estimate-fork.h), and the engine's own decision function (pp_decide, the one llama_moe_cache_pp_decide_fork runs) picks. Per profile the call size
// doubles from 16 to 64k tokens; printed: each path's time, the estimators' best, the planner's pick, and where each changes (the crossovers).
// Checked:
//  - warm (every path known at this size, no spread): the pick is the estimators' best at every size, so the planner's crossovers are the estimators' own;
//    the only rules allowed to differ are named in allowed() below;
//  - the pinned cases of the no-fetch override and the pipeline (Qwen3.6 12k drop / 12-14).
// Cold picks (nothing known) are printed with their regret against the estimators' best: the R1 rules decide there.
#include "../src/llama-estimate-fork.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static int g_fail = 0;
static void check(const char * what, bool ok) { if (!ok) { printf("FAIL %s\n", what); g_fail++; } }

static const char * pname(int p) {
    static char buf[16];
    switch (p) {
        case PP_RING: return "stream"; case PP_MIX: return "mix"; case PP_CHAIN: return "chain"; case PP_DEC: return "dec"; case PP_LP: return "lp"; case PP_DENSE: return "dense";
        default: snprintf(buf, sizeof(buf), "k%d", 1 << (p - PP_K)); return buf;
    }
}

struct profile {
    const char * name;
    pp_machine hw;
    pp_model md;
    bool no_staging = true;   // the engine's default (staging=0)
};

// one call: the candidates and their estimated times, as the engine builds them (llama_moe_cache_pp_decide_fork)
struct call {
    pp_decide_in in;
    pp_sums sums{ (size_t) PP_KN, 1 };
    double est[PP_PATHS] = {};
};
static void build(call & c, const profile & pf, double n) {
    const size_t cards = std::max<size_t>(1, pf.hw.vram_gb.size());
    c.sums = pp_sums((size_t) PP_KN, cards);
    pp_metrics m = pp_metrics_for(pf.hw, pf.md, n, &c.sums);
    m.chunk_us = 0.0;
    const bool has_slower = cards > 1;
    pp_decide_in & in = c.in;
    in = pp_decide_in();
    in.pm = m;
    in.no_staging = pf.no_staging;
    in.home_all = pp_home_holds_all(c.sums, has_slower);
    in.cells = n;
    auto put = [&](int p, double t) { in.cand[p] = true; c.est[p] = std::max(m.comp_us_tok * n, t); };
    put(PP_RING, estimate_fullstream_time_per_token(m) * n);
    if (pf.no_staging && has_slower) { put(PP_LP, estimate_layerparallel_time(m)); }
    if (has_slower && n * pf.md.used >= pf.md.experts) { put(PP_MIX, estimate_mix_time_per_token(m) * n); }
    put(PP_CHAIN, estimate_router_time_per_token(m) * n);
    if (pf.hw.cpu_gbs > 0.0) { put(PP_DEC, estimate_decodechain_time(m)); }
    for (int i = 0; pp_k_arms_apply(c.sums) && i < PP_KN && (double) pf.md.used * (1 << i) < pf.md.experts; ++i) { put(PP_K + i, estimate_predictor_time_per_token(m, i, 1.3) * n); }
}
static int best_of(const call & c, const bool * ok) {
    int b = -1;
    for (int p = 0; p < PP_PATHS; ++p) { if (c.in.cand[p] && (!ok || ok[p]) && (b < 0 || c.est[p] < c.est[b])) { b = p; } }
    return b;
}
// a warm pick may differ from the estimators' best only by these named rules
static const char * allowed(const pp_decide_in & in, const double * est, const pp_decide_out & o, int best) {
    if (in.pm.n < PP_MIN_BATCH && (o.path == PP_CHAIN || o.path == PP_DEC)) { return "under the GPU's smallest expert batch: a chain"; }
    if (in.no_staging && in.home_all && in.cand[PP_LP] && o.path == PP_LP) { return "every card holds its layers' experts: layer parallel, no copies"; }
    if (o.path == PP_CHAIN && in.all_resident && in.no_fetch_override) { return "no-fetch override"; }
    if (best >= 0 && est[o.path] <= est[best] * 1.0001) { return "tie"; }
    return nullptr;
}

static void sweep(const profile & pf) {
    printf("\n## %s\n%7s", pf.name, "tokens");
    const int show[] = { PP_RING, PP_MIX, PP_CHAIN, PP_DEC, PP_LP, PP_K, PP_K + 1, PP_K + 2 };
    for (int p : show) { printf(" %9s", pname(p)); }
    printf("  %-7s %-7s %-7s %s\n", "best", "warm", "cold", "cold regret");
    int prev_best = -1, prev_warm = -1, n_x = 0, n_xw = 0;
    std::string xs;
    // the chains' calculated crossover, as the engine's dec_max: the largest pass where a chain's estimate beats the stream's
    double dmax = 0.0;
    for (double n = 1; n <= 65536; n *= 2) {
        call c; build(c, pf, n);
        const double ch = std::min(c.in.cand[PP_CHAIN] ? c.est[PP_CHAIN] : 1e30, c.in.cand[PP_DEC] ? c.est[PP_DEC] : 1e30);
        if (ch < c.est[PP_RING]) { dmax = n; }
    }
    for (double n = 16; n <= 65536; n *= 2) {
        call c; build(c, pf, n);
        const int best = best_of(c, nullptr);
        // warm: every path known here, its mean its estimate, no spread, many calls of this size
        pp_decide_in w = c.in;
        for (int p = 0; p < PP_PATHS; ++p) { w.mu[p] = c.est[p]; w.var[p] = 0.0; w.kn[p] = w.cand[p]; w.runs[p] = w.cand[p] ? 5 : 0; }
        w.R = 20.0; w.xo = 256.0; w.sw_in = true; w.sw_decides = true;
        const pp_decide_out ow = pp_decide(w);
        // cold: nothing ran, the spread as wide as the mean
        pp_decide_in k = c.in;
        for (int p = 0; p < PP_PATHS; ++p) { k.mu[p] = c.est[p]; k.var[p] = c.est[p] * c.est[p]; }
        k.R = 1.0; k.xo = pp_r1_crossover(32.0, dmax, true);   // cold, but the compute measured (a pass ran at another size)
        const pp_decide_out ok = pp_decide(k);
        printf("%7.0f", n);
        for (int p : show) { if (c.in.cand[p]) { printf(" %9.0f", c.est[p] / 1e3); } else { printf(" %9s", "-"); } }
        printf("  %-7s %-7s %-7s %+.0f%%\n", pname(best), pname(ow.path), pname(ok.path), 100.0 * (c.est[ok.path] / c.est[best] - 1.0));
        if (ow.path != best) {
            const char * why = allowed(w, c.est, ow, best);
            if (!why) {
                char msg[256];
                snprintf(msg, sizeof(msg), "%s at %.0f tokens: warm planner picked %s (%.0f ms), the estimators' best is %s (%.0f ms)", pf.name, n, pname(ow.path),
                         c.est[ow.path] / 1e3, pname(best), c.est[best] / 1e3);
                check(msg, false);
            }
        }
        if (c.est[ok.path] > c.est[best] * 1.10) {   // reported, not failed: R1's 256 cap guards against estimates that are wrong in the engine (the cold regret here is the price)
            printf("  cold regret: %s at %.0f tokens picked %s (%.0f ms), the estimators' best is %s (%.0f ms), R1 crossover %.0f\n", pf.name, n, pname(ok.path),
                   c.est[ok.path] / 1e3, pname(best), c.est[best] / 1e3, k.xo);
        }
        if (prev_best >= 0 && best != prev_best) { ++n_x; xs += std::string(xs.empty() ? "" : ", ") + pname(prev_best) + "->" + pname(best) + " at " + std::to_string((int) n); }
        if (prev_warm >= 0 && ow.path != prev_warm && c.est[ow.path] < c.est[prev_warm] * 0.999) { ++n_xw; }   // a tie is no crossover
        prev_best = best; prev_warm = ow.path;
    }
    printf("crossovers: estimators %d (%s), warm planner %d\n", n_x, xs.empty() ? "none" : xs.c_str(), n_xw);
}

int main() {
    // the two-card machine-like: two 3090s (links 26 and 6.4 GB/s), 101 GB pinned RAM, SSD 6 GB/s, CPU 40 GB/s over expert weights
    auto pc1 = [](double v0, double v1, double comp) {
        pp_machine h; h.ssd_gbs = 6.0; h.cpu_gbs = 40.0; h.ram_gb = 101.0; h.link_gbs = { 26.0, 6.4 }; h.vram_gb = { v0, v1 }; h.comp_us_tok = { comp, comp };
        h.router_wait_us_layer = 300.0; return h;
    };
    std::vector<profile> pfs;
    { profile p{ "Kimi K3.1-like, two-card box two cards (most experts in RAM and on the SSD)", pc1(18, 18, 6000), {} };
      p.md.layers = 61; p.md.experts = 384; p.md.used = 8; p.md.expert_bytes = 22e6; p.md.heat_skew = 0.6; pfs.push_back(p); }
    { profile p{ "Qwen3.6-like, two-card box two cards (every expert resident)", pc1(18, 18, 120), {} };
      p.md.layers = 40; p.md.experts = 256; p.md.used = 8; p.md.expert_bytes = 1.6e6; pfs.push_back(p); }
    { profile p{ "DeepSeek-like, one 8 GB laptop card (link 12 GB/s, 28 GB RAM, SSD 3 GB/s)", {}, {} };
      p.hw.ssd_gbs = 3.0; p.hw.cpu_gbs = 30.0; p.hw.ram_gb = 28.0; p.hw.link_gbs = { 12.0 }; p.hw.vram_gb = { 6.0 }; p.hw.comp_us_tok = { 4000 }; p.hw.router_wait_us_layer = 300.0;
      p.md.layers = 60; p.md.experts = 256; p.md.used = 8; p.md.expert_bytes = 8.6e6; p.md.heat_skew = 0.6; pfs.push_back(p); }
    { profile p{ "OLMoE-like, 1.5 GB card, link 2 GB/s (emulated)", {}, {} };
      p.hw.ssd_gbs = 6.0; p.hw.cpu_gbs = 40.0; p.hw.ram_gb = 8.0; p.hw.link_gbs = { 2.0 }; p.hw.vram_gb = { 1.5 }; p.hw.comp_us_tok = { 150 }; p.hw.router_wait_us_layer = 100.0;
      p.md.layers = 16; p.md.experts = 64; p.md.used = 8; p.md.expert_bytes = 3.4e6; p.md.heat_skew = 0.4; pfs.push_back(p); }
    for (const auto & p : pfs) { sweep(p); }

    // pinned: every expert resident on two cards. The pipeline leaves only layer parallel, the no-fetch override must keep it (Qwen3.6 12k drop: the override
    // forced the prompt chain over the pipeline's layer parallel, 8918 -> 7980 i/s)
    {
        call c; build(c, pfs[1], 12288);
        pp_decide_in in = c.in;
        for (int p = 0; p < PP_PATHS; ++p) { in.mu[p] = c.est[p]; in.kn[p] = in.cand[p]; in.runs[p] = in.cand[p] ? 5 : 0; }
        in.R = 20; in.sw_in = in.sw_decides = true; in.pipe_on = true; in.all_resident = true;
        check("all resident, pipeline on: layer parallel", pp_decide(in).path == PP_LP);
        in.pipe_on = false;
        check("all resident, two cards: layer parallel (each card its own layers, nothing copied)", pp_decide(in).path == PP_LP);
    }
    // pinned: the overrides on their own
    {
        const char * why = "";
        check("pool-v2 takes the prompt chain to the stream", pp_after_overrides(PP_CHAIN, true, false, true, &why) == PP_RING);
        // Qwen4 16k: a chain call with every expert on its card built no chain graph; its pass is the chain's, never the stream's
        check("chain call with nothing to fetch teaches the chain", pp_ran_path(PP_RING, false, PP_CHAIN) == PP_CHAIN);
        check("decode chain call with nothing to fetch teaches the decode chain", pp_ran_path(PP_RING, false, PP_DEC) == PP_DEC);
        check("a stream call stays the stream", pp_ran_path(PP_RING, false, PP_RING) == PP_RING);
        check("a built stream graph is the stream whatever was decided", pp_ran_path(PP_RING, true, PP_CHAIN) == PP_RING);
        check("a built chain stays the chain", pp_ran_path(PP_CHAIN, false, PP_DEC) == PP_CHAIN);
        check("pool-v2 keeps the decode chain", pp_after_overrides(PP_DEC, true, false, true, &why) == PP_DEC);
        check("all resident: the stream becomes one batched graph", pp_after_overrides(PP_RING, false, true, true, &why) == PP_CHAIN);
        check("all resident: layer parallel stays", pp_after_overrides(PP_LP, false, true, true, &why) == PP_LP);
        check("--moe pp-nofetch=0: the stream stays", pp_after_overrides(PP_RING, false, true, false, &why) == PP_RING);
    }
    {   // the rotation (--moe pp-check=2): one card never gets the mix or layer parallel (a forced layer parallel crashed one-card servers), the predictor
        // rungs only up to k_max; two cards with every rung get all nine options
        auto seq = [](bool slower, int kmax, int n) { int call = 0; std::string r; for (int i = 0; i < n; ++i) { const char * o = pp_rot_option(call, slower, kmax); r += o ? o : "planner"; r += " "; } return r; };
        check("rotation on one card, k up to x2", seq(false, 2, 7) == "planner stream chain dec k1 k2 planner ");
        check("rotation on two cards, all rungs", seq(true, 4, 9) == "planner stream chain dec mix lp k1 k2 k4 ");
        check("rotation with every expert on the card: no predictor", seq(true, 0, 7) == "planner stream chain dec mix lp planner ");
        int lc = 0; std::string lm;
        for (int i = 0; i < 4; ++i) { lm += std::to_string(pp_lm_rot_option(lc)) + " "; }
        check("layer-major rotation: planner, passes, layer", lm == "-2 0 1 -2 ");
        int dc = 0; std::string ds;
        for (int i = 0; i < 4; ++i) { ds += std::to_string(pp_ds_rot_option(dc)) + " "; }
        check("dense split rotation: planner, split, one card", ds == "-1 1 0 -1 ");
        check("forced lp streams into the blocks", pp_call_streams_into_blocks("lp", true, false, false));
        check("forced stream, mix and k streams into the blocks", pp_call_streams_into_blocks("stream", true, false, false) && pp_call_streams_into_blocks("mix", true, false, false) && pp_call_streams_into_blocks("k2", true, false, false));
        check("forced chain does not", !pp_call_streams_into_blocks("chain", true, true, false) && !pp_call_streams_into_blocks("dec", true, false, true));
        check("staged: only a forced cstream", !pp_call_streams_into_blocks("lp", false, false, false) && pp_call_streams_into_blocks("cstream", false, false, false));
        check("the planner's own pick: staging=0 and no chain", pp_call_streams_into_blocks(nullptr, true, false, false) && !pp_call_streams_into_blocks(nullptr, true, true, false));
    }
    {   // compute learned from a call that read the SSD: may lower the fit, never raise it (Qwen3.6 8 GB RAM: 2219 us "measured" against 151 in RAM)
        check("ssd call: capped at the fit", pp_compute_sample(2219.0, true, 151.0, 511.0) == 151.0);
        check("ssd call: no fit, capped at the matmul rate", pp_compute_sample(2219.0, true, 0.0, 511.0) == 511.0);
        check("ssd call: a lower sample lowers", pp_compute_sample(120.0, true, 151.0, 511.0) == 120.0);
        check("no ssd: taken as is", pp_compute_sample(2219.0, false, 151.0, 511.0) == 2219.0);
        check("ssd call, nothing known: taken", pp_compute_sample(2219.0, true, 0.0, 0.0) == 2219.0);
        check("no sample stays none", pp_compute_sample(-1.0, true, 151.0, 511.0) < 0.0);
    }
    {   // a lend that leaves a class short of one ring entry: no forced option may stream into the blocks (the late fix aborted, Qwen3.6 16k at 4 GB)
        bool all = true;
        for (const char * o : { "stream", "cstream", "mix", "lp", "k1", "k2", "k4" }) { all = all && strcmp(pp_force_when_cs_short(o, true), "dec") == 0; }
        check("cs short: every streaming option becomes the decode chain", all);
        check("cs short: the prompt chain stays", strcmp(pp_force_when_cs_short("chain", true), "chain") == 0);
        check("cs short: the planner (no force) stays", pp_force_when_cs_short(nullptr, true) == nullptr);
        check("not short: a forced stream stays", strcmp(pp_force_when_cs_short("stream", false), "stream") == 0);
    }
    {   // the uploads a prompt chain pass drops, priced: 2 experts of 8 MiB at 20 GB/s (20000 bytes a us) and one of 4 MiB on a link not measured yet
        const double b[3] = { 8.0 * 1048576, 8.0 * 1048576, 4.0 * 1048576 }, r[3] = { 20000.0, 20000.0, 0.0 };
        const double us = pp_dropped_upload_us(b, r, 3);
        check("chain: dropped uploads priced by bytes over rate", std::fabs(us - 2.0 * 8.0 * 1048576 / 20000.0) < 1e-6);
        check("chain: nothing queued costs nothing", pp_dropped_upload_us(b, r, 0) == 0.0);
    }
    {   // the share of each layer's experts a call touched: 20 tokens 20%, 50 tokens 40%, 100 tokens 80% (the user's example)
        pp_touch_obs o;
        pp_touch_layer(o, 20, 26, 128); pp_touch_layer(o, 20, 25, 128);
        check("touch: 20% at 20 tokens, no switch yet", pp_touch_call_end(o, 0.8) == 0.0);
        pp_touch_layer(o, 50, 51, 128); pp_touch_layer(o, 50, 52, 128);
        check("touch: 40% at 50 tokens, no switch yet", pp_touch_call_end(o, 0.8) == 0.0);
        pp_touch_layer(o, 100, 103, 128); pp_touch_layer(o, 100, 104, 128);
        check("touch: 80% at 100 tokens, the switch size", pp_touch_call_end(o, 0.8) == 100.0);
        pp_touch_layer(o, 300, 120, 128);
        check("touch: a bigger call keeps the smallest size", pp_touch_call_end(o, 0.8) == 100.0);
        check("touch: a call with no layers counted keeps it", pp_touch_call_end(o, 0.8) == 100.0);
        bool okp[PP_PATHS] = {}; okp[PP_RING] = okp[PP_CHAIN] = okp[PP_DEC] = true;
        check("touch: past the size a chain pick becomes the stream", pp_touch_pick(PP_DEC, 300, 100, okp) == PP_RING);
        check("touch: past the size the planner's stream variant stays", pp_touch_pick(PP_K + 1, 300, 100, okp) == PP_K + 1);
        check("touch: under the size a stream pick becomes the chain", pp_touch_pick(PP_K, 60, 100, okp) == PP_CHAIN);
        check("touch: under the size the planner's chain stays", pp_touch_pick(PP_DEC, 60, 100, okp) == PP_DEC);
        {   // Hy4 1k, 258 tokens after a 555-token call touched 80%: took mix 1661, chain 2114, decode chain 2248, stream 1947 ms (logged 13:08)
            double took[PP_PATHS] = {};
            took[PP_MIX] = 1661e3; took[PP_CHAIN] = 2114e3; took[PP_DEC] = 2248e3; took[PP_RING] = 1947e3;
            check("touch: a chain that ran slower here does not replace the planner's mix", pp_touch_pick(PP_MIX, 258, 555, okp, took) == PP_MIX);
            took[PP_CHAIN] = 1500e3;
            check("touch: a chain that ran faster here still replaces it", pp_touch_pick(PP_MIX, 258, 555, okp, took) == PP_CHAIN);
            double none[PP_PATHS] = {};
            check("touch: nothing measured here: the size rule as before", pp_touch_pick(PP_MIX, 258, 555, okp, none) == PP_CHAIN);
        }
        check("touch: no size yet, the planner's pick", pp_touch_pick(PP_K, 60, 0.0, okp) == PP_K);
    }
    {   // the dense split's variant times: a 30k call ran mix, the next 30k call reads it back in the mix slot
        pp_split_took t;
        t.put(30000, 1, 5.9e6); t.put(30000, 0, 6.4e6);
        const double * r = t.at(29000);
        check("split took: the call size's row holds each variant, per token", r[0] == 6.4e6 / 30000 && r[1] == 5.9e6 / 30000 && r[2] == 0.0);
        const bool vok[3] = { true, true, true };
        check("split took: the measured faster variant is picked", split_variant_pick(r, vok, 3) == 2 || split_variant_pick(r, vok, 3) == 1);
        check("split took: another size is its own row", t.at(4000)[1] == 0.0);
        // the logged calls of one size class (Hy4 12k rotation, planner_guardpass): the stream under the split at 300 tokens in 2.0 s, layer
        // parallel at 467 tokens in 2.7 s. Per pass the stream won by its smaller call; per token layer parallel is the faster (5.8 against 6.7 ms)
        pp_split_took h;
        h.put(300, 0, 2.0e6); h.put(467, 2, 2.7e6);
        const bool hok[3] = { true, false, true };
        check("split took: one size class, the variant faster per token wins over the smaller call", split_variant_pick(h.at(471), hok, 3) == 2);
    }
    {   // the measured-time lookup round trip (pp_took_interp), on the logged Hy4 12k chain calls (planner_guardpass): 300 tokens in 2.0 s,
        // 1061 tokens in 5.368 s. A measured point returns its own time, between two points the line, past the last the line through the last two,
        // below the first point in proportion (it returned that point's whole time: 2.0 s for a 260-token call)
        pp_took_pt pts[32];
        pts[8] = { 300.0, 2.0e6 }; pts[10] = { 1061.0, 5.368e6 };
        check("took: a measured point returns its time", pp_took_interp(pts, 32, 300.0) == 2.0e6 && pp_took_interp(pts, 32, 1061.0) == 5.368e6);
        check("took: between two points the line", std::fabs(pp_took_interp(pts, 32, 680.5) - 0.5 * (2.0e6 + 5.368e6)) < 1e-6);
        check("took: below the first point in proportion, not that point's whole time", std::fabs(pp_took_interp(pts, 32, 260.0) - 2.0e6 * 260.0 / 300.0) < 1e-6);
        check("took: past the last point on through the last two",
              std::fabs(pp_took_interp(pts, 32, 1822.0) - (5.368e6 + (5.368e6 - 2.0e6) * (1822.0 - 1061.0) / (1061.0 - 300.0))) < 1e-3);
        pp_took_pt one[32]; one[8] = { 300.0, 2.0e6 };
        check("took: one point, past it in proportion", std::fabs(pp_took_interp(one, 32, 450.0) - 3.0e6) < 1e-6);
        pp_took_pt none[32];
        check("took: no point gives 0", pp_took_interp(none, 32, 450.0) == 0.0);
    }
    {   // the compute floor (pp_compute_floor) from the logged Qwen-Next IQ4_XS 12k passes before the second 303-token call (planner_guardpass, prompt path
        // rotation; us a token, one pass a call). The old floor (the blend after three 157-token calls, 5766.8 us a token) said 1747 ms for 303
        // tokens, above the measured mix (1250), layer parallel (1286), decode chain (1447) and prompt chain (1497) at that size: five arms tied at the floor.
        const double S[][2] = { {67,8398.4},{67,7843.3},{67,7817.8},{157,5841.6},{157,5504.0},{157,5285.9},{303,4685.8},{303,4479.6},{303,4449.5},{303,4504.6},
                                {303,4552.8},{471,3456.9},{471,3422.8},{471,3432.4},{469,3391.6},{1135,2661.9},{1135,2678.1},{1135,2658.2},{2496,2289.1},
                                {2496,2301.7},{2496,2287.6},{67,7407.3},{67,8341.8},{67,7924.1},{157,5275.6},{157,5813.4},{157,5491.2} };
        pp_took_pt fl[32];
        auto bk = [](double n) { int b = 0; while (b < 31 && n >= (double) (2ull << b)) { ++b; } return b; };
        for (const auto & x : S) { pp_compute_floor_add(fl[bk(x[0])], x[0], x[1]); }
        const double f303 = pp_compute_floor(fl, 32, 303.0);
        check("compute floor: below every measured path at 303 tokens (least 1250 ms)", f303 > 0.0 && f303 < 1250e3);
        check("compute floor: no lower than the least measured compute's own bound (469 tokens at 3391.6 us a token)", std::fabs(f303 - 3391.6 * 303.0) < 1e-6);
        // every measured pass is at or above the floor at its own size: a lower bound
        bool lower = true;
        for (const auto & x : S) { if (pp_compute_floor(fl, 32, x[0]) > x[0] * x[1] * (1.0 + 1e-12)) { lower = false; } }
        check("compute floor: no measured pass below it", lower);
        // a long call past every measured size: the largest pass's time at least, never 0 (GLM 4475 tokens: a chain extrapolated to -494 s)
        check("compute floor: past the measured sizes no less than the longest pass", pp_compute_floor(fl, 32, 4475.0) >= 2496.0 * 2287.6);
        pp_took_pt empty[32];
        check("compute floor: nothing measured gives 0", pp_compute_floor(empty, 32, 303.0) == 0.0);
        // two-card paths: one card's compute at 303 tokens (4449.5 us a token, 1348 ms) is above the mix measured there (1250 ms); half of it is not
        pp_took_pt one303[32]; pp_compute_floor_add(one303[8], 303.0, 4449.5);
        const double f1 = pp_compute_floor(one303, 32, 303.0);
        check("compute floor: one card's compute floors a one-card path whole", pp_compute_floor_of(PP_RING, f1) == f1 && pp_compute_floor_of(PP_DEC, f1) == f1);
        check("compute floor: the mix and layer parallel get half, below the mix's 1250 ms", pp_compute_floor_of(PP_MIX, f1) < 1250e3 && pp_compute_floor_of(PP_LP, f1) < 1286e3 && f1 > 1250e3);
    }
    {   // the logged first call of Inkling-2-Mini (47 tokens, every expert on the card): stream 0, chain 0, decode chain 42 ms, nothing known
        double mu[PP_PATHS] = {}, var[PP_PATHS] = {};
        bool ok[PP_PATHS] = {}, known[PP_PATHS] = {}, tonly[PP_PATHS] = {};
        for (int p = 0; p < PP_PATHS; ++p) { mu[p] = 1e9; var[p] = 1.0; }
        mu[PP_RING] = 0.0; mu[PP_CHAIN] = 0.0; mu[PP_DEC] = 42e3;
        var[PP_RING] = 8448e3 * 8448e3; var[PP_CHAIN] = 966e3 * 966e3; var[PP_DEC] = 216e3 * 216e3;
        ok[PP_RING] = ok[PP_CHAIN] = ok[PP_DEC] = true;
        const pp_pick_out o = pp_pick(mu, var, ok, known, tonly, 1.0, nullptr);
        check("tie: a stream no faster than the prompt chain loses to it", o.pick == PP_CHAIN && o.best_mu == PP_CHAIN);
        mu[PP_RING] = -1.0;
        check("tie: a lower stream mean still wins", pp_pick(mu, var, ok, known, tonly, 1.0, nullptr).best_mu == PP_RING);
    }
    {   // Hy4 470 tokens (planner_guardpass): measured here layer parallel 2536 ms, mix 2562, stream 2744; the dense split's own passes of this size
        // ran fastest with the stream variant. The call's one-card side is layer parallel, the split's variant the stream.
        double mu[PP_PATHS] = {}, var[PP_PATHS] = {};
        bool ok[PP_PATHS] = {}, known[PP_PATHS] = {}, tonly[PP_PATHS] = {};
        for (int p = 0; p < PP_PATHS; ++p) { mu[p] = 1e9; var[p] = 1.0; }
        mu[PP_RING] = 2744e3; mu[PP_MIX] = 2562e3; mu[PP_LP] = 2536e3;
        for (int p : { PP_RING, PP_MIX, PP_LP }) { ok[p] = known[p] = true; var[p] = 100e3 * 100e3; }
        const double split_took[3] = { 2.59e6 / 470.0, 2.93e6 / 470.0, 2.95e6 / 470.0 };
        const pp_pick_out o = pp_pick(mu, var, ok, known, tonly, 1.0, split_took);
        check("one card: the split runs its fastest variant (stream)", o.pick == PP_RING);
        check("one card: the call's one-card side stays layer parallel", pp_one_card_pick(o) == PP_LP);
    }
    {   // a grow turn's tail call (4 tokens) takes no rotation slot: the big calls see every option in turn
        int call = 0; std::string seen;
        for (int turn = 0; turn < 9; ++turn) {
            for (uint32_t n : { 201u, 4u }) {
                const char * o = pp_rot_takes_call(n) ? pp_rot_option(call, true, 4) : "tail";
                if (n == 201u) { seen += std::string(o ? o : "planner") + " "; }
            }
        }
        check("rotation: 9 big calls get 9 different options", seen == "planner stream chain dec mix lp k1 k2 k4 ");
        check("rotation: a 4-token call takes no slot", !pp_rot_takes_call(4) && pp_rot_takes_call(8));
    }
    {   // a forced chain the pass refused (decided again: the stream) streams into the blocks (the 8 GB laptop Qwen3.8 crash on plain whole-tensor inputs)
        check("refused forced chain, staging=0: streams", pp_call_streams_into_blocks("chain", true, false, false));
        check("forced chain that runs: does not stream", !pp_call_streams_into_blocks("chain", true, true, false));
        check("refused forced decode chain, staging=0: streams", pp_call_streams_into_blocks("dec", true, false, false));
        check("refused forced chain, staged: the planner's rule (no stream)", !pp_call_streams_into_blocks("chain", false, false, false));
    }
    {   // a path's estimate never goes below its calculated upload x its smallest measured ratio (OLMoE 176 tokens: stream fit 178 ms, U 1854 ms, took/U >= 1.27)
        double r = 0.0;
        check("floor: no sample, no floor", pp_floor_time(178e3, r, 1854e3) == 178e3);
        pp_lo_ratio_add(r, 2354e3, 1854e3, 400e3); pp_lo_ratio_add(r, 3000e3, 1500e3, 400e3); pp_lo_ratio_add(r, 0.0, 1000e3, 400e3);
        check("floor: the smallest ratio is kept", std::fabs(r - 2354.0 / 1854.0) < 1e-9);
        check("floor: the stream's 178 ms fit is lifted to its measured bound", pp_floor_time(178e3, r, 1854e3) > 2300e3);
        check("floor: a mean above the floor stays", pp_floor_time(5000e3, r, 1854e3) == 5000e3);
        check("floor: a path with no upload has no floor", pp_floor_time(178e3, r, 0.0) == 178e3);
        {   // a looped model: a layer that runs twice uploads twice, held or not
            pp_sums a(1, 1), b(1, 1);
            for (int l = 0; l < 74; ++l) { pp_sums_add(a, 512, 2.585e9, 0.0, false, true, 1.0, 25.7e3, 0.0, 25.7e3, 0.0, 0); pp_sums_add(b, 512, 2.585e9, 0.0, false, true, 1.0, 25.7e3, 0.0, 25.7e3, 0.0, 0, l < 28 ? 2 : 1); }
            check("looped layers: GLM 5.4's uploads are 10.2 s a pass, once a layer gives 7.4", std::fabs(b.U / 10.26e6 - 1.0) < 0.01 && std::fabs(b.Ul[0] / b.U - 1.0) < 1e-9 && a.U < 7.5e6);
            pp_sums h(1, 1); pp_sums_add(h, 512, 2.0e9, 0.0, true, true, 1.0, 20e3, 0.0, 20e3, 0.0, 0, 3);
            check("looped layers: an expert the card holds is uploaded for the later runs only", std::fabs(h.U - 2.0 * 2.0e9 / 20e3) < 1.0);
        }
        {   // GLM 5.4 on one card after three passes of 4096 tokens: the stream must stay for 2048 and 512 tokens (it was struck out: 32.3 s for 23.1, 18.6 for 12.9)
            double q = 0.0;
            for (double t : { 46524e3, 44920e3, 44907e3 }) { pp_lo_ratio_add(q, t, 7126e3, 10803.3 * 4096); }
            struct { double n, raw, router; } c[2] = { { 2048, 26139e3, 29503e3 }, { 512, 11629e3, 12576e3 } };
            for (const auto & x : c) {
                pp_metrics m; m.n = x.n; m.comp_us_tok = 10803.3; m.U = 7126e3; m.up = 7377e3;
                const double ran_s = pp_floor_time(x.raw, q, m.U);
                check("floor: passes that computed all the time leave the stream in for a shorter one", ran_s < x.router && pp_switch_pick(m, 0.0, ran_s, true) == PP_SWITCH_ROUTER_OUT);
            }
        }
    }
    {   // the dense split takes a call only when its path is the planner's own (GLM 3.0bit, 140 tokens: the rotation's "k1" ran dense, k never measured)
        check("split may take: the planner's own path", pp_split_may_take(false, false, false, 0.0));
        check("split may take: the planner's k pick (pp-k not set)", pp_split_may_take(false, false, false, 2.0));
        check("split leaves: --moe pp-path", !pp_split_may_take(true, false, false, 0.0));
        check("split leaves: the pp-check=2 rotation's option", !pp_split_may_take(false, true, false, 0.0));
        check("split leaves: --moe pp-k with a multiplier", !pp_split_may_take(false, false, true, 1.0));
        check("split may take: --moe pp-k=0", pp_split_may_take(false, false, true, 0.0));
    }
    printf(g_fail ? "\npp_decide tests: %d failed\n" : "\npp_decide tests: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
