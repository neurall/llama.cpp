// Unit tests of the prompt planner's strategy estimators (src/llama-estimate-fork.h): each strategy's time from hand-made metrics. CPU only, no model.
#include "../src/llama-estimate-fork.h"
#include "../src/llama-threadstart-fork.h"
#include "../src/llama-place-fork.h"
#include "../src/llama-passplan-fork.h"
#include "../src/llama-passbalance-fork.h"
#include "../src/llama-pipe-fork.h"
#include "../common/cpu-topo-fork.h"
#include "../common/moe-place-fork.h"
#include "../src/llama-splitplan-fork.h"
#include "../ggml/src/ggml-jointtimes-fork.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <set>

static int g_fail = 0;
static void near(const char * what, double got, double want) {
    if (std::fabs(got - want) > 1e-6 * std::max(1.0, std::fabs(want))) { printf("FAIL %s: got %.6f, want %.6f\n", what, got, want); g_fail++; }
}

// One server's thread search before its first request (src/llama-threadstart-fork.h): a token costs ms(n) on n threads; while the threads of a higher count before
// still spin (spin_ms after the change), a token costs `beside` times that; on all the threads `spike_p` of the tokens take `spike_ms` more.
struct start_run { int count = 0, tokens = 0; double ms = 0.0; };
template <typename F> static start_run run_start(int need, int cores, int all, F ms, double spike_p, double spike_ms, double spin_ms, double beside, double sd, unsigned seed) {
    std::mt19937 rng(seed); std::normal_distribution<double> g(0.0, 1.0); std::uniform_real_distribution<double> u01(0.0, 1.0);
    thread_ladder lad; lad.start(thread_start_counts(need, cores, all));
    start_run r; int cur = 0; double spin_left = 0.0;
    while (!lad.done() && r.tokens < 100000) {
        const int n = lad.now();
        if (n < cur) { spin_left = spin_ms; } else if (n > cur) { spin_left = 0.0; }
        cur = n;
        const double t = ms(n) * (spin_left > 0.0 ? beside : 1.0) * (1.0 + sd * g(rng)) + (n == all && u01(rng) < spike_p ? spike_ms : 0.0);
        spin_left -= t; r.ms += t; r.tokens++;
        lad.feed(1000.0 * t);
    }
    r.count = lad.best();
    return r;
}

int main() {
    {   // the dense split's look at the cards: a draft's verify call (2, 3 tokens) is decode, at most once a second; a prompt pass every time
        const bool cases_ok = !dsplit_hw_due(2, 5000, 1000) && !dsplit_hw_due(3, 900000, 1000) && !dsplit_hw_due(1, 5000, 1000) &&
                              dsplit_hw_due(2, 1002000, 1000) && dsplit_hw_due(1, 5000, 0) && dsplit_hw_due(64, 5000, 1000) && dsplit_hw_due(512, 5000, 4000);
        if (!cases_ok) { printf("FAIL dsplit_hw_due: a verify call of 2 or 3 tokens looks at the cards on every call\n"); g_fail++; }
        // call_is_pass: a verify call (every token read) and a draft context's catch-up of a few tokens are decode calls; a prompt of any size is a pass,
        // and so is every call above the smallest pass (granule 32)
        const bool pass_ok = !call_is_pass(1, 1, false, 32) && !call_is_pass(2, 2, false, 32) && !call_is_pass(9, 9, false, 32) && !call_is_pass(2, 0, true, 32) &&
                             !call_is_pass(32, 0, true, 32) && call_is_pass(2, 1, false, 32) && call_is_pass(20, 1, false, 32) && call_is_pass(20, 0, false, 32) &&
                             call_is_pass(12000, 1, false, 32) && call_is_pass(12000, 0, true, 32) && call_is_pass(64, 64, false, 32) && call_is_pass(33, 33, false, 32) &&
                             // two users' rounds of 17 tokens in one call; a prompt beside another user's answer token stays a pass
                             !call_is_pass(34, 34, false, 32, 34) && !call_is_pass(34, 0, true, 32, 34) && call_is_pass(35, 35, false, 32, 34) && call_is_pass(34, 2, false, 32, 34);
        if (!pass_ok) { printf("FAIL call_is_pass: a verify call of a few tokens or a draft's catch-up is booked as a prompt pass\n"); g_fail++; }
        // last_pass_waits: only the expert cache learns from the last pass's time; a dense model without it (Qwen3.8-27B, moe_cache 0) must not stall on it
        const bool wait_ok = last_pass_waits(true, true, true) && !last_pass_waits(true, true, false) && !last_pass_waits(true, false, true) &&
                             !last_pass_waits(false, true, true);
        if (!wait_ok) { printf("FAIL last_pass_waits: a call without the expert cache waits for the cards, or a middle pass does\n"); g_fail++; }
    }
    // 100 tokens, 10 us compute per token; all times in us, SSD 2 GB/s = 2000 bytes per us
    pp_metrics m;
    m.n = 100.0; m.comp_us_tok = 10.0; m.ssd_gbs = 2.0;
    m.U = 4000.0; m.M = 20e6;      // 4 ms over the link, 20 MB only the SSD has: 10 ms
    m.Um = 3000.0; m.Mm = 2e6;     // the mix: 3 ms over the link, 1 ms from the SSD
    m.up = 500.0; m.cpu = 1500.0; m.ssd_miss = 200.0; m.wait_us = 300.0;
    m.chunk_us = 50.0;
    const double Uk[2] = { 800.0, 1600.0 }, Mk[2] = { 4e6, 1e6 };
    m.Uk = Uk; m.Mk = Mk;

    {   // layer parallel streams its card's layers in bulk: the link's probed rate, not the per-expert average of decode's uploads (Vulkan: 2 against
        // 22 GB/s, layer parallel priced at 39.6 s for an 11.07 s pass, and its x0.28 miss made the never-run plain stream look like 4.2 s: it took 14.5)
        pp_sums s(0, 2);
        pp_sums_add(s, 100.0, 22e3, 0.0, false, false, 0.5, 22e3, 2e3, 22e3, 1e3, 1);   // 22 kB: bulk 22e3 bytes/us, one expert at a time 2e3
        near("layer parallel upload at the link's bulk rate", s.Ul[1], 1.0);
        near("a miss at the per-expert rate", s.miss.empty() ? -1.0 : s.miss[0].us, 11.0);
    }
    near("ssd", pp_ssd_us(m, 2e6), 1000.0);
    near("miss on gpu: the link is slower", estimate_moe_miss_ongpu_time(m), 500.0);
    near("miss on cpu", estimate_moe_miss_oncpu_time(m), 1500.0);
    near("full stream upload: the SSD is slower", estimate_fullstream_upload_time(m), 10000.0);
    near("full stream per token: the upload hides the compute", estimate_fullstream_time_per_token(m), 100.0);
    near("mix upload: the link is slower", estimate_mix_upload_time(m), 3000.0);
    near("mix per token", estimate_mix_time_per_token(m), 30.0);
    near("router per token: misses + wait + compute", estimate_router_time_per_token(m), (500.0 + 300.0 + 1000.0) / 100.0);
    near("decode chain: side by side + compute + ssd", estimate_decodechain_time(m), 500.0 * 1500.0 / 2000.0 + 1000.0 + 200.0);
    near("decode chain per token", estimate_decodechain_time_per_token(m), (375.0 + 1000.0 + 200.0) / 100.0);
    near("predictor x1: the SSD is slower, late factor", estimate_predictor_upload_time(m, 0, 1.5), 1.5 * 2000.0);
    near("predictor x2: the link is slower", estimate_predictor_upload_time(m, 1, 1.0), 1600.0);
    near("predictor per token: never under the compute", estimate_predictor_time_per_token(m, 1, 0.5), 10.0);

    // a slow SSD turns the misses' time over to it, and with it the router path
    m.ssd_miss = 900.0;
    near("miss on gpu: the SSD is slower", estimate_moe_miss_ongpu_time(m), 900.0);
    near("router per token with it", estimate_router_time_per_token(m), (900.0 + 300.0 + 1000.0) / 100.0);
    // the decode chain's learned parts: fixed, misses ratio, and chunks that pass the compute
    m.dec_f = 100.0; m.dec_r = 2.0; m.dec_kc = 30.0;
    near("decode chain learned", estimate_decodechain_time(m), 100.0 + 375.0 * 2.0 + 1500.0 + 900.0);
    // no SSD rate: the link alone; no compute measured: the upload alone
    m.ssd_gbs = 0.0; m.comp_us_tok = 0.0;
    near("full stream without an SSD rate", estimate_fullstream_time_per_token(m), 40.0);
    // layer parallel: each card's turn is its own uploads (its link or the SSD) or its own compute, whichever is longer, the turns in a row
    {
        pp_metrics l; l.n = 100.0; l.comp_us_tok = 10.0; l.ssd_gbs = 2.0;
        l.Ul = { 3000.0, 1000.0 }; l.Ml = { 8e6, 0.0 }; l.share = { 0.5, 0.5 };   // card 0: 3 ms over its link, 4 ms from the SSD; card 1: 1 ms
        near("layer parallel upload: each card's link or the SSD", estimate_layerparallel_upload_time(l), 4000.0 + 1000.0);
        near("layer parallel: each turn its longest part", estimate_layerparallel_time(l), 4000.0 + 1000.0);
        l.comp_us_tok = 100.0;   // 10 ms of compute, 5 ms a turn
        near("layer parallel compute-bound: the turns add up to the compute", estimate_layerparallel_time(l), 5000.0 + 5000.0);
        near("layer parallel per token", estimate_layerparallel_time_per_token(l), 100.0);
    }
    // the crossover the planner looks for: a short pass favours the router, a long one the stream
    pp_metrics a; a.n = 64.0; a.comp_us_tok = 100.0; a.U = 4e6; a.up = 1e6; a.wait_us = 2e5;
    pp_metrics b = a; b.n = 4096.0; b.up = 3.9e6; b.wait_us = 4e5;
    if (!(estimate_router_time_per_token(a) < estimate_fullstream_time_per_token(a))) { printf("FAIL short pass: router must win\n"); g_fail++; }
    if (!(estimate_fullstream_time_per_token(b) < estimate_router_time_per_token(b))) { printf("FAIL long pass: stream must win\n"); g_fail++; }

    // ---- simulated machines: no model, no card. A DeepSeek-sized model (60 layers x 256 experts of 8.6 MB = 132 GB, 8 picked) on machines made of numbers ----
    pp_model ds; ds.layers = 60; ds.experts = 256; ds.used = 8; ds.expert_bytes = 8.6e6;
    pp_machine pc; pc.ssd_gbs = 3.0; pc.cpu_gbs = 40.0; pc.ram_gb = 101.0; pc.link_gbs = { 26.0, 6.4 }; pc.vram_gb = { 4.0, 4.0 }; pc.comp_us_tok = { 1500.0, 1500.0 }; pc.router_wait_us_layer = 3000.0;
    const double lim = 16384.0;
    auto check = [&](const char * what, bool ok) { if (!ok) { printf("FAIL sim: %s\n", what); g_fail++; } };
    printf("crossover router -> full stream, tokens per pass (0: stream always, %.0f: never)\n", lim + 1.0);
    printf("%-34s %8s\n", "machine", "tokens");
    auto row = [&](const char * name, const pp_machine & hw) { const double x = pp_crossover_tokens(hw, ds, lim); printf("%-34s %8.0f\n", name, x); return x; };
    const double x_pc = row("two cards, 101 GB RAM, SSD 3 GB/s", pc);
    // a slower SSD makes every streamed byte dearer: the router keeps winning up to a larger pass (never the other way)
    double prev = x_pc;
    for (const double ssd : { 2.0, 1.0, 0.5 }) {
        pp_machine hw = pc; hw.ssd_gbs = ssd;
        char nm[64]; snprintf(nm, sizeof nm, "  SSD %.1f GB/s", ssd);
        const double x = row(nm, hw);
        check("a slower SSD never moves the crossover down", x >= prev);
        prev = x;
    }
    // less RAM puts more of the model on the SSD: the same direction (the small-RAM machines users have)
    prev = x_pc;
    for (const double ram : { 64.0, 32.0, 16.0, 8.0 }) {
        pp_machine hw = pc; hw.ram_gb = ram;
        char nm[64]; snprintf(nm, sizeof nm, "  RAM %.0f GB", ram);
        const double x = row(nm, hw);
        check("less RAM never moves the crossover down", x >= prev);
        prev = x;
    }
    // a faster link makes the stream cheaper: the crossover never moves up (all in RAM, so the link is the limit)
    pp_machine ramful = pc; ramful.ram_gb = 200.0;
    prev = row("all experts in RAM, link 6.4 GB/s", [&] { pp_machine hw = ramful; hw.link_gbs = { 6.4 }; hw.vram_gb = { 4.0 }; return hw; }());
    for (const double l : { 13.0, 26.0, 52.0 }) {
        pp_machine hw = ramful; hw.link_gbs = { l }; hw.vram_gb = { 4.0 };
        char nm[64]; snprintf(nm, sizeof nm, "  link %.0f GB/s", l);
        const double x = row(nm, hw);
        check("a faster link never moves the crossover up", x <= prev);
        prev = x;
    }
    // a slower card hides more upload under its compute: the stream is never dearer for it
    {
        pp_machine slow = ramful; slow.comp_us_tok = { 6000.0 };
        check("a slower card never moves the crossover up", row("all in RAM, card 4x slower", slow) <= row("all in RAM", ramful));
    }
    // everything on the cards: nothing to upload, both paths are the compute, plus the router's wait
    {
        pp_machine big = pc; big.vram_gb = { 140.0 }; big.link_gbs = { 26.0 };   // one card: the stream computes on the fastest card, what a second card holds it still uploads
        const pp_metrics mb = pp_metrics_for(big, ds, 512.0);
        near("model on the cards: the stream is the compute", estimate_fullstream_time_per_token(mb), 1500.0);
        near("model on the cards: no misses", estimate_moe_miss_ongpu_time(mb), 0.0);
        check("model on the cards: the stream from the first token", pp_crossover_tokens(big, ds, lim) == 0.0);
    }
    // more card memory never makes any path slower
    for (const double n : { 64.0, 1024.0, 8192.0 }) {
        pp_machine a4 = pc, a16 = pc; a16.vram_gb = { 16.0, 16.0 };
        const pp_metrics m4 = pp_metrics_for(a4, ds, n), m16 = pp_metrics_for(a16, ds, n);
        check("more card memory: stream not slower", estimate_fullstream_time_per_token(m16) <= estimate_fullstream_time_per_token(m4));
        check("more card memory: router not slower", estimate_router_time_per_token(m16) <= estimate_router_time_per_token(m4));
        check("more card memory: decode chain not slower", estimate_decodechain_time_per_token(m16) <= estimate_decodechain_time_per_token(m4));
    }

    // layer parallel on two cards with equal links, everything in RAM: it uploads no more than the stream (each card's cached experts stay where they are) and never
    // beats the compute (the cards take turns)
    {
        pp_machine eq = pc; eq.link_gbs = { 26.0, 26.0 }; eq.ram_gb = 200.0;
        for (const double n : { 512.0, 4096.0, 16384.0 }) {
            const pp_metrics mm = pp_metrics_for(eq, ds, n);
            check("layer parallel uploads no more than the stream", estimate_layerparallel_upload_time(mm) <= estimate_fullstream_upload_time(mm) + 1e-6);
            check("layer parallel never under the compute", estimate_layerparallel_time(mm) >= mm.comp_us_tok * n - 1e-6);
            printf("  equal links, %5.0f tokens: stream %.3f, mix %.3f, layer parallel %.3f ms per token\n", n, estimate_fullstream_time_per_token(mm) / 1e3,
                   estimate_mix_time_per_token(mm) / 1e3, estimate_layerparallel_time_per_token(mm) / 1e3);
        }
    }

    // uneven picks: the cold experts are touched late, so the router keeps winning longer (the real models are far from uniform)
    prev = x_pc;
    for (const double skew : { 0.5, 1.0, 1.5 }) {
        pp_model hot = ds; hot.heat_skew = skew;
        const double x = pp_crossover_tokens(pc, hot, lim);
        printf("  heat skew %.1f                      %8.0f\n", skew, x);
        check("uneven picks never move the crossover down", x >= prev);
        prev = x;
    }

    // ---- estimate against measured (the two-card machine rows; printed, not asserted: where the estimators are off is the planner's weakness list) ----
    {
        pp_machine pc1 = pc; pc1.vram_gb = { 1.2, 1.2 };   // a first request: 6% of the cache blocks hold an expert
        pp_model dsk = ds; dsk.heat_skew = 1.0;
        struct row_t { const char * what; double n; int path; double measured_s; };   // path 0 stream, 1 router, 2 decode chain
        const row_t rows[] = {
            { "DeepSeek 117 tokens, stream",        117.0,   0, 20.0 },
            { "DeepSeek 117 tokens, decode chain",  117.0,   2,  2.2 },
            { "DeepSeek 62 tokens, decode chain",    62.0,   2,  1.6 },
            { "DeepSeek 13489 tokens, stream",    13489.0,   0, 27.5 },
        };
        printf("%-36s %10s %10s %7s\n", "call", "est (s)", "meas (s)", "ratio");
        for (const auto & r : rows) {
            const pp_metrics mm = pp_metrics_for(pc1, dsk, r.n);
            const double est = (r.path == 0 ? estimate_fullstream_time_per_token(mm) : r.path == 1 ? estimate_router_time_per_token(mm) : estimate_decodechain_time_per_token(mm)) * r.n / 1e6;
            printf("%-36s %10.1f %10.1f %7.2f%s\n", r.what, est, r.measured_s, est / r.measured_s, est / r.measured_s > 1.5 || est / r.measured_s < 0.67 ? "  OFF" : "");
        }
    }

    // ---- router or full stream (pp_switch_pick): the arm the planner strikes out. Qwen3.8 IQ3_S, 2442-token calls, 2 x 3090, build chain_grid_claims ----
    {
        pp_metrics q; q.n = 2442.0; q.comp_us_tok = 78.0; q.up = 149e3; q.wait_us = 0.0; q.U = 1334e3;   // first request: compute calculated, no router wait known
        // the router 339 ms against the stream's 1334 struck the stream; the chain took 2449 ms, the release's stream and mix 1767
        check("cold: two calculated estimates strike nothing", pp_switch_pick(q, 0.0, 0.0, false) == PP_SWITCH_NONE);
        // second request: the chain's bound measured 2300 ms of compute; the stream's upload at the per-expert average (10.2 GB/s) is 2863 ms, at the probed maximum 1054
        q.comp_us_tok = 2300e3 / 2442.0; q.up = 436e3;
        q.U = 2863e3; check("per-expert link average: the router wins (the failure)", pp_switch_pick(q, 0.0, 0.0, true) == PP_SWITCH_STREAM_OUT);
        q.U = 1054e3; check("probed link maximum: the stream wins", pp_switch_pick(q, 0.0, 0.0, true) == PP_SWITCH_ROUTER_OUT);
        // a path measured here counts with its real time (Qwen3.8 IQ4_XS 512-token passes: router 2.9-3.0 ms a token, the stream measured 3.6-3.8)
        pp_metrics r; r.n = 512.0; r.comp_us_tok = 2000.0; r.up = 300e3; r.wait_us = 200e3; r.U = 1e6;
        check("measured stream slower than the router's estimate: the stream is struck", pp_switch_pick(r, 0.0, 3.7e3 * 512.0, true) == PP_SWITCH_STREAM_OUT);
        check("measured router slower than the stream's estimate: the router is struck", pp_switch_pick(r, 5e3 * 512.0, 0.0, true) == PP_SWITCH_ROUTER_OUT);
        check("a measured time decides without other measured inputs", pp_switch_pick(r, 5e3 * 512.0, 0.0, false) == PP_SWITCH_ROUTER_OUT);
        check("a tie goes to the stream", pp_switch_pick(r, 1e6, 1e6, true) == PP_SWITCH_ROUTER_OUT);
    }
    // a refused pass (Kimi K3.1 k3onepass): layer parallel's 4588-token pass at 4588 cells, its CUDA1 graph 5329.6 MiB beside the KV in a 6206.6 MiB pool
    {
        const uint32_t n = 4588; const uint64_t cells = 4588;
        const pp_refusal lp = pp_refusal_of(true, n, cells, 0.88, 2304);
        check("layer parallel refused: the ceiling is its own", lp.path_only);
        check("layer parallel refused: the call runs again at the same pass size (the one card held 4190-token passes, 57-63 t/s)", lp.retry_pass == n);
        check("layer parallel refused: its ceiling keeps it off a pass of that size", !pp_pass_under(lp.tc, n, (double) cells));
        check("layer parallel refused: a pass of half the tokens and cells stays its own", pp_pass_under(lp.tc, n / 2, cells / 2.0));
        check("no ceiling: every pass", pp_pass_under(0, 1e6, 1e6));
        const pp_refusal one = pp_refusal_of(false, n, cells, 0.88, 2304);
        check("the last resort refused: every path, smaller passes (as before)", !one.path_only && one.retry_pass == 2304);
        // CUDA1's record of graph sizes after that refusal (split_ab-k3-1pass.server.log): the start-up probes, estimates in the stream's layout (graph + CUDA scratch),
        // and the refused graph. A real size of 512 tokens or more takes the estimates out of the fit (need_real_only); the cap is the largest pass whose line leaves the
        // KV of 4608 cells (19968 B each) under the 8-chunk ring floor, 861 MiB short of the 6206.6 MiB pool
        const double MiB = 1048576.0;
        auto record = [&] { return std::map<int32_t, size_t>{ { 2720, (size_t) (2601.3 * MiB) }, { 5120, (size_t) (4891.2 * MiB) }, { 5152, (size_t) (4921.7 * MiB) },
                                                              { 5440, (size_t) (5196.5 * MiB) }, { 4588, (size_t) (5329.6 * MiB) } }; };
        const std::set<int32_t> est = { 2720, 5120, 5152, 5440 };
        auto cap = [&](const std::map<int32_t, size_t> & need) {
            bool real = false;
            for (const auto & kv : need) { real = real || (kv.first >= 512 && !est.count(kv.first)); }
            std::vector<std::pair<int32_t, size_t>> pts;
            for (const auto & kv : need) { if (!real || !est.count(kv.first)) { pts.push_back(kv); } }
            double a = 0.0, b = 0.0;
            return ppx_lend_line(pts, a, b) ? ((6206.6 - 861.0) * MiB - 4608.0 * 19968.0 - a) / b : 0.0;
        };
        std::map<int32_t, size_t> kept = record(), lp_rec = record(), one_rec = record();
        check("kept, the refused size alone is the fit: the stream's cap under the call (2304 + 2284 ran)", cap(kept) < n);
        pp_refusal_drop(lp, n, lp_rec);
        check("layer parallel refused: its graph's size leaves the record", lp_rec.count((int32_t) n) == 0 && lp_rec.size() == 4);
        check("layer parallel refused: the stream's cap holds the 4588-token call in one pass", cap(lp_rec) >= n);
        pp_refusal_drop(one, n, one_rec);
        check("the last resort refused: its size stays (its next pass is that layout, smaller)", one_rec.count((int32_t) n) == 1);
        printf("refused 4588-token pass: the stream's pool cap on CUDA1 %.0f tokens with the refused size kept, %.0f with it dropped\n", cap(kept), cap(lp_rec));
    }

    // the CPU/GPU split's A/B (ab_tune): token times from a made-up cost of the multiplier, the search must land on its optimum
    {
        auto drive = [](ab_tune & a, int n, auto && cost, bool differs = true) { for (int i = 0; i < n; ++i) { a.feed(cost(a.now(), i), differs); } };
        auto vee = [](double opt) { return [opt](double b, int) { return 400.0 + 20.0 * std::fabs(std::log2(b) - std::log2(opt)); }; };
        ab_tune up; drive(up, 60, vee(4.0));
        check("uploads cheaper than priced: the multiplier climbs to 4 and stops", up.base == 4.0 && up.st == 0);
        ab_tune dn; drive(dn, 60, vee(0.25));
        check("the CPU cheaper than priced: x2 loses, then halves to 0.25", dn.base == 0.25 && dn.st == 0);
        ab_tune same; drive(same, 60, vee(4.0), false);
        check("a candidate that splits no layer differently never wins", same.base == 1.0);
        ab_tune warm; drive(warm, 60, [](double, int i) { return 400.0 - 2.0 * i; });
        check("a warming cache alone (later tokens faster) moves nothing", warm.base == 1.0);
        ab_tune top; drive(top, 80, [](double b, int) { return 400.0 - 10.0 * std::log2(b); });
        check("cheaper the higher: stops at the bound 16", top.base == 16.0 && top.st == 0);
        // settled: the next search starts after `every` tokens (the user's 100)
        ab_tune rs; int i = 0, at = -1;
        for (; i < 1000; ++i) { const bool done = rs.feed(vee(4.0)(rs.now(), i), true); if (done && rs.st == 0 && at < 0) { at = i; } if (at >= 0 && rs.st == 1) { break; } }
        check("the search runs again 100 tokens after it settled", at >= 0 && i - at == 100);
        ab_tune ab; drive(ab, 1, vee(4.0)); ab.abort(); check("abort: the samples are dropped, the search restarts on the next token", ab.st == 0 && ab.since == ab.every);
        // noise: +-5% per token around a flat cost, 20 searches; the multiplier may move only when a pair series says so, never past the bounds
        ab_tune nz; std::mt19937 rng(7); std::uniform_real_distribution<double> u(0.95, 1.05);   // not an LCG: its consecutive outputs correlate with the b c alternation
        drive(nz, 2000, [&](double, int) { return 400.0 * u(rng); });
        check("noise: the multiplier stays within one step of 1", nz.base >= 0.5 && nz.base <= 2.0);
        printf("ab_tune noise: 2000 tokens flat cost +-5%%: multiplier %.4g\n", nz.base);
    }

    // the decode thread search (thread_search) on made-up answers of 100 tokens (answers of 64-100 tokens, "we need quick in max 12t solution").
    // A token's time: a base, its upload MiB at 0.012 ms each, its CPU work (half fixed, half by its CPU MiB) at the shape's speed for that thread count, 4%
    // unexplained and a slow token in 30. CPU MiB scatter 35% around 180; uploads mostly about 40 MiB, one token in 7 about 400, and 6x more on an answer's first
    // tokens (the cache refills after the prompt): raw times scatter 10-15% as after the sane cells' long prompts, and the bytes explain most of it as they did in
    // those cells' TOK lines. The search starts at the computed count (GPUs: the true cores, 32 on the two-card machine; CPU only: all 64 threads) and compares the count in use
    // with its half; an answer samples 2 warm-up tokens and at most 5 pairs, a clear win walks on at the next answer. 200 seeds per shape, 30 answers each: 95%
    // must land within the shape's tolerance of the best count's time, and no answer may spend more than 12 tokens searching.
    {
        struct shape { const char * name; double base; double (*cpu)(int); bool cache; double tol; int start; };
        double (*mem)(int) = [](int n) { return 112.0 / std::min(n, 32) + 0.1 * std::max(0, n - 32); };
        const shape shapes[] = {
            { "memory-bound, best at the 32 cores (DeepSeek, MiMo), GPUs", 28.9, mem, true, 1.05, 32 },
            { "memory-bound, CPU only (all 64 threads first)",             28.9, mem, true, 1.05, 64 },
            { "contention, best near 16 (Vulkan), GPUs",                   20.0, [](int n) { return 80.0 / n + 0.3 * n; }, true, 1.05, 32 },
            { "compute-bound, SMT helps, best at 64, CPU only",            20.0, [](int n) { return 400.0 / (std::min(n, 32) + 0.3 * std::max(0, n - 32)); }, true, 1.05, 64 },
            { "no expert cache (no byte counters), best at 32, GPUs",      28.9, mem, false, 1.05, 32 },
            // MiMo V2.6 12k/1k measured at fixed counts (search off, tokens 200-999 of both runs): 16 threads 26.8 ms a token, 24 25.6, 31 25.8. 16 is 4.7%
            // slower, inside 5%, so this shape asks for 2%
            { "flat top at 24-31, 16 4.7% slower (MiMo measured), GPUs",   23.2, [](int n) { return 57.6 / n + 0.1 * std::max(0, n - 24); }, true, 1.02, 32 },
            // the walk's neighbour checks (thread_plan; the old search settled 32 on 3 servers, 40 on one, 48 on two): a best between the start and its half, and one above the start
            { "best at 24: 32 is 6% slower, 16 13%, GPUs",                 20.0, [](int n) { return 4.0 + (n > 24 ? 0.19 * (n - 24) : 0.38 * (24 - n)); }, true, 1.03, 32 },
            { "best at 24, 16 as fast as 32 (6% slower), GPUs",            20.0, [](int n) { return 4.0 + 0.19 * std::abs(n - 24); }, true, 1.03, 32 },
            { "compute-bound, SMT helps, best at 64, GPUs (start 32)",     20.0, [](int n) { return 400.0 / (std::min(n, 32) + 0.45 * std::max(0, n - 32)); }, true, 1.05, 32 },
        };
        for (const shape & sh : shapes) {
            double best = 1e30; int nbest = 0;
            for (int n = 1; n <= 64; ++n) { if (sh.base + sh.cpu(n) < best) { best = sh.base + sh.cpu(n); nbest = n; } }
            int good = 0, low = 0, high = 0, over12 = 0; double searched = 0.0, cost = 0.0;
            for (int seed = 1; seed <= 200; ++seed) {
                std::mt19937 rng(seed); std::normal_distribution<double> g(0.0, 1.0); std::uniform_real_distribution<double> u01(0.0, 1.0);
                thread_plan pl; pl.start(sh.start, 64);
                thread_search ts; ts.start(pl.b, pl.cand());
                for (int a = 0; a < 30; ++a) {
                    if (ts.settled()) { if (!pl.settled()) { ts.start(pl.b, pl.cand()); } } else { ts.resume(); }   // the engine at an answer's first token
                    int in_search = 0;
                    for (int i = 0; i < 100; ++i) {
                        in_search += ts.sampling() ? 1 : 0;
                        const int n = ts.now();
                        const double x = 180.0 * std::exp(0.35 * g(rng));
                        const double up = (u01(rng) < 1.0 / 7.0 ? 400.0 : 40.0) * std::exp(0.5 * g(rng)) * (1.0 + 5.0 * std::exp(-i / 30.0));
                        double t = (sh.base + 0.012 * up) * (1.0 + 0.05 * std::exp(-i / 40.0)) + sh.cpu(n) * (0.5 + 0.5 * x / 180.0);
                        t *= std::exp(0.04 * g(rng)) * (u01(rng) < 1.0 / 30.0 ? 1.25 : 1.0);
                        cost += (sh.base + sh.cpu(n)) / best;
                        if (sh.cache ? ts.feed(t, x, up) : ts.feed(t)) { pl.step(ts.won); }
                    }
                    searched += in_search; over12 += in_search > 12 ? 1 : 0;
                }
                const double r = (sh.base + sh.cpu(pl.b)) / best;
                if (r <= sh.tol) { ++good; } else if (ts.b < nbest) { ++low; } else { ++high; }
            }
            printf("thread search, %s: %d of 200 within %.0f%% of the best %d (off: %d too low, %d too high); %.1f tokens searched an answer, the counts used %.2f%% over the best\n",
                   sh.name, good, (sh.tol - 1.0) * 100.0, nbest, low, high, searched / 6000.0, (cost / 600000.0 - 1.0) * 100.0);
            check("thread search: within the shape's tolerance of the best count's time in 95% of the seeds", good >= 190);
            check("thread search: no answer spends more than 12 tokens searching", over12 == 0);
        }
    }

    {   // the walk's plan alone: which count is tried next
        thread_plan p; p.start(32, 64);
        check("thread plan: the half first", p.cand() == 16 && p.ph == 'h');
        p.step(false);
        check("thread plan: the half lost: the count between", p.cand() == 24 && p.ph == 'q');
        p.step(false);
        check("thread plan: that lost too and the walk never went down: 3/2 of the count", p.cand() == 48 && p.ph == 'u');
        p.step(true);
        check("thread plan: above won: all the threads next", p.b == 48 && p.cand() == 64 && p.ph == 'a');
        p.step(false);
        check("thread plan: settled on the last winner", p.settled() && p.b == 48);
        thread_plan q; q.start(32, 64); q.step(true);
        check("thread plan: the half won: its own half next", q.b == 16 && q.cand() == 8 && q.ph == 'h');
        q.step(false);
        check("thread plan: its half lost: the count between", q.cand() == 12 && q.ph == 'q');
        q.step(false);
        check("thread plan: then the count never tried, between it and the count it beat", q.cand() == 24 && q.ph == 'u');
        q.step(true);
        check("thread plan: that won: settled there, nothing at or above the count that lost", q.settled() && q.b == 24);
        thread_plan q2; q2.start(32, 64); q2.step(false); q2.step(true);
        check("thread plan: the count between won at once: the walk ends there", q2.settled() && q2.b == 24);
        thread_plan r; r.start(64, 64); r.step(false); r.step(false);
        check("thread plan: a start on all the threads has nothing above", r.settled() && r.b == 64);
        thread_plan o; o.start(1, 64);
        check("thread plan: one thread has no half and no count between: straight to the count above", o.ph == 'u' && o.cand() == 2);
        thread_plan st; st.resume(16, 64, 'q', 32);
        check("thread plan: a stored walk goes on at its phase, under the start it came down from", st.cand() == 12 && st.ph == 'q' && st.hi == 32);
        st.step(false); st.step(false);
        check("thread plan: a stored walk that came down ends under its start", st.settled() && st.b == 16);
    }

    // the drift watch beside the settled thread search (drift_watch). MiMo's decode after a 60k prompt runs in phases of about 320 tokens with and without expert uploads
    // (TOK lines: 26-28 ms at about 520 MiB of CPU + upload work a token, 30-33 ms at about 850 MiB): the box did not change, so no search again. The old rule
    // (time alone, a 64-token window 10% over the best twice) restarted the search from 64 threads once a cell. A box 20% slower at the same work must still be seen, as must
    // one without byte counters (work 0).
    {
        auto run = [](double comparable, bool phases, bool load, int seed) {
            drift_watch dw; dw.comparable = comparable;
            std::mt19937 rng(seed); std::normal_distribution<double> g(0.0, 1.0);
            for (int i = 0; i < 2000; ++i) {
                const bool up = phases && (i / 320) % 2 == 1;
                double t = (up ? 31.0 : 27.0) * std::exp(0.04 * g(rng));
                const double w = phases ? (up ? 850.0 : 520.0) * std::exp(0.15 * g(rng)) : 0.0;
                if (load && i >= 1000) { t *= 1.2; }
                if (dw.feed(t, w)) { return i; }
            }
            return -1;
        };
        int false_old = 0, false_new = 0, seen = 0, seen_flat = 0, false_flat = 0;
        for (int seed = 1; seed <= 100; ++seed) {
            false_old  += run(1e9, true, false, seed) >= 0;
            false_new  += run(0.25, true, false, seed) >= 0;
            const int at = run(0.25, true, true, seed);
            seen       += at >= 1000 && at < 1600;   // the load starts in an upload phase: seen in the next phase without uploads (1280) plus two windows
            false_flat += run(0.25, false, false, seed) >= 0;
            const int af = run(0.25, false, true, seed);
            seen_flat  += af >= 1000 && af < 1000 + 4 * 64;
        }
        printf("drift watch: upload phases restart the search in %d of 100 seeds by time alone, %d at the same work; a 20%% slower box seen in %d (phases) and %d (no byte counters, %d false)\n",
                false_old, false_new, seen, seen_flat, false_flat);
        check("drift watch: upload phases are no drift", false_new == 0);
        check("drift watch: a slower box at the same work is seen", seen >= 98 && seen_flat >= 98 && false_flat == 0);
        drift_watch dw; for (int i = 0; i < 64; ++i) { dw.feed(27.0, 520.0); }
        dw.reset(); for (int i = 0; i < 64; ++i) { dw.feed(40.0, 520.0); }   // a new request: a 128k context runs slower; its own first window is its baseline
        bool again = false; for (int i = 0; i < 256; ++i) { again |= dw.feed(40.0, 520.0); }
        check("drift watch: a new request starts its own baseline", !again);
        // the refill a prompt leaves behind (the expert cache's background uploads) slows a request's first windows at comparable work: GLM two-card Vulkan,
        // "64 tokens at 90.58 ms/token against 73.83 settled" restarted the search from 64 threads in every slow run 2 (11-14 t/s against 17-18)
        auto refill_run = [](bool gate) {
            drift_watch w; int fired = -1;
            for (int i = 0; i < 64 * 12; ++i) {
                const bool refill = i < 64 * 6;
                const double t = refill && i >= 64 ? 91.0 : 74.0;
                if (w.feed(t, 520.0, gate && refill) && fired < 0) { fired = i; }
            }
            return fired;
        };
        check("drift watch: the refill's slow windows restart the search when they count (the GLM failure)", refill_run(false) >= 0);
        check("drift watch: no restart while the expert cache refills after a prompt", refill_run(true) < 0);
        drift_watch w2; bool seen2 = false;
        for (int i = 0; i < 64 * 4; ++i) { w2.feed(91.0, 520.0, true); }    // the refill
        for (int i = 0; i < 64 * 2; ++i) { w2.feed(74.0, 520.0); }          // after it: the baseline
        for (int i = 0; i < 64 * 3; ++i) { seen2 |= w2.feed(90.0, 520.0); } // other load on the box
        check("drift watch: a slower box after the refill is still seen", seen2);
    }
    {   // the self-tuner's knob order (self_tune's list without the predictor): GLM two-card Vulkan, SWAP_LEAD (320-token slices) first left
        // UPLOAD_WAIT untried over both 1k answers in 3 of 6 cells; gate 3 stayed on, 11-14 t/s against 18 with gate 0
        struct knob { const char * name; bool slow; };
        std::vector<knob> k = { { "SWAP_LEAD", true }, { "UPLOAD_WAIT", false }, { "UPLOAD_SHARE", true }, { "WAIT_SWAPS", false } };
        tune_order(k);
        int ahead = 0;   // decode tokens before UPLOAD_WAIT starts: each knob ahead of it at 3 slices of each of its 2 candidates
        size_t i = 0;
        for (; i < k.size() && strcmp(k[i].name, "UPLOAD_WAIT") != 0; ++i) { ahead += 2 * 3 * (k[i].slow ? 320 : 36); }
        check("self-tune: the upload gate is decided within the first 1k-token answer", i < k.size() && ahead + 2 * 3 * 36 <= 1024);
        check("self-tune: transient knobs first, each group in its listed order", strcmp(k[0].name, "UPLOAD_WAIT") == 0 && strcmp(k[1].name, "WAIT_SWAPS") == 0 &&
              strcmp(k[2].name, "SWAP_LEAD") == 0 && strcmp(k[3].name, "UPLOAD_SHARE") == 0);
    }
    {   // the self-tuner's verdict on one knob (tune_decide; slices in ms per token, incumbent 0, 3 to 8 slices each)
        std::vector<std::vector<double>> s = { { 25.0 }, { 28.0 } };
        tune_verdict v = tune_decide(s, 0, 3, 8);
        check("self-tune verdict: an alternative 12% slower after one slice each is dropped", v.done && v.pick == 0);
        s = { { 28.0, 28.1, 27.9 }, { 25.0, 25.1, 24.9 } };
        v = tune_decide(s, 0, 3, 8);
        check("self-tune verdict: a clear 10% win is taken after 3 slices each", v.done && v.sure && v.pick == 1);
        s = { { 28, 31, 26 }, { 27, 24, 29 } };
        v = tune_decide(s, 0, 3, 8);
        check("self-tune verdict: noisy slices are not final before the slice limit", !v.done);
        s = { std::vector<double>(8), std::vector<double>(8) };
        for (int j = 0; j < 8; ++j) { s[0][j] = j % 2 ? 31 : 26; s[1][j] = j % 2 ? 29 : 25; }
        v = tune_decide(s, 0, 3, 8);
        check("self-tune verdict: at the slice limit an unsure alternative leaves the value in use", v.done && !v.sure && v.pick == 0);
    }
    {   // the decode tuners take turns (tune_slice_counts, tune_drift_held). MiMo CUDA 12k/4k: the self-tuner's slices ran inside the thread search,
        // then a drift restart ran inside SWAP_LEAD's slices; SWAP_LEAD -2 (a clear 10% win on b15807) stayed 0, decode 34.5/33.6 t/s against 37.9/38.5
        thread_search s;
        s.start(64);
        int counted = 0, searched = 0;
        for (int i = 0; i < 2000 && s.sampling(); ++i) {
            searched++;
            if (tune_slice_counts(true, false, !s.sampling())) { counted++; }
            const double t = 25000.0 * (1.0 + 0.15 * std::fabs(std::log2(s.now() / 32.0))) * (1.0 + 0.02 * (double) ((i * 7919) % 11 - 5) / 5.0);
            s.feed(t, 1.0 + 0.01 * (i % 7), 1.0 + 0.01 * (i % 5));
        }
        check("decode tuners take turns: no self-tune slice token while the thread search samples", searched > 0 && counted == 0);
        check("decode tuners take turns: a slice counts a decode token once the search is quiet",
              tune_slice_counts(true, false, true) && !tune_slice_counts(true, true, true) && !tune_slice_counts(false, false, true));
        drift_watch open, closed;
        int fired_open = 0, fired_closed = 0;
        for (int i = 0; i < 64 * 12; ++i) {
            const double t = i < 64 * 4 ? 25000.0 : 28000.0;   // an arm under test, 12% slower at the same work
            fired_open += open.feed(t, 2.0, tune_drift_held(false, true));
            fired_closed += closed.feed(t, 2.0, tune_drift_held(false, false));
        }
        check("decode tuners take turns: a self-tune arm 12% slower does not restart the thread search", fired_open == 0);
        check("decode tuners take turns: with no cycle open a box 12% slower still restarts it", fired_closed > 0);
    }

    {   // the self-tuner's stored verdicts (tune_history_push, tune_history_pick: resume where the last server left off). MiMo CUDA 12k/4k: SWAP_LEAD -2
        // won 10% on b15807, yet every server tuned from the defaults and the b15828 candidate never reached it in 4096 tokens. A knob keeps its last 8 clear verdicts;
        // the next server starts it at the most frequent one, the newest on a tie
        std::string h;
        double v = 1.0;
        check("tune history: nothing stored, nothing picked", !tune_history_pick(h, v));
        tune_history_push(h, 0); tune_history_push(h, -2); tune_history_push(h, -2);
        check("tune history: the most frequent verdict", tune_history_pick(h, v) && v == -2);
        tune_history_push(h, 0);
        check("tune history: a tie goes to the newest", tune_history_pick(h, v) && v == 0);
        for (int i = 0; i < 10; ++i) { tune_history_push(h, 0.25); }
        check("tune history: the last 8 only", std::count(h.begin(), h.end(), ',') == 7 && tune_history_pick(h, v) && v == 0.25);
        check("tune history: a damaged entry picks nothing", !tune_history_pick(std::string("x,,y"), v));
    }

    {   // the refill after a prompt is a phase of its own (upload_gate_for). The DDR gate (UPLOAD_WAIT 3, on by default) held every upload while
        // the CPU computed uncached experts, the refill's too: after 12k prompts the refill of the blocks the prompt borrowed (8-17 GB on two cards) ran at 15-30
        // GB/s of the links' 53 (MiMo and GLM CUDA logs), and its decode tokens took 1.2-2.6x the steady ones
        {   // the self-tuner's slice order cancels a trend: two equal values on a token time that falls 0.05% a token (36-token slices, 8 each)
            auto trial = [](bool mirrored, size_t inc) {
                double sum[2] = { 0, 0 }; size_t tok = 0;
                for (size_t sl = 0; sl < 16; ++sl) {
                    const size_t v = mirrored ? tune_slice_value(sl, inc, 2) : (inc + sl) % 2;
                    for (int i = 0; i < 36; ++i, ++tok) { sum[v] += 30000.0 * (1.0 - 0.0005 * (double) tok); }
                }
                return (sum[1 - inc] - sum[inc]) / sum[inc];   // the alternative against the value in use
            };
            check("tuner slices: plain rotation favours the alternative on a falling token time (the measured bias)", trial(false, 1) < -0.01);
            check("tuner slices: there and back costs both values the same", std::fabs(trial(true, 1)) < 1e-9 && std::fabs(trial(true, 0)) < 1e-9);
            std::string o2, o3;
            for (size_t sl = 0; sl < 8; ++sl) { o2 += (char) ('0' + tune_slice_value(sl, 1, 2)); }
            for (size_t sl = 0; sl < 6; ++sl) { o3 += (char) ('0' + tune_slice_value(sl, 0, 3)); }
            check("tuner slices: the value in use runs first, then there and back", o2 == "10011001" && o3 == "012210");
        }
        check("refill phase: a refill upload waits for no gate", upload_gate_for(3, true) == 0 && upload_gate_for(2, true) == 0 && upload_gate_for(1, true) == 0);
        check("refill phase: a steady upload keeps the gate", upload_gate_for(3, false) == 3 && upload_gate_for(1, false) == 1 && upload_gate_for(0, false) == 0);
        check("refill phase: --moe refill-gate=1 keeps the gate on refill uploads (the A/B arm)", upload_gate_for(3, true, true) == 3 && upload_gate_for(0, true, true) == 0 && upload_gate_for(3, false, true) == 3);
    }

    // the CPUs this process may use cut the topology (common_cpu_groups_masked_fork). the two-card machine's 3975WX: 8 L3 groups of 4 cores, CPU c and c+32 are siblings. Under taskset to the
    // first chiplet (0-7,32-39, run.py simjoe: an 8-core desktop) 2 groups of 8 CPUs and 8 cores are left; earlier the probe and the default thread counts took all 64
    {
        std::vector<std::vector<int>> l3, cores;
        for (int g3 = 0; g3 < 8; ++g3) { std::vector<int> m; for (int c = 4 * g3; c < 4 * g3 + 4; ++c) { m.push_back(c); } for (int c = 4 * g3; c < 4 * g3 + 4; ++c) { m.push_back(c + 32); } l3.push_back(m); }
        for (int c = 0; c < 32; ++c) { cores.push_back({ c, c + 32 }); }
        std::vector<int> allowed; for (int c = 0; c < 8; ++c) { allowed.push_back(c); } for (int c = 32; c < 40; ++c) { allowed.push_back(c); }
        const auto d = common_cpu_groups_masked_fork(l3, allowed), k = common_cpu_groups_masked_fork(cores, allowed);
        check("cpu mask: 2 L3 groups left", d.size() == 2);
        check("cpu mask: 8 cores left", k.size() == 8);
        check("cpu mask: the first group is 0-3 and 32-35", !d.empty() && d[0] == std::vector<int>({ 0, 1, 2, 3, 32, 33, 34, 35 }));
        check("cpu mask: no mask keeps every group", common_cpu_groups_masked_fork(l3, {}).size() == 8);
    }

    {   // the decode thread search's start (common_thread_start_fork): with GPUs the true cores (the two-card machine CUDA: 32 of 64 threads within 1% of the best,
        // 64 22-30% slower), CPU only every thread the process may use; under run.py simjoe (one chiplet: 8 cores, 16 CPUs) the same rule on the mask
        check("thread start: the true cores, with and without a card", common_thread_start_fork(32, 64) == 32);
        check("thread start: a masked process counts its own cores", common_thread_start_fork(8, 16) == 8 && common_thread_start_fork(16, 16) == 16);
        check("thread start: no core count found keeps every thread", common_thread_start_fork(0, 64) == 64);
    }

    {   // a model that fits one card runs on it (Inkling 2 Mini UD-IQ4_XS 14.6 GiB, two 3090s, 12k chat prompt: two cards by layers 1074 i/s
        // prompt, 33.9 o/s decode, one card 1372 i/s, 56.9 o/s: the split's host-bounced copies of the attention-residual blocks, 193 a token)
        const size_t G = (size_t) 1 << 30;
        const size_t two[2] = { 23 * G, 23 * G }, uneven[2] = { 10 * G, 22 * G };
        if (fits_one_card_pick(15 * G, G, two, 2) != 0)    { printf("FAIL one card: 15 GiB on 2x23 should pick card 0\n"); g_fail++; }
        if (fits_one_card_pick(15 * G, G, uneven, 2) != 1) { printf("FAIL one card: 15 GiB on 10+22 should pick card 1\n"); g_fail++; }
        if (fits_one_card_pick(23 * G, G, two, 2) != -1)   { printf("FAIL one card: 23 GiB + 1 reserve on 2x23 does not fit one card\n"); g_fail++; }
        if (fits_one_card_pick(5 * G, G, two, 1) != -1)    { printf("FAIL one card: a single card needs no pick\n"); g_fail++; }
        // of the cards with the room the fastest: the second 3090 limited to 100 W at night, with 80 MiB more free, took Qwen3.6 35B (2958 i/s, 83 o/s
        // against 6931 i/s, 165 o/s on the first)
        const size_t night[2] = { 23800 * (G / 1024), 23880 * (G / 1024) }, small_fast[2] = { 8 * G, 24 * G }, three[3] = { 20 * G, 21 * G, 22 * G };
        const double limited[2] = { 1.3e13, 0.7e13 }, equal[2] = { 1.30e13, 1.27e13 }, one_unknown[2] = { 1.3e13, 0.0 }, close[3] = { 1.04e13, 1.02e13, 1.00e13 };
        check("one card: the unlimited card, though the limited one has more free", fits_one_card_pick(12 * G, G, night, 2, limited) == 0);
        check("one card: equal cards (within 3 %) by free VRAM", fits_one_card_pick(12 * G, G, night, 2, equal) == 1);
        check("one card: a card not measured: by free VRAM", fits_one_card_pick(12 * G, G, night, 2, one_unknown) == 1);
        check("one card: the fast card without the room is no choice", fits_one_card_pick(12 * G, G, small_fast, 2, limited) == 1);
        check("one card: the fast small card holds it", fits_one_card_pick(6 * G, G, small_fast, 2, limited) == 0);
        check("one card: 3 % from the fastest, not from card to card", fits_one_card_pick(12 * G, G, three, 3, close) == 1);
    }
    {   // --moe mode=cache only where the cache can hold a layer (Inkling 2 Mini, merged ffn_gate_up_exps, one card, before the cache split it in
        // place: the forced cache left every expert in RAM with 0 cache slots, decode 31.5 o/s against 79 without it)
        if (!moe_cache_holds_tensor("blk.0.ffn_gate_exps.weight"))    { printf("FAIL cacheable: a separate gate tensor is held\n"); g_fail++; }
        if (!moe_cache_holds_tensor("blk.3.ffn_up_exps.weight"))      { printf("FAIL cacheable: a gateless FFN's up tensor is held (Ergo)\n"); g_fail++; }
        if (!moe_cache_holds_tensor("blk.0.ffn_gate_up_exps.weight")) { printf("FAIL cacheable: a merged gate_up tensor is held (split in place)\n"); g_fail++; }
        if (moe_cache_holds_tensor("blk.0.ffn_gate_chexps.weight"))   { printf("FAIL cacheable: chunk experts are not held\n"); g_fail++; }
        if (moe_mode_cache_forced("cache", 0))                     { printf("FAIL forced cache: no cacheable layer runs without the cache\n"); g_fail++; }
        if (!moe_mode_cache_forced("cache", 1 << 30))                 { printf("FAIL forced cache: a cacheable model keeps --moe mode=cache\n"); g_fail++; }
        if (moe_mode_cache_forced(nullptr, 1 << 30) || moe_mode_cache_forced("stock", 1 << 30)) { printf("FAIL forced cache: no mode=cache, nothing forced\n"); g_fail++; }
    }
    {   // moe place: the pool always (owner, "static ctx is nonsense"). Release b16903 ran Qwen3.6 35B-A3B (11.4 GiB, 46.6 GiB free on two 3090s)
        // and Inkling 2 Mini as "fits VRAM (stock)", and a model within 1.25x of the free VRAM ran stock too. Stock now only: no GPU, shared RAM, --moe off, no
        // layer the cache holds (no gate expert tensor; Inkling 2's merged ffn_gate_up_exps is held), no room for the cache (GLM 3.0-bit on one 3090 with 10.9
        // GiB free: out of memory)
        const double G = 1073741824.0, free2 = 46.6 * G;
        auto need = [&](double model, double experts, int n_gpu) { return model - experts + 1.5 * G + 0.25 * G * n_gpu; };   // cache_need as common.cpp counts it
        auto check = [&](const char * what, bool ok) { if (!ok) { printf("FAIL moe place: %s\n", what); g_fail++; } };
        // a dense model in the pool: --fork off is pure stock whatever --moe says, no GPU no pool
        check("dense pool: --fork off wins over --moe dense-pool=1", !dense_pool_on(true, 1, "1", true, false));
        check("dense pool: no GPU", !dense_pool_on(false, 0, "1", true, false));
        check("dense pool: set by hand", dense_pool_on(false, 1, "1", false, false) && !dense_pool_on(false, 1, "0", true, false));
        check("dense pool: the default for one KV store, not for a KV per slot or embeddings",
              dense_pool_on(false, 1, nullptr, true, false) && !dense_pool_on(false, 1, nullptr, false, false) && !dense_pool_on(false, 1, nullptr, true, true));
        check("dense pool: a small model takes its q8_0 KV, its graph and its mask; one that needs more or whose layers come and go takes the card; a draft adds only its own size",
              dense_pool_cap((size_t) (20 * G), false, (size_t) G, (size_t) (0.5 * G), 131072, 4096, 0) == (size_t) (2.5 * G) && dense_pool_cap((size_t) (2 * G), false, (size_t) G, (size_t) (0.5 * G), 131072, 4096, 0) == (size_t) (2 * G) &&
              dense_pool_cap((size_t) (20 * G), true, (size_t) G, (size_t) (0.5 * G), 131072, 4096, 0) == (size_t) (20 * G) && dense_pool_cap((size_t) (20 * G), false, (size_t) G, 0, 131072, 4096, 0) == (size_t) (20 * G) &&
              dense_pool_cap((size_t) (20 * G), false, (size_t) G, (size_t) (0.5 * G), 131072, 4096, (size_t) G) == (size_t) (3.5 * G));
        check("dense pool: a model without a state takes its graph, not the card (Kokoro: 22 GiB for a graph of 10 MiB)",
              dense_pool_cap((size_t) (22 * G), false, 0, (size_t) (0.01 * G), 0, 4096, 0, (size_t) (0.03 * G)) == (size_t) (0.03 * G) &&
              dense_pool_cap((size_t) (22 * G), false, 0, (size_t) G, 0, 4096, 0, (size_t) (0.03 * G)) == (size_t) G && dense_pool_cap((size_t) (22 * G), false, 0, (size_t) G, 0, 4096, 0) == (size_t) (22 * G));
        check("dense pool: a voice has room for its sound graphs, 24 MiB a second (46 MiB for two seconds ran on the CPU in a pool of 32)",
              stateless_pool_b(true) >= (size_t) 5 * 24 << 20 && stateless_pool_b(false) >= (size_t) 40 * 24 << 20 && stateless_pool_b(true) < (size_t) (0.25 * G));
        check("one card for one-pass requests: equal cards the first, a card at night's limit is passed over whichever it is",
              one_pass_card(8e8, { 23e9, 23e9 }, { 1.0, 1.01 }) == 0 && one_pass_card(8e8, { 23e9, 23e9 }, { 1.0, 0.4 }) == 0 && one_pass_card(8e8, { 23e9, 23e9 }, { 0.4, 1.0 }) == 1);
        check("one card for one-pass requests: the fast card is full, three cards, no speed measured",
              one_pass_card(8e8, { 5e8, 23e9 }, { 3.0, 1.0 }) == 1 && one_pass_card(8e8, { 23e9, 23e9, 23e9 }, { 1.0, 2.0, 1.5 }) == 1 && one_pass_card(8e8, { 23e9, 23e9 }, { 0.0, 0.0 }) == 0);
        check("one card for one-pass requests: no card holds it, one card, no size known: no pick",
              one_pass_card(8e8, { 5e8, 6e8 }, { 1.0, 1.0 }) == -1 && one_pass_card(8e8, { 23e9 }, { 1.0 }) == -1 && one_pass_card(0.0, { 23e9, 23e9 }, { 1.0, 1.0 }) == -1);
        {   // one card for a whole dense model unless several are 3 % faster. us of one layer of Qwen3-ASR 0.6B, the log: two RTX 3090, the second at 100 W
            const cut_in night { 28, { 1, 256, 512, 1024, 2048 }, { { 56, 359, 582, 1009, 1844 }, { 106, 858, 1390, 2410, 4494 } }, {}, {} };
            cut_in day = night, slow = night;
            day.card[1] = day.card[0];
            for (double & v : slow.card[1]) { v *= 20; }
            const std::vector<double> both { 23e9, 23e9 };
            const one_card a = one_card_pick(night, 6000, 600, 1710, 1e9, both), b = one_card_pick(day, 6000, 600, 0, 1e9, both), c = one_card_pick(day, 200, 20, 0, 1e9, both);
            check("one card: the second at 100 W, 1.33 s on both and 1.10 alone: the fast card", a.card == 0 && fabs(a.several_ms / 1330 - 1) < 0.02 && fabs(a.one_ms / 1100 - 1) < 0.02);
            check("one card: equal cards and a prompt of three passes: both, their passes overlap", b.card == -1 && b.several_ms < 0.97 * b.one_ms);
            check("one card: equal cards and a prompt of one pass: the first card", c.card == 0);
            check("one card: the first card is full: the second; a full fast card: both beat the slow one alone; a card 20 times slower stays out", one_card_pick(day, 200, 20, 0, 1e9, { 5e8, 23e9 }).card == 1 &&
                  one_card_pick(night, 200, 20, 0, 1e9, { 5e8, 23e9 }).card == -1 && one_card_pick(slow, 6000, 600, 0, 1e9, both).card == 0);
            check("one card: 2 % faster on several cards is not enough, 4 % is", one_card_pick(day, 200, 20, 0.98 * c.one_ms, 1e9, both).card == 0 && one_card_pick(day, 200, 20, 0.96 * c.one_ms, 1e9, both).card == -1);
            check("one card: no card holds model and context, or nothing timed: several", one_card_pick(night, 6000, 600, 0, 24e9, both).card == -1 && one_card_pick(cut_in(), 6000, 600, 0, 1e9, both).card == -1);
        }
        {   // two cards, a dense model: whole layers per card or every matrix halved over both. us of one layer from the measured rows (two RTX 3090, 1024-token
            // answers, no draft): an answer's token whole = 1e6 / (o/s) / layers, halved the same; a prompt token whole on one card from the one-card rows (i/s)
            struct row { const char * name; int layers; double one_ps, half_ps, whole_os, half_os; };   // i/s on one card, i/s halved, o/s with whole layers, o/s halved
            const row gemma = { "Gemma 4 31B", 60, 1034.7, 1489.6, 34.05, 48.53 }, glim = { "Glimmer 1.5 30B", 52, 1430.1, 1804.3, 47.70, 65.61 };
            auto est = [](const row & r, double n_p, double n_g) {
                halves_in in;
                in.n_layer = r.layers;
                in.toks    = { 1, 512 };
                in.a = in.b = { 1e6 / r.whole_os / r.layers, 512e6 / r.one_ps / r.layers };
                in.half     = { 1e6 / r.half_os / r.layers, 512e6 / r.half_ps / r.layers };
                return halves_pick(in, n_p, n_g);
            };
            const halves_est g = est(gemma, 15795, 1024), m = est(glim, 12685, 1024);
            check("halves: Gemma 15795 / 1024 and Glimmer 12685 / 1024 halve, the estimate within 5 % of the measured 31.70 and 22.64 s",
                  g.halve && m.halve && fabs(g.halves_ms / 31700 - 1) < 0.05 && fabs(m.halves_ms / 22640 - 1) < 0.05);
            check("halves: ... and whole layers within 5 % of the measured 39.06 and 26.62 s", fabs(g.layers_ms / 39060 - 1) < 0.05 && fabs(m.layers_ms / 26620 - 1) < 0.05);
            check("halves: a coding turn (6000 / 600) halves", est(gemma, 6000, 600).halve && est(glim, 6000, 600).halve);
            check("halves: a long prompt with a short answer keeps the layers", !est(gemma, 100000, 200).halve && !est(glim, 100000, 200).halve);
            check("halves: prompt only (--prefer input) keeps the layers, answers only (--prefer output) halve", !est(gemma, 6000, 0).halve && est(gemma, 0, 600).halve);
            halves_in small;   // a 4B model: 30 us of reading a layer, two merges of 45 us beside its half
            small.n_layer = 28; small.toks = { 1, 512 }; small.a = small.b = { 60, 2000 }; small.half = { 30 + 90, 1000 + 300 };
            check("halves: a small model keeps the layers, its merges cost more than the half it saves", !halves_pick(small, 6000, 600).halve);
            halves_in slow = small;   // one card at a third of the other's rate: halved both wait for it
            slow.a = { 500, 8000 }; slow.b = { 1500, 24000 }; slow.half = { 1500 / 2 + 90, 24000 / 2 + 300 };
            check("halves: a slow second card is priced by what the halves measured, not by the fast card", fabs(halves_pick(slow, 0, 1).halves_ms - 28 * 0.84) < 0.01);
            small.half[1] = 0;
            check("halves: nothing measured, nothing changes", !halves_pick(small, 6000, 600).halve && !halves_pick(halves_in(), 6000, 600).halve);
            halves_in longer = small;
            longer.toks = { 1, 512, 2048 }; longer.a = longer.b = { 400, 9000, 36000 }; longer.half = { 250, 5400, 19000 };
            check("halves: the prompt's pass is the one with the least time a token", halves_pick(longer, 6000, 600).pass == 2048 && halves_pick(longer, 6000, 600).halve);
            cut_in three;   // three cards, the third at half the others' rate, the cut measured with its smaller part
            three.n_layer = 60; three.toks = { 1, 512 }; three.card = { { 400, 6000 }, { 400, 6000 }, { 800, 12000 } }; three.cut = { 400 * 0.4 + 60, 6000 * 0.4 + 1400 };
            const halves_est t3 = cut_pick(three, 6000, 600);
            check("cut: three unequal cards, layers by their speeds (24, 24, 12): 6000 / 600 costs 11.7 + 2 passes of 144 ms and 600 tokens of 28.8 ms (20 layers each: 32 ms)",
                  fabs(t3.layers_ms - ((6000.0 / 512 + 2) * 144.0 + 600.0 * 28.8)) < 1e-6 && t3.halve);
            // Qwen3.8 27B with the second card at 100 W (row 56980: 47 and 18 layers, 13746 prompt tokens in 7.7 s, 34.3 o/s; 33 and 31 layers: 12.7 s, 29.7 o/s)
            const cut_in nq = { 64, { 1, 384 }, { { 337, 4270 }, { 730, 11760 } }, { 420, 9999.0 } };
            const halves_est ne = cut_pick(nq, 13746, 1024), nb = cut_pick(nq, 13746, 1024, 300.0);
            check("cut: a card 2.75 times slower: whole layers by speed within 7 % of the measured 37.6 s", fabs(ne.layers_ms / 37600 - 1) < 0.07);
            // 47 and 17 layers: 17 on each card have a twin and are cut, 30 stay whole on the fast card. The prompt keeps its layers by speed
            check("cut: ... the answer cuts the slow card's layers and as many of the fast one's, the others stay whole: 24.4 ms a token instead of 28.3, the prompt as fast as before",
                  fabs(nb.halves_ms - (ne.layers_ms - 1024 * (28.27 - 24.40) + 300.0 * 0.533)) < 20 && nb.halve);
            cut_in np = nq;   // the same start with a memory that holds only 32 layers of the fast card's 47
            np.placed = { 32, 32 };
            const halves_est nm = cut_pick(np, 13746, 1024, 300.0);
            check("cut: layers placed evenly for their memory: all of them cut (26.9 ms a token), the prompt waits for the slow card", fabs(nm.halves_ms - (13746.0 / 384 * 32 * 11.76 + 32 * 4.27 +
                  1024 * 64 * 0.42 + 300.0)) < 1 && nm.layers_ms == ne.layers_ms);
            // the prompt on whole layers, the answer cut (Gemma 4 31B, rows 56789-56807: 30.1 s, KV moves 0.3 s): never slower than whole layers by more than the moves
            const cut_in gc = { 60, { 1, 512 }, { { 489.5, 494800 / 1000.0 * 15.0 }, { 489.5, 494800 / 1000.0 * 15.0 } }, { 1e6 / 48.8 / 60, 9999.0 } };
            const halves_est gl = cut_pick(gc, 15795, 1024, 300.0), gz = cut_pick(gc, 100000, 1, 300.0);
            check("cut: prompt on whole layers, answer cut: the prompt costs what whole layers cost, plus the KV's moves",
                  gl.halve && fabs(gl.halves_ms - (gl.layers_ms - 1024 * (489.5 * 60 / 1e3 - 1e3 / 48.8) + 300.0)) < 1e-6 && gl.pass == 512);
            check("cut: ... and a one-token answer does not pay for the moves", !gz.halve && gz.halves_ms > gz.layers_ms);
            check("cut: the two-card form gives what it gave", fabs(halves_pick(longer, 6000, 600).halves_ms - cut_pick(cut_in { 28, longer.toks, { longer.a, longer.b }, longer.half }, 6000, 600).halves_ms) < 1e-9);
            check("cut: a card alone, 6000 prompt tokens at its best pass and 600 answer tokens", fabs(cut_card_us(three, 2, 6000, 600) - (6000.0 * 12000 / 512 + 600.0 * 800)) < 1e-6 &&
                  cut_card_us(three, 3, 6000, 600) == 0.0);
            cut_room rm;   // an 18 GiB model, 90 KiB of KV a token, 1.5 GiB of graphs a card
            rm.ctx[0] = 8192; rm.ctx[1] = 32768; rm.fixed[0] = rm.fixed[1] = 1.5 * 1073741824.0;
            rm.shared[0] = 18.0 * 1073741824.0 + 8192 * 90.0 * 1024; rm.shared[1] = 18.0 * 1073741824.0 + 32768 * 90.0 * 1024;
            rm.room = { 23.0 * 1073741824.0, 23.0 * 1073741824.0 };
            const uint32_t c2 = cut_room_ctx(rm, 262144);
            check("cut memory: two 24 GB cards hold the model with its largest context, each could hold more than half", c2 == 262144 && cut_room_caps(rm, c2)[0] > 0.5 && cut_room_caps(rm, c2)[0] < 1.0);
            rm.room = { 23.0 * 1073741824.0, 11.0 * 1073741824.0 };
            const uint32_t c3 = cut_room_ctx(rm, 262144);
            const auto cap3 = cut_room_caps(rm, c3);
            check("cut memory: a 24 and a 12 GB card: the context that fits both together, the small card holds its share only", c3 > 100000 && c3 < 262144 && c3 % 256 == 0 &&
                  cap3[0] + cap3[1] >= 1.0 && cap3[0] + cap3[1] < 1.01 && cap3[1] < 0.35);
            const auto cap8 = cut_room_caps(rm, 8192);
            check("cut memory: the same cards at 8192 tokens: the small one holds half, the large one all", cap8[1] > 0.49 && cap8[1] < 0.53 && cap8[0] > 1.0);
            rm.room = { 23.0 * 1073741824.0, 1.0 * 1073741824.0 };
            check("cut memory: a card that does not hold its own graphs: no cut", cut_room_ctx(rm, 262144) == 0);
            rm.room = { 8.0 * 1073741824.0, 8.0 * 1073741824.0 };
            check("cut memory: two 8 GB cards do not hold an 18 GiB model: no cut", cut_room_ctx(rm, 262144) == 0);
            // the logged start (Gemma 4 31B on two cards with 22.25 GiB free each): 20.5 GiB cut by the parts and 0.7 GiB of graphs a card at 8192
            // tokens, 21.5 GiB of KV at the model's 262144. The start took all 262144 tokens for itself and did not check given parts: 60/40 asked card 0 for
            // 0.6 x 41.3 GiB and the server stopped at "cudaMalloc failed: out of memory" (runs.db 56658, 75/25 56659)
            const double G = 1073741824.0, kv = 21.5 * G / 262144;
            cut_room lg;
            lg.ctx[0] = 8192; lg.ctx[1] = 32768; lg.fixed[0] = lg.fixed[1] = 0.7 * G;
            lg.shared[0] = 20.5 * G; lg.shared[1] = 20.5 * G + (32768 - 8192) * kv;
            lg.room = { 22.25 * G, 22.25 * G };
            check("cut context: the start takes the expected request in whole steps of 256, a longer request makes it grow", cut_start_ctx(6600, 4096, 262144, true) == 6656);
            check("cut context: a short expected request starts at the least context, never above what the cards hold", cut_start_ctx(100, 4096, 262144, true) == 4096 &&
                  cut_start_ctx(6600, 4096, 5120, true) == 5120);
            check("cut context: without growth (ctx-grow=0) all the cards hold, as before", cut_start_ctx(6600, 4096, 262144, false) == 262144);
            check("cut parts: the logged 60/40 at the whole 262144 tokens: card 0 does not hold its part (the old start did not look)",
                  cut_parts_over({ 0.6, 0.4 }, cut_room_caps(lg, 262144)) == 0);
            check("cut parts: the same parts at the start's 6656 tokens fit both cards, 75/25 too", cut_parts_over({ 0.6, 0.4 }, cut_room_caps(lg, 6656)) == -1 &&
                  cut_parts_over({ 0.75, 0.25 }, cut_room_caps(lg, 6656)) == -1);
            check("cut parts: a card left out of the cut (part 0) is never over", cut_parts_over({ 1.0, 0.0 }, { 1.2, 0.0 }) == -1 && cut_parts_over({ 0.5, 0.5 }, { 0.6 }) == 1);
            const uint32_t g55 = cut_room_ctx_parts(lg, { 0.5, 0.5 }, 262144), g64 = cut_room_ctx_parts(lg, { 0.6, 0.4 }, 262144), g71 = cut_room_ctx_parts(lg, { 0.75, 0.25 }, 262144);
            check("cut growth: equal parts reach the model's maximum, 60/40 stops where card 0 is full (about 196k tokens), 75/25 sooner (about 108k)",
                  g55 == 262144 && g64 > 190000 && g64 < 200000 && g64 % 256 == 0 && g71 > 104000 && g71 < 112000 && g71 < g64);
            // whole layers per card with the answer's parts in their memory: the same start, 30 layers on each card, the output's 0.9 GiB on the second. Earlier the parts lay
            // beside the layers: everything twice
            for (int i : { 0, 1 }) { lg.card[i] = { 9.8 * G + 0.7 * G + i * (32768 - 8192) * kv / 2, 10.7 * G + 0.7 * G + i * (32768 - 8192) * kv / 2 }; }
            const uint32_t g_cut = cut_room_ctx_layers(lg, (0.9 + 0.284) * G / 2, 262144);
            cut_room twice = lg;
            twice.shared[0] *= 2; twice.shared[1] *= 2;
            check("cut in place: the answer is cut up to about 258k tokens, whole layers take the model's 262144; with the parts beside the layers both stopped below 40k", g_cut > 250000 && g_cut < 262144 &&
                  cut_room_ctx_layers(lg, 0.0, 262144) == 262144 && cut_room_ctx_parts(twice, { 0.5, 0.5 }, 262144) < 40000);
            printf("cut in place: %u tokens; beside: %u\n", g_cut, cut_room_ctx_parts(twice, { 0.5, 0.5 }, 262144));
            lg.room = { 22.25 * G, 16.0 * G };
            const uint32_t in_place = cut_room_ctx_layers(lg, 0.6 * G, 262144), alone = cut_room_ctx_layers(lg, 0.0, 262144);
            check("cut in place: a smaller second card stops the growth, a little later without the parts", in_place > 8192 && in_place < alone && alone < 262144);
            lg.room = { 22.25 * G, 11.0 * G };
            check("cut in place: a card that does not hold its layers at any context: 0; no dry run: 0", cut_room_ctx_layers(lg, 0.0, 262144) == 0 && cut_room_ctx_layers(rm, 0.0, 262144) == 0);
            check("cut in place: the matrices of Gemma 4 31B and 2.4 GB of KV to their parts and back over two links of 26 GB/s: 0.8 s; no measured link: 0",
                  fabs(cut_move_ms(18.3e9 + 2.4e9, 2, 26.0) - 796.2) < 0.1 && cut_move_ms(1e9, 2, 0.0) == 0.0 && cut_move_ms(9e9, 3, 10.0) < cut_move_ms(9e9, 2, 10.0));
            lg.room = { 22.25 * G, 4.0 * G };
            check("cut growth: a card that does not hold its part at any context: 0; parts for other cards than the rooms: 0", cut_room_ctx_parts(lg, { 0.5, 0.5 }, 262144) == 0 &&
                  cut_room_ctx_parts(lg, { 1.0 }, 262144) == 0);
            check("cut growth: the small card with the part its memory holds grows as far as that part allows", cut_room_ctx_parts(lg, { 0.86, 0.14 }, 262144) > 8192);
        }
        {   // the joint device's cards in one run of 3 steps (2 merges): stamps of each card's piece and merge, us
            // card 0 holds 0.6 of every matrix and takes 600 a piece, card 1 holds 0.4 and takes 400: it stands ready 200 a step; a merge takes 100
            const int64_t ready[6]  = { 1600, 2300, 3000,   1400, 2100, 2800 };
            const int64_t merged[6] = { 1700, 2400, 0,      1700, 2400, 0 };
            const std::vector<joint_card_us> t = joint_card_times(ready, merged, 2, 3, 1000);
            check("joint times: the card with the larger part computes 1800 us and never waits, the other computes 1200 and stands ready 600; both merge 200",
                  t.size() == 2 && t[0].compute == 1800 && t[0].wait == 0 && t[0].merge == 200 && t[1].compute == 1200 && t[1].wait == 600 && t[1].merge == 200);
            check("joint times: a card's compute, wait and merge add up to the run", t[0].compute + t[0].wait + t[0].merge == 2000 && t[1].compute + t[1].wait + t[1].merge == 2000);
            const std::vector<double> alone = joint_alone_us(t, { 0.6, 0.4 });
            const std::vector<double> sh = dsb_matrix_shares(alone, {}, 256.0 / 5376);
            check("joint times: parts of 0.6 and 0.4 on two equal cards: each would take 3000 us alone, so the share rule says equal parts",
                  alone.size() == 2 && std::fabs(alone[0] - 3000) < 1e-6 && std::fabs(alone[1] - 3000) < 1e-6 && sh.size() == 2 && std::fabs(sh[0] - 0.5) < 0.03);
            // equal parts on a card twice as fast as the other: it is ready in half the time and waits the other half
            const int64_t r2[6] = { 1600, 2300, 3000,   1300, 2000, 2700 };
            const std::vector<joint_card_us> u = joint_card_times(r2, merged, 2, 3, 1000);
            const std::vector<double> sh2 = dsb_matrix_shares(joint_alone_us(u, { 0.5, 0.5 }), {}, 256.0 / 5376);
            check("joint times: equal parts, one card twice as fast: it waits as long as it computes and the share rule gives it two thirds",
                  u.size() == 2 && u[1].compute == 900 && u[1].wait == 900 && sh2.size() == 2 && std::fabs(sh2[1] - 2.0 / 3.0) < 0.03);
            const int64_t r3[6] = { 1600, 2300, 3000,   1400, 0, 2800 };
            check("joint times: a stamp that was never written: no times, and no parts from them", joint_card_times(r3, merged, 2, 3, 1000).empty() &&
                  joint_alone_us({}, { 0.5, 0.5 }).empty() && joint_alone_us(t, { 1.0, 0.0 }).empty());
        }
        {   // a cut model's prompt pass by time: Gemma 4 31B on two RTX 3090 (32 query heads; 10 whole-context layers with keys and values of 512, 50 window layers of 256, window 1024)
            const double ew = 10 * 32 * 1024.0, es = 50 * 32 * 512.0, win = 1024;
            ppx_cut_model truth; truth.fixed_us = 52000; truth.tok_us = 489; truth.elem_us = 7.0e-3 / ew; truth.ok = true;   // 7 ns a token and cell of the whole-context layers (measured)
            check("cut pass: a cell of the window layers costs 2.5 x one of the whole-context layers (query heads x key and value length, not the KV heads' 10 x)", std::fabs(es / ew - 2.5) < 1e-9);
            std::vector<ppx_cut_pass> ran;
            for (int k = 1; k <= 6; ++k) { ppx_cut_pass s; s.p = 2048; s.elems = ppx_cut_elems(ew, es, win, 2048, 2048.0 * k); s.us = ppx_cut_us(truth, s.p, s.elems); ran.push_back(s); }
            const ppx_cut_model m = ppx_cut_fit(ran, 52000);
            check("cut pass: six passes of one size at growing cells give back a token's time and an element's", m.ok && std::fabs(m.tok_us - 489) < 1.0 &&
                  std::fabs(m.elem_us / truth.elem_us - 1.0) < 0.01);
            const uint32_t best = ppx_cut_best_pass(m, ew, es);
            check("cut pass: the best reserve of that model is near 1570 tokens (sqrt(52 ms / 21 ns)), so 2048 is within 3 % of the best and 512 and 8192 are not",
                  best > 1500 && best < 1650 &&
                  ppx_cut_prompt_us(m, ew, es, win, 15795, 2048) < 1.03 * ppx_cut_prompt_us(m, ew, es, win, 15795, best) &&
                  ppx_cut_prompt_us(m, ew, es, win, 15795, 512) > 1.03 * ppx_cut_prompt_us(m, ew, es, win, 15795, best) &&
                  ppx_cut_prompt_us(m, ew, es, win, 15795, 8192) > 1.03 * ppx_cut_prompt_us(m, ew, es, win, 15795, best));
            check("cut pass: every layer sees the whole context (no window): larger passes, sqrt(2 x fixed / cost of a cell)",
                  ppx_cut_best_pass(m, ew, 0.0) > 2 * best);
            std::vector<ppx_cut_pass> flat(ran.begin(), ran.begin() + 1);
            check("cut pass: one pass is no model", !ppx_cut_fit(flat, 52000).ok);
            {   // the rows of a landed piece that belong to a card's part (llama-matrix-split-fork.cpp: every row goes to one card, in its place)
                const int64_t at[4] = { 0, 3, 3, 10 };   // three cards: rows 0-2, none, 3-9
                int64_t seen[10] = {}, sum = 0;
                for (int64_t r0 = 0; r0 < 10; r0 += 4) {
                    const int64_t r1 = std::min<int64_t>(10, r0 + 4);
                    for (int j = 0; j < 3; ++j) { const msplit_rows r = msplit_rows_in(r0, r1, at[j], at[j + 1]); for (int64_t i = 0; i < r.n; ++i) { seen[r.first + i] += r.first + i >= at[j] && r.first + i < at[j + 1]; } sum += r.n; }
                }
                check("matrix split: every row of a landed piece goes to the one card that holds it", sum == 10 && std::all_of(seen, seen + 10, [](int64_t x) { return x == 1; }));
            }
            check("cut pass: no fixed cost measured is no model", !ppx_cut_fit(ran, 0.0).ok && ppx_cut_fit(ran, 1.0).ok);
            flat.push_back(ran[0]);
            const ppx_cut_model f = ppx_cut_fit(flat, 52000);
            check("cut pass: passes at one position say nothing of a cell: no best reserve from them (the largest that fits stays)", f.ok && f.elem_us == 0.0 && ppx_cut_best_pass(f, ew, es) == 0);
            // within one reserve the planner's search keeps the fewest equal passes: a shorter pass only pays the fixed part again
            const auto cost = [&](uint32_t done, uint32_t p) { plx_pass e; e.us = ppx_cut_us(m, p, ppx_cut_elems(ew, es, win, 2048, (double) done + p)); return e; };
            const std::vector<plx_pass> plan = plx_schedule(13747, 2048, 64, 1, 0.0, cost);
            check("cut pass: 13747 tokens under a reserve of 2048: 7 passes, none shorter than 1900", plan.size() == 7 && plan.front().n >= 1900 && plan.back().n >= 1900);
        }
        check("KV in RAM: no cap without layers there, none with 200 GB free, 8 GB free over a 2 GB floor hold 98304 tokens of 32 KiB, never under 4096",
              kv_ram_ctx_cap(262144, 0, 0, 0) == 262144 && kv_ram_ctx_cap(262144, 32768, 200ull << 30, 4ull << 30) == 262144 &&
              kv_ram_ctx_cap(262144, 32768, 8ull << 30, 2ull << 30) == 98304 && kv_ram_ctx_cap(262144, 32768, 1ull << 30, 2ull << 30) == 4096);
        {   // Qwen3.8 27B with every layer in RAM: 64 layers, each fourth one full attention, the other 48 recurrent (has_kv is true for them too), the same row bytes in each
            const uint64_t row = 4096, avail = 20ull << 30, margin = 4ull << 30;
            uint64_t old_sum = 0, sum = 0, plain = 0, swa = 0, gpu = 0;
            for (int il = 0; il < 64; ++il) {
                const bool recurrent = (il + 1) % 4 != 0;
                old_sum += row;   // the rule before: has_kv, no sliding window, not on a GPU
                sum     += kv_layer_grows_in_ram(true, false, recurrent, false) ? row : 0;
                plain   += kv_layer_grows_in_ram(true, false, false, false) ? row : 0;
                swa     += kv_layer_grows_in_ram(true, true, false, false) ? row : 0;
                gpu     += kv_layer_grows_in_ram(true, false, false, true) ? row : 0;
            }
            check("KV in RAM: recurrent layers count nothing, the row is the 16 full-attention layers'", sum == 16 * row);
            check("KV in RAM: ... and the context cap is 4 times the one with every layer counted",
                  kv_ram_ctx_cap(262144, old_sum, avail, margin) == 32768 && kv_ram_ctx_cap(262144, sum, avail, margin) == 4 * 32768);
            check("KV in RAM: a model without recurrent layers counts every layer, as before", plain == old_sum);
            check("KV in RAM: a sliding-window layer, a layer on a GPU and a layer without rows of its own count nothing", swa == 0 && gpu == 0 && !kv_layer_grows_in_ram(false, false, false, false));
        }
        check("dense pool: passes of 2048, one step up for the prompt, one down for the answer", dense_pool_ubatch(1048576, false, false) == 2048 &&
              dense_pool_ubatch(1048576, true, true) == 2048 && dense_pool_ubatch(1048576, true, false) == 4096 && dense_pool_ubatch(1048576, false, true) == 1024);
        check("dense pool: the card's layers move, the output does not", dense_movable_pattern(5, 3) == "^blk\\.(3|4)\\.");
        check("dense pool: nothing moves when the whole model or none of it is on the card", dense_movable_pattern(5, 6).empty() && dense_movable_pattern(5, 1).empty() && dense_movable_pattern(0, 3).empty());
        check("a dense model on several cards takes the pipeline, the split by tokens only when asked for; an expert model keeps its own rule", llama_pipe_dense(true, true, nullptr) && llama_pipe_dense(true, true, "auto")
                && !llama_pipe_dense(true, true, "1") && llama_pipe_dense(true, true, "pipe") && !llama_pipe_dense(false, true, "pipe") && !llama_pipe_dense(true, false, "pipe"));
        {   // the pipeline's pass, calculated. A layer whose time is 1.2 ms a pass and 14.3 us a token (Gemma 4 31B, 60 layers on two cards: 37 ms and 0.43 ms a token for a card's half, the fit
            // over the pass sweep)
            const std::vector<int> toks = { 1, 512, 2048 };
            std::vector<double> us;
            for (int t : toks) { us.push_back(1233.0 + 14.3 * t); }
            auto total = [&](uint32_t n, uint32_t p) { const uint32_t k = (n + p - 1) / p; return (k + 1) * (1233.0 + 14.3 * ((n + k - 1) / k)); };
            const uint32_t p16k = llama_pipe_best_pass(15795, 2, toks, us, 4096), p2k = llama_pipe_best_pass(2000, 2, toks, us, 4096);
            check("pipeline pass: a 15795-token prompt takes about sqrt(n x fixed / per token) = 1167 tokens, 4 % less time than 512", p16k > 1000 && p16k < 1350 && total(15795, p16k) < 0.965 * total(15795, 512));
            check("pipeline pass: a short prompt takes smaller passes, a longer one larger", p2k > 300 && p2k < 600 && llama_pipe_best_pass(100000, 2, toks, us, 4096) > 2 * p16k);
            check("pipeline pass: never past what fits, never past the prompt", llama_pipe_best_pass(15795, 2, toks, us, 992) <= 992 && llama_pipe_best_pass(40, 2, toks, us, 4096) == 40);
            check("pipeline pass: no pass is quicker among all equal cuts", [&] { for (uint32_t k = 1; k <= 400; ++k) { if (total(15795, (15795 + k - 1) / k) < total(15795, p16k) - 1e-6) { return false; } } return true; }());
            {   // the layers a card: Gemma 4 31B, 60 layers of 0.3 GB, the output 1.1 GB, two cards of 23 GB
                const std::vector<double> l(60, 0.3e9);
                const auto two = llama_pipe_layers(l, 1.1e9, { 23e9, 23e9 }, {}), fast = llama_pipe_layers(l, 1.1e9, { 23e9, 23e9 }, { 1.0, 2.0 }), three = llama_pipe_layers(l, 1.1e9, { 23e9, 23e9, 23e9 }, { 0.0, 1.0, 1.0 });
                check("pipeline: two equal cards take 30 and 30 layers, the output no layer (by memory: 31 and 29)", two == std::vector<int>({ 30, 30 }));
                check("pipeline: a card twice as fast takes twice the layers; three cards, one not measured: equal", fast == std::vector<int>({ 20, 40 }) && three == std::vector<int>({ 20, 20, 20 }));
                check("pipeline: a card that cannot hold its layers with their KV and the output takes what fits, the other the rest", llama_pipe_layers(l, 1.1e9, { 23e9, 8.0e9 }, {}) == std::vector<int>({ 37, 23 })
                        && llama_pipe_layers(l, 1.1e9, { 9.0e9, 23e9 }, { 3.0, 1.0 }) == std::vector<int>({ 30, 30 }));
                check("pipeline: cards that do not hold the model together: the split by memory stays", llama_pipe_layers(l, 1.1e9, { 9e9, 9e9 }, {}).empty() && llama_pipe_layers(l, 1.1e9, { 23e9, 0.5e9, 1e9 }, {}).empty());
                check("pipeline: no work known in any layer: half of them a card, not all on the last", llama_pipe_layers(std::vector<double>(8, 0.0), 0.0, { 23e9, 23e9 }, {}, std::vector<double>(8, 0.0)) == std::vector<int>({ 4, 4 }));
                check("pipeline: a third card with room for one layer takes one", llama_pipe_layers(l, 1.1e9, { 23e9, 0.5e9, 9e9 }, {}) == std::vector<int>({ 33, 1, 26 }));
                {   // Qwen3.8 27B, 64 layers of 0.24 GB, one card at 100 W: 2.76 times slower
                    const std::vector<double> q(64, 0.24e9);
                    check("pipeline: a card 2.76 times slower takes 17 of 64 layers", llama_pipe_layers(q, 0.5e9, { 23e9, 23e9 }, { 2.76, 1.0 }) == std::vector<int>({ 47, 17 }));
                    // its file has a draft layer behind them, which no prompt runs: counted as work it left 33 and 31 real layers, the first card worked 12 % longer than the second
                    std::vector<double> all(65, 0.24e9), work(65, 1.0);
                    work[64] = 0.0;
                    check("pipeline: a draft layer is memory, no work: 32 and 32 of the 64 layers a prompt runs", llama_pipe_layers(all, 0.5e9, { 23e9, 23e9 }, {}, work) == std::vector<int>({ 32, 33 }));
                    check("pipeline: the first card 5 % slower: 31 and 33 of them", llama_pipe_layers(all, 0.5e9, { 23e9, 23e9 }, { 1.0, 1.05 }, work) == std::vector<int>({ 31, 34 }));
                }
                {   // an expert model that lies wholly on the cards: whole passes of Qwen4 35B at an empty context, two RTX 3090 (ms). The measured calls: 12288 tokens in passes of
                    // 512 1925 ms, 1024 1580, 1536 1447, 2048 1443. The stock tuner's rule never took more than 2048, whatever the prompt
                    const std::vector<int> t = { 128, 256, 512, 1024, 2048 };
                    const std::vector<double> u = { 75.7e3, 105.1e3, 146.4e3, 227.4e3, 376.2e3 };
                    const uint32_t p4k = llama_pipe_best_pass(4096, 2, t, u, 16384, 128), p12k = llama_pipe_best_pass(12288, 2, t, u, 16384, 128), p64k = llama_pipe_best_pass(65536, 2, t, u, 16384, 128);
                    check("pipeline: an expert model's passes grow with the prompt: 1024-1536 tokens at 4k, 1536-3072 at 12k, more than 4096 at 64k",
                          p4k >= 1024 && p4k <= 1536 && p12k >= 1536 && p12k <= 3072 && p64k > 4096 && p64k <= 8192);
                }
            }
            {   // the prompt's end behind the checkpoint's cut: Gemma 4 31B, 15791 tokens before the 4-token tail, the start's probe of row 56824; the largest pass that fits was 2675
                const std::vector<int> t2 = { 512, 2048 };
                const std::vector<double> u2 = { 6517.0, 25012.0 };
                auto best = [&](uint32_t n) { const uint32_t p = llama_pipe_best_pass(n, 2, t2, u2, 2675), k = (n + p - 1) / p; return (k + 1) * (6517.0 + (25012.0 - 6517.0) * ((double) p - 512.0) / 1536.0); };
                const uint32_t q = llama_pipe_last_call(15791, 15791, 256, 2, t2, u2, 2675);
                check("pipeline: the prompt's last call is one calculated pass with the cut on a pad of 256 cells, not the 2632 tokens that fit", q >= 600 && q < 1024 && (15791 - q) % 256 == 0);
                check("pipeline: that end takes less time in all than the largest that fits", best(15791 - q) + best(q) < best(15791 - 2632) + best(2632));
                check("pipeline: nothing measured: no last call; never more than the prompt", llama_pipe_last_call(15791, 15791, 256, 2, {}, {}, 2675) == 0 && llama_pipe_last_call(300, 1300, 256, 2, t2, u2, 2675) <= 300);
            }
            {   // the end is cut off once a request: Qwen3.8 27B, 13742 tokens before the 4-token tail, the start's pass times of row 56980
                const std::vector<int> t = { 128, 256, 1024 };
                const std::vector<double> u = { 137.0, 234.0, 892.5 };
                auto calls = [&](bool whole) {   // the server asks for the end's size at every call: from the request's tokens, or as before from the tokens left
                    std::vector<uint32_t> c;
                    for (uint32_t left = 13742; left > 0; ) {
                        const uint32_t q = std::min(left, llama_pipe_last_call(whole ? 13742 : left, 13742, 256, 2, t, u, 2048, 128)), n = q < left ? left - q : left;
                        c.push_back(n); left -= n;
                    }
                    return c;
                };
                check("pipeline: the end of a prompt is one call; planned from the tokens left it was cut again at every call", calls(true).size() == 2 && calls(false).size() > 2);
            }
            {   // Qwen3.8 27B, 11008 tokens on two RTX 3090: the probe layer (norms and matrices, 32 layers a card) against the passes the prompt really ran, ms at 304 and 612 tokens
                const std::vector<int> probe = { 512, 2048 }, real = { 304, 612 };
                const uint32_t small = llama_pipe_best_pass(11008, 2, probe, { 4579.0, 17512.0 }, 2979), right = llama_pipe_best_pass(11008, 2, real, { 136.0, 213.0 }, 2979);
                auto ms = [&](uint32_t p) { const uint32_t k = (11008 + p - 1) / p; return (k + 1) * (136.0 + (213.0 - 136.0) * ((double) p - 304.0) / 308.0); };
                check("pipeline pass: from whole passes of the real graph the passes are larger than from the probe layer, which misses a pass's fixed part, and the prompt takes 3 % less time",
                      small < 700 && right > 1200 && right < 2000 && ms(right) < 0.97 * ms(small));
            }
            {   // the matmul's tiles on an RTX 3090, us a call at 512 and a little more: only 128 tokens more fill them again
                const std::vector<int> t = { 512, 528, 544, 576, 640, 768 };
                const std::vector<double> u = { 1220.0, 1345.0, 1360.0, 1490.0, 1489.0, 1759.0 };
                const uint32_t step = llama_pipe_step(t, u), p = llama_pipe_best_pass(15795, 2, toks, us, 4096, step);
                check("pipeline pass: the lengths go in steps of the matmul's tiles, 128 tokens here", step == 128 && p % 128 == 0 && p > 900 && p < 1500);
                {   // Qwen3.8 27B on two 3090: the matrices timed at every 128 tokens (us a token), whole passes at three lengths: 640 and 896 must cost more than the line says
                    std::vector<int> x = { 128, 512, 1280 }, mt; std::vector<double> y = { 128 * 340.0, 512 * 305.0, 1280 * 291.0 }, mu;
                    const double a_tok[] = { 0.470, 0.456, 0.4481, 0.4365, 0.4478, 0.4247, 0.4380, 0.4304, 0.4320, 0.4234 };
                    for (int j = 0; j < 10; ++j) { mt.push_back(128 * (j + 1)); mu.push_back(128 * (j + 1) * a_tok[j] * 500.0); }
                    llama_pipe_curve_by_matrices(x, y, mt, mu);
                    const auto tok = [&](int n) { for (size_t j = 0; j < x.size(); ++j) { if (x[j] == n) { return y[j] / n; } } return 0.0; };
                    check("pipeline curve: every timed length is on it, the measured passes stay", x.size() == 10 && std::is_sorted(x.begin(), x.end()) && tok(512) == 305.0 && tok(1280) == 291.0 && tok(128) == 340.0);
                    check("pipeline curve: a length whose tiles do not fill the card costs more than both its neighbours", tok(640) > tok(512) && tok(640) > tok(768) && tok(896) > tok(768) && tok(896) > tok(1024));
                    const uint32_t p = llama_pipe_best_pass(12000, 2, x, y, 1280, 128);
                    check("pipeline curve: the pick is no such length", p != 640 && p != 896 && p != 1152 && p > 0);
                    std::vector<int> x1 = { 256, 512 }; std::vector<double> y1 = { 10.0, 20.0 };
                    llama_pipe_curve_by_matrices(x1, y1, {}, {});
                    check("pipeline curve: nothing timed, nothing changed", x1.size() == 2 && y1[1] == 20.0);
                    // a length for every pass: the sum is the call, borders on the step, and never slower than the best single length by the same price
                    const auto price = [&](const std::vector<uint32_t> & v, const std::function<double(double, double)> & more) {
                        double sum = 0.0, top = 0.0; uint32_t done = 0;
                        for (const uint32_t p : v) { const double u = tok(p) > 0.0 ? tok(p) * p : 1e18; done += p; sum += u + more(p, done); top = std::max(top, u); }
                        return sum + top;
                    };
                    // a window that fills: before 6400 cells a token reads what is there, a long pass its own tokens too; behind it the price is flat
                    const auto win = [](double q, double end) { return q * 0.02 * std::min(end, 6400.0 + q); };
                    const std::vector<uint32_t> v = llama_pipe_lengths(12800, 2, x, y, 1280, 128, 0, 64, win);
                    uint32_t sum = 0; bool on = true;
                    for (const uint32_t q : v) { sum += q; on = on && (q % 128 == 0 || sum == 12800); }
                    check("pipeline lengths: they add up to the call, every border on the step", sum == 12800 && on);
                    bool least = true;
                    for (uint32_t one = 128; one <= 1280; one += 128) { if (12800 % one == 0) { least = least && price(v, win) <= 1.02 * price(std::vector<uint32_t>(12800 / one, one), win); } }
                    check("pipeline lengths: no single length is quicker by more than the price's line for the longest pass", least);
                    check("pipeline save: the last border with a longest pass behind it", llama_pipe_save_at({ 512, 768, 768, 686 }) == 1280 && llama_pipe_save_at({ 512, 512, 512 }) == 1024);
                    check("pipeline save: one pass, or a short one behind the only border: none", llama_pipe_save_at({ 700 }) == 0 && llama_pipe_save_at({ 512, 100 }) == 0 && llama_pipe_save_at({}) == 0);
                    check("pipeline lengths: nothing measured, no plan", llama_pipe_lengths(12800, 2, {}, {}, 1280, 128, 0, 64, win).empty());
                }
                check("pipeline pass: no step where every length costs the same a token; a short prompt is one pass", llama_pipe_step(t, { 512.0, 528.0, 544.0, 576.0, 640.0, 768.0 }) == 1 && llama_pipe_best_pass(100, 2, toks, us, 4096, 128) <= 100);
            }
            {   // Gemma 4 31B: two measured lengths with the same cost a token drew a line with no fixed cost down to 128 tokens; with 128 measured (dearer a token) it is not picked
                const uint32_t line = llama_pipe_best_pass(15616, 2, { 256, 1408 }, { 195.4, 1073.4 }, 2979, 128), seen = llama_pipe_best_pass(15616, 2, { 128, 256, 1408 }, { 110.0, 195.4, 1073.4 }, 2979, 128);
                check("pipeline pass: the shortest length is measured, not drawn on from longer ones", line == 128 && seen > 128 && seen % 128 == 0);
            }
            {   // the stamps of two passes that overlap over two cards: card 1 waits for its turn in the first, 1 us for card 0 in the second; card 0 waits 2 us for the host
                std::vector<int64_t> b, w;
                const int64_t u1 = llama_pipe_pass_us({ 100, 110 }, { 110, 125 }, {}, b, w);
                check("pipeline waits: the first pass runs from the first card's start to the last card's end", u1 == 25 && b == std::vector<int64_t>({ 10, 15 }) && w == std::vector<int64_t>({ 0, 10 }));
                const int64_t u2 = llama_pipe_pass_us({ 112, 126 }, { 122, 141 }, { 110, 125 }, b, w);
                check("pipeline waits: a later pass is the time between two ends of the last card, a card's wait is from its own end", u2 == 16 && b == std::vector<int64_t>({ 10, 15 }) && w == std::vector<int64_t>({ 2, 1 }));
                check("pipeline waits: no stamps, no time", llama_pipe_pass_us({}, {}, {}, b, w) == 0 && b.empty() && w.empty());
            }
            check("pipeline pass: one card waits for nobody: the largest that fits; nothing measured: no pick", llama_pipe_best_pass(8192, 1, toks, us, 4096) == 4096 && llama_pipe_best_pass(8192, 2, {}, {}, 4096) == 0);
        }
        check("the fit counts a draft, but not for a dense model in the pool", fit_counts_draft(true, 0) && !fit_counts_draft(true, 64) && !fit_counts_draft(false, 0));
        check("dense pool: two card layers are the output and the last layer", dense_movable_pattern(2, 2) == "^blk\\.(1)\\.");
        check("dense pool, layers stay: a model that is whole on the cards keeps its fit (the fit changed nothing, or gave every layer and the output)",
              !dense_stay_refit(true, 64, -1) && !dense_stay_refit(true, 64, 65) && !dense_stay_refit(true, 65, 66));
        check("dense pool, layers stay: a model that is not whole on the cards is fitted again with fixed layers (some layers, only the output, none)",
              dense_stay_refit(true, 64, 64) && dense_stay_refit(true, 64, 23) && dense_stay_refit(true, 64, 1) && dense_stay_refit(true, 64, 0));
        check("dense pool, layers stay: no second fit with layers that move or with the switch at 0", !dense_stay_refit(false, 64, 23) && !dense_stay_refit(true, 0, 0));
        check("dense pool, layers stay: a model that is not whole on the cards runs passes of 512, the layer fit's own (2048 cost 3 of 29 layers and 9% of the answer speed)",
              dense_stay_ubatch(2048, false, false) == 512 && dense_stay_ubatch(2048, true, true) == 512 && dense_stay_ubatch(1024, false, true) == 512 && dense_stay_ubatch(512, false, false) == 512);
        check("dense pool, layers stay: --prefer input keeps the pool's larger pass", dense_stay_ubatch(4096, true, false) == 4096);
        // no --moe dense-layers given: the weights of the card layers are entries of the cache only for a model that is not whole on the cards, with pinned RAM for them
        const size_t GiB = (size_t) 1 << 30;
        check("dense pool, no switch given: a model that is not whole on the cards moves its card weights (Qwen3.8 27B on 8 GB: 23 of 64 layers)",
              dense_entries_auto(false, 64, 23, 5 * GiB, 200 * GiB) && dense_entries_auto(false, 64, 64, 14 * GiB, 0) && dense_entries_auto(false, 64, 2, GiB / 4, 32 * GiB));
        check("dense pool, no switch given: a model whole on the cards, or one the fit left alone, stays as it is",
              !dense_entries_auto(false, 64, 65, 15 * GiB, 200 * GiB) && !dense_entries_auto(false, 64, -1, 0, 200 * GiB) && !dense_entries_auto(false, 0, 0, 0, 200 * GiB));
        check("dense pool, no switch given: only the output or nothing on the card: no weight to move, the layers stay fixed",
              !dense_entries_auto(false, 64, 1, 0, 200 * GiB) && !dense_entries_auto(false, 64, 0, 0, 200 * GiB));
        check("dense pool, no switch given: pinned RAM short of the card weights and a tenth more: the layers stay fixed",
              !dense_entries_auto(false, 64, 23, 5 * GiB, 5 * GiB) && !dense_entries_auto(false, 64, 23, 5 * GiB, 5 * GiB + GiB / 4) && dense_entries_auto(false, 64, 23, 5 * GiB, 5 * GiB + GiB * 6 / 10));
        check("dense pool: a switch the user gave is kept (stay, 0, auto, entries)", !dense_entries_auto(true, 64, 23, 5 * GiB, 200 * GiB));
        check("dense pool: moved layers need the whole model in RAM (Gemma 4 31B, 17.5 GiB, 16 GB of RAM; 32 GB hold it)",
              !dense_entries_auto(false, 60, 13, 17 * GiB + GiB / 2, 14 * GiB) && dense_entries_auto(false, 60, 13, 17 * GiB + GiB / 2, 28 * GiB));
        check("moved layers off for want of RAM: says so", dense_entries_refused(false, 64, 23, 5 * GiB, 5 * GiB) != nullptr);
        check("moved layers: nothing to say when they move, the model is whole, no layer is on the card, or the user chose",
              !dense_entries_refused(false, 64, 23, 5 * GiB, 200 * GiB) && !dense_entries_refused(false, 64, 65, 15 * GiB, GiB) && !dense_entries_refused(false, 64, 1, 0, GiB) &&
              !dense_entries_refused(true, 64, 23, 5 * GiB, 5 * GiB));
        {   // a model that is whole on the card: its layers can leave only where its longest context needs their room
            const double KiB = 1024.0;
            const dense_kv_card gemma24 = { 4.0 * GiB, 80 * KiB, 1 * KiB }, gemma48 = { 14.0 * GiB, 40 * KiB, 1 * KiB }, glim24 = { 7.0 * GiB, 13 * KiB, 1 * KiB };
            check("whole model, long KV: Gemma 4 31B on one 24 GB card (262144 tokens, 5.6 GiB in q4_0 for 4 free) is short", dense_kv_short({ gemma24 }, 8192, 262144));
            check("whole model, long KV: on two such cards it is not, nor Glimmer 30B with its million tokens on one", !dense_kv_short({ gemma48, gemma48 }, 8192, 262144) && !dense_kv_short({ glim24 }, 8192, 1048576));
            check("whole model, long KV: one short card of two is enough; nothing measured or no longer context: not short",
                  dense_kv_short({ gemma48, gemma24 }, 8192, 262144) && !dense_kv_short({}, 8192, 262144) && !dense_kv_short({ gemma24 }, 8192, 8192));
            check("whole model: its layers can move when the KV is short, and only then",
                  dense_entries_auto(false, 60, -1, 18 * GiB, 200 * GiB, true) && dense_entries_auto(false, 60, 61, 18 * GiB, 200 * GiB, true) && !dense_entries_auto(false, 60, 61, 18 * GiB, 200 * GiB, false));
            check("whole model, KV short: not with the user's own switch, nor without RAM for the weights (that is said)",
                  !dense_entries_auto(true, 60, -1, 18 * GiB, 200 * GiB, true) && !dense_entries_auto(false, 60, -1, 18 * GiB, 18 * GiB, true) && dense_entries_refused(false, 60, -1, 18 * GiB, 18 * GiB, true));
            check("whole model, KV short: every layer moves, the output does not", dense_movable_pattern(3, -1, true) == "^blk\\.(0|1|2)\\." && dense_movable_pattern(3, 4, true) == "^blk\\.(0|1|2)\\." &&
                  dense_movable_pattern(3, 2, true) == "^blk\\.(2)\\.");
        }
        {   // the answer on every card's part of each matrix: where a start may price it, where not
            const auto why = [](auto change) { cut_gate g; g.cards = 2; g.bytes = 16e9; g.room = 48e9; change(g); return cut_refused(g); };
            check("matrix parts: two or three cards that hold the model are priced", !why([](cut_gate &) {}) && !why([](cut_gate & g) { g.cards = 3; }));
            check("matrix parts: one card, or more than the cut takes, are not", why([](cut_gate & g) { g.cards = 1; }) && why([](cut_gate & g) { g.cards = 17; }));
            check("matrix parts: a model larger than the cards is not, nor one of unknown size", why([](cut_gate & g) { g.bytes = 60e9; }) && why([](cut_gate & g) { g.bytes = 0; }));
            check("matrix parts: switched off is off, the user's switch on wins", why([](cut_gate & g) { g.off = true; }) && !why([](cut_gate & g) { g.off = g.given = true; }));
            check("matrix parts: not for shared-RAM GPUs, looped or folded weights, an unknown architecture, embeddings, the user's split, adapters",
                  why([](cut_gate & g) { g.shared_gpu = true; }) && why([](cut_gate & g) { g.plain = false; }) && why([](cut_gate & g) { g.arch = false; }) &&
                  why([](cut_gate & g) { g.embedding = true; }) && why([](cut_gate & g) { g.own_split = true; }) && why([](cut_gate & g) { g.adapters = true; }));
            check("matrix parts: a dense model reads all its bytes a token, an expert model its used experts only (8 of 128: 3.0 of 18 GB)",
                  cut_read_bytes(16e9, 0, 0, 0) == 16e9 && fabs(cut_read_bytes(18e9, 16e9, 8, 128) - 3e9) < 1 && cut_read_bytes(18e9, 16e9, 128, 128) == 18e9);
        }
        {   // an expert model in the dense spill: the first layers whose dense weights fit beside the stream ring's least move (GLM 5.3 Flash on 8 GB: 20 of 45)
            check("expert model, dense spill with a held layer: the layers that fit beside the ring move", expert_entries_auto(false, 0, 20) == 20);
            check("expert model, --moe spill-hold=0: the layers that fit are on the card for good, none moves", expert_entries_auto(false, 20, 20) == 0 && expert_entries_auto(false, 0, 0) == 0);
            check("expert model, --moe expert-dense-entries=0: none moves", expert_entries_auto(true, 0, 20) == 0);
            {   // --moe dense-stream: as many layers as asked for, never the first, no two neighbours while half or fewer wait
                bool ok = true;
                for (int n : { 0, 1, 4, 20, 39, 40, 1000 }) {
                    int got = 0, near = 0;
                    for (int il = 0; il < 41; ++il) { const bool w = dense_streams(il, 41, n); got += w; near += w && dense_streams(il - 1, 41, n); }
                    ok = ok && got == std::min(n, 40) && !dense_streams(0, 41, n) && (n > 20 || near == 0);
                }
                check("dense-stream: the waiting layers lie evenly, the first stays", ok && !dense_streams(1, 1, 5));
            }
            // the walk both arms share: 45 layers of 220 MiB, 4.5 GiB of room beside the ring: 20 fit; beside a held layer no room: none
            const std::vector<double> dl(45, 220.0 * 1048576);
            check("expert model: the fit walk gives the layers for the answer", moe_spill_from(dl, 4.5 * GiB) == 20 && moe_spill_from(dl, 1.0) == 0);
            {
                const double MiB = 1048576.0;
                const std::vector<double> qwen(65, 217 * MiB), bonsai(64, 82 * MiB), lfm3(24, 35 * MiB);
                // 2 GB: 1782 MiB free, 484 kept, a small pass of 160 and 4 of rounding
                const pool_count q = pool_layers_count(qwen, 995 * MiB, 1 * MiB, { 1134 * MiB }, false), b = pool_layers_count(bonsai, 265 * MiB, 1 * MiB, { 1134 * MiB }, false);
                check("pool count: an output matrix heavier than the layers in its place waits in RAM", q.n == 5 && !q.out);
                check("pool count: a light one lies on the card, the layers take the rest", b.n == 10 && b.out);
                const pool_count l = pool_layers_count(lfm3, 205 * MiB, 1 * MiB, { 1134 * MiB }, true);
                check("pool count: a model that is whole for an answer", l.n == 24 && l.out);
                check("pool count: a token table that is the output too is never left out", pool_layers_count(qwen, 995 * MiB, 1 * MiB, { 1134 * MiB }, true).n == 0);
                const pool_count two = pool_layers_count(qwen, 995 * MiB, 1 * MiB, { 2200 * MiB, 3200 * MiB }, false);
                check("pool count: two cards, the last one holds the output and the last layers", two.out && two.per == std::vector<int>({ 10, 10 }) && two.n == 20);
                std::vector<double> mtp(65, 217 * MiB); mtp[64] = 253 * MiB;
                layers_not_loaded(mtp, 995 * MiB, (64 * 217 + 995 + 1) * MiB);
                check("pool count: a built-in draft's layer that is not loaded takes no room", mtp[64] == 0.0 && mtp[63] > 0.0 && pool_layers_count(mtp, 995 * MiB, 1 * MiB, { 1134 * MiB }, false).n == 6);
                std::vector<double> all(65, 217 * MiB);
                layers_not_loaded(all, 995 * MiB, (65 * 217 + 995 + 1) * MiB);
                check("pool count: every layer loaded, every layer counted", all[64] > 0.0);
                check("pool count: no room, no layer", pool_layers_count(qwen, 995 * MiB, 1 * MiB, { -5 * MiB }, false).n == 0);
            }
            check("the pool counts the layers when they can leave", dense_can_move(false, 65, 15 * GiB, 200 * GiB) && dense_can_move(false, 65, 15 * GiB, 0));
            check("the layer fit places them with a switch of the user or too little RAM", !dense_can_move(true, 65, 15 * GiB, 200 * GiB) && !dense_can_move(false, 65, 15 * GiB, 15 * GiB) && !dense_can_move(false, 0, 0, 0));
            {   // OLMoE on a 2 GB card: 1.74 GiB free, 16 layers with 0.2 GiB of dense weights, 0.01 GiB outside them (the output went to RAM), a layer of experts 0.23 GiB
                const std::vector<double> small(16, 0.2 * GiB / 16);
                const double least = 0.625 * GiB, guess = 1.75 * GiB;   // what an answer needs of KV and buffers, and the guess for the largest prompt pass
                check("expert model on 2 GB: every layer's dense weights come for the answer", moe_spill_from(small, expert_entries_room(1.74 * GiB, least, 0.01 * GiB, 0.23 * GiB)) == 16);
                std::vector<double> with_out = small;   // 16 layers and the output matrix behind them
                with_out.push_back(0.1 * GiB);
                check("expert model on 2 GB: the output matrix comes along behind the last layer", moe_spill_from(with_out, expert_entries_room(1.74 * GiB, least, 0.01 * GiB, 0.23 * GiB)) == 17);
                check("expert model: no room for the output matrix: the layers alone", moe_spill_from(with_out, expert_entries_room(1.1 * GiB, least, 0.01 * GiB, 0.23 * GiB)) == 16);
                check("expert model on 2 GB: with the prompt's guess none came", moe_spill_from(small, expert_entries_room(1.74 * GiB, guess, 0.01 * GiB, 0.23 * GiB)) == 0);
                check("expert model: no room in an answer either: none moves", expert_entries_auto(false, 0, moe_spill_from(small, expert_entries_room(0.8 * GiB, least, 0.01 * GiB, 0.23 * GiB))) == 0);
            }
        }
        {   // layers that leave for the prompt: Glimmer on 8 GB (24 card layers of 288 MB, 25 GB/s, 0.37 MiB of graph a token, room for 22 layers and 1856 tokens)
            dense_req_fork r;
            r.n_layer = r.n_card = 24; r.layer_b = 288e6; r.link_bps = 25e9; r.graph_tok_b = 0.369 * 1048576; r.room_b = 22 * r.layer_b + 1856 * r.graph_tok_b; r.pass_max = 4096;
            r.n_in = 100;
            const dense_plan_fork a = dense_plan_calc_fork(r, true);
            r.n_in = 12685;
            const dense_plan_fork b = dense_plan_calc_fork(r, true);
            check("layers come and go: a short prompt moves none", a.n_in_layers == a.n_out_layers && a.move_s == 0);
            // Glimmer on 8 GB, row 55308: 29 more layers are the CPU's and every pass sends them too; without them in the sum all 23 stayed (1024 i/s, 12 stay: 1046)
            dense_req_fork c;
            c.n_in = 11264; c.n_card = 23; c.n_layer = 23 + 29; c.layer_b = 260 * 1048576.0; c.link_bps = 25e9; c.graph_tok_b = 0.44 * 1048576; c.room_b = 6700 * 1048576.0; c.pass_max = 4096;
            const dense_plan_fork d = dense_plan_calc_fork(c, true);
            check("layers come and go: with the CPU's layers in the sum fewer passes win", d.n_in_layers < d.n_out_layers && std::ceil(c.n_in / d.pass) == 3 && d.n_out_layers == 23);
            check("layers come and go: a long prompt sends some away and all come back", b.n_in_layers < b.n_out_layers && b.n_out_layers == a.n_out_layers);
            check("layers come and go: the pass fits the room", b.pass <= 4096 && b.n_in_layers * r.layer_b + b.pass * r.graph_tok_b <= r.room_b);
            for (int k = 0; k <= b.n_out_layers; ++k) {   // no other count is faster
                const double pass = std::min({ r.n_in, r.pass_max, std::floor((r.room_b - k * r.layer_b) / r.graph_tok_b) });
                if (pass >= 512) { check("layers come and go: the pick is the fastest", b.total() <= dense_in_s_fork(r, k, pass) + (b.n_out_layers - k) * r.layer_b / r.link_bps + 1e-9); }
            }
        }
        {   // a layer waits in RAM when its upload hides behind the compute of a pass (layer_need, the rule of the picture networks): 20 GB in 40 layers, 25 GB/s, 25e12 bytes x tokens a second:
            // a pass of 1,000 tokens computes a layer as long as the link brings one
            dense_req_fork r;
            r.n_layer = r.n_card = 40; r.layer_b = 500e6; r.link_bps = 25e9; r.in_tok_s = 20e9 / 25e12; r.graph_tok_b = 1; r.room_b = 30e9; r.pass_max = 2000;
            r.n_in = 2000;
            const double all = dense_in_s_fork(r, 40, 2000), none = dense_in_s_fork(r, 0, 2000);
            check("one layer rule: a long pass hides every upload", std::fabs(all - none) < 1e-9 && std::fabs(all - 1.6) < 1e-9);
            check("one layer rule: no answer follows, so no layer keeps room", dense_plan_calc_fork(r, false).n_in_layers == 0);
            check("one layer rule: an answer follows and needs them back: all stay", dense_plan_calc_fork(r, true).n_in_layers == 40);
            r.n_in = 500;   // computes 10 ms a layer, a layer comes in 20 ms
            check("one layer rule: a short pass waits for the rest of each upload", std::fabs(dense_in_s_fork(r, 0, 500) - (0.4 + 40 * 0.01)) < 1e-9);
            check("one layer rule: ... so all stay, for an encoder too", dense_plan_calc_fork(r, false).n_in_layers == 40);
            r.n_in = 2500;  // the last pass of 500 hides less than the first
            check("one layer rule: the last pass is counted by its own length", std::fabs(dense_in_s_fork(r, 0, 2000) - (2.0 + 0.4)) < 1e-9);
            r.in_tok_s = 0;
            check("one layer rule: a card of unknown speed hides nothing", std::fabs(dense_in_s_fork(r, 0, 2500) - 0.8) < 1e-9);
        }
        check("dense pool: never above the context, never under 512", dense_pool_ubatch(1500, false, false) == 1500 && dense_pool_ubatch(256, false, false) == 512);
        const moe_place fits = moe_place_pick(2, false, "", true, need(11.4 * G, 8.4 * G, 2), free2);
        check("a model that fits the VRAM runs the cache (Qwen3.6)", fits.cache && fits.why.find("the pool always") == 0);
        check("a model 1.1x the free VRAM runs the cache (stock before: under 1.25x)", moe_place_pick(2, false, "", true, need(1.1 * free2, 0.9 * 1.1 * free2, 2), free2).cache);
        check("a model 1.3x the free VRAM runs the cache", moe_place_pick(2, false, "", true, need(1.3 * free2, 0.9 * 1.3 * free2, 2), free2).cache);
        check("--moe mode=retest is automatic", moe_place_pick(2, false, "retest", true, need(11.4 * G, 8.4 * G, 2), free2).cache);
        const moe_place gpu0 = moe_place_pick(0, false, "", true, need(11.4 * G, 8.4 * G, 0), 0);
        check("no GPU runs stock", !gpu0.cache && gpu0.why == "no GPU");
        check("shared RAM runs stock", !moe_place_pick(1, true, "", true, need(11.4 * G, 8.4 * G, 1), free2).cache);
        const moe_place off = moe_place_pick(2, false, "stock", true, need(11.4 * G, 8.4 * G, 2), free2);
        check("--moe off runs stock, by hand", !off.cache && off.why.find("--moe off") != std::string::npos);
        const moe_place nofit = moe_place_pick(1, false, "", true, 12.0 * G, 10.9 * G);
        check("no room for the cache runs stock", !nofit.cache && nofit.why.find("the cache cannot fit") == 0);
        // dense spill: Ergo on the 8 GB laptop (6.9 GiB free): layers of 0.36 GiB dense each, 3.5 GiB of room keeps the first 9 on the card, the rest spill
        std::vector<double> dl(60, 0.36 * 1073741824.0);
        check("dense spill: the first layers that fit keep their dense weights", moe_spill_from(dl, 3.5 * 1073741824.0) == 9);
        check("dense spill: room for all: none spilled", moe_spill_from(dl, 30.0 * 1073741824.0) == 60);
        check("dense spill: no room: every layer spilled", moe_spill_from(dl, 0.1 * 1073741824.0) == 0);
        check("a model with no layer the cache holds runs stock, also with --moe on", !moe_place_pick(2, false, "", false, need(14.6 * G, 13.1 * G, 2), free2).cache &&
              !moe_place_pick(2, false, "cache", false, need(14.6 * G, 13.1 * G, 2), free2).cache);
        const bool ink = moe_cache_holds_tensor("blk.0.ffn_gate_up_exps.weight");   // Inkling 2 Mini, merged gate_up: held, the pool always
        check("Inkling 2 Mini (merged gate_up) fits the VRAM: the cache, the pool always", moe_place_pick(2, false, "", ink, need(14.6 * G, 13.1 * G, 2), free2).cache);
        check("--moe on runs the cache past the room check", moe_place_pick(1, false, "cache", true, 12.0 * G, 10.9 * G).cache);
        // one card or the layer split on the cache path (moe_cards_estimate), from real rows: Inkling 2 Mini 12k/1k (18642/1024) on two 3090s, one card 1353 i/s
        // 69 o/s, the stock split 1134 i/s 41 o/s (runs.db 35977-78, 35922-23); Qwen3.6 13744/1024, the stock split with its pipeline ~8.6k i/s, one card ~6k.
        // The cache path's old pick (place_start_pick on the cache layout) always tied and kept the split.
        const moe_loop_path ink_mid = moe_loop_cross(24, 6, 18, 3, 24), ink_rel = moe_loop_cross(24, 6, 18, 3, 11), q36_mid = moe_loop_cross(40, 0, 0, 0, 20);
        check("loop path: Inkling split in the middle, 24 rerun layers on the other card, 3 card changes", ink_mid.cross == 24 && ink_mid.bounds == 3);
        check("loop path: Inkling split as the release (11/37), 10 rerun layers across, 1 card change", ink_rel.cross == 10 && ink_rel.bounds == 1);
        check("loop path: a model without a loop, one card change, nothing across", q36_mid.cross == 0 && q36_mid.bounds == 1);
        moe_cards_in ik;
        ik.p1 = 1000.0 / 1353; ik.pass_tokens = 16384; ik.passes_per_call = 2; ik.pipe = true; ik.bounds = ink_mid.bounds; ik.cross = ink_mid.cross;
        ik.act_bytes = 4.0 * 2304; ik.link_gbs = 26.58; ik.res_ms = 0.031; ik.layer_exp_bytes = 584.8e6; ik.used_share = 8.0 / 128;
        const moe_cards_est ie = moe_cards_estimate(ik, 18642, 1024);
        printf("cards Inkling: %s (%s)\n", ie.one ? "one card" : "split", ie.why.c_str());
        check("Inkling 2 Mini takes one card, even with the pipeline on (the rerun layers' experts cross the link)", ie.one && ie.gap_ms > 0);
        ik.pipe = false;
        check("Inkling 2 Mini takes one card without the pipeline", moe_cards_estimate(ik, 18642, 1024).one);
        moe_cards_in q;
        q.p1 = 1000.0 / 6000; q.pass_tokens = 4096; q.passes_per_call = 2; q.pipe = true; q.bounds = 1; q.act_bytes = 4.0 * 2048; q.link_gbs = 26.61; q.res_ms = 0.031;
        q.layer_exp_bytes = 226.5e6; q.used_share = 8.0 / 256;
        const moe_cards_est qe = moe_cards_estimate(q, 13744, 1024);
        printf("cards Qwen3.6: %s (%s)\n", qe.one ? "one card" : "split", qe.why.c_str());
        check("Qwen3.6 12k takes the split: the pipeline over 2 passes a call saves more than the hand-offs cost", !qe.one && qe.gap_ms < 0);
        q.pass_tokens = 16384;
        check("Qwen3.6 12k in one pass a call: the pipeline cuts it in two (llama_context), the split", !moe_cards_estimate(q, 13744, 1024).one);
        q.pass_tokens = 4096;
        q.rate = { 1.3e13, 1.3e13 }; q.share = { 0.525, 0.475 };
        check("Qwen3.6 12k, two like cards (probe rates), 21/19 layers: the split", !moe_cards_estimate(q, 13744, 1024).one);
        q.rate = { 1.3e13, 0.325e13 };
        const moe_cards_est qs = moe_cards_estimate(q, 13744, 1024);
        printf("cards Qwen3.6, CUDA1 at a quarter: %s (%s)\n", qs.one ? "one card" : "split", qs.why.c_str());
        check("Qwen3.6 12k, the second card at a quarter of the rate (100 W at night): one card, the split is ~2x slower", qs.one && qs.f > 2.0);
        q.p1 = -1;
        check("a slower card and one card's time unknown: one card", moe_cards_estimate(q, 13744, 1024).one);
        q.p1 = 1000.0 / 6000; q.rate.clear(); q.share.clear();
        q.pass_tokens = 4096; q.pipe = false;
        check("Qwen3.6 12k without the pipeline takes one card (the split only costs)", moe_cards_estimate(q, 13744, 1024).one);
        q.pipe = true; q.p1 = -1;
        const moe_cards_est qu = moe_cards_estimate(q, 13744, 1024);
        check("one card's prompt time unknown: the pipeline's saving left out and named", qu.one && qu.why.find("unknown: one card's prompt time") != std::string::npos);
        const moe_cards_est none = moe_cards_estimate(moe_cards_in(), 6000, 600);
        check("nothing known: one card, no tie rule, the line names what is missing", none.one && none.gap_ms == 0 && none.why.find("the link") != std::string::npos);
    }
    {   // the predictions' k arms only where the fastest card lacks an expert (Qwen3.6 one card, every expert on it: k x2 trials, nothing to upload)
        pp_sums all_on(2, 1), one_off(2, 1), no_rate(2, 1), slow_card(2, 2);
        pp_sums_add(all_on, 100.0, 1e6, 0.0, true, true, 0.1, 20e3, 20e3, 20e3, 1e3, 0);
        pp_sums_add(one_off, 100.0, 1e6, 0.0, true, true, 0.1, 20e3, 20e3, 20e3, 1e3, 0);
        pp_sums_add(one_off, 100.0, 1e6, 0.0, false, true, 0.1, 20e3, 20e3, 20e3, 1e3, 0);
        pp_sums_add(no_rate, 100.0, 1e6, 0.0, false, true, 0.1, 0.0, 0.0, 0.0, 0.0, 0);        // no link rate measured yet: still an expert to upload
        pp_sums_add(slow_card, 100.0, 1e6, 0.0, true, false, 0.1, 20e3, 5e3, 5e3, 1e3, 1);     // on the slower card: the stream brings it to the fastest
        if (pp_k_arms_apply(all_on))     { printf("FAIL k arms: every expert on the fastest card, nothing to predict\n"); g_fail++; }
        if (!pp_k_arms_apply(one_off))   { printf("FAIL k arms: an expert off the card is a prediction's to upload\n"); g_fail++; }
        if (!pp_k_arms_apply(no_rate))   { printf("FAIL k arms: an unknown link rate does not hide an expert off the card\n"); g_fail++; }
        if (pp_k_arm_pays(1.3 * 1.99e6, 2.00e6))    { printf("FAIL k arms: a call that touches every expert (Hy 4.1, 9216 tokens) has no upload to save\n"); g_fail++; }
        if (!pp_k_arm_pays(1.3 * 0.148e6, 2.41e6))  { printf("FAIL k arms: a few tokens' experts (Hy 4.1, 2 tokens) are far fewer than whole layers\n"); g_fail++; }
        if (!pp_k_arms_apply(slow_card)) { printf("FAIL k arms: an expert on the slower card counts as off the fastest\n"); g_fail++; }
        // layers on two cards, each holding every expert of its own layers (Qwen3.6 -ts 1,1): the stream and the mix copied CUDA1's layers to CUDA0,
        // 3888 MiB a request, 4602 against 6132 prompt i/s off; each layer where it sits is the plain layer split
        if (!pp_home_holds_all(slow_card, true)) { printf("FAIL home: every layer's card holds its experts, layer parallel only\n"); g_fail++; }
        if (pp_home_holds_all(slow_card, false)) { printf("FAIL home: all layers on one card is no layer parallel\n"); g_fail++; }
        if (pp_home_holds_all(one_off, true))    { printf("FAIL home: an expert its card lacks keeps the stream's arms\n"); g_fail++; }
        if (pp_home_holds_all(no_rate, true))    { printf("FAIL home: an unknown link rate does not hide an expert its card lacks\n"); g_fail++; }
        if (pp_home_holds_all(pp_sums(4, 2), true)) { printf("FAIL home: no expert counted (no cacheable layer) is no pick\n"); g_fail++; }
    }
    {   // one card or the layer split, from measured ms per token (Qwen3.6 two 3090s 12k/1k: split 8400 i/s 160 o/s, one card 6200 i/s 151 o/s)
        const double q_one_p = 1000.0 / 6200, q_one_g = 1000.0 / 151, q_spl_p = 1000.0 / 8400, q_spl_g = 1000.0 / 160;
        if (place_one_card_pick(false, 0, 0, false, 0, 0, 12000, 1024, false)) { printf("FAIL place: nothing measured runs the estimate's pick (split)\n"); g_fail++; }
        if (!place_one_card_pick(false, 0, 0, false, 0, 0, 12000, 1024, true)) { printf("FAIL place: nothing measured runs the estimate's pick (one card)\n"); g_fail++; }
        if (place_one_card_pick(true, q_one_p, q_one_g, false, 0, 0, 12000, 1024, true)) { printf("FAIL place: one card measured, split not: should try the split\n"); g_fail++; }
        if (!place_one_card_pick(false, 0, 0, true, q_spl_p, q_spl_g, 12000, 1024, true)) { printf("FAIL place: split measured, one card not: should try one card\n"); g_fail++; }
        if (place_one_card_pick(true, q_one_p, q_one_g, true, q_spl_p, q_spl_g, 12000, 1024, true)) { printf("FAIL place: Qwen3.6 numbers should keep the split\n"); g_fail++; }
        // Inkling 2 Mini two 3090s 12k chat: split 1074 i/s 33.9 o/s, one card 1372 i/s 56.9 o/s
        if (!place_one_card_pick(true, 1000.0 / 1372, 1000.0 / 56.9, true, 1000.0 / 1074, 1000.0 / 33.9, 12000, 1024, true)) { printf("FAIL place: Inkling numbers should keep one card\n"); g_fail++; }
        // by total time: faster prompt, slower decode; a long answer decides for decode
        if (!place_one_card_pick(true, 0.20, 10.0, true, 0.10, 12.0, 1000, 4096, true)) { printf("FAIL place: long answers should pick the faster decode\n"); g_fail++; }
        if (place_one_card_pick(true, 0.20, 10.0, true, 0.10, 12.0, 60000, 16, true)) { printf("FAIL place: long prompts should pick the faster prompt\n"); g_fail++; }
        if (place_one_card_pick(true, 0.10, 10.0, true, 0.10, 10.0, 12000, 1024, true)) { printf("FAIL place: equal totals keep the stock layer split\n"); g_fail++; }
        // a phase only one arm timed is not weighed (-1: the record never timed it, prompts under 1024 tokens): the split's untimed prompt counted as -1 ms a token
        if (!place_one_card_pick(true, 0.20, 10.0, true, -1, 12.0, 60000, 16, true)) { printf("FAIL place: a prompt only one card timed must not decide\n"); g_fail++; }
    }
    {   // place estimate: the first start's pick, from each past bad first pick's real inputs (server logs, two 3090s). Today's rule before it ran
        // the stock layer split on every cold start (one card first lost the relgate1k gate on Qwen3.6, the split first lost Inkling's 40% decode).
        const double GiB = 1073741824.0;
        auto in_of = [](double host, double used, double ram, double link, double pass, double ppc) {
            place_est_in in; in.host_bytes = host; in.used_share = used; in.ram_gbs = ram; in.link_gbs = link; in.pass_tokens = pass; in.passes_per_call = ppc; return in;
        };
        auto check = [&](const char * what, bool ok) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); g_fail += !ok; };
        // the cold pick of today's rule before the estimate: the stock split for every model (place_one_card_pick with nothing measured)
        auto old_rule = [](bool want_one) { const bool one = false; return one == want_one; };
        // Inkling 2 Mini UD-IQ4_XS 18642/1024 (cold_split_first_tested-inkling-12k-2gpu): the split's fitter left 6.7 - 0.5 GiB of weights in RAM (host weights
        // read, against one card's), 8 of 128 experts used, RAM read 111.92 GB/s, uploads 26.66 / 26.61 GB/s, split passes of 2048 in calls of 4096.
        // Measured: one card 0.73 / 14.31 ms a token (1367 i/s 69.9 o/s), split 0.88 / 25.55 (1137 i/s 39.1 o/s): one card.
        const place_est_in ink = in_of(6.2 * GiB, 8.0 / 128, 111.92, 26.61, 2048, 2);
        const place_est ek = place_estimate(ink, 18642);
        printf("place estimate Inkling 12k: today's rule %s, the estimate %s\n", old_rule(true) ? "right" : "WRONG (split)", place_estimate_pick(ek, 18642, 1024) ? "right (one card)" : "WRONG");
        check("place estimate Inkling 12k: one card", place_estimate_pick(ek, 18642, 1024));
        check("place estimate Inkling: no pipeline with weights in RAM", ek.f == 1.0);
        place_est_in ink1 = ink; ink1.p1 = 0.73; ink1.g1 = 14.31;   // the second start knows one card: the split derived from it
        const place_est ek1 = place_estimate(ink1, 18642);
        printf("place estimate Inkling from one card measured: split %.3f ms (measured 0.88), %.2f ms (measured 25.55)\n", ek1.p2, ek1.g2);
        check("place estimate Inkling: split prompt within 20% of measured", std::fabs(ek1.p2 - 0.88) < 0.2 * 0.88);
        check("place estimate Inkling: split decode slower than one card", ek1.g2 > ek1.g1);
        check("place estimate Inkling: measured agrees, no wrong line", !place_estimate_wrong(true, 18642 * 0.73 + 1024 * 14.31, 18642 * 0.88 + 1024 * 25.55));
        // Inkling tetris 64/1k cold: one card 81.5 o/s, split 41.2: a short prompt, decode decides
        check("place estimate Inkling tetris: one card", place_estimate_pick(place_estimate(ink, 64), 64, 1024));
        // Qwen3.6 35B-A3B 13744/1024 (cold_start_runs_layer_split_first-q35, relgate1k): no weights in RAM on either arm (0.9 GiB host both, tensor
        // overrides 0, pipeline parallelism on), passes of 4096 in calls of 8192. Measured: one card 5810 i/s 152.5 o/s, split 8133-8195 i/s 159.7-162.2 o/s.
        const place_est_in q = in_of(0, 8.0 / 256, 112.21, 26.61, 4096, 2);
        const place_est eq = place_estimate(q, 13744);
        printf("place estimate Qwen3.6 13744: today's rule %s, the estimate %s\n", old_rule(false) ? "right (split)" : "WRONG", !place_estimate_pick(eq, 13744, 1024) ? "right (split)" : "WRONG");
        check("place estimate Qwen3.6 13744: the split", !place_estimate_pick(eq, 13744, 1024));
        place_est_in q1 = q; q1.p1 = 1000.0 / 5810; q1.g1 = 1000.0 / 152.5;
        const place_est eq1 = place_estimate(q1, 13744);
        printf("place estimate Qwen3.6 13744 from one card measured: split %.0f i/s (measured 8133-8195)\n", 1000 / eq1.p2);
        check("place estimate Qwen3.6 13744: split faster prompt", eq1.p2 < eq1.p1 && !place_estimate_pick(eq1, 13744, 1024));
        // Qwen3.6 2404/1024 (2k/1k): one card 6029 i/s 164 o/s, split 6084 i/s 171 o/s, a near tie (0.26 s of 6.6): one pass, nothing to
        // pipeline. Either pick; the estimated gap must stay inside the measured one, and the 4% is no wrong estimate.
        place_est_in q2 = q; q2.p1 = 1000.0 / 6029; q2.g1 = 1000.0 / 164;
        const place_est eq2 = place_estimate(q2, 2404);
        const double m1 = 2404 * 1000.0 / 6029 + 1024 * 1000.0 / 164, m2 = 2404 * 1000.0 / 6084 + 1024 * 1000.0 / 171;
        check("place estimate Qwen3.6 2k: estimated gap within the measured gap", std::fabs(place_estimate_gap(eq2, 2404, 1024)) <= std::fabs(m1 - m2));
        check("place estimate Qwen3.6 2k: the 4% is noise, no wrong line", !place_estimate_wrong(place_estimate_pick(eq2, 2404, 1024), m1, m2));
        // a wrong estimate: Inkling's inputs with the spill missed (host 0) pick the split, the measured one card wins by 33%: one line with the inputs
        const place_est_in miss = in_of(0, 8.0 / 128, 111.92, 26.61, 2048, 2);
        const place_est em = place_estimate(miss, 18642);
        const double t1 = 18642 * 0.73 + 1024 * 14.31, t2 = 18642 * 0.88 + 1024 * 25.55;
        check("place estimate: a missed spill picks the split", !place_estimate_pick(em, 18642, 1024));
        check("place estimate: measured contradicts it", place_estimate_wrong(false, t1, t2));
        const std::string wl = place_estimate_wrong_line(miss, em, 18642, 1024, t1, t2);
        printf("%s\n", wl.c_str());
        check("place estimate: the wrong line carries the inputs", wl.find("host_bytes 0 used_share 0.06250 ram_gbs 111.92 link_gbs 26.61 pass_tokens 2048 passes_per_call 2 n_cards 2") != std::string::npos);
        check("place estimate: the cold line says why", place_pick_line(true, false, -1, -1, false, -1, -1, 0, 0, place_estimate_why(ek, 18642, 1024)).why.find("decode +") != std::string::npos);
    }
    {   // place start: this start's estimate decides, records earlier starts wrote never do. Release b16903 (e9f67c1135) ran Inkling 2 Mini
        // UD-IQ4_XS on two 3090s by layers at 41 o/s (runs.db 35922/35923, list gainers, ink2m-i 18642/1024, 1134-1141 i/s) where one card runs 1357 i/s
        // 69 o/s (35897/35898). Its line: "layer split (measured) (... one card 157.6 s (244 i/s, 12.6 o/s), layer split 149.6 s (266 i/s, 12.9 o/s))":
        // both records came from the 100 W night power cap (pl 100+100): one card 4.09439 / 79.35675 ms = row 34395 (place_measured), the
        // split's .nofuse arm = row 34489 (equal_prompt_passes); the file's .split = row 34403 is 1.6% faster decode than one card.
        const double GiB = 1073741824.0;
        auto check = [&](const char * what, bool ok) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); g_fail += !ok; };
        const double p1 = 4.09439, g1 = 79.35675;                                       // .one, row 34395
        const double p2 = 1000 / 266.3301818214236, g2 = 1000 / 12.870527612748244;    // .split.nofuse at 15:33, row 34489
        const double p2f = 4.10831, g2f = 78.05235;                                     // .split, row 34403
        // old rule: the records' totals, the smaller wins (place_one_card_pick), as the release read them
        check("place start: old rule on the 100 W records picks the split", !place_one_card_pick(true, p1, g1, true, p2, g2, 18642, 1024, true));
        const place_line ol = place_pick_line(false, true, p1, g1, true, p2, g2, 18642, 1024, "");
        printf("old line: %s (%s)\n", ol.label.c_str(), ol.why.c_str());
        check("place start: old line is the release's", ol.why.find("one card 157.6 s (244 i/s, 12.6 o/s), layer split 149.6 s (266 i/s, 12.9 o/s)") != std::string::npos);
        check("place start: old rule on the file's .one / .split (split decode 1.6% faster) picks the split", g1 / g2f > 1.016 && !place_one_card_pick(true, p1, g1, true, p2f, g2f, 18642, 1024, true));
        double t1 = 0, t2 = 0;
        place_totals(p1, g1, p2, g2, 18642, 1024, t1, t2);
        // a 5% margin over noise (place_estimate_wrong's bar) keeps the split too: the split arm is 5.3% faster on these records
        check("place start: a 5% margin rule still overrides one card", place_estimate_wrong(true, t1, t2));
        // the file as it is after today's cells: .split.nofuse 0.96738 / 19.71136 from 4781-token draft cells (rows 35931, 35933) beside the 100 W .one:
        // np averages 18642 and 4781, the split wins 4x, past any margin
        place_totals(p1, g1, 0.96738, 19.71136, (18642 + 4781) / 2.0, 1024, t1, t2);
        check("place start: the file now: old rule and a 5% margin pick the split", !place_one_card_pick(true, p1, g1, true, 0.96738, 19.71136, (18642 + 4781) / 2.0, 1024, true) && place_estimate_wrong(true, t1, t2));
        // new rule: this start's inputs (server log 15:33: the split's fitter leaves 6.7 - 0.5 GiB of weights in RAM, 8 of 128 experts used, RAM read
        // 106.48 GB/s, uploads 26.58 / 26.67 GB/s, split passes of 2048 in calls of 4096), a server start without -p (6000 / 600) and the cell's request
        place_est_in ink; ink.host_bytes = 6.2 * GiB; ink.used_share = 8.0 / 128; ink.ram_gbs = 106.48; ink.link_gbs = 26.58; ink.pass_tokens = 2048; ink.passes_per_call = 2;
        const place_start ns = place_start_pick(ink, 6000, 600);
        printf("new line: %s (%s)\n", ns.label.c_str(), ns.why.c_str());
        check("place start: new rule keeps one card (server start)", ns.one && ns.label == "one card (estimated)");
        check("place start: new rule keeps one card (18642 / 1024, 64 / 1024)", place_start_pick(ink, 18642, 1024).one && place_start_pick(ink, 64, 1024).one);
        check("place start: no record word in the new line", (ns.label + ns.why).find("measured") == std::string::npos && ns.why.find("next start") == std::string::npos);
        // the real result agrees: one card 1357.2 i/s 69.3 o/s (35897), split 1134.3 i/s 40.6 o/s (35922), both phases faster on one card
        check("place start: one card faster in both measured phases", 1357.18 > 1134.34 && 69.34 > 40.56);
        // Qwen3.6 keeps the split (relgate1k: one card cold lost 31% prompt): no weights in RAM, the tie keeps the stock split
        place_est_in q; q.used_share = 8.0 / 256; q.ram_gbs = 112.21; q.link_gbs = 26.61; q.pass_tokens = 4096; q.passes_per_call = 2;
        check("place start: Qwen3.6 keeps the split", !place_start_pick(q, 6000, 600).one && !place_start_pick(q, 13744, 1024).one);
    }
    {   // prompt pass hill-climb
        uint32_t b = 2048;
        if (ub_climb_step({}, b, 13744, 4096, false) != 2048) { printf("FAIL ub: the base is measured first\n"); g_fail++; }
        b = 2048;
        if (ub_climb_step({ { 2048, 1859.0 } }, b, 6912, 4096, false) != 2048) { printf("FAIL ub: 6912-token calls cannot measure 4096, must not try it\n"); g_fail++; }
        b = 2048;
        if (ub_climb_step({ { 2048, 1859.0 } }, b, 13744, 4096, false) != 4096) { printf("FAIL ub: a call of 2+ passes of 4096 tries it\n"); g_fail++; }
        b = 2048;
        if (ub_climb_step({ { 2048, 1859.0 }, { 4096, 1750.0 } }, b, 13744, 4096, false) != 2048 || b != 2048) { printf("FAIL ub: slower trial must not win\n"); g_fail++; }
        b = 2048;
        if (ub_climb_step({ { 2048, 1859.0 }, { 4096, 1900.0 } }, b, 13744, 4096, false) != 2048) { printf("FAIL ub: 2%% faster is noise, base stays\n"); g_fail++; }
        b = 2048;
        if (ub_climb_step({ { 2048, 1000.0 }, { 4096, 1200.0 } }, b, 20000, 8192, false) != 8192 || b != 4096) { printf("FAIL ub: faster trial becomes base, climb goes on\n"); g_fail++; }
        // Qwen3.6 12k on two 3090s under the micro-batch pipeline (pool_pipe_room2 rows 37338-41): 2048 measured 8831 t/s in 7 passes of
        // 1963; the climb tried 4096 (4 passes of 3435, ceiling 5376) and ran 7425 i/s. 2 cards fill (7+1)/(2*7) = 0.571 of the call against
        // (4+1)/(2*4) = 0.625: the estimate is 8831 * 0.571 / 0.625 = 8074 t/s, a loss, so the step is not tried
        b = 2048;
        if (ub_climb_step({ { 2048, 8831.0 } }, b, 13740, 5376, false, 2) != 2048) { printf("FAIL ub: under a 2-card pipeline 4 passes fill worse than 7, 4096 must not be tried\n"); g_fail++; }
        b = 2048;
        if (ub_climb_step({ { 2048, 8831.0 } }, b, 13740, 5376, false, 1) != 4096) { printf("FAIL ub: without a pipeline the step is tried as before\n"); g_fail++; }
    }
    {   // decode fusions (EW_CHAIN, MM_MULTI, NORM_Q8) on or off, per placement: Qwen3.6 layer split two 3090s 100 W 12k/512:
        // on 1555 i/s 33.3 o/s, off 1599 i/s 35.2 o/s (fewer kernels, no faster, and they lose the side-stream overlap)
        if (measured_ab_pick(true, 1000.0 / 1555, 1000.0 / 33.3, true, 1000.0 / 1599, 1000.0 / 35.2, 13744, 512)) { printf("FAIL fuse: Qwen3.6 split should turn the fusions off\n"); g_fail++; }
        if (!measured_ab_pick(true, 1000.0 / 1599, 1000.0 / 35.2, true, 1000.0 / 1555, 1000.0 / 33.3, 13744, 512)) { printf("FAIL fuse: the faster arm A should stay\n"); g_fail++; }
    }

    {   // the stream variant inside a dense split pass: picked by split passes measured per variant, never a draw that no pass can answer
        // (GLM 3.5 two 3090s 12k: one-card arms mix and layer parallel both n=0, drawn every call; split passes: mix 59.9 s, layer parallel 61.6 s)
        const bool ok3[3] = { true, true, true };
        const double none[3] = { 0, 0, 0 }, mix_only[3] = { 0, 59.9, 0 }, both[3] = { 0, 59.9, 61.6 }, all3[3] = { 63.0, 59.9, 61.6 };
        if (split_variant_pick(none, ok3, 3) != 0)     { printf("FAIL split variant: nothing measured should try the first allowed\n"); g_fail++; }
        if (split_variant_pick(mix_only, ok3, 3) != 0) { printf("FAIL split variant: an untried variant goes first\n"); g_fail++; }
        if (split_variant_pick(all3, ok3, 3) != 1)     { printf("FAIL split variant: all measured should keep the fastest (mix)\n"); g_fail++; }
        const bool no_ring[3] = { false, true, true };
        if (split_variant_pick(both, no_ring, 3) != 1) { printf("FAIL split variant: a struck variant is never picked\n"); g_fail++; }
        // estimates decide the trials (Qwen3.8 12k two 3090s, q8_0 KV: layer parallel untried under the split was tried first, 6.01 s against the
        // stream's 5.10 s, +0.9 s a call; its one-card estimate 1454 ms was above the stream's 1409)
        const double est[3] = { 1409, 1454, 1454 }, ring_ran[3] = { 5.10, 0, 0 }, est_lp[3] = { 1409, 1454, 1300 };
        if (split_variant_pick(none, ok3, 3, est) != 0)        { printf("FAIL split variant: nothing measured should start on the lowest estimate\n"); g_fail++; }
        if (split_variant_pick(ring_ran, ok3, 3, est) != 0)    { printf("FAIL split variant: an untried variant estimated slower is no trial\n"); g_fail++; }
        if (split_variant_pick(ring_ran, ok3, 3, est_lp) != 2) { printf("FAIL split variant: an untried variant estimated faster is tried\n"); g_fail++; }
        if (split_variant_pick(none, ok3, 3, est_lp) != 2)     { printf("FAIL split variant: the lowest estimate starts\n"); g_fail++; }
        const bool none_ok[3] = { false, false, false };
        if (split_variant_pick(both, none_ok, 3) != -1) { printf("FAIL split variant: nothing allowed is -1\n"); g_fail++; }
    }
    {   // pipeline on the cache path (llama-pipe-fork.h): Qwen3.6 on two cards, every expert on its layer's card, 10240 experts
        auto check = [&](const char * what, bool ok) { if (!ok) { printf("FAIL pipe rule: %s\n", what); g_fail++; } };
        llama_pipe_in p; p.stock_ok = true; p.experts = 10240; p.at_home = 10240; p.cards_short = 0;
        check("every expert at home, room on every card: on", llama_pipe_on(p));
        llama_pipe_in q = p; q.at_home = 10240 - 256;
        check("one layer streamed: off", !llama_pipe_on(q) && llama_pipe_why_off(q).find("256 of 10240") == 0);
        // NemoChonk Nano + MTP: 760 of 14336 experts short behind 1716.6 MiB of draft that leaves for every prompt; the old rule turned the pipeline off
        q = p; q.experts = 14336; q.at_home = 14336 - 760;
        const std::vector<size_t> behind(760, (size_t) (2.25 * 1048576)), more(800, (size_t) (2.25 * 1048576));
        const size_t draft = (size_t) 1717 << 20;
        check("short by what the draft covers, not counted: off", !llama_pipe_on(q));
        q.at_home += llama_pipe_behind_draft(behind, draft);
        check("short by what the draft covers: on", llama_pipe_on(q));
        check("more experts short than the draft gives back: none counted", llama_pipe_behind_draft(more, draft) == 0);
        check("a draft that stays covers nothing", llama_pipe_behind_draft(behind, 0) == 0);
        q = p; q.cards_short = 1;
        check("a card without room for the whole context: off", !llama_pipe_on(q));
        q = p; q.cards_short = -1;
        check("room not known yet: off", !llama_pipe_on(q));
        // a draft context never takes the pipeline: its per-shape schedulers share one pool area, the pipeline's host-stream input copies ran under the
        // previous shape's graph (2-card MTP crash); the old rule took the stock answer for every context
        check("a draft context: off even where the stock rule says on", !llama_pipe_ctx_on(true, true));
        check("the target: the stock answer", llama_pipe_ctx_on(true, false) && !llama_pipe_ctx_on(false, false));
        check("--moe draft-pipe=1: a draft takes the stock answer (research)", llama_pipe_ctx_on(true, true, 1) && !llama_pipe_ctx_on(false, true, 1));
        check("--moe draft-pipe=0: off", !llama_pipe_ctx_on(true, true, 0));
        q = p; q.opt = 0;
        check("--moe pipe-stock=0: off", !llama_pipe_on(q));
        q = p; q.shared_bufs = true;
        check("a draft shares the compute buffers: off (the scheduler may not be replaced)", !llama_pipe_on(q));
        q.opt = 1;
        check("a draft shares the compute buffers: off even with --moe pipe-stock=1", !llama_pipe_on(q));
        q = p; q.opt = 1; q.at_home = 0; q.cards_short = 1;
        check("--moe pipe-stock=1: on whatever the cache holds", llama_pipe_on(q));
        q = p; q.stock_ok = false; q.opt = 1;
        check("one card (stock conditions fail): off, also forced", !llama_pipe_on(q));
        q = p; q.experts = 0; q.at_home = 0;
        check("no cached expert layer: off", !llama_pipe_on(q));
        {   // the room rule at the pass the pipeline runs: Qwen3.6, 262144 cells, CUDA0 pool 22947 MiB, experts 4536, KV 2560, lend of 16384 tokens 46146 MiB (the log)
            const double M = 1048576.0, pool = 22947 * M, held = 4536 * M, kv = 2560 * M, b = 46146.0 * M / 16384.0;
            check("room: the 16384-token ceiling's lend does not fit (the old check turned the pipeline off)", !llama_pipe_pass_fits(pool, held, kv, 0, 0, b, 16384));
            check("room: the stock tuner's 2048-token pass fits", llama_pipe_pass_fits(pool, held, kv, 0, 0, b, 2048));
            check("room: the largest pass is 5376 tokens", llama_pipe_max_pass(pool, held, kv, 0, 0, b) == 5376);
            check("room: no room beside the experts and the KV: pass 0", llama_pipe_max_pass(pool, pool, kv, 0, 0, b) == 0);
        }
        check("pipeline runs, layer parallel can take the call: layer parallel only", llama_pipe_lp_only(true, true));
        check("pipeline runs, layer parallel cannot take the call: the planner picks", !llama_pipe_lp_only(true, false));
        check("no pipeline: the planner picks", !llama_pipe_lp_only(false, true));
        // under the pipeline the cache path takes the stock path's passes: a 6912-token call from the hill climb's start of 2048 runs 4 x 1728, as static did
        check("6912 tokens at the start size 2048: passes of 1728", ppx_equal_pass(6912, 2048, 0) == 1728);
        check("1500 tokens at the start size 2048: one pass", ppx_equal_pass(1500, 2048, 0) == 2048);
    }
    {   // the SSD read benchmarks open one file: a split model's first shard can be metadata only (Qwen3.8 on the 8 GB laptop: 10.9 MB), under the benchmark's 1 GiB,
        // and the readers kept 256 KiB x 32 (0.48 GB/s against 0.82 at 4096 KiB x 8)
        const std::map<std::string, long long> f = {{"d/q-00001-of-00003.gguf", 10946624}, {"d/q-00002-of-00003.gguf", 49835229856LL}, {"d/q-00003-of-00003.gguf", 43836407744LL}, {"d/one.gguf", 5}};
        auto size = [&](const std::string & p) -> long long { auto it = f.find(p); return it == f.end() ? -1 : it->second; };
        check("split model: the largest shard", ppx_bench_file("d/q-00001-of-00003.gguf", size) == "d/q-00002-of-00003.gguf");
        check("split model given a later shard: the largest", ppx_bench_file("d/q-00003-of-00003.gguf", size) == "d/q-00002-of-00003.gguf");
        check("one file: itself", ppx_bench_file("d/one.gguf", size) == "d/one.gguf");
        check("shards not found: the path given", ppx_bench_file("x/m-00001-of-00002.gguf", size) == "x/m-00001-of-00002.gguf");
    }
    {   // the eviction cost: copies into free room evict nothing; past it, the evicted bytes come back at the refetch cost x how often they are needed again
        check("eviction: copies fit the free blocks, no cost", estimate_eviction_cost(100.0, 100.0, 1.0, 2.0) == 0.0);
        check("eviction: every copied byte past the free room comes back", estimate_eviction_cost(100.0, 40.0, 1.0, 2.0) == 120.0);
        check("eviction: half of the evicted are needed again", estimate_eviction_cost(100.0, 0.0, 0.5, 2.0) == 100.0);
        check("eviction: no reuse measured, no cost", estimate_eviction_cost(100.0, 0.0, 0.0, 2.0) == 0.0);
        check("eviction: a reuse above 1 counts as 1", estimate_eviction_cost(10.0, 0.0, 3.0, 1.0) == 10.0);
    }
    {   // the lookup tables' A/B inside decode (kernel_ab): tokens of 10 ms rising with the context, +-1% noise; tables 7% slower a token (the OLMoE iq1_s
        // finding) end on the dots as lost, 7% quicker stay, no difference ends on the dots as undecided (not as lost), no table rows: nothing starts
        auto run = [](double tables, bool rows, int n, int * used) {
            kernel_ab ab; uint32_t r = 2463534242u; int i = 0;
            for (; i < n && (ab.verdict == 0); ++i) {
                if (i % 100 == 0) { ab.resume(); }   // answers of 100 tokens
                const bool d = ab.dots();
                r ^= r << 13; r ^= r >> 17; r ^= r << 5;
                const double t = 10000.0 * (1.0 + 0.0005 * i) * (d ? 1.0 : tables) * (1.0 + 0.01 * ((double) (r % 2001u) / 1000.0 - 1.0));
                ab.feed(t, d || !rows ? 0 : 4096);
            }
            *used = i;
            return ab;
        };
        int n = 0;
        kernel_ab a = run(1.07, true, 400, &n);
        check("kernel A/B: tables 7% slower a token: the dots, as lost, within 20 tokens", a.verdict == -1 && a.dots() && n <= 20);
        a = run(0.93, true, 400, &n);
        check("kernel A/B: tables 7% quicker a token: they stay, within 20 tokens", a.verdict == 1 && !a.dots() && n <= 20);
        a = run(1.0, true, 400, &n);
        check("kernel A/B: no difference: the dots as undecided, not as lost", a.verdict == -2 && a.dots());
        a = run(1.07, false, 400, &n);
        check("kernel A/B: no rows from tables: nothing starts, the pick stays", a.verdict == 0 && !a.dots() && !a.sampling());
        kernel_ab v; v.feed(1.0, 1); v.abort();
        check("kernel A/B: voided samples: the pick's arm until tables run again", !v.dots() && !v.sampling());
    }
    {   // the thread search before the first request (thread_ladder)
        auto check = [](const char * what, bool ok) { if (!ok) { printf("FAIL %s\n", what); g_fail++; } };
        check("thread start: compute-bound on 32 cores: 56 first, then the cores, 48, 64", thread_start_counts(66, 32, 64) == std::vector<int>({ 56, 32, 48, 64 }));
        check("thread start: memory-bound: the computed count and the cores", thread_start_counts(24, 32, 64) == std::vector<int>({ 24, 32 }));
        // GB/s: Threadripper 3975WX 128 and 19.2 by one thread, Ryzen 9 8945HS 50 and 46; the kernels' rates a thread as measured in cache
        check("thread need: two-card box Q8_0 24, Q4_K 29, IQ2_S above the 32 cores", thread_need(128, 19.2, 25.6) == 24 && thread_need(128, 19.2, 17.3) == 29 && thread_need(128, 19.2, 5.3) > 32);
        check("thread need: 8945HS IQ2_S above the 8 cores: 14 first", thread_start_counts(thread_need(50, 46, 6.5), 8, 16)[0] == 14);
        check("thread need: 8945HS Q4_K: 7 of 8 cores", thread_start_counts(thread_need(50, 46, 26), 8, 16) == std::vector<int>({ 7, 8 }));
        check("thread need: no probe: unknown", thread_need(0, 0, 5) == 0);
        check("thread start: 8 cores, 16 threads, nothing known", thread_start_counts(0, 8, 16) == std::vector<int>({ 14, 8, 12, 16 }));
        check("thread start: no SMT, no probe: the cores", thread_start_counts(0, 8, 8) == std::vector<int>({ 8 }));
        check("thread start: one thread has nothing to compare", thread_start_counts(1, 1, 1).size() == 1 && run_start(1, 1, 1, [](int) { return 10.0; }, 0, 0, 0, 1, 0, 1).tokens == 0);
        // the two-card machine OLMoE IQ2_XXS without a card: 32 threads 8.04 ms a token in answers, 48 9.2, 64 10.07 with spikes, 24 9.6; 32 read 10.45 while the
        // 16 threads that 48 had more still spun (KMP_BLOCKTIME 200 ms): 1.3 x
        const auto olmoe = [](int n) { return n >= 64 ? 10.07 : n >= 56 ? 9.6 : n >= 48 ? 9.2 : n >= 32 ? 8.04 : 9.6; };
        int right = 0; double worst = 0.0;
        for (unsigned seed = 1; seed <= 200; ++seed) { const start_run r = run_start(66, 32, 64, olmoe, 0.125, 20.0, 200.0, 1.3, 0.03, seed); right += r.count == 32; worst = std::max(worst, r.ms); }
        check("thread start: OLMoE IQ2_XXS with spinning threads beside: 32 threads in 200 of 200 starts, under 4.5 s", right == 200 && worst < 4500.0);
        const auto smt = [](int n) { return 320.0 / (std::min(n, 32) + 0.25 * std::max(0, n - 32)); };   // compute-bound: 64 threads 8.0 ms, 32 threads 10.0
        int kept = 0;
        for (unsigned seed = 1; seed <= 200; ++seed) { kept += run_start(66, 32, 64, smt, 0.0, 0.0, 200.0, 1.3, 0.03, seed).count == 64; }
        check("thread start: 64 threads 20% quicker than 32 on a quiet machine: every thread in 190 of 200 starts or more", kept >= 190);
        const auto small = [](int n) { return n >= 16 ? 30.0 : n >= 12 ? 27.0 : n >= 8 ? 24.0 : 40.0; };   // 8 cores, 16 threads
        int at8 = 0;
        for (unsigned seed = 1; seed <= 200; ++seed) { at8 += run_start(18, 8, 16, small, 0.125, 20.0, 200.0, 1.3, 0.03, seed).count == 8; }
        check("thread start: 16 threads on 8 cores, 8 threads quickest: 8 in 190 of 200 starts or more", at8 >= 190);
        // Ryzen 9 8945HS, OLMoE IQ2_S without a card: 14 threads 18.2 ms a token in answers, 12 19.8, 16 21.7, 8 20.2; the start did not visit 14 and took 12
        const auto olmoe_w = [](int n) { return n >= 16 ? 21.7 : n >= 14 ? 18.2 : n >= 12 ? 19.8 : n >= 8 ? 20.2 : 38.4; };
        int at14 = 0;
        for (unsigned seed = 1; seed <= 200; ++seed) { at14 += run_start(18, 8, 16, olmoe_w, 0.125, 20.0, 200.0, 1.3, 0.03, seed).count == 14; }
        check("thread start: 14 of 16 threads quickest: 14 in 190 of 200 starts or more", at14 >= 190);
        const start_run slow = run_start(66, 32, 64, [](int n) { return n == 32 ? 1000.0 : 1100.0; }, 0.0, 0.0, 200.0, 1.3, 0.01, 1);
        check("thread start: a token a second: 3 tokens a visit, 29 at most", slow.count == 32 && slow.tokens <= 29);
        thread_ladder cut; cut.start({ 32, 48 });
        check("thread start: no visit finished: the computed start", cut.best() == 32);
    }
    {   // where an answer's token meets the weights in RAM: each way claims its time, the lowest claim runs
        // Qwen3.8 27B on two 6 GB cards: 65 layers of 252 MB, 36 of them on the cards; a layer takes a 3090 330 us, cut over two 190
        dense_way_in m;
        m.n_layer = 65; m.layer_b = 252e6; m.n_fit = 36; m.card_us = { 330, 330 }; m.link_bps = { 26.7e9, 26.7e9 }; m.cut_us = 190; m.cpu_us = 2680;
        const bool all[DENSE_N_WAYS] = { true, true, true };
        const auto near = [](double a, double b) { return fabs(a - b) < 1.0; };
        check("layers in RAM: the CPU's way is its layers on the CPU and the others on the cards", near(estimate_dense_cpu_time_per_token(m), 36 * 330.0 + 29 * 2680.0));
        check("layers in RAM: sent whole, each link carries its half while the cards compute, the first layer is waited for", near(estimate_dense_sent_time_per_token(m), (29 / 2.0 + 1) * 252e6 / 26.7e9 * 1e6));
        check("layers in RAM: cut, two links send half each at the same time", near(estimate_dense_cut_time_per_token(m), 30 * 126e6 / 26.7e9 * 1e6));
        check("layers in RAM: eight channels of memory beat two links: the CPU computes them", dense_way_pick(m, all).pick == DENSE_CPU);
        dense_way_in pc = m;   // two channels of DDR4, about 40 GB/s
        pc.cpu_us = 6300;
        check("layers in RAM: on a PC with two memory channels both cards together win", dense_way_pick(pc, all).pick == DENSE_CUT);
        const bool no_cut[DENSE_N_WAYS] = { true, true, false };
        pc.cpu_us = 12000;
        check("layers in RAM: no cut for the model and a slow CPU: sent whole", dense_way_pick(pc, no_cut).pick == DENSE_SENT);
        pc.link_bps = { 3.2e9, 3.2e9 };
        check("layers in RAM: behind slow links the CPU keeps them", dense_way_pick(pc, all).pick == DENSE_CPU);
        dense_way_in one = m;
        one.card_us = { 330 }; one.link_bps = { 26.7e9 }; one.cpu_us = 12000;
        check("layers in RAM: one card has nothing to cut, but takes them whole", std::isinf(estimate_dense_cut_time_per_token(one)) && dense_way_pick(one, all).pick == DENSE_SENT);
        dense_way_in kv = m;
        kv.kv_layer_b = 126e6;   // the KV of 29 layers takes the room of 14.5 layers
        check("layers in RAM: their KV on the cards costs layers there, only for the ways that need it", dense_fit_with_kv(kv) == 21 && near(estimate_dense_cpu_time_per_token(kv), estimate_dense_cpu_time_per_token(m)) &&
              estimate_dense_cut_time_per_token(kv) > estimate_dense_cut_time_per_token(m));
        dense_way_in not_measured = m;
        not_measured.link_bps = { 0, 26.7e9 }; not_measured.cut_us = 0;
        check("layers in RAM: a speed nobody measured is no claim", std::isinf(estimate_dense_sent_time_per_token(not_measured)) && std::isinf(estimate_dense_cut_time_per_token(not_measured)) &&
              dense_way_pick(not_measured, all).pick == DENSE_CPU);
        dense_way_in close = m;
        close.cpu_us = (estimate_dense_cut_time_per_token(m) * 1.01 - 36 * 330.0) / 29;
        check("layers in RAM: claims nearer than 3 % are equal: the CPU's way stays", dense_way_pick(close, all).pick == DENSE_CPU);
        // the claims against the clock, RTX 3090 cards given 8 GB and 12-29: ms a token of the answer
        const auto off = [](double us, double ms) { return fabs(us / 1e3 / ms - 1.0); };
        dense_way_in q1;   // Qwen3.8 27B, one card at 100 W
        q1.n_layer = 65; q1.layer_b = 240 * 1048576.0; q1.n_fit = 27; q1.card_us = { 1062 }; q1.link_bps = { 26.5e9 }; q1.cpu_us = 2913;
        check("layers in RAM: one 8 GB card, sent whole: 375 ms measured", off(estimate_dense_sent_time_per_token(q1), 375) < 0.05);
        check("layers in RAM: one 8 GB card: the CPU computes them (117 ms against 375)", dense_way_pick(q1, all).pick == DENSE_CPU);
        dense_way_in q2 = q1;   // the same on two cards
        q2.n_fit = 58; q2.card_us = { 320, 719 }; q2.link_bps = { 26.5e9, 26.5e9 }; q2.cut_us = 445;
        check("layers in RAM: two 8 GB cards: sent 43.8 ms, cut 38.2, CPU 45.5 measured: the cut wins", off(estimate_dense_sent_time_per_token(q2), 43.8) < 0.05 &&
              off(estimate_dense_cut_time_per_token(q2), 38.2) < 0.05 && off(estimate_dense_cpu_time_per_token(q2), 45.5) < 0.15 && dense_way_pick(q2, all).pick == DENSE_CUT);
    }
    printf(g_fail ? "%d failed\n" : "estimators: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
