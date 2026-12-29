// Unit tests of the layer-major prompt plan (src/llama-layermajor-fork.h, fork/docs/layer-major-prompt.md): the layer groups and token chunks of a prompt call and
// its time against today's passes (the formulas of src/llama-passplan-fork.h). CPU only, no model:
//   groups   lm_groups                 : consecutive layers of one card; kept in the ring for all chunks when they fit, else streamed by every chunk
//   time     estimate_layermajor_time  : the call's time with k chunks, its parts (drives, link, compute, graphs)
//   pick     lm_pick                   : the chunk count with the least time (the fewest chunks within 1%)
//   passes   lm_passes_time            : today's equal passes from the same inputs (ppx_stream_us, ppx_stream_pass_us)
//   replay   lm_views, lm_view_apply   : a memory context's view of each chunk from its first apply, given back to the later groups without applying it again
//   order    lm_fixed_groups, lm_run_order : the (group, pass) steps of a call and the hidden-state rows each reads and writes
// Numbers: Kimi K3.1 IQ1_S on the two-card machine (2 x 24 GiB, one drive; server logs), OLMoE-1B-7B Q4_K_M (its tensors) on the restricted machine of the first engine row.
// build: cmake --build <dir> --target test-layermajor-fork;  or alone: clang++ -std=c++17 -O1 tests/test-layermajor-fork.cpp -o /tmp/t && /tmp/t
#include "../src/llama-layermajor-fork.h"
#include "../src/llama-lmdense-fork.h"

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <string>

static int g_fail = 0;
static std::string fmt(const char * f, ...) __attribute__((format(printf, 1, 2)));
static std::string fmt(const char * f, ...) {
    char b[512]; va_list a; va_start(a, f); vsnprintf(b, sizeof b, f, a); va_end(a); return b;
}
static void check(const char * what, bool ok, const std::string & why = "") {
    printf("  %-96s %s%s%s\n", what, ok ? "OK" : "FAILED", why.empty() ? "" : "  ", why.c_str());
    g_fail += ok ? 0 : 1;
}

static const double MiB = 1048576.0, GiB = 1073741824.0;

// Kimi K3.1: 93 layers, layer 0 dense, 1-46 on CUDA0, 47-92 on CUDA1 (46 expert layers a card), 896 experts a layer, 16 picks a token. The expert slices add up to
// 507.9 GiB, 217.9 of them in the RAM pool, so 290 GiB a pass come from the drive (pool line; the 6.15 MiB of the log is the block of the common size class).
// The hidden state a group reads: the residual stream and the residual checkpoints banked every 12 layers (attn_res.block_size), 7168 floats each; layer 0 reads
// the token embeddings (no carry). Pools of 1056 blocks a card; free_b from the cap measured at 12558 cells with 6 entries a layer: 4160 tokens at 1.1248 MiB a token
// (the 10240-cell lend line 1.1115, 7.0764 at the context's end) beside one entry of 150 experts and two blocks (6.15 MiB each). Compute per token as the planner
// had it: measured 5814 us (581.4 a further entry), calculated 1651 us (165.1). One graph's host cost and the RAM the stream may keep its reads in are inputs the
// first rows measure (here 20 ms, 7.5 GiB: the pool's probation blocks).
static lm_in k31(uint32_t n, double tok_us, double ssd_gbs = 5.4) {
    lm_in in;
    in.n = n; in.cap = 16384; in.max_entries = 8;   // the stream's chunk counts go up to 8 (cs_cand)
    for (int l = 0; l < 93; ++l) {
        lm_layer x;
        x.card = l <= 46 ? 0 : 1;
        if (l > 0) {
            x.S = 507.9 * GiB / 92.0;
            x.M = (507.9 - 217.9) * GiB / 92.0;
            x.state_b = (1.0 + (double) ((l + 11) / 12)) * 7168.0 * 4.0;
        }
        in.layers.push_back(x);
    }
    const double entry = 150.0 * 6.15 * MiB + 2.0 * 6.15 * MiB;
    lm_card c0, c1;
    c0.lend_b = 1.1248 * MiB; c0.free_b = 4160.0 * c0.lend_b + entry; c0.link_gbs = 26.5;
    c1.lend_b = 1.0597 * MiB; c1.free_b = c0.free_b;                  c1.link_gbs = 26.6;
    in.cards = { c0, c1 };
    in.ssd_gbs = ssd_gbs; in.tok_us = tok_us; in.entry_us_tok = 0.1 * tok_us; in.graph_us = 20e3; in.hold_b = 7.5 * GiB;
    return in;
}

// OLMoE-1B-7B-0924 Q4_K_M: 16 layers, 64 experts of 8 picks; a layer's experts 249 MiB (down in Q6_K: layers 0 1 4 7 10 13 14 15) or 216 MiB, 3.633 GiB in all;
// 2048 floats of residual stream. The machine of the first engine row: one card with 1.2 GiB of pool beside the graph's 0.3 MiB a token, a 1 GiB RAM pool (the
// drive has the rest), 26.6 GB/s link, 5.4 GB/s drive, 60 us a token, 2 ms a graph. Mechanism only: no speed conclusion from OLMoE's dimensions.
static lm_in olmoe(uint32_t n, double ram_gib = 1.0, double free_gib = 1.2) {
    lm_in in;
    in.n = n; in.cap = 2048; in.max_entries = 8;
    const bool q6[16] = { 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1 };
    const double all = 3.633 * GiB, ram = std::min(all, ram_gib * GiB);
    for (int l = 0; l < 16; ++l) {
        lm_layer x;
        x.S = (q6[l] ? 249.0 : 216.0) * MiB;
        x.M = x.S * (1.0 - ram / all);
        x.state_b = l > 0 ? 2048.0 * 4.0 : 0.0;
        in.layers.push_back(x);
    }
    lm_card c;
    c.free_b = free_gib * GiB; c.lend_b = 0.3 * MiB; c.link_gbs = 26.6;
    in.cards = { c };
    in.ssd_gbs = 5.4; in.tok_us = 60.0; in.entry_us_tok = 6.0; in.graph_us = 2e3; in.hold_b = 1.0 * GiB;
    return in;
}

static int count_kind(const std::vector<lm_group> & gs, int kind) { int n = 0; for (const auto & g : gs) { n += g.kind == kind; } return n; }

static void test_groups() {
    printf("Testing the layer groups:\n");
    std::vector<lm_group> gs;
    {   // K3.1 at the 4186-token chunks of a 12558 prompt: a layer (5.52 GiB) is larger than a card's whole pool beside any graph, so every chunk streams it again
        const lm_in in = k31(12558, 5814.0);
        const bool ok = lm_groups(in, 4186, gs);
        bool cards_ok = true, cover = !gs.empty() && gs.front().a == 0 && gs.back().b == 93;
        for (size_t i = 0; i < gs.size(); ++i) {
            for (uint32_t l = gs[i].a; l < gs[i].b; ++l) { cards_ok = cards_ok && in.layers[l].card == gs[i].card; }
            if (i > 0) { cover = cover && gs[i].a == gs[i - 1].b; }
        }
        check("K3.1, 4186-token chunks: 92 groups of one expert layer, the dense layer 0 inside the first", ok && gs.size() == 92 && gs[0].a == 0 && gs[0].b == 2,
              fmt("%zu groups, first [%u, %u)", gs.size(), gs.empty() ? 0 : gs[0].a, gs.empty() ? 0 : gs[0].b));
        check("K3.1: every group streamed by every chunk (a layer > the pool), none read again (2 x 3.15 GiB in a 7.5 GiB hold)",
              count_kind(gs, LM_STREAMED) == 92 && [&] { for (const auto & g : gs) { if (g.reread) { return false; } } return true; }());
        check("K3.1: the groups cover the layers in order and never span the cards (46 | 47)", cover && cards_ok);
        check("K3.1: a streamed layer goes through the ring in entries: 7 on CUDA0 (906 MiB beside 4186 tokens), 5 on CUDA1",
              gs.size() == 92 && gs[1].entries == 7 && gs[50].entries == 5, fmt("%d %d", gs.size() > 1 ? gs[1].entries : -1, gs.size() > 50 ? gs[50].entries : -1));
        lm_in h = in;
        h.hold_b = 6.0 * GiB;
        lm_groups(h, 4186, gs);
        check("K3.1 with a 6 GiB hold: a layer's drive bytes and the next one's read ahead do not fit, every chunk reads them again",
              gs.size() == 92 && [&] { for (const auto & g : gs) { if (!g.reread) { return false; } } return true; }());
        check("K3.1: the most tokens beside a layer in 8 entries is the 8-chunk cap measured (4352), from the 6-chunk one (4160): 4352 run, 4400 do not",
              lm_groups(in, 4352, gs) && !lm_groups(in, 4400, gs));
    }
    {   // OLMoE: the ring beside the graph holds layers; with room for the next group beside it, the uploads of one group overlap the compute of the one before
        const lm_in in = olmoe(8192);
        lm_groups(in, 2048, gs);   // 1228.8 - 614.4 = 614.4 MiB: one layer and the next one's uploads (2 x 249), not two layers (2 x 498)
        check("OLMoE, 2048-token chunks: 16 groups of one layer, each kept on the card with the next one's beside it",
              gs.size() == 16 && count_kind(gs, LM_HELD2) == 16, fmt("%zu groups, %d HELD2", gs.size(), count_kind(gs, LM_HELD2)));
        lm_groups(in, 512, gs);    // 1075 MiB: two layers and the next two (2 x (249 + 249) = 996)
        check("OLMoE, 512-token chunks: 8 groups of two layers", gs.size() == 8 && count_kind(gs, LM_HELD2) == 8 && gs[0].b == 2 && gs[7].a == 14,
              fmt("%zu groups", gs.size()));
        const lm_in tight = olmoe(8192, 1.0, 0.9);   // 921.6 - 614.4 = 307 MiB: one layer fits (249), not with the next one beside it
        lm_groups(tight, 2048, gs);
        check("OLMoE, 0.9 GiB pool (307 MiB ring): every layer kept alone, the next group's uploads wait for its last chunk",
              gs.size() == 16 && count_kind(gs, LM_HELD) == 16, fmt("%zu groups, %d HELD", gs.size(), count_kind(gs, LM_HELD)));
        const lm_in pair = olmoe(8192, 1.0, (470.0 + 614.4) / 1024.0);   // a 470 MiB ring: 249 + 249 do not fit it, 249 + 216 do
        lm_groups(pair, 2048, gs);
        check("OLMoE, 470 MiB ring: a kept group takes the next layer while both fit the ring once (layers 1 and 2: 249 + 216)",
              gs.size() > 1 && gs[0].b == 1 && gs[1].a == 1 && gs[1].b == 3 && gs[1].kind == LM_HELD, fmt("[%u, %u) kind %d", gs.size() > 1 ? gs[1].a : 0, gs.size() > 1 ? gs[1].b : 0, gs.size() > 1 ? gs[1].kind : -1));
        const lm_in tiny = olmoe(8192, 1.0, 0.8);    // 819.2 - 614.4 = 205 MiB: no layer fits, every chunk streams them (two entries each)
        lm_groups(tiny, 2048, gs);
        check("OLMoE, 0.8 GiB pool: no layer fits beside 2048 tokens: streamed in two entries, groups grow while twice their drive bytes fit the 1 GiB hold",
              count_kind(gs, LM_STREAMED) == (int) gs.size() && !gs.empty() && gs[0].entries == 2 && gs.size() == 6,
              fmt("%zu groups, entries %d", gs.size(), gs.empty() ? 0 : gs[0].entries));
        lm_in none = in;
        for (auto & l : none.layers) { l.S = l.M = 0.0; }
        lm_groups(none, 2048, gs);
        check("OLMoE, every expert on the card already: nothing to stream, one group", gs.size() == 1 && gs[0].a == 0 && gs[0].b == 16);
    }
}

static void test_time() {
    printf("Testing the call's time:\n");
    {
        const lm_in in = k31(12558, 5814.0);
        lm_plan p;
        const double t = estimate_layermajor_time(in, 3, &p);
        const double ssd_once = 290.0 * GiB / 5.4e3;   // us
        double S = 0.0, carry = 0.0;
        for (uint32_t l = 1; l < 93; ++l) { S += in.layers[l].S / (in.layers[l].card == 0 ? 26.5e3 : 26.6e3); }
        for (const auto & g : p.groups) { carry += 12558.0 * in.layers[g.a].state_b / (in.cards[g.card].link_gbs * 1e3); }
        check("K3.1, 3 chunks: the drives give the 290 GiB once (57.7 s, a pass's worth)", t > 0.0 && std::fabs(p.ssd_us - ssd_once) < 1.0,
              fmt("%.1f s", p.ssd_us / 1e6));
        check("K3.1, 3 chunks: the link carries every expert once per chunk and each group's hidden state in",
              std::fabs(p.link_us - (3.0 * S + carry)) < 1.0, fmt("%.1f s (experts %.1f, hidden state %.1f)", p.link_us / 1e6, 3.0 * S / 1e6, carry / 1e6));
        check("K3.1, 3 chunks: 276 graphs", std::fabs(p.fixed_us - 276.0 * 20e3) < 1.0 && p.k == 3 && p.chunk == 4186, fmt("%.1f s", p.fixed_us / 1e6));
        check("a chunk past the cap or the pools cannot run", estimate_layermajor_time(in, 2) < 0.0 && estimate_layermajor_time(in, 0) < 0.0);
        lm_in r = in;
        r.hold_b = 6.0 * GiB;
        lm_plan pr;
        estimate_layermajor_time(r, 3, &pr);
        check("K3.1 with a 6 GiB hold: the drives read every layer again in every chunk (no gain from the drives)", std::fabs(pr.ssd_us - 3.0 * ssd_once) < 3.0);
    }
    {   // OLMoE kept on the card: every expert crosses the link once, its drive bytes once
        const lm_in in = olmoe(8192);
        lm_plan p;
        estimate_layermajor_time(in, 4, &p);
        double S = 0.0, M = 0.0;
        for (const auto & l : in.layers) { S += l.S; M += l.M; }
        check("OLMoE, 4 chunks kept on the card: the experts cross the link once and the drives once",
              std::fabs(p.link_us - (S / 26.6e3 + 15.0 * 8192.0 * 8192.0 / 26.6e3)) < 1.0 && std::fabs(p.ssd_us - M / 5.4e3) < 1.0,
              fmt("link %.0f ms, drives %.0f ms", p.link_us / 1e3, p.ssd_us / 1e3));
        const lm_in tight = olmoe(8192, 1.0, 0.9);
        lm_plan pt;
        estimate_layermajor_time(tight, 4, &pt);
        check("OLMoE alone in the ring: a group's uploads add to its compute (they wait for the group before)", pt.us > p.us, fmt("%.0f against %.0f ms", pt.us / 1e3, p.us / 1e3));
    }
}

static void test_pick() {
    printf("Testing layer-major against today's passes:\n");
    {   // K3.1 13k: today 3 equal passes of 4186 (8 chunks a layer, 7 further entries, cap 4352), each reading the 290 GiB again (46-70 s a pass)
        for (const double tok : { 5814.0, 1651.0 }) {
            const lm_in in = k31(12558, tok);
            const double passes = lm_passes_time(in, 4352, 7);
            const lm_plan p = lm_pick(in, 32);
            const double want = tok > 2000.0 ? 0.60 : 0.45;
            check(fmt("K3.1 12558 tokens, compute %.0f us a token: one stream beats 3 passes (under %.0f%% of their time)", tok, 100.0 * want).c_str(),
                  p.us > 0.0 && p.us < want * passes,
                  fmt("%u chunks of %u: %.1f s (drives %.1f, link %.1f, compute %.1f, graphs %.1f) against %.1f s", p.k, p.chunk, p.us / 1e6, p.ssd_us / 1e6, p.link_us / 1e6,
                      p.comp_us / 1e6, p.fixed_us / 1e6, passes / 1e6));
        }
        const lm_in slow = [] { lm_in in = k31(12558, 5814.0); in.graph_us = 100e3; return in; }();
        const lm_plan ps = lm_pick(slow, 32);
        check("K3.1: still one stream at 100 ms a graph", ps.us > 0.0 && ps.us < 0.75 * lm_passes_time(slow, 4352, 7), fmt("%.1f s", ps.us / 1e6));
        const lm_in two = k31(12558, 5814.0, 10.8);
        const double p2 = lm_passes_time(two, 4352, 7);
        const lm_plan l2 = lm_pick(two, 32);
        check("K3.1 on two drives: the passes get faster, the stream still wins (compute and link bound it)", l2.us > 0.0 && l2.us < p2,
              fmt("%.1f s against %.1f s", l2.us / 1e6, p2 / 1e6));
        const lm_in one = k31(1000, 5814.0);
        const double p1 = lm_passes_time(one, 4352, 7);
        const lm_plan l1 = lm_pick(one, 32);
        check("K3.1 1000 tokens, one pass: layer-major only adds graphs and hidden-state copies", l1.us >= p1, fmt("%.1f s against %.1f s", l1.us / 1e6, p1 / 1e6));
    }
    {
        const lm_in in = olmoe(8192);
        const double passes = lm_passes_time(in, 2048, 0);
        const lm_plan p = lm_pick(in, 32);
        check("OLMoE 8192 tokens, 2.6 of 3.6 GiB from the drive: 4 chunks kept on the card, under half the 4 passes",
              p.k == 4 && count_kind(p.groups, LM_HELD2) == 16 && p.us < 0.5 * passes, fmt("%u chunks: %.0f ms against %.0f ms", p.k, p.us / 1e3, passes / 1e3));
        lm_in none = in;
        for (auto & l : none.layers) { l.S = l.M = 0.0; }
        const lm_plan pn = lm_pick(none, 32);
        check("OLMoE, every expert on the card: the passes (nothing to stream)", pn.us >= lm_passes_time(none, 2048, 0));
        const lm_in ram = olmoe(8192, 4.0);
        const lm_plan pr = lm_pick(ram, 32);
        const double prs = lm_passes_time(ram, 2048, 0);
        check("OLMoE, every expert in RAM: nothing from the drives, the experts over the link once (4 passes: 4 x 147 ms); the compute and graphs decide",
              pr.us > 0.0 && pr.ssd_us == 0.0 && std::fabs(pr.link_us - (3.633 * GiB / 26.6e3 + 15.0 * 8192.0 * 8192.0 / 26.6e3)) < 1e3,
              fmt("%.0f ms against %.0f ms (%s)", pr.us / 1e3, prs / 1e3, pr.us < prs ? "layer-major" : "passes"));
    }
}

// Two cards whose links upload side by side (an expert split: each card its own layers): the passes' upload is the slower card's, not the sum of both
// (the two-card machine 2x3090 Qwen3.8 14k at 8 GB / 24 GB, rel_lm8: estimated 4.79 ms a token for the passes, measured 2.48; the default took layer-major at 4.4)
static void test_passes_two_cards() {
    printf("Testing the passes' upload on two cards:\n");
    auto mk = [](int ncard) {
        lm_in in; in.n = 15543; in.ssd_gbs = 0.0; in.tok_us = 0.0;
        for (int c = 0; c < ncard; ++c) { lm_card k; k.link_gbs = 26.0; in.cards.push_back(k); }
        for (int l = 0; l < 48; ++l) { lm_layer x; x.card = ncard == 1 ? 0 : (l < 24 ? 0 : 1); x.S = 1.15e9; x.M = 0.0; in.layers.push_back(x); }
        return in;
    };
    const double one = lm_passes_time(mk(1), 8192, 0), two = lm_passes_time(mk(2), 8192, 0);
    // the default's pick with the estimates (DECISION lines, ms a token x tokens): the 8 GB laptop Qwen3.8 13782 tokens 5 passes est layer 1.92 / passes 5.67 -> layer;
    // the two-card machine 15543 tokens 2 passes, the passes now estimated under the layer walk -> passes; no estimates -> the bytes decide as before
    check("default: 8 GB laptop Qwen3.8 (layer estimated 3x faster) takes layer-major", lm_default_take(37.6e9, 0.6e9, 5, 1.92 * 13782e3, 5.67 * 13782e3));
    {   // the 8 GB laptop Qwen3.8 run 1 (3 passes, M 35.8 GB drive-only, R 15 GB in the RAM pool, hold 1.38 GB; measured passes 7.4 against layer 3.3 ms a token): M alone
        // estimated the passes at 2.06 ms, under the layer walk's 2.16, and only a 1.3 margin took the walk. With the RAM residents the passes' reads evict (read
        // again every later pass) the estimate itself goes over it.
        lm_in w; w.n = 13782; w.ssd_gbs = 3.7; w.hold_b = 1.38e9; w.tok_us = 400.0;
        w.cards.push_back(lm_card{ 7e9, 1e9, 1e5, 12.8 });
        for (int l = 0; l < 48; ++l) { lm_layer x; x.card = 0; x.M = 35.8e9 / 48; x.S = (35.8e9 + 15e9) / 48; w.layers.push_back(x); }
        const double later = lm_passes_later_b(35.8e9, 15e9, 1.38e9), tp = lm_passes_time(w, 4608, 0), ms = tp / 1e3 / 13782.0;
        check("later passes read M + the RAM residents they evict", std::fabs(later - 50.8e9) < 1e6, fmt("%.2f GB", later / 1e9));
        check("8 GB laptop Qwen3.8 run 1: the passes estimated over the layer walk's 2.16 ms a token", ms > 2.162, fmt("%.2f ms a token", ms));
        check("8 GB laptop Qwen3.8 run 1: takes layer-major (no margin)", lm_default_take(35.8e9, 1.38e9, 3, 2.162 * 13782e3, tp));
        check("no churn when the RAM pool keeps the drive bytes, or one pass", lm_passes_drive_b(1e9, 5e9, 2e9, 13782, 4608) == 1e9 && lm_passes_drive_b(5e9, 5e9, 0, 4000, 4608) == 5e9);
        const double f1 = lm_churn_feed(1.0, 35.8e9 + 2 * 25.4e9, 35.8e9, 50.8e9, 3);
        check("churn feed: half the modelled re-reads -> halfway to 0.5; small or one-pass calls teach nothing", std::fabs(f1 - 0.75) < 1e-9 && lm_churn_feed(0.8, 9e9, 1e9, 0.5e9, 3) == 0.8 && lm_churn_feed(0.8, 90e9, 9e9, 9e9, 1) == 0.8);
    }
    // the two-card machine Ergo 10752 tokens 2 passes (M 0.46 GB, hold 0): layer 4.80 against passes 3.77 ms a token estimated, measured 44-59 against 60-72 i/s: the passes
    check("default: two-card box Ergo, passes estimated faster (1.27x, under the old 1.3 margin) keep the passes", !lm_default_take(0.46e9, 0.0, 2, 4.80 * 10752e3, 3.77 * 10752e3));
    check("default: passes estimated faster keep the passes", !lm_default_take(35.5e9, 1.35e9, 2, 3.54 * 15543e3, 2.4 * 15543e3));
    check("default: no estimates, the bytes decide", lm_default_take(35.5e9, 1.35e9, 2) && !lm_default_take(1e9, 2e9, 2) && !lm_default_take(35.5e9, 1e9, 1));
    check("two cards with equal links: half the upload time of one", one > 0.0 && std::fabs(two - 0.5 * one) < 0.02 * one, fmt("one %.1f s, two %.1f s", one / 1e6, two / 1e6));
}

// The KV context's apply() as the engine wires it (llama-kv-cache.cpp): the cells of a ubatch are marked in use, and the cells its graph reads are the cells in use
// padded to 256 (llama_kv_cache::get_n_kv). A 3-chunk call of 600 tokens, chunks of 200.
static void test_replay() {
    printf("Testing the memory's replay of a chunk:\n");
    uint32_t used = 0;   // cells in use (one sequence, from cell 0)
    int n_apply = 0;
    auto apply_chunk = [&](uint32_t c) {   // apply_ubatch + get_n_kv for chunk c
        n_apply++;
        used = std::max(used, 200 * (c + 1));
        return std::pair<uint32_t, uint32_t>((used + 255) / 256 * 256, 0);
    };
    lm_views<std::pair<uint32_t, uint32_t>> vs;
    uint32_t n_kv[3] = {};
    for (uint32_t c = 0; c < 3; ++c) { n_kv[c] = lm_view_apply(vs, c, [&] { return apply_chunk(c); }).first; }   // the first group: as passes
    check("the first group applies every chunk once, each reads the cells in use then (256, 512, 768)",
          n_apply == 3 && n_kv[0] == 256 && n_kv[1] == 512 && n_kv[2] == 768, fmt("%d applies, %u %u %u", n_apply, n_kv[0], n_kv[1], n_kv[2]));
    bool same = true;
    for (uint32_t c = 0; c < 3; ++c) { same = same && lm_view_apply(vs, c, [&] { return apply_chunk(c); }).first == n_kv[c]; }   // a later group
    check("a later group gets each chunk's own view back, chunk 0 reads 256 cells, not the 768 in use by now; nothing applied again", same && n_apply == 3);
    check("a chunk never applied has no view (its replay is refused)", vs.at(3) == nullptr && vs.at(2) != nullptr);
    check("views go in only for the next ubatch (applies come in order)", !vs.put(5, { 1, 1 }) && !vs.put(1, { 1, 1 }) && vs.at(1)->first == 512 && vs.put(3, { 1024, 0 }));

    // DeepSeek V4.1, 2996 tokens in chunks of 999: a replay of chunk 0 shows the window at position 998, the call wrote rows up to position 2995
    check("rows written by position count from the furthest position, not the window a replay put back (ratio 2: 1498, ratio 1: 2996)",
          lm_pos_rows(998, 2995, 2) == 1498 && lm_pos_rows(998, 2995, 1) == 2996, fmt("%zu %zu", lm_pos_rows(998, 2995, 2), lm_pos_rows(998, 2995, 1)));
    check("rows written by position: outside a replay both parts agree (as the window alone); no position, no rows",
          lm_pos_rows(2995, 2995, 2) == 1498 && lm_pos_rows(0, 0, 2) == 0 && lm_pos_rows(1, -1, 2) == 1 && lm_pos_rows(-1, -1, 1) == 0);

    // the class, not the instance (bug-log, stale-number): over a whole layer-major walk (each group replays chunks 0..c with the window put back
    // to chunk c's end) the rows in use never drop below what any chunk already wrote, for any chunk size, ratio and group order; a count that drops lets the
    // pad zero / zone move cut rows a later layer still reads
    {
        bool mono = true;
        for (int32_t chunk : { 1, 7, 256, 999 }) for (uint32_t ratio : { 1u, 2u, 4u, 128u }) for (int nch : { 1, 3, 9 }) {
            int32_t written = -1; size_t most = 0;
            for (int g = 0; g < 3; ++g) for (int c = 0; c < nch; ++c) {   // group g replays every chunk; group 0 writes them
                const int32_t end = (c + 1) * chunk - 1;
                if (g == 0) { written = std::max(written, end); }
                const size_t r = lm_pos_rows(end, written, ratio);
                mono = mono && r >= most && r == (size_t) (written + 1) / ratio;
                most = std::max(most, r);
            }
        }
        check("rows in use never drop over a walk's replays (any chunk, ratio, group): the pad zero only ever sees the furthest written row", mono);
    }
}

// What makes an order the passes' math in another order ("" when it holds): every layer takes every pass once and its passes in token order (its KV and recurrent
// state), a step's rows are its pass's, a step reads the residual stream of its rows exactly where the step before it on those rows left it (the group before, at
// this group's first layer), it writes them unless it ends at the last layer, and only steps through the last layer make logits.
static std::string order_broken(const std::vector<lm_step> & st, uint32_t n_layer, const std::vector<uint32_t> & passes) {
    std::vector<uint32_t> next(n_layer, 0), t0;      // per layer the pass it takes next; per pass its first token in the call
    std::vector<uint32_t> at(passes.size(), 0);      // per pass the layer its stored residual stream stands at (0: nothing stored)
    for (uint32_t t = 0, c = 0; c < passes.size(); t += passes[c++]) { t0.push_back(t); }
    for (size_t i = 0; i < st.size(); ++i) {
        const lm_step & s = st[i];
        if (s.c >= passes.size() || s.a >= s.b || s.b > n_layer) { return fmt("step %zu: pass %u, layers [%u, %u)", i, s.c, s.a, s.b); }
        if (s.t0 != t0[s.c] || s.n != passes[s.c]) { return fmt("step %zu: rows [%u, +%u), the pass has [%u, +%u)", i, s.t0, s.n, t0[s.c], passes[s.c]); }
        if (s.state_in != (s.a > 0) || (s.state_in && at[s.c] != s.a)) { return fmt("step %zu: layer %u reads the state of pass %u at layer %u", i, s.a, s.c, at[s.c]); }
        if (s.state_out != (s.b < n_layer)) { return fmt("step %zu: ends at layer %u, state out %d", i, s.b, (int) s.state_out); }
        if (s.n_out > 0 && s.b != n_layer) { return fmt("step %zu: logits after layer %u", i, s.b - 1); }
        for (uint32_t l = s.a; l < s.b; ++l) {
            if (next[l] != s.c) { return fmt("step %zu: layer %u takes pass %u, its next is %u", i, l, s.c, next[l]); }
            next[l]++;
        }
        at[s.c] = s.state_out ? s.b : 0;
    }
    for (uint32_t l = 0; l < n_layer; ++l) { if (next[l] != passes.size()) { return fmt("layer %u took %u of %zu passes", l, next[l], passes.size()); } }
    return "";
}

static void test_order() {
    printf("Testing the run order of a call:\n");
    const std::vector<uint32_t> p13 = { 4224, 4224, 4110 }, o13 = { 0, 0, 1 };   // a 12558-token prompt in 3 passes, the logits of its last token
    {
        const auto st = lm_run_order(lm_fixed_groups(16, 1), { 4224 }, { 1 });
        check("one pass: one step through every layer, its logits, no hidden state (today's order)",
              st.size() == 1 && st[0].a == 0 && st[0].b == 16 && !st[0].state_in && !st[0].state_out && !st[0].replay && st[0].n_out == 1);
    }
    for (const uint32_t size : { 16u, 100u }) {
        const auto st = lm_run_order(lm_fixed_groups(16, size), p13, o13);
        bool today = st.size() == 3;
        for (size_t c = 0; today && c < 3; ++c) { today = st[c].c == c && st[c].a == 0 && st[c].b == 16 && !st[c].state_in && !st[c].state_out && !st[c].replay && st[c].n_out == o13[c]; }
        check(fmt("groups of %u of 16 layers: one group, today's order (pass by pass through every layer, no replay)", size).c_str(), today && order_broken(st, 16, p13).empty());
    }
    {   // the checker itself names what breaks
        const std::vector<uint32_t> p = { 100, 100 }, o = { 0, 1 };
        const auto st = lm_run_order(lm_fixed_groups(4, 2), p, o);   // (0, 0) (0, 1) (1, 0) (1, 1)
        auto pass_swap = st;  std::swap(pass_swap[0], pass_swap[1]);
        auto read_early = st; std::rotate(read_early.begin(), read_early.begin() + 2, read_early.end());   // (1, 0) (1, 1) (0, 0) (0, 1)
        auto head_early = st; head_early[0].n_out = 1;
        auto missing = st;    missing.pop_back();
        check("the checker names each broken order: a layer's passes swapped, a state read before it is written, logits before the last layer, a pass left out",
              st.size() == 4 && order_broken(st, 4, p).empty() && !order_broken(pass_swap, 4, p).empty() && !order_broken(read_early, 4, p).empty() &&
              !order_broken(head_early, 4, p).empty() && !order_broken(missing, 4, p).empty());
    }
    {   // OLMoE, 16 layers one by one, an 8192-token prompt in 4 passes
        const std::vector<uint32_t> p = { 2048, 2048, 2048, 2048 }, o = { 0, 0, 0, 1 };
        const auto st = lm_run_order(lm_fixed_groups(16, 1), p, o);
        int n_replay = 0, n_in = 0, n_out = 0, logits = 0;
        bool gmajor = st.size() == 64;
        for (size_t i = 0; i < st.size(); ++i) {
            const lm_step & s = st[i];
            gmajor = gmajor && s.g == i / 4 && s.c == i % 4 && s.a == s.g && s.b == s.g + 1 && s.t0 == 2048 * s.c;
            n_replay += s.replay; n_in += s.state_in; n_out += s.state_out; logits += (int) s.n_out;
            if (s.replay && !(s.g > 0 && s.c == 0)) { gmajor = false; }
        }
        const std::string why = order_broken(st, 16, p);
        check("OLMoE, 4 passes, groups of one layer: 64 steps, every pass of a layer before the next layer, rows [2048 c, +2048)", gmajor && why.empty(), why);
        check("the memory goes back to pass 0 at every group after the first (15 replays); 60 steps read the state, 60 write it",
              n_replay == 15 && n_in == 60 && n_out == 60, fmt("%d replays, %d in, %d out", n_replay, n_in, n_out));
        check("the last group makes the logits of the one token that has them, in its last pass only", logits == 1 && st.back().n_out == 1 && st.back().g == 15 && st.back().c == 3);
    }
    {
        const auto gs = lm_fixed_groups(16, 5);
        check("groups of 5 of 16 layers: [0, 5) [5, 10) [10, 15) [15, 16)", gs.size() == 4 && gs[1].a == 5 && gs[2].b == 15 && gs[3].a == 15 && gs[3].b == 16);
        const std::vector<uint32_t> p = { 300, 300, 100 }, o = { 2, 0, 3 };   // outputs in several passes (a batch, not a prompt)
        const auto st = lm_run_order(gs, p, o);
        uint32_t early = 0, last = 0;
        for (const auto & s : st) { (s.g + 1 == gs.size() ? last : early) += s.n_out; }
        check("outputs in several passes: only the last group's steps make logits, each pass its own (2 + 0 + 3), none before",
              early == 0 && last == 5 && st.size() == 12 && order_broken(st, 16, p).empty());
    }
    {   // Kimi K3.1: layers 0-46 on CUDA0, 47-92 on CUDA1
        std::vector<int> card(93);
        for (int l = 0; l < 93; ++l) { card[(size_t) l] = l <= 46 ? 0 : 1; }
        const auto g50 = lm_fixed_groups(93, 50, card);
        check("K3.1, groups of 50: cut at the cards' edge, [0, 47) on CUDA0 and [47, 93) on CUDA1",
              g50.size() == 2 && g50[0].b == 47 && g50[0].card == 0 && g50[1].a == 47 && g50[1].card == 1);
        const auto g10 = lm_fixed_groups(93, 10, card);
        bool one_card = g10.size() == 10;
        for (const auto & g : g10) { for (uint32_t l = g.a; l < g.b; ++l) { one_card = one_card && card[l] == g.card; } }
        check("K3.1, groups of 10: 5 a card ([40, 47) and [87, 93) shorter), none spans the cards", one_card && g10[4].a == 40 && g10[4].b == 47 && g10[9].a == 87,
              fmt("%zu groups", g10.size()));
        const auto st = lm_run_order(g10, p13, o13);
        check("K3.1 13k, 3 passes, groups of 10: 30 steps in order", st.size() == 30 && order_broken(st, 93, p13).empty(), order_broken(st, 93, p13));
    }
    {   // the cost model's groups (lm_groups) drive the same order
        const lm_in in = olmoe(8192, 1.0, 0.8);
        std::vector<lm_group> gs;
        lm_groups(in, 2048, gs);
        const std::vector<uint32_t> p = { 2048, 2048, 2048, 2048 }, o = { 0, 0, 0, 1 };
        const auto st = lm_run_order(gs, p, o);
        check("the groups of lm_groups (OLMoE 0.8 GiB pool: 6 streamed groups) give a valid order", gs.size() == 6 && st.size() == 24 && order_broken(st, 16, p).empty());
    }
    {
        int bad = 0;
        size_t n_cases = 0;
        for (uint32_t L = 1; L <= 12; ++L) {
            for (uint32_t size = 1; size <= L + 1; ++size) {
                for (uint32_t P = 1; P <= 4; ++P) {
                    std::vector<uint32_t> p, o(P, 0);
                    for (uint32_t c = 0; c < P; ++c) { p.push_back(64 + 32 * ((c * 7 + L) % 5)); }
                    o[P - 1] = 1;
                    const auto gs = lm_fixed_groups(L, size);
                    const auto st = lm_run_order(gs, p, o);
                    const size_t want = P == 1 ? 1 : gs.size() * P;
                    bad += st.size() != want || !order_broken(st, L, p).empty();
                    n_cases++;
                }
            }
        }
        check(fmt("every layer count 1-12, group size 1 to layers + 1, 1-4 passes (%zu calls): the order holds, one step per group and pass", n_cases).c_str(), bad == 0,
              fmt("%d broken", bad));
    }
    {
        lm_group hole; hole.a = 0; hole.b = 4;
        lm_group far; far.a = 5; far.b = 8;
        check("refused (empty): group size 0, no layers, a card list of another length",
              lm_fixed_groups(16, 0).empty() && lm_fixed_groups(0, 1).empty() && lm_fixed_groups(16, 1, std::vector<int>(15, 0)).empty());
        const auto gs = lm_fixed_groups(16, 4);
        check("refused (empty): no pass, a pass of 0 tokens, more outputs than tokens, not one output count per pass, groups with a hole",
              lm_run_order(gs, {}, {}).empty() && lm_run_order(gs, { 100, 0 }, { 0, 0 }).empty() && lm_run_order(gs, { 100, 2 }, { 0, 3 }).empty() &&
              lm_run_order(gs, { 100, 100 }, { 1 }).empty() && lm_run_order({ hole, far }, { 100, 100 }, { 0, 1 }).empty() && lm_run_order({}, { 100 }, { 1 }).empty());
    }
}

static void test_chunk_max() {
    printf("Testing the largest chunk beside a held layer and the next one's uploads:\n");
    {   // OLMoE, 1.2 GiB pool, 0.3 MiB a token: (1228.8 - 2 x 249) / 0.3 = 2436 tokens
        lm_in in = olmoe(8192);
        in.cap = 0;
        const uint32_t c = lm_chunk_max(in);
        check("OLMoE 1.2 GiB, no cap: 2435-2436 tokens", c >= 2435 && c <= 2436, fmt("%u", c));
        std::vector<lm_group> gs;
        check("OLMoE: at that chunk every layer is HELD2, one past it the first is not", lm_groups(in, c, gs) && count_kind(gs, LM_HELD2) == (int) gs.size() &&
              lm_groups(in, c + 1, gs) && gs[0].kind != LM_HELD2);
    }
    {   // 0.9 GiB pool: (921.6 - 498) / 0.3 = 1412; capped by the 1024 cap
        lm_in in = olmoe(8192, 1.0, 0.9);
        check("OLMoE 0.9 GiB: 1411-1412 tokens", lm_chunk_max(in) >= 1411 && lm_chunk_max(in) <= 1412, fmt("%u", lm_chunk_max(in)));
        in.cap = 1024;
        check("OLMoE 0.9 GiB, cap 1024: 1024", lm_chunk_max(in) == 1024);
    }
    {   // K3.1: a layer (5.52 GiB) is larger than half the pool: no chunk holds it
        check("K3.1: 0 (a layer and the next do not fit at any chunk)", lm_chunk_max(k31(12558, 5814.0)) == 0);
        check("K3.1, one layer alone: 0 too (5.52 GiB > the pool)", lm_chunk_max(k31(12558, 5814.0), 1) == 0);
    }
    {   // OLMoE 0.9 GiB, one layer alone: (921.6 - 249) / 0.3 = 2242, and at that chunk every layer is HELD
        lm_in in = olmoe(8192, 1.0, 0.9);
        in.cap = 0;
        const uint32_t c = lm_chunk_max(in, 1);
        std::vector<lm_group> gs;
        check("OLMoE 0.9 GiB, one layer alone: 2241-2242 tokens, every layer held", c >= 2241 && c <= 2242 && lm_groups(in, c, gs) && count_kind(gs, LM_STREAMED) == 0,
              fmt("%u", c));
    }
}

// The FFN half of a layer held on its card, on Kimi K3.1 IQ1_S's pools on the two-card machine (k31lm, lmk31a): 896 experts a layer; CUDA0 7.55 MiB x 109 then
// 6.15 MiB x 968 (933 in front of the 35-block tail area); CUDA1 6.85 x 115, 7.55 x 168, then 6.15 x 756 (721 in front of the tail area); 7.55 grid of 868 on
// CUDA0. KV zone at 12464 cells: 13056 B a cell on CUDA0. The FFN half (lm_ffn_super): 1.1 x 4 x 2 x 2 x 7168 B a token of state rows, 1.1 x 4 x (16 x
// (3 x 3072 + 7168) + (3 x 3072 + 7168) + 3 x 2 x 7168) B a token of the experts' rows.
static void test_hold() {
    printf("Testing the FFN half of a layer held on its card (lm_hold_lend_end, lm_hold_super):\n");
    const double B6 = 6.15 * MiB, B7 = 7.55 * MiB, zone = 12464.0 * 13056.0;
    const double e0 = lm_hold_lend_end(109 * B7, B6, 933, 896, 2, zone);
    check("CUDA0 6.15 class: the lend may end 823 + 35 x 6.15 - 155 = 883 MiB in", std::fabs(e0 / MiB - 883.0) < 1.0, fmt("%.1f MiB", e0 / MiB));
    check("CUDA1 6.15 class (721 blocks in front of the tail area): no hold", lm_hold_lend_end(115 * 6.85 * MiB + 168 * B7, B6, 721, 896, 2, zone) <= 0.0);
    check("CUDA0 7.55 class (grid of 868): no hold", lm_hold_lend_end(0.0, B7, 868, 896, 2, zone) <= 0.0);
    check("exactly E + slack blocks: the lend ends at the class's start less the zone", lm_hold_lend_end(1000.0, 10.0, 12, 10, 2, 100.0) == 900.0);
    const double b_tok = 1.1 * 4 * 2 * 2 * 7168, b_sub = 1.1 * 4 * (16 * (3 * 3072 + 7168) + (3 * 3072 + 7168) + 3 * 2 * 7168);
    const double room = e0 - 64 * MiB;   // the half's scratch (llama_moe_cache_lm_hold_room_fork)
    const uint32_t S = lm_hold_super(12460, room, b_tok, b_sub, 256);
    check("K3.1 12460 tokens held on CUDA0: 23 equal super-chunks of 542 (557 the most the room holds)", S == 542 && (12460 + S - 1) / S == 23, fmt("%u", S));
    check("a call the room holds whole: one super-chunk (k = 1)", lm_hold_super(500, room, b_tok, b_sub, 256) == 500);
    check("a call shorter than s_min the room holds: one super-chunk", lm_hold_super(100, 160 * (b_tok + b_sub), b_tok, b_sub, 256) == 100);
    check("room for fewer than 256 tokens: not held", lm_hold_super(12460, 255 * (b_tok + b_sub), b_tok, b_sub, 256) == 0);
    check("no room: not held", lm_hold_super(12460, -1.0, b_tok, b_sub, 256) == 0 && lm_hold_super(0, room, b_tok, b_sub, 256) == 0);
    check("k = 1 at 12460 tokens would need the state rows alone (1.5 GiB) past the room", 12460 * b_tok > room, fmt("%.0f vs %.0f MiB", 12460 * b_tok / MiB, room / MiB));
}

// Compute in the dense weight buffer (lm_dense_*), on Kimi K3.1 IQ1_S's weight buffers on the two-card machine (header-only GGUF read): layer 0 631 MiB, the
// 24 MLA layers (il % 4 == 3) 266 MiB, the 68 KDA layers 365 MiB; CUDA0 holds layers 0-46 (15.94 GiB), CUDA1 the head first (output 919 MiB, created before
// the layers) then 47-92. Each layer runs two groups (attention half, FFN half) over the same weights, the head runs last. A 1 MiB cell model checks the rules
// against what the graphs really do: a group's graphs make its whole window stale, an upload makes its range valid, the end's restore makes all valid.
static void test_dense() {
    printf("Testing the dense region of a card (lm_dense_plan, lm_dense_fetch_plan):\n");
    const size_t M = 1 << 20, A = 256;
    // Kimi K3.1 on the two-card machine: CUDA0 layers 0-46 (layer 0 631 MiB, MLA layers il % 4 == 3 266 MiB, KDA 365 MiB), CUDA1 47-92 and the head (919 MiB, created first)
    auto card = [&](int l0, int l1, size_t head) {
        std::vector<lm_dense_t> ts;
        if (head) { ts.push_back({ -1, head - 7, 0 }); ts.push_back({ -1, 7, 0 }); }   // output and output_norm, before the layers as the loader makes them
        for (int il = l0; il <= l1; ++il) {
            const size_t b = (il == 0 ? 631 : il % 4 == 3 ? 266 : 365) * M;
            ts.push_back({ il, b / 2 + 3, 0 });   // two tensors a layer, odd sizes: the alignment shows
            ts.push_back({ il, b - b / 2 - 3, 0 });
        }
        return ts;
    };
    for (int k = 0; k < 2; ++k) {
        auto ts = k == 0 ? card(0, 46, 0) : card(47, 92, 919 * M);
        lm_dense_plan_t p;
        const bool ok = lm_dense_plan(ts, A, p);
        size_t sum = 0;
        for (const auto & t : ts) { sum += t.size; }
        bool runs = true, glob = true, aligned = true;
        size_t prev_hi = 0;
        for (size_t il = 0; il < p.layer.size(); ++il) {
            if (p.layer[il].empty()) { continue; }
            runs = runs && p.layer[il].lo >= prev_hi;
            prev_hi = p.layer[il].hi;
        }
        for (const auto & t : ts) {
            aligned = aligned && t.off % A == 0;
            if (t.il >= 0) { runs = runs && lm_dense_holds(p.layer[(size_t) t.il], { t.off, t.off + t.size }); }
            else           { glob = glob && t.off >= p.glob_lo && t.off + t.size <= p.R; }
        }
        const size_t big = k == 0 ? 631 * M : 365 * M;
        check(k == 0 ? "CUDA0: a plan, layers ascending in one run each, aligned" : "CUDA1: a plan, layers ascending in one run each, aligned", ok && runs && aligned,
              fmt("R %.0f MiB of %.0f", p.R / (double) M, sum / (double) M));
        check(k == 0 ? "CUDA0: slot = the largest layer (layer 0), two of them under the top" : "CUDA1: slot = the largest layer (365 MiB), the head at the top",
              p.slot >= big && p.slot <= big + 2 * A && p.slots_lo + 2 * p.slot <= p.glob_lo && glob && (k == 0 ? p.glob_lo == p.R : p.R - p.glob_lo >= 919 * M),
              fmt("slot %.0f MiB, slots from %.0f, top %.0f of %.0f MiB", p.slot / (double) M, p.slots_lo / (double) M, p.glob_lo / (double) M, p.R / (double) M));
        check(k == 0 ? "CUDA0: streaming room = R less the slots, ~14.6 GiB" : "CUDA1: streaming room = R less the slots and the head, ~13.4 GiB",
              p.slots_lo > (k == 0 ? 14 : 13) * 1024 * M, fmt("%.2f GiB", p.slots_lo / (1024.0 * M)));
        // the walk over the call: each layer uploaded once, il and il + 1 readable at il, nothing else; the slot addresses stay in the slots
        int held[2] = { -1, -1 }, up[2], n_up = 0;
        bool once = true, readable = true, inside = true;
        std::vector<int> times(p.layer.size(), 0);
        for (int il = 0; il <= 92; ++il) {
            const int n = lm_dense_fetch_plan(p, il, held, up);
            for (int i = 0; i < n; ++i) { times[(size_t) up[i]]++; n_up++; }
            if (lm_dense_has(p, il)) {
                readable = readable && lm_dense_readable(p, held, il) && (!lm_dense_has(p, il + 1) || lm_dense_readable(p, held, il + 1));
                if (lm_dense_has(p, il + 1)) { readable = readable && !(lm_dense_has(p, il - 1) && lm_dense_readable(p, held, il - 1)); }   // il + 1 took the slot of il - 1
                for (const auto & t : ts) {
                    if (t.il != il) { continue; }
                    const size_t a = lm_dense_slot_at(p, il, t.off);
                    inside = inside && a >= p.slots_lo && a + t.size <= p.slots_lo + 2 * p.slot && a + t.size <= p.glob_lo;
                }
            }
        }
        for (size_t il = 0; il < times.size(); ++il) { once = once && times[il] == (p.layer[il].empty() ? 0 : 1); }
        check(k == 0 ? "CUDA0 walk: every layer uploaded once, il and il + 1 readable, il - 1 not" : "CUDA1 walk: the same, the first layer fetched at the other card's last",
              once && readable && inside, fmt("%d uploads", n_up));
        check("the top (no layer) is always readable", lm_dense_readable(p, held, -1));
    }
    {   // a card with one layer's worth: no streaming (the two slots do not fit)
        std::vector<lm_dense_t> ts = { { 0, 100 * M, 0 }, { -1, 10 * M, 0 } };
        lm_dense_plan_t p;
        check("one layer: no plan (two slots need two layers' worth)", !lm_dense_plan(ts, A, p), fmt("R %zu", p.R));
        std::vector<lm_dense_t> none = { { -1, 10 * M, 0 } };
        check("no layer's tensor: no plan", !lm_dense_plan(none, A, p));
    }
}

// the default's pick against measured runs: the arm it picks must be the faster one (prompt i/s, off = passes, on = layer by layer). Inputs from the runs' own
// "layer-major default:" lines; a run that fits RAM has no drive-only bytes.
static void test_default_take() {
    printf("default pick (lm_default_take) against measured runs\n");
    const double GB = 1e9;
    struct row { const char * what; double drive, hold; uint32_t passes; double off, on; };
    const row rows[] = {
        // constrained: the 8 GB laptop 4060 8 GB + 31 GiB RAM, Qwen3.8 UD-IQ4_XS 14k (off lm_rpadmit_w10, on lm_def2_w10)
        { "8 GB laptop 8 GB card, 31 GiB RAM, Qwen3.8 14k",            42.14 * GB, 1.35 * GB, 8, 135.0, 317.0 },
        // constrained sim: the two-card machine one card at sim-vram=6963, sim-ram=25190 (sim_shared2 off, slots default)
        { "two-card box sim 6.8 GiB card + 24.6 GiB RAM, Qwen3.8 14k",  44.38 * GB, 2.70 * GB, 6,  87.0, 230.0 },
        // unconstrained: the two-card machine 256 GiB RAM, the experts all in RAM (lm_port3 tp16 off vs forced on)
        { "two-card box sim 8 GB cards, 256 GiB RAM, Qwen3.8 14k",       0.0,       60.0 * GB, 2, 393.0, 289.0 },
        // unconstrained: MiMo fits RAM on the two-card machine (lm_port2 off vs on: equal, passes keep it)
        { "two-card box 256 GiB RAM, MiMo 14k",                          0.0,       60.0 * GB, 2, 206.0, 206.0 },
    };
    for (const auto & r : rows) {
        const bool take = lm_default_take(r.drive, r.hold, r.passes);
        const bool ok = take ? r.on > r.off : r.off >= r.on;
        check(fmt("%s: picks %s", r.what, take ? "layer by layer" : "passes").c_str(), ok, fmt("off %.0f, on %.0f i/s", r.off, r.on));
    }
    check("one pass: passes", !lm_default_take(42.14 * GB, 1.35 * GB, 1));
    check("drive-only bytes the RAM pool can keep: passes", !lm_default_take(1.0 * GB, 1.35 * GB, 8));
}

static void test_next_pick() {
    lm_next_in in;
    in.split_ok = true;
    check("next: no layer walked yet: layer-major", lm_next_pick(in) == LM_NEXT_LM);
    in.done.push_back({ 100.0, 1.0, false });
    check("next: split not measured yet: probe it", lm_next_pick(in) == LM_NEXT_SPLIT);
    in.done.push_back({ 70.0, 1.0, true });
    check("next: split measured faster (70 vs 100): split", lm_next_pick(in) == LM_NEXT_SPLIT);
    lm_next_in in2 = in; in2.done[1].us = 130.0;
    check("next: split measured slower (130 vs 100): layer-major", lm_next_pick(in2) == LM_NEXT_LM);
    lm_next_in in3 = in; in3.split_ok = false;
    check("next: no split possible: layer-major", lm_next_pick(in3) == LM_NEXT_LM);
    // weights: a dense-lead layer (w 0.25) at 40 us is a rate of 160, worse than 100 per unit
    lm_next_in in4; in4.split_ok = true; in4.done = { { 100.0, 1.0, false }, { 40.0, 0.25, true } };
    check("next: rates per unit of work (split 160/unit vs 100): layer-major", lm_next_pick(in4) == LM_NEXT_LM);
    // probe: every 8th layer the losing kind again
    lm_next_in in5; in5.split_ok = true;
    for (int i = 0; i < 7; ++i) { in5.done.push_back({ 100.0, 1.0, false }); }
    in5.done.push_back({ 70.0, 1.0, true });
    check("next: 8 layers walked, split wins: the 8th boundary probes layer-major", lm_next_pick(in5) == LM_NEXT_LM);
    // passes for the rest: walk measured 2x its estimate; passes estimated 300 for 10 units -> 600 corrected vs walk 100/unit x 10 = 1000: passes
    lm_next_in in6; in6.done = { { 200.0, 1.0, false }, { 200.0, 1.0, false } };
    in6.est_lm_done = 200.0; in6.w_rest = 10.0; in6.est_pass_rest = 300.0;
    check("next: passes estimate (corrected) below the walk's rest: passes", lm_next_pick(in6) == LM_NEXT_PASSES);
    in6.est_pass_rest = 1200.0;
    check("next: passes estimate (corrected 2400) above the walk's rest (2000): keep walking", lm_next_pick(in6) == LM_NEXT_LM);
}

static void test_passes_min() {
    // the 8 GB laptop Inkling 12k (rel_q4zm_w10): 6400 tokens, VRAM cap 4736, a 4736-token host buffer of 849 MiB, 304 MiB free beside the margin, an 8 GiB
    // pool that lends: 2 passes. The build cut to 1696 tokens (no loan) = 4 passes: waste
    pass_room r; r.n_tokens = 6400; r.ub_max = 4736; r.granule = 32;
    r.host_fixed = 50e6; r.host_per_tok = (849.0 * 1048576 - 50e6) / 4736; r.ram_room = 304.0 * 1048576; r.pool_lend = 8.0 * 1073741824;
    check("passes_min: 8 GB laptop Inkling, the pool lends: 2 passes", passes_min(r) == 2);
    pass_room r0 = r; r0.pool_lend = 0.0;
    check("passes_min: no loan: the RAM cuts the pass (4 or more)", passes_min(r0) >= 4);
    // VRAM: a graph of 0.2 MiB a token beside 1 GiB of room caps the pass at ~4.9k (the RAM is no limit)
    pass_room v; v.n_tokens = 12000; v.granule = 256; v.vram_room = 1.0 * 1073741824; v.vram_fixed = 64e6; v.vram_per_tok = 0.2 * 1048576;
    check("passes_min: VRAM caps the pass: 3 passes for 12000 tokens", passes_min(v) == 3);
    v.vram_room = 4.0 * 1073741824;
    check("passes_min: more VRAM: one pass", passes_min(v) == 1);
    pass_room l = v; l.vram_room = 0.5 * 1073741824;
    check("passes_min: layer-major chunks by the same rule (0.5 GiB: 6 chunks of ~2.1k)", passes_min(l) == 6);
    pass_room z; z.n_tokens = 100; z.granule = 256;
    check("passes_min: a call under one granule: one pass", passes_min(z) == 1);
}

static void test_split_in() {
    printf("split: the walk priced at each card's share of a layer under an expert split\n");
    const lm_in in = k31(12558, 5814.0);
    check("K3.1 plain: one layer alone does not fit (5.52 GiB > the pool)", lm_chunk_max(in, 1) == 0);
    const lm_in s = lm_in_split(in, 2);
    const uint32_t c = lm_chunk_max(s, 1);
    check("K3.1 split over 2 cards: half a layer fits", c > 0, fmt("%u", c));
    const uint32_t ch = c > 0 ? std::min(c, in.cap > 0 ? in.cap : c) : 1;
    const double t = estimate_layermajor_time(s, (in.n + ch - 1) / ch);
    check("K3.1 split: the walk can run (time > 0)", t > 0.0, fmt("%.1f s", t / 1e6));
    const double tp = estimate_layermajor_time(in, (in.n + ch - 1) / ch);   // plain: every layer streamed again by every chunk
    check("K3.1 split: faster than the plain walk at the same chunks (held, not streamed)", t > 0.0 && (tp <= 0.0 || t < tp), fmt("%.1f vs %.1f s", t / 1e6, tp / 1e6));
    double M0 = 0.0, M1 = 0.0, S0 = 0.0, S1 = 0.0;
    for (const auto & x : in.layers) { M0 += x.M; S0 += x.S; }
    for (const auto & x : s.layers) { M1 += x.M; S1 += x.S; }
    check("split: drive bytes whole, upload bytes halved", M1 == M0 && std::fabs(S1 - S0 / 2.0) < 1.0);
    check("split of 1: the inputs as they are", lm_in_split(in, 1).cards.size() == in.cards.size());
    check("split needed: K3.1 over 2 cards (a layer does not stay on a card, half of it does)", lm_split_needed(in, 2));
    check("split not needed: K3.1 on one card", !lm_split_needed(in, 1));
    check("split not needed: OLMoE (a layer fits one card)", !lm_split_needed(olmoe(4096), 2));
}

static void test_missing_link_not_free() {   // bughotspots.md: a card with no measured link rate was priced as a free upload
    lm_in in = k31(12558, 5814.0, 0.0);   // no drive rate either: the passes then hinge on the links alone
    const double both = lm_passes_time(in, 4352, 7);
    in.cards[1].link_gbs = 0.0;           // card 1's rate missing
    const double miss = lm_passes_time(in, 4352, 7);
    check("a missing link rate is not a free upload: priced at the other card's (slowest measured) rate", miss >= 0.99 * both, fmt("%.1f s against %.1f s", miss / 1e6, both / 1e6));
}

int main() {
    test_missing_link_not_free();
    test_split_in();
    {   // a tie keeps the passes (Qwen4 32k 12-05: 0.565 = 0.565 took the walk, 1186 vs 2084 i/s)
        if (lm_default_take(8.6e9, 0.7e9, 3, 20.2e6, 20.2e6)) { printf("FAIL default: a tie keeps the passes\n"); return 1; }
        if (!lm_default_take(8.6e9, 0.7e9, 3, 19.0e6, 20.2e6)) { printf("FAIL default: a faster walk is taken\n"); return 1; }
    }
    test_groups();
    test_time();
    test_pick();
    test_passes_two_cards();
    test_default_take();
    test_chunk_max();
    test_hold();
    test_dense();
    test_replay();
    test_order();
    test_next_pick();
    test_passes_min();
    if (g_fail > 0) {
        printf("%d tests failed\n", g_fail);
        return 1;
    }
    printf("All tests passed\n");
    return 0;
}
