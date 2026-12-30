// Unit tests of the decisions around the expert cache that can break and have no GPU in them (header-only, the engine's own code: src/llama-poolalloc-fork.h and
// src/llama-passplan-fork.h):
//   hot cache      poolx_pick_slot  : which block an expert takes (free first, else the coldest evictable; never a lent, zone, busy or streaming block)
//   prefetch       ppx_stage_slots  : staging slots behind the graph (at least 2 or none, inside the lendable bytes, at most the configured number)
//   dense weights  dense_ring       : the buffer for weights sent ahead (length, places, order: ggml/src/ggml-dense-ring-fork.h)
//   prompt passes  ppx_equal_pass   : equal passes, never a nearly empty last pass
//   dense split    ppx_ds_edge      : the token ranges of the cards (both non-empty, each at least the minimum when the pass allows)
//   stream chunks  ppx_pick_chunks  : the chunk count of a staging=0 stream call (ring reserve against passes against entries; a pass costs its link upload or
//                                     its SSD reads, ppx_stream_pass_us)
//   pass size      ppx_pass_pick    : a prompt call's pass from the equation's blocks (fixed part a pass, attention kinds, the largest pass that fits)
//   checkpoint cut ppx_cut_last     : the last pass of a request cut off as its own call (fewest passes, the cut on a 256-cell pad, the last pass never longer
//                                     than the equal ones when the passes before it can take the pad)
//
// build: cmake --build <dir> --target test-pass-fork;  run: ctest -R test-pass-fork   or   test-pass-fork [iterations] [seed]
#undef NDEBUG
#include <cassert>
#include <chrono>
#include "../src/llama-passplan-fork.h"
#include "../src/llama-predlist-fork.h"
#include "../src/llama-kvpad-fork.h"
#include "../src/llama-poolalloc-fork.h"
#include "../src/llama-kvzone-fork.h"
#include "../ggml/src/ggml-sched-fork.h"
#include "../ggml/src/ggml-dense-ring-fork.h"

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

static int  n_failed = 0;
static long g_iters  = 20000;
static unsigned long g_seed = 1;

static std::string fmt(const char * f, ...) __attribute__((format(printf, 1, 2)));
static std::string fmt(const char * f, ...) {
    char b[512]; va_list a; va_start(a, f); vsnprintf(b, sizeof b, f, a); va_end(a); return b;
}
static void report(const char * what, bool ok, const std::string & why = "") {
    printf("  %-62s %s%s%s\n", what, ok ? "OK" : "FAILED", why.empty() ? "" : "  ", why.c_str());
    if (!ok) { n_failed++; }
}

// ---- hot cache ----------------------------------------------------------------------------------------------------------------------------------
struct hps { std::vector<int32_t> owner, free; };
struct hot_state { hps ps; std::vector<char> busy; std::vector<int32_t> expert; std::vector<double> rank; };   // per block (the owner's layer is in ps.owner)

static void test_hot_cache() {
    printf("Testing the hot cache victim choice:\n");
    std::mt19937_64 rng(g_seed);
    long bad = 0, n_free = 0, n_victim = 0, n_none = 0; std::string first;
    auto fail = [&](const std::string & s) { if (bad++ == 0) { first = s; } };
    for (long it = 0; it < g_iters; ++it) {
        const int N = 1 + (int) (rng() % 40), NL = 1 + (int) (rng() % 4);
        hot_state h; h.ps.owner.resize(N); h.busy.resize(N); h.expert.resize(N); h.rank.resize(N);
        const bool with_free = rng() % 4 == 0;
        for (int b = 0; b < N; ++b) {
            const int r = (int) (rng() % 10);
            h.ps.owner[b] = r == 0 ? -2 : r == 1 ? -3 : r == 2 && with_free ? -1 : (int32_t) (rng() % NL);
            if (h.ps.owner[b] == -1) { h.ps.free.push_back(b); }
            h.busy[b]   = rng() % 6 == 0;
            h.expert[b] = rng() % 8 == 0 ? -1 : (int32_t) (rng() % 64);
            h.rank[b]   = rng() % 5 == 0 ? -1.0 : (double) (rng() % 1000);   // < 0: may not be evicted
        }
        const int32_t n_active = (int32_t) (rng() % (N + 1));
        double best = 0;
        const poolx_pick p = poolx_pick_slot(h.ps, n_active,
                [&](int32_t, int32_t b) { return h.busy[b] != 0; }, [&](int32_t, int32_t b) { return h.expert[b]; },
                [&](int32_t, int32_t e) { double r = -1; for (int b = 0; b < N; ++b) { if (h.expert[b] == e) { r = h.rank[b]; break; } } return r; }, best);
        // the oracle: what may be handed out
        if (!h.ps.free.empty()) {
            n_free++;
            const int32_t hi = *std::max_element(h.ps.free.begin(), h.ps.free.end());
            if (p.slot != hi || best != 0) { fail(fmt("free blocks exist: expected the highest (%d), got %d", hi, p.slot)); }
            continue;
        }
        if (p.slot >= 0) {
            n_victim++;
            if (p.slot >= n_active) { fail(fmt("block %d is past the active blocks %d", p.slot, n_active)); }
            const int32_t o = h.ps.owner[p.slot];
            if (o == -2 || o == -3) { fail(fmt("handed out block %d with owner %d (lent / under the zone)", p.slot, o)); }
            if (o >= 0 && h.busy[p.slot]) { fail(fmt("handed out a busy block %d", p.slot)); }
            if (o >= 0 && best != 0 && h.expert[p.slot] >= 0) {
                double rv = -1; for (int c = 0; c < N; ++c) { if (h.expert[c] == h.expert[p.slot]) { rv = h.rank[c]; break; } }
                if (rv < 0) { fail(fmt("evicted block %d whose rank %.0f says it may not be evicted", p.slot, rv)); }
                // nothing evictable before it has a lower (>= 0) rank; ranks here are looked up by expert id, so recompute the same way
                for (int b = 0; b < n_active; ++b) {
                    const int32_t ob = h.ps.owner[b];
                    if (ob < 0 || h.busy[b] || h.expert[b] < 0) { continue; }
                    double r = -1; for (int c = 0; c < N; ++c) { if (h.expert[c] == h.expert[b]) { r = h.rank[c]; break; } }
                    if (r >= 0 && r < best) { fail(fmt("block %d has rank %.0f, below the victim's %.0f", b, r, best)); }
                }
            }
        } else {
            n_none++;
            for (int b = 0; b < n_active; ++b) {
                const int32_t o = h.ps.owner[b];
                if (o == -1) { fail("a free block was there but none was handed out"); }
                if (o >= 0 && !h.busy[b] && h.expert[b] < 0) { fail("an empty owned block was there but none was handed out"); }
            }
        }
    }
    report("free block first (the highest); else the coldest evictable; never lent / zone / busy", bad == 0, first);
    report("the run met all three cases (free, victim, nothing evictable)", n_free > 100 && n_victim > 100 && n_none > 10, fmt("%ld free, %ld victim, %ld none", n_free, n_victim, n_none));
    // fixed cases
    hot_state h; h.ps.owner = { -2, -3, 0, 1 }; h.busy = { 0, 0, 1, 0 }; h.expert = { 5, 5, 6, 7 }; h.rank = { 1, 1, 1, 9 };
    double best = 0;
    const poolx_pick p = poolx_pick_slot(h.ps, 4, [&](int32_t, int32_t b) { return h.busy[b] != 0; }, [&](int32_t, int32_t b) { return h.expert[b]; },
            [&](int32_t, int32_t e) { return e == 7 ? 9.0 : 1.0; }, best);
    report("lent, zone and busy blocks skipped: the only candidate is block 3", p.slot == 3 && p.owner == 1 && best == 9.0);
    {   // regression: a free-list entry whose block was lent or taken by the zone since is never picked (the highest entry used to win without a look at the owner)
        hot_state st; st.ps.owner = { -1, -3, -2, 0 }; st.ps.free = { 0, 1, 2 }; st.busy = { 0, 0, 0, 0 }; st.expert = { -1, -1, -1, 4 }; st.rank = { 0, 0, 0, 5 };
        double b3 = 0;
        const poolx_pick q = poolx_pick_slot(st.ps, 4, [&](int32_t, int32_t) { return false; }, [&](int32_t, int32_t b) { return st.expert[b]; }, [&](int32_t, int32_t) { return 5.0; }, b3);
        report("stale free entries (blocks lent or under the zone) are skipped: the free block 0 is picked", q.slot == 0 && b3 == 0);
        hot_state su; su.ps.owner = { -3, -2 }; su.ps.free = { 0, 1 }; su.busy = { 0, 0 }; su.expert = { -1, -1 }; su.rank = { 0, 0 };
        const poolx_pick q2 = poolx_pick_slot(su.ps, 2, [&](int32_t, int32_t) { return false; }, [&](int32_t, int32_t b) { return su.expert[b]; }, [&](int32_t, int32_t) { return 5.0; }, b3);
        report("only stale free entries: no pick", q2.slot < 0);
    }
    {   // regression: an empty block found after a candidate: the candidate's owner must not stay in the answer, a caller evicts by owner and slot (an adoption took expert -1 of that owner)
        hot_state se; se.ps.owner = { 0, 1 }; se.busy = { 0, 0 }; se.expert = { 4, -1 }; se.rank = { 5, 0 };
        double b4 = 0;
        const poolx_pick q = poolx_pick_slot(se.ps, 2, [&](int32_t, int32_t) { return false; }, [&](int32_t, int32_t b) { return se.expert[b]; }, [&](int32_t, int32_t) { return 5.0; }, b4);
        report("an owned empty block after a candidate: picked, with no owner", q.slot == 1 && q.owner == -1 && b4 == 0);
        hot_state sf; sf.ps.owner = { 0, -1 }; sf.busy = { 0, 0 }; sf.expert = { 4, -1 }; sf.rank = { 5, 0 };
        const poolx_pick q3 = poolx_pick_slot(sf.ps, 2, [&](int32_t, int32_t) { return false; }, [&](int32_t, int32_t b) { return sf.expert[b]; }, [&](int32_t, int32_t) { return 5.0; }, b4);
        report("a free block after a candidate, not on the free list: picked, with no owner", q3.slot == 1 && q3.owner == -1);
    }
    report("no pick when every block is lent, zone or busy",
            [&]() { hot_state g; g.ps.owner = { -2, -3, 0 }; g.busy = { 0, 0, 1 }; g.expert = { 1, 1, 1 }; double b2 = 0;
                    return poolx_pick_slot(g.ps, 3, [&](int32_t, int32_t b) { return g.busy[b] != 0; }, [&](int32_t, int32_t) { return 1; }, [&](int32_t, int32_t) { return 1.0; }, b2).slot == -1; }());
}

// ---- prefetch staging ---------------------------------------------------------------------------------------------------------------------------
// the picks of a step from one scan (poolx_pick_order) against a scan a pick (poolx_pick_slot), while picked blocks are taken as the cache step takes them
static void test_hot_order() {
    printf("Testing the hot cache's picks of a step from one scan:\n");
    std::mt19937_64 rng(g_seed + 17);
    long bad = 0, n_pick = 0, n_take = 0, n_rescan = 0; std::string first;
    for (long it = 0; it < g_iters; ++it) {
        const int N = 1 + (int) (rng() % 60), NL = 1 + (int) (rng() % 4);
        hot_state h; h.ps.owner.resize(N); h.busy.resize(N); h.expert.resize(N); h.rank.resize(N);
        const bool with_free = rng() % 4 == 0;
        for (int b = 0; b < N; ++b) {
            const int r = (int) (rng() % 10);
            h.ps.owner[b] = r == 0 ? -2 : r == 1 ? -3 : r == 2 && with_free ? -1 : (int32_t) (rng() % NL);
            if (h.ps.owner[b] == -1 && rng() % 4 != 0) { h.ps.free.push_back(b); }   // one in four free blocks is not in the stack
            h.busy[b]   = rng() % 6 == 0;
            h.expert[b] = rng() % 8 == 0 ? -1 : (int32_t) (1000 * b + (int32_t) (rng() % 64));   // an expert id of its own a block
            h.rank[b]   = rng() % 5 == 0 ? -1.0 : (double) (rng() % 12);                          // few values: equal ranks are common
        }
        const int32_t n_active = (int32_t) (rng() % (N + 1));
        const auto busy   = [&](int32_t, int32_t b) { return h.busy[b] != 0; };
        const auto expert = [&](int32_t, int32_t b) { return h.expert[b]; };
        const auto rank   = [&](int32_t, int32_t e) { return h.rank[e / 1000]; };
        poolx_pick_order ord;
        const size_t cap = (size_t) (rng() % 6);
        poolx_pick_order_make(ord, h.ps, n_active, busy, expert, rank, cap);
        for (int k = 0; k < 12; ++k) {
            double b0 = 0, b1 = 0;
            const poolx_pick want = poolx_pick_slot(h.ps, n_active, busy, expert, rank, b0);
            const size_t before = ord.i_ranked;
            const poolx_pick got  = poolx_pick_order_next(ord, h.ps, n_active, busy, expert, rank, b1);
            n_pick++;
            n_rescan += ord.cut && ord.i_ranked == ord.ranked.size() && before <= ord.ranked.size();
            if (want.slot != got.slot || want.owner != got.owner || b0 != b1) {
                if (bad++ == 0) { first = fmt("pick %d of a step: a scan gives block %d (owner %d, rank %g), the order block %d (owner %d, rank %g)", k, want.slot, want.owner, b0, got.slot, got.owner, b1); }
                break;
            }
            if (want.slot < 0) { break; }
            if (rng() % 4 != 0) {   // taken, as the step does: out of the free stack, another layer's now, its upload in flight
                n_take++;
                const int32_t b = want.slot;
                h.ps.free.erase(std::remove(h.ps.free.begin(), h.ps.free.end(), b), h.ps.free.end());
                h.ps.owner[b] = (int32_t) (rng() % NL);
                h.expert[b]   = -1;
                h.busy[b]     = 1;
            }
        }
    }
    report("the order of one scan gives every pick a scan of its own gives", bad == 0, first);
    printf("  (%ld picks, %ld blocks taken, %ld picks past a cut list)\n", n_pick, n_take, n_rescan);
}

static void test_prefetch() {
    printf("Testing prefetch staging slots:\n");
    std::mt19937_64 rng(g_seed + 1);
    long bad = 0; std::string first;
    auto fail = [&](const std::string & s) { if (bad++ == 0) { first = s; } };
    for (long it = 0; it < g_iters; ++it) {
        const size_t slot_b = rng() % 5 == 0 ? 0 : 1 + rng() % (64 << 20), stage_off = rng() % (1 << 30), cap_b = rng() % (3u << 30);
        const int n_cfg = (int) (rng() % 12) - 1, plan_k = rng() % 3 ? -1 : (int) (rng() % 12);
        const int n = ppx_stage_slots(slot_b, cap_b, stage_off, n_cfg, plan_k);
        if (n != 0 && n < 2) { fail(fmt("%d slots: fewer than 2 must be none", n)); }
        if (n > std::max(0, n_cfg)) { fail(fmt("%d slots, only %d configured", n, n_cfg)); }
        if (plan_k >= 0 && n > plan_k) { fail(fmt("%d slots, the planner chose %d", n, plan_k)); }
        if (n > 0 && stage_off + (size_t) n * slot_b > cap_b) { fail(fmt("%d slots of %zu from %zu leave the %zu lendable bytes", n, slot_b, stage_off, cap_b)); }
        if (n > 0 && slot_b == 0) { fail("slots of 0 bytes"); }
        // not too few: one more slot would still have been allowed
        if (n >= 2 && n < n_cfg && (plan_k < 0 || n < plan_k) && stage_off + (size_t) (n + 1) * slot_b <= cap_b) { fail(fmt("%d slots, room and permission for one more", n)); }
    }
    report("2 or none; at most configured / planned; inside the lendable bytes; no room wasted", bad == 0, first);
    report("room for exactly 1 slot gives none, for 2 gives 2", ppx_stage_slots(100, 150, 0, 8, -1) == 0 && ppx_stage_slots(100, 200, 0, 8, -1) == 2);
}

// one layer after the other, each weight of `mib` read by a split of its own over `rows` rows, in `pieces` rounds a layer
static dense_ring dense_pass(int layers, const std::vector<std::pair<double, int>> & mib_rows, double rate, int pieces = 1) {
    dense_ring r;
    const int n = (int) mib_rows.size();
    for (int l = 0; l < layers; l++) {
        for (int p = 0; p < pieces; p++) {
            for (int k = 0; k < n; k++) {
                const size_t b = (size_t) (mib_rows[k].first * 1048576.0) / 256 * 256;
                if (p == 0) { r.it.push_back({ (int) r.s.size(), (int) r.s.size() + (pieces - 1) * n, b }); }
                r.s.push_back((double) b * mib_rows[k].second / pieces / rate);
            }
        }
    }
    return r;
}

static void test_dense_prefetch() {
    // the start's default (staging=0) turns the experts' places off, never the dense ones
    assert(ppx_ring_slots(0, true) >= 2 && ppx_ring_slots(0, false) == 0);
    printf("Testing the buffer of dense weights:\n");
    const size_t M = 1 << 20;
    std::mt19937_64 rng(g_seed + 7);
    long bad = 0; std::string first;
    const auto fail = [&](const std::string & w) { if (bad++ == 0) { first = w; } };
    for (long t = 0; t < g_iters / 20; ++t) {   // any pass: weights of any size, read once or again, splits without a weight between them
        dense_ring r;
        const int n = 1 + rng() % 40, n_ev = 2 + rng() % 15;
        for (int i = 0; i < n; i++) {
            while (rng() % 3 == 0) { r.s.push_back(rng() % 2 ? 0.0 : 1e-3); }
            r.it.push_back({ (int) r.s.size(), (int) r.s.size(), 256 * (1 + rng() % 400) });
            r.s.push_back(rng() % 4 == 0 ? 0.0 : 1e-4 * (rng() % 100));
        }
        for (auto & x : r.it) { if (rng() % 4 == 0) { x.last = std::min<int>((int) r.s.size() - 1, x.first + rng() % 12); } }
        const size_t cap = 256 * (rng() % 1500);
        const auto p = r.plan(cap, n_ev);
        for (int i = 0; i < n; i++) {
            if (!r.ahead(p, i)) { continue; }
            if (p[i].off + r.it[i].b > cap) { fail(fmt("weight %d ends behind the buffer", i)); }
            for (int j = 0; j < i; j++) {
                if (!r.ahead(p, j)) { continue; }
                const bool over = p[j].off < p[i].off + r.it[i].b && p[i].off < p[j].off + r.it[j].b;
                if (over && p[i].after < r.it[j].last) { fail(fmt("weight %d is overwritten by %d while split %d still reads it", j, i, r.it[j].last)); }
                if ((i - j) % n_ev == 0 && p[i].after < r.it[j].last) { fail(fmt("weights %d and %d use one fence at the same time", j, i)); }
            }
        }
        const double link = 1e6 * (1 + rng() % 1000), all = r.wait(r.plan(0, n_ev), link);
        const size_t c = r.size(cap, link, n_ev);
        double send = 0.0;
        for (const auto & x : r.it) { send += (double) x.b; }
        if (c > cap || (c > 0 && (double) c >= send)) { fail(fmt("%zu bytes for %.0f to send, room for %zu", c, send, cap)); }
        if (std::abs(all - send / link) > 1e-9 * all) { fail("without a buffer every upload is waited for"); }
        if (c > 0 && r.wait(r.plan(c, n_ev), link) >= all) { fail("a buffer that hides nothing"); }
    }
    report("no weight overwritten before its last reader; one fence, one weight", bad == 0, first);

    const double rate = 3.7e13, link = 25e9;   // an RTX 3090 on PCIe 4 x16
    const auto say = [&](const dense_ring & r, size_t c) { return fmt("%.0f MiB, waits %.1f ms, %.1f without it", c / 1048576.0, 1e3 * r.wait(r.plan(c, 16), link), 1e3 * r.wait(r.plan(0, 16), link)); };
    {
        const dense_ring r = dense_pass(25, { { 86, 4608 }, { 38, 4608 } }, rate);
        const size_t c = r.size(4096 * M, link, 16);
        report("FLUX.2: the matrix that is read and the next one", c == r.need(1) && c <= 124 * M && r.wait(r.plan(c, 16), link) < 5e-3, say(r, c));
        const size_t c2 = r.size(100 * M, link, 16);
        report("FLUX.2: room for one matrix still hides some uploads", c2 == 100 * M && r.wait(r.plan(c2, 16), link) < 0.6 * r.wait(r.plan(0, 16), link), say(r, c2));
        report("no room, no buffer", r.size(30 * M, link, 16) == 0);
        const dense_ring p4 = dense_pass(25, { { 86, 4608 }, { 38, 4608 } }, rate, 4);
        const size_t c4 = p4.size(4096 * M, link, 16);
        report("a layer in four pieces keeps its matrices to the last one", c4 >= 210 * M && c4 <= 250 * M && p4.wait(p4.plan(c4, 16), link) < 10e-3, say(p4, c4));
    }
    {
        const dense_ring r = dense_pass(40, { { 21, 14040 }, { 21, 14040 }, { 21, 14040 }, { 21, 14040 }, { 21, 14040 }, { 21, 512 }, { 21, 512 }, { 21, 14040 }, { 55, 14040 }, { 55, 14040 } }, rate);
        const size_t c = r.size(4096 * M, link, 16);
        report("Wan 2.2 14B: the text's small products get a longer way ahead", c > r.need(1) && c <= 165 * M && r.wait(r.plan(c, 16), link) < 10e-3, say(r, c));
    }
    {
        const dense_ring r = dense_pass(40, { { 18, 512 }, { 18, 512 }, { 18, 512 }, { 18, 512 }, { 72, 512 }, { 72, 512 }, { 72, 512 } }, rate);
        const size_t c = r.size(4096 * M, link, 16);
        report("512 tokens, the link is the slower one: it is never idle", c > 0 && c <= 220 * M, say(r, c));
        report("a pass of 8 tokens hides less than the buffer costs", dense_pass(40, { { 72, 8 }, { 72, 8 }, { 72, 8 } }, rate).size(4096 * M, 5e9, 16) == 0);
        report("less to send than the buffer holds", dense_pass(1, { { 72, 4096 }, { 72, 4096 } }, rate).size(4096 * M, link, 16) == 0);
        report("nothing to send", dense_ring().size(4096 * M, link, 16) == 0);
        report("speeds not known: as far ahead as there are fences, the pass is timed", r.size(4096 * M, 0.0, 16) == r.need(15));
    }
    {
        dense_clock c;   // splits 0, 2 and 3 are this card's; 2 waited 40 us for its weight, 3 brought its own in 10
        c.start = 1000; c.rows = 100.0;
        c.own = { 1, 0, 1, 1 };
        c.at  = { { 0, 0, 1100 }, {}, { 1110, 1150, 1350 }, { 1350, 1360, 1400 } };
        const auto s = c.seconds(200.0);
        const auto is = [](double a, double us) { return std::abs(a - us * 1e-6) < 1e-12; };
        report("a timed pass: seconds of each split without the wait for its weight, in proportion to the rows", c.done() && is(s[0], 200) && s[1] == 0.0 && is(s[2], 420) && is(s[3], 80));
        report("... as far from half as from twice the rows", std::abs(c.off(200.0) - c.off(50.0)) < 1e-12 && c.off(100.0) == 0.0);
        c.at[2].end = 0;
        report("... not used before its last stamp is there", !c.done());
        dense_ring r = dense_pass(25, { { 86, 2304 }, { 38, 2304 } }, rate);
        const size_t alone = r.size(4096 * M, link, 16);
        const double w = r.wait(r.plan(alone, 16), link);
        r.x.assign(r.s.size(), 0.0);
        for (size_t k = 0; k < r.x.size(); k += 2) { r.x[k] = 100e6; }
        report("rows of another card on the same link hold the uploads up", r.wait(r.plan(alone, 16), link) > w, say(r, alone));
    }
    {
        // FLUX.2 cut over two cards, a layer as measured: its first product, then 27 MB of the other card's keys and values and the attention, then its second product
        dense_ring r;
        for (int l = 0; l < 25; l++) {
            const int k = (int) r.s.size();
            r.it.push_back({ k, k, 86 * M });
            r.it.push_back({ k + 2, k + 2, 38 * M });
            r.s.insert(r.s.end(), { 4.4e-3, 2.5e-3, 2.1e-3 });
            r.x.insert(r.x.end(), { 0.0, 27e6, 0.0 });
        }
        const size_t c = r.size(4096 * M, link, 16);
        const auto p = r.plan(c, 16, link);
        const double w = r.wait(p, link), front = r.wait(r.plan(c, 16), link), wide = r.wait(r.plan(r.need(15), 16), link);
        size_t n = 0;
        for (const auto & x : p) { n += x.rows && r.x[x.after] > 0.0; }
        report("rows of another card go first when the weight behind them still arrives in time", n >= 23 && w < 5e-3 && front > 5 * w && wide > 5 * w && c <= 165 * M,
                fmt("%.0f MiB, %zu weights behind rows, waits %.1f ms, %.1f with the weights in front, %.1f with 15 weights ahead", c / 1048576.0, n, 1e3 * w, 1e3 * front, 1e3 * wide));
        for (size_t k = 1; k < r.s.size(); k += 3) { r.s[k] = 0.1e-3; r.s[k + 1] = 0.1e-3; }   // hardly any work behind the rows: a weight behind them would come too late
        report("a weight whose reader would wait longer for it stays in front", r.wait(r.plan(c, 16, link), link) <= r.wait(r.plan(c, 16), link) + 1e-9);
    }
    {
        dense_ring r = dense_pass(60, { { 40, 4096 } }, rate);
        r.it[2].last = 50;   // a layer that runs twice
        const auto p = r.plan(r.need(1), 16);
        size_t n = 0;
        for (size_t i = 0; i < r.it.size(); i++) { n += r.ahead(p, i); }
        report("parts: 16 for 256 experts, 20 for 384, 1 for a layer of 2: a further one saves less than a block", ppx_parts_most(256) == 16 && ppx_parts_most(384) == 20 && ppx_parts_most(128) == 11 && ppx_parts_most(2) == 1);
        report("a weight read again much later does not hold up the others", !r.ahead(p, 2) && n >= 57, fmt("%zu of 60 go ahead", n));
    }
    {
        const dense_ring r = dense_pass(80, { { 18, 4096 }, { 18, 4096 }, { 18, 4096 }, { 18, 4096 }, { 72, 4096 }, { 72, 4096 }, { 72, 4096 } }, rate);
        const int64_t t0 = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        size_t c = 0;
        for (int k = 0; k < 10; k++) { c += r.size(4096 * M, link, 16); }
        const int64_t t1 = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        printf("  560 weights: %.2f ms to find the size, %s\n", (t1 - t0) / 1e4, say(r, c / 10).c_str());
    }
}

// ---- prompt passes ------------------------------------------------------------------------------------------------------------------------------
static void test_passes() {
    printf("Testing equal prompt passes:\n");
    std::mt19937_64 rng(g_seed + 2);
    long bad = 0; std::string first;
    auto fail = [&](const std::string & s) { if (bad++ == 0) { first = s; } };
    for (long it = 0; it < g_iters; ++it) {
        const uint32_t n = 1 + (uint32_t) (rng() % 200000), ub = 1 + (uint32_t) (rng() % 16384), mb = 1 + (uint32_t) (rng() % 600);
        const uint32_t u = ppx_equal_pass(n, ub, mb);
        if (u == 0 || u > ub) { fail(fmt("pass size %u outside 1..%u", u, ub)); continue; }
        const uint32_t passes = (n + u - 1) / u, last = n - (passes - 1) * u;
        if (u == ub) {
            if (n > ub && ub > mb && n % ub > mb && (n + (n + ub - 1) / ub - 1) / ((n + ub - 1) / ub) != ub) { fail(fmt("n %u ub %u mb %u: a tail of %u that the cache path does not take was left", n, ub, mb, n % ub)); }
        } else {
            if (passes != (n + ub - 1) / ub) { fail(fmt("equal passes %u more than the %u full passes needed", passes, (n + ub - 1) / ub)); }
            if (last + passes < u) { fail(fmt("last pass %u of size %u: nearly empty", last, u)); }   // equal passes differ by less than one per pass
        }
    }
    report("one pass size for the prompt: <= ub, as few passes as full ones, no stranded tail", bad == 0, first);
    report("a prompt of 1500 with ub 1024 and max batch 31 runs two equal passes (750)", ppx_equal_pass(1500, 1024, 31) == 750);
    report("Qwen3.6 split call of 6912 with ub 2048, no cache path: 4 equal passes (1728), not 3x2048 + 768", ppx_equal_pass(6912, 2048, 0) == 1728);
    report("a call that is a multiple of ub keeps full passes", ppx_equal_pass(4096, 2048, 0) == 2048);
    report("a tail the cache path takes (1030 with ub 1024, mb 31) keeps full passes", ppx_equal_pass(1030, 1024, 31) == 1024);
}

// ---- dense split --------------------------------------------------------------------------------------------------------------------------------
static void test_dense_split() {
    printf("Testing dense split token ranges:\n");
    std::mt19937_64 rng(g_seed + 3);
    long bad = 0; std::string first;
    auto fail = [&](const std::string & s) { if (bad++ == 0) { first = s; } };
    for (long it = 0; it < g_iters; ++it) {
        const int64_t min_t = 1 + (int64_t) (rng() % 1024), n = min_t + (int64_t) (rng() % 40000);   // the planner runs a pass of at least the minimum
        const double share = (double) (rng() % 1001) / 1000.0;
        const int64_t e = ppx_ds_edge(n, min_t, share);
        if (n >= 2) {
            if (e < 1 || e > n - 1) { fail(fmt("n %lld min %lld share %.3f: edge %lld leaves a range empty", (long long) n, (long long) min_t, share, (long long) e)); continue; }
            if (n >= 2 * min_t && (e < min_t || n - e < min_t)) { fail(fmt("n %lld min %lld: ranges %lld / %lld under the minimum", (long long) n, (long long) min_t, (long long) e, (long long) (n - e))); }
        }
    }
    report("both ranges non-empty; each at least the minimum when the pass has room", bad == 0, first);
    report("a pass of exactly the minimum (512 tokens) still gives two ranges", ppx_ds_edge(512, 512, 0.55) >= 1 && ppx_ds_edge(512, 512, 0.55) <= 511);
    report("one token is one range (edge = n), not an empty second range", ppx_ds_edge(1, 512, 0.55) == 1 && ppx_ds_edge(0, 512, 0.55) == 0);
    report("passes in whole steps of 128: 675 -> 768 (640 would add a pass)", ppx_step_pass(2025, 675, 4096, 128) == 768 && ppx_step_pass(2000, 675, 4096, 128) == 768);
    report("the multiple below when the count stays", ppx_step_pass(1900, 700, 700, 128) == 640);
    report("no room above: the pick stays, never a pass more", ppx_step_pass(14000, 7000, 7000, 128) == 7000);
    // the sweep around the pick (--moe pass-bias)
    report("bias: a pipeline's 512 becomes 768 and 256", ppx_step_pass(13312, ppx_bias_pass(13312, 512, 256, 2979, 128), 2979, 128) == 768 && ppx_step_pass(13312, ppx_bias_pass(13312, 512, -256, 2979, 128), 2979, 128) == 256);
    report("bias: 6 passes of 5975 become 5 and 7 where 256 tokens leave the count", ppx_bias_pass(35849, 5975, 256, 11968, 128) == 7170 && ppx_bias_pass(35849, 5975, -256, 11968, 128) == 5122);
    report("bias: no room above, one pass already, nothing below a step: the pick stays", ppx_bias_pass(35849, 11968, 256, 11968, 128) == 11968 && ppx_bias_pass(12000, 12000, 256, 16384, 128) == 12000 &&
           ppx_bias_pass(13312, 128, -256, 2979, 128) == 128 && ppx_bias_pass(13312, 512, 0, 2979, 128) == 512);
    report("one pass, a small pool's pick and a multiple stay", ppx_step_pass(500, 600, 4096, 128) == 600 && ppx_step_pass(900, 96, 96, 128) == 96 && ppx_step_pass(9000, 1024, 4096, 128) == 1024);
    report("every pick: no more passes than before, never past the fit", [&]() { for (uint32_t n = 1; n < 6000; n += 37) { for (uint32_t p = 1; p < 3000; p += 41) {
        const uint32_t q = ppx_step_pass(n, p, 3000, 128); if (q == 0 || q > 3000 || (n + q - 1) / q > (n + p - 1) / p) { return false; } } } return true; }());
    report("share 0.55 of 4000 tokens: first range 2200", ppx_ds_edge(4000, 512, 0.55) == 2200);
    report("share is monotone: more share, no smaller first range", [&]() { int64_t prev = 0; for (int i = 0; i <= 100; ++i) { const int64_t e = ppx_ds_edge(5000, 512, i / 100.0); if (e < prev) { return false; } prev = e; } return true; }());
}

// ---- stream into the cache's blocks ------------------------------------------------------------------------------------------------------------
static void test_stream_chunks() {
    printf("Testing the stream's chunk count (--moe staging=0):\n");
    std::mt19937_64 rng(g_seed + 4);
    long bad = 0, n_first = 0, n_other = 0; std::string first;
    auto fail = [&](const std::string & s) { if (bad++ == 0) { first = s; } };
    for (long it = 0; it < g_iters; ++it) {
        const int nc = 1 + (int) (rng() % 6);
        uint32_t cap[6]; int extra[6]; double us[6];
        const uint32_t n = 1 + (uint32_t) (rng() % 100000);
        uint32_t c = 64 + (uint32_t) (rng() % 8000);
        for (int i = 0; i < nc; ++i) {   // caps rise with the chunks (a smaller ring), entries too; now and then a candidate cannot run
            cap[i]   = rng() % 7 == 0 ? 0 : c;
            extra[i] = i == 0 ? 0 : extra[i - 1] + (int) (rng() % 2);
            c += (uint32_t) (rng() % 3000);
        }
        const double up = (double) (rng() % 5000000), comp = (double) (rng() % 2000), ent = (double) (rng() % 200);
        const int b = ppx_pick_chunks(n, cap, extra, nc, up, comp, ent, us);
        bool any = false;
        for (int i = 0; i < nc; ++i) { any = any || cap[i] > 0; }
        if (!any) { if (b != -1) { fail("a pick though no candidate can run"); } continue; }
        if (b < 0 || b >= nc || cap[b] == 0) { fail(fmt("pick %d cannot run", b)); continue; }
        (b == 0 ? n_first : n_other)++;
        double t_min = -1.0;
        for (int i = 0; i < nc; ++i) { if (cap[i] > 0 && (t_min < 0.0 || us[i] < t_min)) { t_min = us[i]; } }
        if (us[b] > 1.01 * t_min) { fail(fmt("the pick %d takes %.0f us, the fastest %.0f", b, us[b], t_min)); }
        const uint32_t kb = (n + cap[b] - 1) / cap[b];
        for (int i = 0; i < nc; ++i) {
            if (cap[i] == 0) { if (us[i] >= 0.0) { fail("a time for a candidate that cannot run"); } continue; }
            if (us[i] > 1.01 * t_min) { continue; }
            const uint32_t k = (n + cap[i] - 1) / cap[i];
            if (k < kb) { fail(fmt("candidate %d is as fast with %u passes, the pick %d runs %u", i, k, b, kb)); }
            if (k == kb && i < b) { fail(fmt("candidate %d is as fast with as few passes and fewer chunks than the pick %d", i, b)); }
        }
        uint32_t p = 0;
        const double t = ppx_stream_us(n, cap[b], up, comp + ent * extra[b], &p);
        if (p == 0 || p > cap[b] || t != us[b]) { fail(fmt("pass %u of cap %u", p, cap[b])); }
        if ((uint64_t) p * ((n + cap[b] - 1) / cap[b]) < n) { fail("the passes do not cover the prompt"); }
    }
    report("runnable; within 1% of the fastest; of those the fewest passes, then the fewest chunks; passes cover the prompt", bad == 0, first);
    report("the run met both outcomes (fewest chunks, more chunks)", n_first > 100 && n_other > 100, fmt("%ld first, %ld other", n_first, n_other));
    report("ring reserve: two common entries + two blocks; one of the largest when that is more",
            ppx_ring_reserve(100, 100, 3) == 206 && ppx_ring_reserve(500, 100, 7) == 514 && ppx_ring_reserve(0, 0, 0) == 0);
    report("entries beyond the first: whole layer 1/2/4 chunks -> 0/1/3; half a layer 1/2/3/4/8 -> 0/0/1/1/3",
            ppx_extra_entries(1, 1.0) == 0 && ppx_extra_entries(2, 1.0) == 1 && ppx_extra_entries(4, 1.0) == 3 && ppx_extra_entries(1, 0.5) == 0 &&
            ppx_extra_entries(2, 0.5) == 0 && ppx_extra_entries(3, 0.5) == 1 && ppx_extra_entries(4, 0.5) == 1 && ppx_extra_entries(8, 0.5) == 3);
    {   // Qwen3.8 IQ4_XS, 13.7k prompt, 2 x 8 GiB, layers on one card each (rows): upload 2.5 s a pass, 470 us a token, 47 us a further entry
        const uint32_t cap[4] = { 4400, 6470, 7100, 7500 }; const int extra[4] = { 0, 1, 2, 3 }; double us[4];
        const int b = ppx_pick_chunks(13720, cap, extra, 4, 2.5e6, 470.0, 47.0, us);
        report("13.7k tokens, upload-bound at 1 chunk (4 passes): 2 chunks (3 passes) picked", b == 1, fmt("pick %d: %.1f %.1f %.1f %.1f s", b, us[0] / 1e6, us[1] / 1e6, us[2] / 1e6, us[3] / 1e6));
        const uint32_t cap2[3] = { 3300, 5300, 6300 }; const int extra2[3] = { 0, 0, 1 };   // the expert split: half layers, 2 chunks cost no entry
        report("expert split: 2 chunks (no further entry, 3 passes for 5) picked", ppx_pick_chunks(13720, cap2, extra2, 3, 1.3e6, 425.0, 85.0) == 1);
        {   // GLM 5.3 on 8 GB, the second request's own numbers: 3178 tokens, 4039 ms an upload, 3881 us a token, 388 a further entry
            const uint32_t c8[] = { 1088, 3200 };
            const int      x8[] = { 1, 5 };
            const double   w8[] = { 1.0, 3.0 / 17.0 };
            double u8[2];
            const int old8 = ppx_pick_chunks(3178, c8, x8, 2, 4039e3, 3881.0, 388.1, u8);
            const double o0 = u8[0], o1 = u8[1];
            const int new8 = ppx_pick_chunks(3178, c8, x8, 2, 4039e3, 3881.0, 388.1, u8, nullptr, w8);
            report("no room for two entries: the upload adds to the compute (took 27.0 and 18.9 s), 1 pass picked", old8 == 0 && new8 == 1 && u8[0] > 25e6 && u8[0] < 28e6 && u8[1] > 18e6 && u8[1] < 20e6,
                   fmt("hidden %.1f / %.1f s, now %.1f / %.1f s", o0 / 1e6, o1 / 1e6, u8[0] / 1e6, u8[1] / 1e6));
            report("288 experts of 7.88 MiB: 2 chunks wait behind a 580 MiB graph, 6 chunks do not behind 1781 MiB",
                   ppx_upload_waits((2702.8 - 580.0), 144 * 7.88) && !ppx_upload_waits((2702.8 - 1781.0), 48 * 7.88));
        }
        report("a prompt that fits one pass at 1 chunk keeps 1 chunk", ppx_pick_chunks(3000, cap, extra, 4, 2.5e6, 470.0, 47.0) == 0);
        report("compute not measured yet (0): the fewest passes, then the fewest chunks", ppx_pick_chunks(13720, cap, extra, 4, 2.5e6, 0.0, 0.0) == 2);
        {   // a compute read too high makes 5 small passes and 3 big ones look alike: the 3 win (the links never beat their rates, a pass under the upload bound costs more than planned)
            const uint32_t cap3[2] = { 3300, 5300 }; const int extra3[2] = { 0, 0 }; double us3[2];
            const int b3 = ppx_pick_chunks(13720, cap3, extra3, 2, 1.2e6, 503.0, 50.3, us3);
            report("equal times (within 1%): the fewer passes", b3 == 1, fmt("pick %d: %.2f %.2f s", b3, us3[0] / 1e6, us3[1] / 1e6));
        }
    }
    {   // Kimi K3.1 IQ1_S, 13k prompt (12558 tokens), two cards, rows k31-i-mir. Chunks 1/2/3/4/6/8, a layer on one card (share 1). The drives stream the
        // experts the RAM pool does not hold, 290 GiB a pass, at about 6.5 GB/s together (passes took 46-50 s); the link upload is 20.5 s a pass.
        const double up = 20495e3, ssd_b = 290.0 * 1073741824.0;
        const int extra[6] = { 0, 1, 2, 3, 5, 7 };
        double us[6];
        // request 2, caps measured, compute measured 5814 us a token (581 a further entry)
        const uint32_t cap[6] = { 0, 2272, 3264, 3776, 4160, 4352 };
        const int b0 = ppx_pick_chunks(12558, cap, extra, 6, ppx_stream_pass_us(up, 0.0, 0.0), 5814.0, 581.4, us);
        report("K3.1 priced by the link alone: 3 chunks, 4 passes (what ran)", b0 == 2, fmt("pick %d", b0));
        const int b1 = ppx_pick_chunks(12558, cap, extra, 6, ppx_stream_pass_us(up, ssd_b, 6.5), 5814.0, 581.4, us);
        report("K3.1 with the drives' 290 GiB a pass: 8 chunks, 3 passes", b1 == 5,
                fmt("pick %d: %.0f %.0f %.0f %.0f %.0f s", b1, us[1] / 1e6, us[2] / 1e6, us[3] / 1e6, us[4] / 1e6, us[5] / 1e6));
        // request 1, first call: no pass measured yet, caps estimated, compute calculated 1651 us a token
        const uint32_t cap_e[6] = { 0, 2656, 3616, 4064, 4416, 4544 };
        const int b2 = ppx_pick_chunks(12558, cap_e, extra, 6, ppx_stream_pass_us(up, ssd_b, 6.82), 1651.0, 165.1, us);
        report("K3.1 caps estimated, no error known: 6 chunks (3 passes planned; measured 4160 < 4186 ran 4)", b2 == 4, fmt("pick %d", b2));
        double err[6];
        ppx_cap_err(cap_e, cap, 6, err);
        report("K3.1 estimate error per chunk count from the next pick: 6 chunks 6.2% (4416 / 4160), 8 chunks 4.4%",
                err[0] == 0.0 && err[4] > 0.061 && err[4] < 0.063 && err[5] > 0.043 && err[5] < 0.045, fmt("%.4f %.4f %.4f", err[1], err[4], err[5]));
        const int b3 = ppx_pick_chunks(12558, cap_e, extra, 6, ppx_stream_pass_us(up, ssd_b, 6.82), 1651.0, 165.1, us, err);
        report("K3.1 caps estimated, error known: 8 chunks, 3 passes", b3 == 5, fmt("pick %d", b3));
        const uint32_t est3[3] = { 100, 0, 300 }, now3[3] = { 80, 40, 330 };
        double e3[3];
        ppx_cap_err(est3, now3, 3, e3);
        report("estimate error: a cap that fell 100 -> 80 is 25% high; none for one that rose or could not run", std::abs(e3[0] - 0.25) < 1e-12 && e3[1] == 0.0 && e3[2] == 0.0);
        report("the SSD part: the slower of link and drives; none without a rate",
                ppx_stream_pass_us(20e6, 650e9, 6.5) == 100e6 && ppx_stream_pass_us(20e6, 65e9, 6.5) == 20e6 && ppx_stream_pass_us(20e6, 650e9, 0.0) == 20e6);
    }
}

// ---- the server's checkpoint cut before the last pass ------------------------------------------------------------------------------------------
static void test_pass_cut() {
    printf("Testing the checkpoint cut before the last pass:\n");
    std::mt19937_64 rng(g_seed + 6);
    long bad = 0, n_up = 0, n_down = 0; std::string first;
    auto fail = [&](const std::string & s) { if (bad++ == 0) { first = s; } };
    for (long it = 0; it < g_iters; ++it) {
        const uint32_t cap = 64 + (uint32_t) (rng() % 16000);
        uint32_t n = 1 + (uint32_t) (rng() % 120000);
        if (it % 2) { n = (2 + (uint32_t) (rng() % 8)) * cap - (uint32_t) (rng() % std::min<uint32_t>(cap, 300)); }   // passes nearly full: little room before the cut or in the last pass
        const uint32_t end = n + (uint32_t) (rng() % 60000);
        auto passes = [&](uint32_t m) { return (m + cap - 1) / cap; };
        const uint32_t k = passes(n), p = (n + k - 1) / k;
        const uint32_t q = ppx_cut_last(n, end, 256, passes);
        if (q == 0 || q > n || q > cap) { fail(fmt("n %u cap %u: last pass %u", n, cap, q)); continue; }
        if (k == 1) { if (q != n) { fail(fmt("n %u cap %u: one pass cut to %u", n, cap, q)); } continue; }
        if (passes(n - q) != k - 1) { fail(fmt("n %u cap %u: %u passes before the last, %u planned", n, cap, passes(n - q), k - 1)); continue; }
        const uint32_t r = (end - p) % 256;
        const bool up_ok = r > 0 && p > 256 - r && passes(n - (p - (256 - r))) == k - 1;
        const bool down_ok = r > 0 && p + r < n && passes(p + r) == 1;
        if ((r == 0 || up_ok || down_ok) && (end - q) % 256 != 0) { fail(fmt("n %u end %u cap %u: cut at %u off its pad though one was in reach", n, end, cap, end - q)); }
        if (up_ok && q > p) { fail(fmt("n %u end %u cap %u: last pass %u grew though the passes before it take the pad", n, end, cap, q)); }
        n_up += q < p; n_down += q > p;
    }
    report("the last pass fits; no pass more than the equal ones; on a pad when one is in reach; shorter before longer", bad == 0, first);
    report("the run met both moves (shorter, longer)", n_up > 100 && n_down > 100, fmt("%ld shorter, %ld longer", n_up, n_down));
    {   // Kimi K3.1 (rows k31-i): 12558 tokens before the 4-token tail; cap at the request's end estimated 4416 (6 chunks), measured 4160 after the first passes
        auto est = [](uint32_t m) { return (m + 4416 - 1) / 4416; };
        const uint32_t q = ppx_cut_last(12558, 12558, 256, est);
        report("K3.1 12558 tokens: the last pass fits the cap measured later (4160), the cut on a pad", q <= 4160 && (12558 - q) % 256 == 0, fmt("last pass %u, cut at %u", q, 12558 - q));
        report("K3.1: the two passes before the cut stay two", est(12558 - q) == 2, fmt("%u", est(12558 - q)));
    }
    report("one pass: the call is the pass", ppx_cut_last(3000, 3000, 256, [](uint32_t m) { return (m + 4095) / 4096; }) == 3000);
    report("no plan: 0", ppx_cut_last(3000, 3000, 256, [](uint32_t) { return 0u; }) == 0);
    report("passes before full, no room in the last: the equal cut, off a pad", ppx_cut_last(8000, 8000, 256, [](uint32_t m) { return (m + 3999) / 4000; }) == 4000);
    report("passes before full, room in the last: the cut moves down to the pad", ppx_cut_last(8000, 8106, 256, [](uint32_t m) { return (m + 4049) / 4050; }) == 4010);
}

// ---- a graph's bytes from the sizes measured ---------------------------------------------------------------------------------------------------
static void test_lend_line() {
    printf("Testing the graph size line (pass cap, find_slot's limit, the least lend):\n");
    typedef std::vector<std::pair<int32_t, size_t>> pts_t;
    const double MiB = 1048576.0;
    double a = 0.0, b = 0.0;
    report("no size: no line", !ppx_lend_line(pts_t(), a, b));
    report("one size: bytes per token, no fixed part", ppx_lend_line(pts_t{ { 512, 1000 * 512 } }, a, b) && a == 0.0 && b == 1000.0);
    {   // sizes on a line come back as that line
        const bool ok = ppx_lend_line(pts_t{ { 64, 5000 + 64 * 300 }, { 512, 5000 + 512 * 300 }, { 4096, 5000 + 4096 * 300 } }, a, b);
        report("sizes on a line: that line", ok && std::fabs(a - 5000.0) < 1e-6 && std::fabs(b - 300.0) < 1e-9, fmt("a %.3f b %.6f", a, b));
    }
    {   // Qwen3.8 IQ4_XS --moe staging=0: 6656 and 6860 tokens ran (0.41 MiB per token each), the old two-point line sized 7064 tokens at 4.2 GiB
        const pts_t p{ { 6656, (size_t) (2734 * MiB) }, { 6860, (size_t) (2862 * MiB) } };
        const bool ok = ppx_lend_line(p, a, b);
        const double y = (a + b * 7064.0) / MiB;
        report("two passes of nearly one size: the next size 204 tokens up is within 3% of the largest measured", ok && y >= 2862.0 && y <= 2862.0 * 1.03, fmt("7064 tokens: %.1f MiB", y));
    }
    {   // GLM 3.0: the larger pass measured less (a slope of noise, negative)
        const bool ok = ppx_lend_line(pts_t{ { 8973, (size_t) (4500 * MiB) }, { 8995, (size_t) (4490 * MiB) } }, a, b);
        const double y = (a + b * 9100.0) / MiB;
        report("the larger size measured less: still a rising line near the sizes", ok && b > 0.0 && y > 4400.0 && y < 4650.0, fmt("9100 tokens: %.1f MiB", y));
    }
    std::mt19937_64 rng(g_seed + 5);
    long bad = 0; std::string first;
    auto fail = [&](const std::string & s) { if (bad++ == 0) { first = s; } };
    for (long it = 0; it < g_iters; ++it) {   // any sizes: a fixed part never negative, a slope never above the least bytes per token, the line through the mean
        pts_t p;
        const int n = 1 + (int) (rng() % 6);
        int32_t x = 64 + (int32_t) (rng() % 512);
        for (int i = 0; i < n; ++i) { p.push_back({ x, (size_t) (1 + rng() % 4000000) * 1024 }); x += 1 + (int32_t) (rng() % 4000); }
        if (!ppx_lend_line(p, a, b)) { fail("no line through sizes"); continue; }
        double rmin = 0.0, mx = 0.0, my = 0.0;
        for (const auto & q : p) { const double r = (double) q.second / q.first; rmin = rmin > 0.0 ? std::min(rmin, r) : r; mx += q.first; my += (double) q.second; }
        mx /= n; my /= n;
        if (a < 0.0 || b <= 0.0) { fail(fmt("a %.1f b %.3f", a, b)); }
        if (b > rmin * (1.0 + 1e-12)) { fail(fmt("slope %.3f above the least bytes per token %.3f", b, rmin)); }
        if (std::fabs(a + b * mx - my) > 1e-6 * my + 1.0) { fail(fmt("the line misses the mean: %.1f against %.1f", a + b * mx, my)); }
    }
    report("any sizes: fixed part >= 0, 0 < slope <= least bytes per token, through the mean", bad == 0, first);
}

// ---- card stamps: which splits are expert time ---------------------------------------------------------------------------------------------------
// one rule cuts a prompt into passes and a layer of a picture or clip into pieces, on any number of GPUs
static void test_equal_passes() {
    report("the fixed part alone has no room", ppx_fits({ 100.0, 1.0 }, 100.0, 50) == 0);
    report("all units fit", ppx_fits({ 100.0, 1.0 }, 151.0, 50) == 50);
    report("whole steps", ppx_fits({ 0.0, 1.0 }, 100.0, 1000, 32) == 96);
    report("nothing grows with the units", ppx_fits({ 10.0, 0.0 }, 11.0, 1000) == 1000);

    int asked = 0;
    auto on = [&](std::vector<ppx_own_line> gpus, std::vector<double> room, int64_t n, int most, int least = 1) {
        asked = 0;
        return ppx_passes(n, room, least, most, [&](int k) {
            asked++;
            std::vector<double> res;
            for (const auto & g : gpus) { res.push_back(g.own((double) ((n + k - 1) / k))); }
            return res;
        });
    };
    report("one pass has room: one graph is built", on({ { 100.0, 1.0 } }, { 2000.0 }, 1000, 64) == 1 && asked == 1);
    // Wan 2.2 14B on a 2 GB card, MiB: 684 of 14,040 rows stay whatever the pieces are, 0.077 a row
    report("a clip's layer on a 2 GB card", on({ { 684.0, 0.0775 } }, { 1506.0 }, 14040, 64) == 2 && asked == 2);
    report("the fewest that fit on all GPUs", on({ { 684.0, 0.0775 }, { 342.0, 0.0388 } }, { 900.0, 400.0 }, 14040, 64) == 10);
    report("no number has room", on({ { 684.0, 0.0775 } }, { 600.0 }, 14040, 64) == 0);
    report("not more than allowed", on({ { 684.0, 0.0775 } }, { 700.0 }, 14040, 8) == 0);
    report("the pool refused two: three at least", on({ { 684.0, 0.0775 } }, { 1506.0 }, 14040, 64, 3) == 3);
    uint32_t seed = 1;
    auto rnd = [&](double lo, double hi) { seed = seed * 1664525u + 1013904223u; return lo + (hi - lo) * (seed >> 8) / 16777216.0; };
    bool fewest = true, quick = true;
    for (int it = 0; it < 2000; it++) {
        const int64_t n = (int64_t) rnd(64, 50000);
        std::vector<ppx_own_line> gpus;
        std::vector<double> room;
        for (int j = 0; j < 1 + it % 4; j++) {
            gpus.push_back({ rnd(0.0, 1e9), rnd(1e3, 1e5) });
            room.push_back(rnd(1e8, 3e9));
        }
        const int most = 64, k = on(gpus, room, n, most);
        quick = quick && asked <= 5;
        auto fits = [&](int k) {
            for (size_t j = 0; j < gpus.size(); j++) { if (gpus[j].own((double) ((n + k - 1) / k)) > room[j]) { return false; } }
            return true;
        };
        int want = 1;
        while (want <= most && !fits(want)) { want++; }
        fewest = fewest && k == (want <= most ? want : 0);
        if (!fewest) { printf("  n %d: %d instead of %d\n", (int) n, k, want); break; }
    }
    report("random graphs on 1 to 4 GPUs: the fewest passes", fewest);
    report("and few graphs are built for it", quick);
}

static void test_split_class() {
    printf("Testing the card stamps' expert/dense class of a split:\n");
    // Qwen3.8 IQ4_XS 12k staging=0: the stream part's reduce over all tokens (ffn_moe_cs_rel) read as dense on the expert card, 324 us/token against staged's 270
    report("a stream part's reduce (ffn_moe_cs_rel) is expert time", ggml_sched_split_moe(false, true, false, "ffn_moe_cs_rel-12"));
    report("a stream part's start (ffn_moe_cs_slots) is expert time", ggml_sched_split_moe(false, true, false, "ffn_moe_cs_slots-3"));
    {   // whatever op stands in front of (or behind) an expert matmul, the split is expert time in a stream pass or over an expert range; without one it is dense
        ggml_init_params ip = { 64 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * mm = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1), * mr = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1), * o = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1);
        mm->op = mr->op = GGML_OP_MUL_MAT_ID;
        ggml_fork_mmid_set_range(mr, 0, 8);
        int bad = 0;
        for (int op = 1; op < GGML_OP_COUNT; op++) {
            if (op == GGML_OP_MUL_MAT_ID) { continue; }
            o->op = (ggml_op) op;
            for (ggml_tensor * m : { mm, mr }) {
                ggml_tensor * front[] = { o, o, m }, * back[] = { m, o, o };
                for (bool cs : { false, true }) {
                    const bool want = cs || m == mr;
                    bad += ggml_sched_split_moe_nodes(front, 3, cs, "any") != want;
                    bad += ggml_sched_split_moe_nodes(back,  3, cs, "any") != want;
                }
            }
            ggml_tensor * none[] = { o, o };
            bad += ggml_sched_split_moe_nodes(none, 2, true, "any");
        }
        ggml_free(c);
        report("an expert matmul anywhere in a split makes it expert time, whatever op comes first", bad == 0);
    }
    report("an expert matmul first in a stream pass is expert time", ggml_sched_split_moe(true, true, false, "ffn_moe_up-3"));
    report("an expert matmul over an expert range is expert time", ggml_sched_split_moe(true, false, true, "ffn_moe_up-3"));
    report("an expert matmul first in a cache pass without a range is dense", !ggml_sched_split_moe(true, false, false, "ffn_moe_up-3"));
    report("an attention node is dense", !ggml_sched_split_moe(false, true, false, "attn_norm-3"));
    report("a stream split is named by its slots, not by its reduce", ggml_sched_cs_split_name("ffn_moe_cs_slots-0") && !ggml_sched_cs_split_name("ffn_moe_cs_rel-0"));
}

// Qwen3.8 IQ3_S at 8 GB simulated: the last class's grid counts 163 blocks of the tail area, which the stream never writes; a layer in 1 chunk passed and aborted
static void test_ring_floor() {
    printf("Testing the ring reserve's per-class block count (--moe staging=0):\n");
    struct R { int32_t E, gn; size_t B, gbase; };
    struct S { size_t base; int n; size_t B; };
    const size_t B[7] = { 1900800, 2663424, 1749888, 1511424, 2344320, 2201472, 1983744 };
    const int    n[7] = { 112, 36, 108, 180, 324, 504, 540 };
    const int    g[7] = { 1781, 1191, 1758, 1911, 1116, 843, 540 };
    std::vector<R> rc; std::vector<S> sg; size_t base = 0;
    for (int i = 0; i < 7; ++i) { rc.push_back({ 512, g[i], B[i], 0 }); sg.push_back({ base, n[i], B[i] }); base += (size_t) n[i] * B[i]; }
    const size_t tail_end = 3386790144ull;
    // each grid starts where the one before it ends in the memory order, reaching over the next classes: gbase = own base
    for (int i = 0; i < 7; ++i) { rc[(size_t) i].gbase = sg[(size_t) i].base; }
    size_t fe = 0;
    report("the layout ends at 3710140416", base == 3710140416ull);
    report("a layer in 1 chunk does not fit: the last class has 377 blocks in front of the tail, not 540", !ppx_ring_floor(rc, sg, tail_end, 1, fe));
    bool all = true;
    for (int N = 2; N <= 8; ++N) { all = all && ppx_ring_floor(rc, sg, tail_end, N, fe); }
    report("a layer in 2..8 chunks fits", all);
    report("at 8 chunks the floor is 168 MiB short of the tail", ppx_ring_floor(rc, sg, tail_end, 8, fe) && (int) ((tail_end - fe) / 1048576.0) == 168);
    report("the last class's blocks in front of the tail are 377", ppx_ring_hi(rc[6], tail_end) == 377);
}

static void test_refused_rerun() {
    printf("refused pass rerun\n");
    report("outputs on the last token: the call goes on after the passes that ran", ppx_refused_rerun_from(true, 2731) == 2731);
    report("logits on every token (llama-perplexity): the whole call runs again", ppx_refused_rerun_from(false, 2731) == 0);
    report("logits on every token, first pass refused: from token 0", ppx_refused_rerun_from(false, 0) == 0);
}

// ---- a card's part of a cut matrix as places in the one RAM copy ----------------------------------------------------------------------------------
static void test_part_cut() {
    printf("a card's part of a cut matrix is read from the whole matrix in RAM: a byte range (rows) or strided rows (columns)\n");
    // every byte of the whole tensor lies in exactly one card's part, and a part's bytes follow each other in the part's own layout
    const auto covers = [](size_t total, size_t run, size_t ub, size_t un, const std::vector<int64_t> & ne, const std::vector<uint32_t> & nr, size_t n) {
        std::vector<int> seen(total, 0);
        bool ok = true;
        for (size_t j = 0; j < n; ++j) {
            const msplit_cut c = msplit_part_cut(total, run, ub, un, ne.data(), nr.data(), (uint32_t) nr.size(), n, j);
            std::vector<int> part(msplit_part_bytes(c), 0);
            for (size_t i = 0; i < c.count; ++i) {
                for (const msplit_piece & p : c.piece) {
                    for (size_t b = 0; b < p.bytes; ++b) { seen[i * c.run + p.off + b]++; part[i * c.part_run + p.at + b]++; }
                }
            }
            for (int v : part) { ok = ok && v == 1; }
        }
        for (int v : seen) { ok = ok && v == 1; }
        return ok;
    };
    // f16 [64 columns, 10 rows] cut by rows 6/3/1 over three unequal cards: the last axis, one pass
    {
        const std::vector<int64_t> ne = { 6, 3, 1 };
        const std::vector<uint32_t> nr = { 1 };
        const size_t row = 64 * 2, total = 10 * row;
        const msplit_cut c = msplit_part_cut(total, total, row, 1, ne.data(), nr.data(), 1, 3, 1);
        report("rows: the second card's part is one byte range behind the first card's rows", c.count == 1 && c.piece.size() == 1 && c.piece[0].off == 6 * row && c.piece[0].bytes == 3 * row,
               fmt("%zu pieces x %zu passes", c.piece.size(), c.count));
        report("rows: its bytes are its rows", msplit_part_bytes(c) == 3 * row);
        report("rows: the three parts hold every byte once", covers(total, total, row, 1, ne, nr, 3));
    }
    // the same matrix cut by columns 40/24: every row gives each card one run of its columns
    {
        const std::vector<int64_t> ne = { 40, 24 };
        const std::vector<uint32_t> nr = { 1 };
        const size_t row = 64 * 2, total = 10 * row;
        const msplit_cut c = msplit_part_cut(total, row, 2, 1, ne.data(), nr.data(), 1, 2, 1);
        report("columns: the second card reads 10 runs of its 24 columns, a row apart, into rows of its own width",
               c.count == 10 && c.run == row && c.part_run == 48 && c.piece.size() == 1 && c.piece[0].off == 80 && c.piece[0].bytes == 48, fmt("%zu x %zu B, stride %zu -> %zu", c.count, c.part_run, c.run, c.part_run));
        report("columns: the two parts hold every byte once", covers(total, row, 2, 1, ne, nr, 2));
    }
    // a quantized row is cut at its blocks: 32 elements in 18 bytes (Q4_0), 96 columns as 64/32
    {
        const std::vector<int64_t> ne = { 64, 32 };
        const std::vector<uint32_t> nr = { 1 };
        const size_t row = 96 / 32 * 18, total = 5 * row;
        const msplit_cut c = msplit_part_cut(total, row, 18, 32, ne.data(), nr.data(), 1, 2, 1);
        report("columns of a quantized matrix: whole blocks", c.piece.size() == 1 && c.piece[0].off == 36 && c.piece[0].bytes == 18 && covers(total, row, 18, 32, ne, nr, 2));
    }
    // a fused matrix (query, key and value rows in one): cut inside each of its three blocks, a card that holds nothing of the second kind of block, four cards
    {
        const std::vector<int64_t> ne = { 2, 1, 1, 0,   3, 0, 1, 0 };
        const std::vector<uint32_t> nr = { 2, 1 };
        const size_t row = 16 * 4, total = 12 * row;   // 2 x (2 + 1 + 1) + 4 rows
        const msplit_cut c = msplit_part_cut(total, total, row, 1, ne.data(), nr.data(), 2, 4, 2);
        report("a fused matrix: a card's part is one piece of each block it holds rows of", c.piece.size() == 3 && c.piece[0].off == 3 * row && c.piece[1].off == 7 * row && c.piece[2].off == 11 * row &&
               c.piece[1].at == row && msplit_part_bytes(c) == 3 * row);
        report("a fused matrix: the four parts hold every byte once, the empty card none", covers(total, total, row, 1, ne, nr, 4) &&
               msplit_part_bytes(msplit_part_cut(total, total, row, 1, ne.data(), nr.data(), 2, 4, 3)) == 0);
    }
    {   // an answer pays for its change to the parts and back when its tokens save more: no fixed length. Muse Glimmer 30B: 20.98 ms a token whole, 14.83 on the parts, 0.90 s both ways
        report("split: 1024 tokens pay", msplit_pays(1024, 20980, 14830, 900e3));
        report("split: 8 tokens do not", !msplit_pays(8, 20980, 14830, 900e3));
        report("split: the border is where both are equal", !msplit_pays(146, 20980, 14830, 900e3) && msplit_pays(147, 20980, 14830, 900e3));
        report("split: half the way's time, half the tokens", !msplit_pays(73, 20980, 14830, 450e3) && msplit_pays(74, 20980, 14830, 450e3));
        report("split: parts no faster never pay", !msplit_pays(100000, 14000, 14830, 900e3));
        {   // the start's tokens under a power limit that acts after 0.3 s: the settled time counts, not the fastest
            std::vector<double> v(12, 25180.0);
            v.insert(v.end(), 28, 27200.0);
            report("split: the start's time is the settled one", std::fabs(settled_token_us(v) - 27200.0) < 1e-6);
            report("split: one slow token is its own time, none is no time", settled_token_us({ 900e3 }) == 900e3 && settled_token_us({ 100.0, 900e3 }) == 900e3 && settled_token_us({}) == 0.0);
        }
        {   // Muse Glimmer 30B, cards at 280 and 100 W, 12.7k cells: timed at the start 25.18 ms on the parts and 26.03 on whole layers, answered in 27.2 and 26.6
            const double w0 = 26030, p0 = 25180, way = 330e3, c = 12700;
            const auto pick = [&](const msplit_times & m, double cells) { return msplit_pays(1024, m.at(false, cells, w0), m.at(true, cells, p0), way); };
            msplit_times m;
            report("split: before an answer the start's timing decides", pick(m, c));
            m.ran(true, c, 27200);
            report("split: the parts ran slower than whole layers were timed: whole layers next", !pick(m, c));
            m.ran(false, c, 26600);
            report("split: and it stays there, both measured", !pick(m, c) && !pick(m, c + 1000));
            report("split: a longer KV is another length: the parts' longest time so far against whole layers'", m.at(true, 40000, p0) == 27200 && m.at(false, 40000, w0) == 26600);
            report("split: a shorter one goes by the start's timing", m.at(true, 100, p0) == p0 && pick(m, 100));
            m.ran(false, c, 21000);   // 09:01, both cards at 280 W
            report("split: the limit is gone: the parts are tried again by the start's timing", m.at(true, c, 14830) == 14830);
            msplit_times d;           // by day the first answer confirms the start's timing
            d.ran(true, c, 15100);
            report("split: the winner stays", msplit_pays(1024, d.at(false, c, 20980), d.at(true, c, 14830), way));
        }
        report("split: an unknown length or time leaves the start's pick", msplit_pays(0, 20980, 14830, 900e3) && msplit_pays(8, 0, 14830, 900e3) && msplit_pays(8, 20980, 0, 900e3) && msplit_pays(8, 20980, 14830, 0));
    }
}

static void test_outputs_rows() {
    printf("graph bytes carry the logits of the pass's outputs (Inkling 2 Mini PPL, 2026-11-28)\n");
    // second call of the chunk (-c 18432, -b 8192): outputs from position 9216 on. Pass 1 (2731 tokens at positions 8192..) held 1707 output rows and borrowed 2914.8 MiB;
    // the pool then lent 3399.9 MiB. The row is the vocabulary's f32 logits at least: 201024 x 4 bytes (the start-up reserve measures the real figure, more with copies).
    const double MiB = 1048576.0, row = 201024.0 * 4.0, lend = 3399.9 * MiB, tok = 2731, seen = 2914.8 * MiB;
    const double old_est = seen;                                                   // the rule before: the size as it was measured
    const double est = ppx_need_for_outputs(seen, 1707, row, tok, 7168);            // a pass at the end of the call: all its tokens are outputs
    report("old rule: the 2731-token pass fits the lend (the miss)", old_est <= lend, fmt("%.1f MiB", old_est / MiB));
    report("new rule: the pass at the call's end no longer fits: planned smaller", est > lend || est > old_est + 1000 * row * 0.99, fmt("%.1f MiB", est / MiB));
    report("a call with one output (a server request): the size stays as measured", std::fabs(ppx_need_for_outputs(seen, 1, row, tok, 1) - seen) < 1.0);
    report("a call without outputs on this pass's tokens: smaller than measured", ppx_need_for_outputs(seen, 1707, row, tok, 0) < seen);
}

static void test_split_points_without_copies() {
    printf("a split pass's sizes leave out the dense split's copies (Qwen3.6 squeezed pf60k request 2, 2026-12-15, --moe log=w on CUDA1)\n");
    // the split layout's graphs at 68276 cells, measured from the start of the buffer (the copies, 798 MiB, in front): the cap charged the copies again as mirror_b
    struct seg { size_t base = 0, B = 0; int n = 0, pcls = 0; };
    struct pool { std::vector<int> kvt; std::vector<seg> segs; size_t span = 0, kv_h = 0, kv_fixed = 0, kv_row = 0, floor_end = 0, tail_end = 0, kv_start = 0; } ap;
    ap.span = ap.tail_end = ap.floor_end = 1541210112;   // the logged lend potential (no zone in this stand-in: the potential is the span)
    const size_t mirror = 836763648;
    const std::vector<std::pair<int32_t, size_t>> logged = { { 2160, 1313057310 }, { 2272, 1314527262 }, { 5664, 1868755230 }, { 5728, 1942923038 } };
    std::vector<ppx_own_pt> own;
    for (const auto & p : logged) { own.push_back({ p.first, ppx_own_bytes(p.second, mirror) }); }
    double a = 0.0, b = 0.0;
    ppx_own_line l;
    const bool l1 = ppx_lend_line(logged, a, b), l2 = ppx_lend_line(own, l);
    const double a2 = l.a, b2 = l.b;
    const unsigned old_cap = l1 ? kvz_pass_cap(ap, 68276, 8384, a, b, 1, mirror) : 0, cap = l2 ? kvz_pass_cap(ap, 68276, 8384, a2, b2, 1, mirror) : 0;
    report("old rule: copies in the points and in mirror_b: the cap falls to its floor of 64", old_cap == 64, fmt("cap %u, a %.0f MB", old_cap, a / 1e6));
    report("new rule: the cap is a real pass size and its estimate fits the room", cap >= 2048 && (double) mirror + a2 + b2 * cap <= (double) ap.span, fmt("cap %u, a %.0f MB", cap, a2 / 1e6));
}

static void test_cap_admits_what_ran() {
    printf("round trip: a pass that ran, recorded and fed back through the cap at the same room, is admitted again (any copies in front, any sizes)\n");
    // the class of bug: a size recorded in one frame (from the pool start, the copies inside) and charged in another (the copies added again as mirror_b)
    struct seg { size_t base = 0, B = 0; int n = 0, pcls = 0; };
    struct pool { std::vector<int> kvt; std::vector<seg> segs; size_t span = 0, kv_h = 0, kv_fixed = 0, kv_row = 0, floor_end = 0, tail_end = 0, kv_start = 0; } ap;
    std::mt19937_64 rng(7);
    int bad = 0, n = 0;
    std::string why;
    for (int it = 0; it < 2000; ++it, ++n) {
        const double fixed = std::uniform_real_distribution<double>(20e6, 400e6)(rng), per = std::uniform_real_distribution<double>(50e3, 400e3)(rng);
        const size_t base = it % 3 == 0 ? 0 : (size_t) std::uniform_real_distribution<double>(100e6, 1500e6)(rng);
        const int32_t t1 = 256 + (int32_t) (rng() % 4096), t2 = t1 + 512 + (int32_t) (rng() % 4096);
        // what the record sees: stage_off from the pool start, the copies in front
        std::vector<ppx_own_pt> pts;
        for (int32_t t : { t1, t2 }) { pts.push_back({ t, ppx_own_bytes(base + (size_t) (fixed + per * t), base) }); }
        ppx_own_line l;
        if (!ppx_lend_line(pts, l)) { continue; }
        const double a = l.a, b = l.b;
        // the other direction: the lend from the pool start the line gives back for a measured size is what that graph lent (the zone layout, the lend-ahead)
        const double back = ppx_at_start(l.own((double) t2), base), meas = (double) base + fixed + per * t2;
        if (std::fabs(back - meas) > 1e-6 * meas + 64.0) { ++bad; if (why.empty()) { why = fmt("lend from the start %.0f MB, measured %.0f MB", back / 1e6, meas / 1e6); } }
        ap.span = ap.tail_end = ap.floor_end = base + (size_t) (fixed + per * t2) + 1;   // exactly the room the larger pass had
        const unsigned cap = kvz_pass_cap(ap, 4096, 65536, a, b, 1, base);
        if (cap + 32 < (unsigned) t2) { ++bad; if (why.empty()) { why = fmt("base %zu MB: ran %d tokens, cap %u", base / 1000000, t2, cap); } }
    }
    report("every recorded pass is admitted at the room it ran with", bad == 0, bad ? why : fmt("%d cases", n));
}

static void test_floor_fallback() {
    printf("no silent floor: a cap on its floor yields to a pass that ran at as many cells (bughotspots.md, the pass cap)\n");
    // bug N's numbers: request 1's passes ran with 1238 MB of room; request 2 has 700 MB
    const std::vector<ppx_ran> ran = { { 2272, 68276, 650e6 }, { 5728, 68276, 1238e6 }, { 8384, 20000, 600e6 } };
    report("floor, passes ran at these cells with no more room: the largest of them (2272)", ppx_floor_fallback(64, 64, 8384, ran, 68272, 700e6) == 2272);
    report("stale: the 5728 pass ran with more room than now, it proves nothing", ppx_floor_fallback(64, 64, 8384, ran, 68272, 1000e6) == 2272);
    report("same room as request 1: the 5728 pass counts", ppx_floor_fallback(64, 64, 8384, ran, 68272, 1238e6) == 5728);
    report("floor, nothing ran at these cells: the floor stays", ppx_floor_fallback(64, 64, 8384, ran, 90000, 2000e6) == 64);
    report("a pass with no recorded room counts for nothing", ppx_floor_fallback(64, 64, 8384, { { 4096, 70000, 0.0 } }, 68272, 2000e6) == 64);
    report("not on the floor: the cap stands", ppx_floor_fallback(3680, 64, 8384, ran, 68272, 700e6) == 3680);
    report("never above the micro-batch", ppx_floor_fallback(64, 64, 2048, ran, 68272, 700e6) == 2048);
}

static void test_missing_rate_not_free() {
    printf("missing inputs are never 0: a link with no measured rate is not a free upload (bughotspots.md)\n");
    report("own rate measured: it", ppx_rate_known(12.0, { 3.0 }) == 12.0);
    report("own missing: the slowest other measured link", ppx_rate_known(0.0, { 12.0, 3.0, 0.0 }) == 3.0);
    report("nothing measured: missing (-1), not 0", ppx_rate_known(0.0, { 0.0 }) < 0.0 && ppx_rate_known(-1.0, {}) < 0.0);
    report("an upload at a missing rate is -1, never 0 us", ppx_upload_us(1e9, -1.0) < 0.0 && ppx_upload_us(1e9, 0.0) < 0.0);
    report("an upload at a known rate", std::fabs(ppx_upload_us(12e9, 12.0) - 1e6) < 1e-6);
}

static void test_rising_floor() {
    printf("a floor that can rise: the lower envelope of one-sided noisy samples, following the machine when it gets slower or faster\n");
    std::mt19937_64 rng(5);
    std::exponential_distribution<double> ex(1.0);
    const double v = 1000.0, s = 50.0;   // true value, mean excess (the chain's compute per token and its contention noise, us; any scale works: all relative)
    ppx_floor f;
    double err = 0.0; int cnt = 0;
    for (int i = 0; i < 10000; ++i) { ppx_floor_add(f, v + s * ex(rng)); if (i >= 100) { err += f.m - v; ++cnt; } }
    report("steady machine: the floor's mean error stays under the mean excess (it tracks the envelope, not the mean)", err / cnt < s, fmt("%.1f vs %.1f", err / cnt, s));
    ppx_floor g = f;
    ppx_floor_add(g, 1.6 * v);
    report("one outlier does not move it", g.m == f.m);
    int took = -1;
    for (int i = 0; i < 2000 && took < 0; ++i) { ppx_floor_add(g, 1.6 * v + s * ex(rng)); if (g.m >= 1.6 * v) { took = i + 1; } }
    report("60% slower: the floor follows", took > 1 && took < 2000, fmt("after %d samples", took));
    double err2 = 0.0; for (int i = 0; i < 1000; ++i) { ppx_floor_add(g, 1.6 * v + s * ex(rng)); err2 += g.m - 1.6 * v; }
    report("and then tracks the new envelope", err2 / 1000.0 < s, fmt("%.1f", err2 / 1000.0));
    ppx_floor_add(g, 0.7 * v);
    report("faster: it falls at once", g.m == 0.7 * v);
    ppx_floor z; ppx_floor_add(z, 0.0); ppx_floor_add(z, -1.0);
    report("no sample, a 0 or a negative: no floor (0)", z.m == 0.0);
}

static void test_compute_known() {
    printf("the compute a call is priced with: the first known figure, never a silent 0\n");
    {   // MiMo V2.6, one build, two starts: the 2-token pass after the first (ms), then 4 and 31 tokens as the good start took them
        bool ok = true;
        for (const auto & a : { std::pair<double, double>{ 8.45, 7.02 }, std::pair<double, double>{ 7.4, 7.46 } }) {
            ppx_dec_parts d = { 0.0, 1.0, -1.0 };
            ppx_dec_learn(d, 2.0, 68.5, a.first, a.second);
            const auto t = [&](double d0, double ch) { return std::max(0.0, d.f) + d0 * (d.ratio > 0.0 ? d.ratio : 1.0) + ch * d.kc; };
            ok &= std::fabs(t(96.0, 14.9) / 154.9 - 1.0) < 0.15 && t(469.0, 115.7) < 1.5 * 474.5;
        }
        report("a first small decode-chain pass teaches its fixed part, not a factor", ok);
        ppx_dec_parts d = { 0.0, 1.0, -1.0 };
        ppx_dec_learn(d, 15000.0, 2000.0, 100.0, 1000.0);
        report("a long first pass teaches the chunks, no fixed part", d.f < 0.0 && d.kc > 1.0);
    }
    report("stream measured wins", ppx_compute_known(5.0, 7.0, 9.0) == 5.0);
    report("chain when no stream", ppx_compute_known(0.0, 7.0, 9.0) == 7.0);
    report("the chain's rest only lowers the calculation (ERNIE's first pass, 128 tokens)", ppx_compute_known(0.0, 9395.2, 241.4) == 241.4);
    report("the chain's rest alone", ppx_compute_known(0.0, 7.0, 0.0) == 7.0);
    report("the calculated one on a first call (it was 0 with staging on)", ppx_compute_known(0.0, 0.0, 9.0) == 9.0);
    report("none known: -1, not 0", ppx_compute_known(0.0, 0.0, 0.0) == -1.0);
}

static void test_dec_fixed_known() {
    printf("the decode chain's fixed part a call is priced with: learned, else the measured graph host time, never a silent 0 before its first call\n");
    report("learned wins", ppx_dec_fixed_known(30000.0, 120000.0) == 30000.0);
    report("a learned 0 stays 0 (it was measured)", ppx_dec_fixed_known(0.0, 120000.0) == 0.0);
    report("not learned yet: the graph host time (Qwen3.8 qn_iq4xs log: graph_us 124501)", ppx_dec_fixed_known(-1.0, 124501.0) == 124501.0);
    report("neither known: 0", ppx_dec_fixed_known(-1.0, 0.0) == 0.0);
}

static void test_cap_with_entries() {
    printf("the stream pass cap with further chunk entries: smaller, on the step, and 0 when under the least pass (never a pass the pool was not shown to hold)\n");
    report("no further entries: the pool cap", ppx_cap_with_entries(4096, 1e5, 0, 4096, 64) == 4096);
    report("no bytes known: the pool cap", ppx_cap_with_entries(4096, 0.0, 2, 4096, 64) == 4096);
    report("pool cap 0 stays 0", ppx_cap_with_entries(0, 1e5, 2, 4096, 64) == 0);
    const uint32_t r = ppx_cap_with_entries(4096, 1e5, 2, 4096, 64);   // 1e5 / (1e5 + 2 x 4096 x 4) of 4096
    report("two entries shrink it by b / (b + 2 x embd x 4), on 32", r == (uint32_t) (4096.0 * 1e5 / (1e5 + 32768.0)) / 32 * 32, fmt("%u", r));
    report("under the least pass: 0, this chunk count does not fit", ppx_cap_with_entries(96, 1e4, 8, 8192, 64) == 0);
    report("the bare value without a least pass", ppx_cap_with_entries(96, 1e4, 8, 8192, 0) == 0 || ppx_cap_with_entries(96, 1e4, 8, 8192, 0) < 64);
}

static void test_refused_pass() {
    printf("the pass after a refusal: the pool's ratio, else the fit estimate, else a bisection; always smaller, on the step, never under the least pass\n");
    report("the pool's ratio: 12288 of 16384 with room 3/4 of the need", ppx_refused_pass(16384, 4000, 3000, 0, 64, 32) == 12288);
    report("no numbers: the fit estimate at these cells", ppx_refused_pass(16384, 0, 0, 9000, 64, 32) == 8992);
    report("the estimate admits the refused size: half", ppx_refused_pass(16384, 0, 0, 20000, 64, 32) == 8192);
    report("room just under the need: still one step smaller", ppx_refused_pass(16384, 1000, 999, 0, 64, 32) == 16352);
    report("never under the least pass", ppx_refused_pass(96, 0, 0, 0, 64, 32) == 64);
    bool ok = true;
    for (uint32_t n = 96; n <= 65536; n += 97) { const uint32_t u = ppx_refused_pass(n, 0, 0, 0, 64, 32); ok = ok && u < n && u >= 64 && u % 32 == 0; }
    report("every size from 96 up: smaller, a multiple of the step, at least the least pass", ok);
}

static void test_bisect_cells() {
    printf("the slot limit's bisection over cells (kv-tail cap): the most whole pads a monotone fit admits, never more\n");
    std::mt19937_64 rng(11);
    int bad = 0; std::string why;
    for (int it = 0; it < 5000; ++it) {
        const size_t pad = (size_t) 1 << (rng() % 9), cap = rng() % 300000, lim = rng() % 320000;
        const auto fits = [&](size_t c) { return c <= lim; };
        const size_t got = kvz_bisect_cells(cap, pad, fits);
        const size_t want = std::min(cap, lim) / pad * pad;   // what a linear scan over pads finds (closed form: the test stays fast)
        if (got != want || got % pad != 0 || got > cap) { ++bad; if (why.empty()) { why = fmt("pad %zu cap %zu lim %zu: got %zu want %zu", pad, cap, lim, got, want); } }
    }
    report("equals a scan over pads, in whole pads, never above the cap (5000 random cases)", bad == 0, why);
    report("nothing fits: 0 (the caller warns)", kvz_bisect_cells(4096, 256, [](size_t) { return false; }) == 0);
    report("pad 0: 0, no endless loop", kvz_bisect_cells(4096, 0, [](size_t) { return true; }) == 0);
}

static void test_no_zone_cap() {
    printf("a pool without a KV zone caps the pass too (Inkling 2 Mini PPL, 2026-11-28, --moe log=w)\n");
    // call 1 of the chunk (no outputs) lent 2752 tokens: 1159.4 + 61.7 MiB, 2688 tokens: 1161.1 + 60.2 MiB; the graph holds 1151 KiB per output row (start-up reserve).
    // Call 2 (8192 tokens, 7168 outputs) was planned as passes of 2731: its last pass (2730 outputs) needed 4226.5 MiB, the pool (no KV zone in it) spans 3717.9 MiB.
    struct seg { size_t base = 0, B = 0; int n = 0, pcls = 0; };
    struct pool { std::vector<int> kvt; std::vector<seg> segs; size_t span = 0, kv_h = 0, kv_fixed = 0, kv_row = 0, floor_end = 0, tail_end = 0, kv_start = 0; } ap;   // the kv-zone templates read these; kvt empty: no zone
    const double MiB = 1048576.0, row = 1151.0 * 1024.0;
    ap.span = ap.tail_end = ap.floor_end = 3898506368;   // no ring reserve: the floor at the tail, as the layout sets it
    std::vector<std::pair<int32_t, size_t>> pts;
    for (auto m : { std::pair<int32_t, double>{ 2688, 1161.1 + 60.2 }, { 2752, 1159.4 + 61.7 } }) {
        pts.push_back({ m.first, (size_t) ppx_need_for_outputs(m.second * MiB, 0, row, m.first, 7168) });
    }
    double a = 0.0, b = 0.0;
    const bool line = ppx_lend_line(pts, a, b);
    const unsigned old_cap = 3680;                                   // the rule before: no zone, the pass was not capped (pp_cap_to_pool returned ub)
    const unsigned cap = line ? kvz_pass_cap(ap, 16384, 3680, a, b, 1, 0) : 0;
    const uint32_t passes = (8192 + cap - 1) / std::max(1u, cap), pass = (8192 + passes - 1) / passes;
    report("old rule: the 2731-token pass is planned, its graph (4226.5 MiB measured) does not fit the 3717.9 MiB pool", old_cap >= 2731 && 4226.5 * MiB > (double) ap.span, fmt("cap %u", old_cap));
    report("new rule: the cap is below 2731 and its estimate fits the pool", line && cap < 2731 && a + b * cap <= (double) ap.span, fmt("cap %u, a %.0f MiB, b %.3f MiB/token", cap, a / MiB, b / MiB));
    // the run's own later sizes at all-output passes (independent of the inputs above): 1639 tokens 2532.7 MiB, 1024 tokens 1585.2 MiB: a line through them at the planned pass
    const double real = 1585.2 + (2532.7 - 1585.2) / (1639 - 1024) * (pass - 1024.0);
    report("the planned equal pass fits by the run's all-output graphs", real * MiB <= (double) ap.span, fmt("%u passes of %u: %.0f MiB", passes, pass, real));
}

static void test_no_zone_floor() {
    printf("a pool without a KV zone keeps the stream's ring floor too (kd2-tail0, kd2-tm0: Qwen3.8 IQ4_XS, simulated 8 GiB card, 2026-11-30)\n");
    // CUDA0 with kv-tail=0 or kv-token-major=0: the KV in its own buffer, no zone in the pool. The classes in memory order, the fewest layers first: 1 layer of
    // IQ4_XS up and gate with Q8_0 down (a grid over the pool), 4 layers of IQ3_S with Q8_0 down (a grid), 43 layers of IQ3_S with IQ4_NL down (its last blocks
    // the tail area); 512 experts a layer, the block bytes are poolx_block_class of the GGUF's slices. A request of 15482 tokens to 15486 cells was planned as
    // 2 passes of at most 8544 (8416 in kd2-tm0) with a layer in 1 chunk, the ring floor 1708 MiB short of the tail: the 7936-token pass's graph took 808 (801)
    // class-0 blocks in front of the tail area and left 130 for a layer of 512, "cstream: layer 0 finds too few blocks for its experts". The graph line is the
    // start-up probes': 5856 tokens 1637.1 + 162.3 MiB, 8608 tokens 2406.2 + 238.1 MiB; the micro-batch 8608.
    struct R { int32_t E, gn; size_t B, gbase; };
    struct seg { size_t base = 0, B = 0; int n = 0, pcls = 0; };
    struct pool { std::vector<int> kvt; std::vector<seg> segs; size_t span = 0, kv_h = 0, kv_fixed = 0, kv_row = 0, floor_end = 0, tail_end = 0, kv_start = 0; };   // kvt empty: no zone
    struct shape { const char * name; int n[3], gn[3], tail; double pool_mib; int lent0; };
    const shape runs[2] = { { "kd2-tail0", { 78, 96, 1032 }, { 798, 776, 1032 },  94, 2862.3, 808 },
                            { "kd2-tm0",   { 79, 100, 1075 }, { 798, 775, 1075 }, 144, 2974.0, 801 } };
    const double MiB = 1048576.0;
    const size_t B[3] = { 3483776, 3231360, 2344320 };
    const int    E = 512;
    double a = 0.0, b = 0.0;
    const bool line = ppx_lend_line({ { 5856, (size_t) ((1637.1 + 162.3) * MiB) }, { 8608, (size_t) ((2406.2 + 238.1) * MiB) } }, a, b);
    for (const auto & r : runs) {
        pool ap; std::vector<R> rc; size_t at = 0;
        for (int i = 0; i < 3; ++i) { seg s; s.base = at; s.B = B[i]; s.n = r.n[i]; s.pcls = i; ap.segs.push_back(s); rc.push_back({ E, r.gn[i], B[i], at }); at += (size_t) r.n[i] * B[i]; }
        ap.tail_end = ap.span = at - (size_t) r.tail * B[2];   // the tail area's start: the lend, the ring and a zone stop there
        size_t fe1 = 0;
        const bool ring1 = ppx_ring_floor(rc, ap.segs, ap.tail_end, 1, fe1);
        const int  hi0   = ppx_ring_hi(rc[2], ap.tail_end);   // class 0's blocks in front of the tail area (the logged pool adds the 4096-byte read-past tail)
        report(fmt("%s: the run's layout (pool, 1-chunk ring, class 0's blocks left by the lend)", r.name).c_str(),
               line && ring1 && std::lround((at + 4096) / MiB * 10) == std::lround(r.pool_mib * 10) && std::lround((ap.tail_end - fe1) / MiB) == 1708 && hi0 - r.lent0 == 130,
               fmt("pool %.1f MiB, ring %.0f MiB, %d - %d lent = %d", (at + 4096) / MiB, (ap.tail_end - fe1) / MiB, hi0, r.lent0, hi0 - r.lent0));
        ap.floor_end = fe1;   // the call's pick in force (cs_ring_apply)
        const unsigned cap1 = kvz_pass_cap(ap, 15486, 8608, a, b, 1, 0);
        const size_t   lend = (size_t) (a + b * cap1);
        const int      left = hi0 - poolx_lend_blocks(ap.segs[2], lend);
        report(fmt("%s: a layer in 1 chunk: the run's 7936-token pass is above the cap", r.name).c_str(), cap1 < 7936, fmt("cap %u", cap1));
        report(fmt("%s: a layer in 1 chunk: the capped pass leaves class 0 a layer's blocks", r.name).c_str(), left >= E,
               fmt("lend %.0f MiB, %d blocks left for %d", lend / MiB, left, E));
        // every chunk count a call may pick (cs_cand): the capped pass ends in front of that count's floor, behind which every class holds an entry (ppx_ring_floor)
        bool all = true; std::string why;
        for (int N : { 1, 2, 3, 4, 6, 8 }) {
            size_t fe = 0;
            if (!ppx_ring_floor(rc, ap.segs, ap.tail_end, N, fe)) { all = false; why += fmt(" %d: no floor;", N); continue; }
            ap.floor_end = fe;
            const unsigned cap = kvz_pass_cap(ap, 15486, 8608, a, b, 1, 0);
            all = all && a + b * cap <= (double) fe;
            why += fmt(" %d: %u, %.0f of %.0f MiB;", N, cap, (a + b * cap) / MiB, fe / MiB);
        }
        report(fmt("%s: every chunk count: the capped pass stays in front of its floor", r.name).c_str(), all, why);
    }
}

static void test_call_lend_keep() {
    printf("a call starts with the lend of its own pass, not the call before's (Inkling 2 Mini PPL, 2026-11-28)\n");
    // The abort (ppl_lend_fix3, chunk 2's first call): class 0 has 624 blocks in [812.5, 3717.9) MiB, 519 of them lent (68 + 451 under another class's), 105 claimable,
    // and a layer needs a run of 128 ("no run of 128 blocks in class 0"). That call's pass (2752 tokens, no logits rows) measured 1159.4 + 61.7 MiB.
    const double MiB = 1048576.0, c0 = 812.5, blk = (3717.9 - c0) / 624.0;
    const int lent0 = 68 + 451, claimable = 105, layer = 128;
    const double kept = c0 + lent0 * blk, pass = 1159.4 + 61.7;
    auto takeable = [&](double lend) { return claimable + lent0 - (int) std::ceil(std::max(0.0, lend - c0) / blk); };   // blocks back from the lend join the claimable ones
    const double keep = (double) ppx_call_lend_keep((size_t) (kept * MiB), (size_t) (pass * MiB), 0) / MiB;
    report("the lend this call starts with leaves a layer's blocks", takeable(keep) >= layer, fmt("lend %.0f MiB: %d blocks for a layer of %d (kept as before: %d)", keep, takeable(keep), layer, takeable(kept)));
    // Nano + MTP, card 2 (MiB): the last pass's own bytes estimated 721.7, measured 711.4 behind the draft's 14.4
    report("a call's first pass lends what its last one takes, the draft's area in front included",
           ppx_at_start(721.7, 0) < 711.4 + 14.4 && ppx_at_start(721.7 * MiB, ppx_call_front(0, (size_t) (14.4 * MiB))) >= (711.4 + 14.4) * MiB);
    report("a bigger pass keeps the lend; an unknown pass keeps it", ppx_call_lend_keep(100, 200, 10) == 100 && ppx_call_lend_keep(100, 0, 10) == 100);
    report("never below a decode graph's lend", ppx_call_lend_keep(100, 5, 10) == 10);
}

static void test_ssd_rate() {
    printf("a stream call's SSD rate counts every pass's bytes (8 GB laptop Qwen3.8 14k, 2026-11-28)\n");
    // the 8 GB laptop 4060L, b17211, request 2 (row 37327): 5 stream passes of ~50 GB from the SSD each in 146.4 s, the RAM pool readers at 1.75 GB/s.
    const double g = ppx_ssd_rate_gbs(50e9, 5.0, 146.4e6);
    report("the measured rate is near the readers' 1.75 GB/s", g > 1.5 && g < 2.0, fmt("%.2f GB/s", g));
    report("one pass over its own time is that pass's rate", std::fabs(ppx_ssd_rate_gbs(50e9, 1.0, 29e6) - 50.0 / 29.0) < 1e-9);
    report("no time or no bytes: 0", ppx_ssd_rate_gbs(0, 3, 1e6) == 0.0 && ppx_ssd_rate_gbs(1e9, 3, 0) == 0.0);
}

// bug-log 65 class "blocking input write over a running graph": a pipelined card's first blocking input write of a graph waits for the copy index's last user,
// and after a layout change without a drain (re-plan, stored plan of another shape) also for the graph just before, whose memory the new layout may reuse
static void test_first_wait_copies() {
    int w[2];
    bool ok = ggml_backend_sched_first_wait_copies_fork(1, 0, 0, true, w) == 0;                       // no pipeline: the stock drain elsewhere
    ok = ok && ggml_backend_sched_first_wait_copies_fork(2, 1, 0, false, w) == 1 && w[0] == 1;          // same layout: only the copy index
    ok = ok && ggml_backend_sched_first_wait_copies_fork(2, 1, 0, true, w) == 2 && w[0] == 1 && w[1] == 0;   // new layout: the graph before too
    ok = ok && ggml_backend_sched_first_wait_copies_fork(4, 3, 2, true, w) == 2 && w[1] == 2;
    ok = ok && ggml_backend_sched_first_wait_copies_fork(2, 0, 0, true, w) == 1;                        // the first graph: no graph before
    ok = ok && ggml_backend_sched_first_wait_copies_fork(2, 1, -1, true, w) == 1;
    // every layout change without a drain waits for every graph that may still run on the card: with n_copies graphs in flight at most, the two newest
    for (int nc = 2; nc <= 4 && ok; ++nc) {
        for (int cur = 0; cur < nc && ok; ++cur) {
            const int prev = (cur + nc - 1) % nc;
            const int n = ggml_backend_sched_first_wait_copies_fork(nc, cur, prev, true, w);
            bool has_cur = false, has_prev = false;
            for (int k = 0; k < n; ++k) { has_cur |= w[k] == cur; has_prev |= w[k] == prev; }
            ok = has_cur && has_prev;
        }
    }
    if (!ok) { printf("FAIL test_first_wait_copies\n"); n_failed++; } else { printf("ok   test_first_wait_copies\n"); }
}

// GLM 5.3 on 8 GB, 3178 tokens: the chunk and pass counts that ran keep their measured times
static void test_run_miss() {
    const uint32_t cap[5] = { 1088, 2272, 2784, 3200, 3264 };
    const int chunks[5] = { 2, 3, 4, 6, 8 }, extra[5] = { 1, 2, 3, 5, 7 };
    const double wait[5] = { 1.0, 0.14, 0.07, 0.07, 0.0 };
    double us[5], miss[5];
    std::vector<ppx_run> runs;
    const auto pick = [&] {
        (void) ppx_pick_chunks(3178, cap, extra, 5, 4041e3, 3887, 389, us, nullptr, wait);
        ppx_run_miss(runs, 3178, cap, chunks, us, 5, miss);
        return ppx_pick_chunks(3178, cap, extra, 5, 4041e3, 3887, 389, us, nullptr, wait, miss);
    };
    ppx_run_add(runs, { 3178, 6, 1, 18.9e6 });
    const int b2 = pick();
    ppx_run_add(runs, { 3178, 3, 2, 24.2e6 });
    const int b3 = pick();
    const bool other = miss[2] > 1.4 && miss[0] == 1.0;   // 4 chunks, 2 passes as well: the same miss; 3 passes never ran
    ppx_run_add(runs, { 3170, 3, 2, 12.0e6 });            // run again at about this size: the new time counts
    const int b4 = pick();
    // a prompt of another length: without the costs it tried the 2 passes again, with them it takes their miss at 3178; far off (6400) nothing carries over
    std::vector<ppx_run> seen;
    ppx_run_add(seen, { 3178, 6, 1, 18.9e6 });
    ppx_run_add(seen, { 3178, 3, 2, 22.6e6 });
    const ppx_costs costs = { extra, 4041e3, 3887, 389, wait };
    {   // GLM 5.4 at token 4096 on one card (100 W, upload 9.96 s a pass, a further part 230 ms at 512 tokens and 295 at 1024 for all layers): measured 512 tokens in 1, 2, 3, 4 parts
        // 11.6, 11.3, 11.6, 11.9 s, 1024 tokens 17.4, 17.8, 18.2, 18.5 s. A further part's price does not follow the token's compute: 10 % of it would be 1.1 and 1.7 s
        const ppx_entry e(65e3 / 512, 165e3);
        const double u4 = ppx_stream_us(1024, 1024, 9.96e6, 17.31e6 / 1024 + 3 * e.tok_us, nullptr, 0.0, 3 * e.pass_us), u1 = ppx_stream_us(1024, 1024, 9.96e6, 17.31e6 / 1024);
        if (std::abs(u4 - u1 - 885e3) > 2e3) { printf("test_run_miss: three further parts of 1024 tokens cost %.0f ms, measured 885\n", (u4 - u1) / 1e3); n_failed++; }
    }
    int bo[2];
    for (int k = 0; k < 2; ++k) {
        (void) ppx_pick_chunks(2900, cap, extra, 5, 4041e3, 3887, 389, us, nullptr, wait);
        ppx_run_miss(seen, 2900, cap, chunks, us, 5, miss, k ? &costs : nullptr);
        bo[k] = ppx_pick_chunks(2900, cap, extra, 5, 4041e3, 3887, 389, us, nullptr, wait, miss);
    }
    ppx_run_miss(seen, 6400, cap, chunks, us, 5, miss, &costs);
    if (bo[0] != 1 || bo[1] != 3 || miss[3] != 1.0) { printf("test_run_miss: other size: picks %d %d, far miss %.2f\n", bo[0], bo[1], miss[3]); n_failed++; }
    {   // GLM 5.3 on 8 GB, 11457 tokens (rows 56424, 56425): 2 passes took 17.1 s, the untried 3 passes (they take 23.1 s) must not win by a bare estimate
        const uint32_t gc[4] = { 4672, 8096, 9056, 9344 };
        const int gk[4] = { 1, 2, 3, 4 }, ge[4] = { 0, 1, 2, 3 };
        const double gw[4] = { 0.14, 0.07, 0.0, 0.0 };
        const ppx_costs gcost = { ge, 4043e3, 803, 80, gw };
        std::vector<ppx_run> gr;
        ppx_run_add(gr, { 11457, 2, 2, 17.1e6 });
        int g[3];
        for (int k = 0; k < 3; ++k) {
            if (k == 2) { ppx_run_add(gr, { 11457, 2, 2, 9.0e6 }); }   // it ran faster than its estimate: nothing is made cheaper by that
            (void) ppx_pick_chunks(11457, gc, ge, 4, 4043e3, 803, 80, us, nullptr, gw);
            ppx_run_miss(gr, 11457, gc, gk, us, 4, miss, &gcost, k > 0);
            g[k] = ppx_pick_chunks(11457, gc, ge, 4, 4043e3, 803, 80, us, nullptr, gw, miss);
        }
        if (g[0] != 0 || g[1] == 0 || miss[0] != 1.0) { printf("test_run_miss: untried pass count: picks %d %d, miss %.2f\n", g[0], g[1], miss[0]); n_failed++; }
    }
    {   // Ergo, 4096 tokens at cell 4096, two cards: a layer in 1 to 6 parts took 12.1, 14.0, 15.7, 18.1, 20.8, 23.6 s, 1 part the last to run; 7 parts were tried next and took 25.6
        const int N = 8;
        const uint32_t ec[N] = { 8032, 10304, 10368, 10016, 9696, 9408, 9120, 8832 };
        const int ek[N] = { 1, 2, 3, 4, 5, 6, 7, 8 }, ee[N] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        const double ew[N] = { 0.08 }, took[6] = { 12.1e6, 14.0e6, 15.7e6, 18.1e6, 20.8e6, 23.6e6 };
        double eu[N], em[N];
        std::vector<ppx_run> er;
        const ppx_entry none(0.0, 0.0, false);   // the start timed no further part
        const auto next = [&](const ppx_entry & e) {
            const ppx_costs ec_costs = { ee, 11.625e6, 519, e, ew };
            (void) ppx_pick_chunks(4096, ec, ee, N, 11.625e6, 519, e, eu, nullptr, ew);
            ppx_run_miss(er, 4096, ec, ek, eu, N, em, &ec_costs, true);
            return ppx_pick_chunks(4096, ec, ee, N, 11.625e6, 519, e, eu, nullptr, ew, em);
        };
        const int first = next(none);
        for (int i = 5; i >= 0; --i) { ppx_run_add(er, { 4096, ek[i], 1, took[i] }); }
        const int after = next(none), seven = next(ppx_entry(0.0));   // the second: a price of nothing, the times of the counts that ran must do
        if (first != 0 || after != 0) { printf("test_run_miss: a further part without a price: %d and %d parts picked, 1 is right\n", first + 1, after + 1); n_failed++; }
        if (seven != 0 || em[6] < 1.9) { printf("test_run_miss: 7 parts, never run, beside 6 at x2.03 of their estimate: priced x%.2f, %d parts picked\n", em[6], seven + 1); n_failed++; }
        // where one part cannot hold the call, the parts that make the passes fewer are still taken without a price (Kimi K3.1: a layer of 5.5 GiB, pools of 6.3 GiB)
        const uint32_t kc[4] = { 64, 1024, 4416, 4544 };
        const int kk = ppx_pick_chunks(4096, kc, ee, 4, 20.5e6, 3000, none);
        if (kk != 2) { printf("test_run_miss: a layer that only fits in parts: candidate %d picked, 2 is right\n", kk); n_failed++; }
    }
    ppx_run_miss(runs, 6000, cap, chunks, us, 5, miss);   // another size: the estimates alone
    if (b2 != 1 || b3 != 3 || !other || b4 != 1 || runs.size() != 2 || miss[1] != 1.0) {
        printf("test_run_miss: picks %d %d %d, runs %zu, miss %.2f\n", b2, b3, b4, runs.size(), miss[1]);
        n_failed++;
    }
}

// The cells a token reads in the layers that see the whole context, measured on the CUDA cards as the share of the full count (every cell up to the pass's
// end). From 1024 queries on the kernel leaves out the masked cells of its own pass, under that it reads them all
static void test_att_rows() {
    printf("Testing the cells a token's attention reads:\n");
    ppx_att_kind full = { 0.0127, 0.0, 0.0 }; full.skip = 1024.0;
    struct row { double pass, before, lo, hi; };
    const double tol = 0.011;   // the table has two digits, and its 0.97 behind 12288 cells stands where the rule says 0.981
    for (const row & m : { row { 512, 0, 1.0, 1.0 }, row { 1024, 0, 0.72, 0.75 }, row { 2048, 0, 0.62, 0.63 }, row { 4096, 0, 0.56, 0.56 }, row { 8192, 0, 0.53, 0.53 },
                           row { 512, 12288, 1.0, 1.0 }, row { 1024, 12288, 0.97, 0.97 }, row { 8192, 12288, 0.81, 0.81 } }) {
        const double share = ppx_att_rows(full, m.pass, m.before + m.pass) / (m.before + m.pass);
        report(fmt("%.0f queries behind %.0f cells: %.2f-%.2f of the full count", m.pass, m.before, m.lo, m.hi).c_str(), m.pass < 1024 ? share == 1.0 : share >= m.lo - tol && share <= m.hi + tol, fmt("%.3f", share));
    }
    {   // between the two measured ends behind 12288 cells the share falls with the pass
        const auto at = [&](double p) { return ppx_att_rows(full, p, 12288 + p) / (12288 + p); };
        report("behind 12288 cells: a longer pass reads a smaller share", at(1024) > at(2048) && at(2048) > at(4096) && at(4096) > at(8192));
    }
    ppx_att_kind win = { 0.069, 1024.0, 512.0 }, whole = { 0.1, 128.0, 1e18 }, gate = { 0.0127, 4096.0, 0.0 };
    win.skip = whole.skip = gate.skip = 1024.0;
    report("a window in blocks of 512 queries: no skipping in a block that short", ppx_att_rows(win, 4096, 20000) == 1024 + 512);
    report("a window that reads its whole pass: the window and half the pass", ppx_att_rows(whole, 4096, 20000) == 128 + 2048 + 256);
    {   // a kind with a measured curve: the samples themselves, a line between them, the last slope behind them; without one the straight line
        ppx_att_kind c = { 0.01, 0.0, 0.0 };
        report("a kind without a curve: its line", std::fabs(ppx_att_us(c, 512, 4000) - 40.0) < 1e-9);
        c.np = 2; c.nc = 2; c.P[0] = 128; c.P[1] = 1024; c.C[0] = 2048; c.C[1] = 8192;
        c.us[0][0] = 128 * 40.0; c.us[0][1] = 128 * 100.0; c.us[1][0] = 1024 * 10.0; c.us[1][1] = 1024 * 70.0;
        report("a kind's curve: its samples", std::fabs(ppx_att_us(c, 128, 2048) - 40.0) < 1e-9 && std::fabs(ppx_att_us(c, 1024, 8192) - 70.0) < 1e-9);
        report("a kind's curve: cells between two samples", std::fabs(ppx_att_us(c, 1024, 5120) - 40.0) < 1e-9);
        report("a kind's curve: a longer pass costs a token less where it was measured so", ppx_att_us(c, 512, 4096) < ppx_att_us(c, 128, 4096) && ppx_att_us(c, 512, 4096) > ppx_att_us(c, 1024, 4096));
        report("a kind's curve: past the last cells its slope", std::fabs(ppx_att_us(c, 1024, 14336) - 130.0) < 1e-9);
    }
    report("past a sparse gate: the gate's cells", ppx_att_rows(gate, 4096, 20000) == 4096);
    bool same = true;   // no skipping: the rule as it was
    for (double until : { 0.0, 128.0, 4096.0 }) { for (double block : { 0.0, 512.0, 1e18 }) { for (double p : { 1.0, 512.0, 1024.0, 3000.0, 16384.0 }) { for (double c0 : { 0.0, 100.0, 5000.0, 50000.0 }) {
        const ppx_att_kind k = { 0.01, until, block };
        const double end = c0 + p, old = until > 0.0 ? std::min(end, until + std::min(p, block)) : end;
        same = same && ppx_att_rows(k, p, end) == old;
    } } } }
    report("a kernel that skips nothing: every cell up to the pass's end, as before", same);
}

// The pass size of a prompt call from the equation's blocks (ppx_pass_pick): fixed part a pass, the way back a token of the largest pass, the attention kinds.
// The numbers are the two-card machine's (RTX 3090): Qwen3.8 27B on a simulated 8 GB card sends 8.0 GiB a pass (0.34 s), its 16 full layers read a cell in 12.7 ns a
// token (whole calls); Gemma 4 31B has 10 full layers and 50 of a 1024-cell window that attend in blocks of 512; DeepSeek has windows of 128 only.
static void test_pass_pick() {
    printf("Testing the calculated pass size of a prompt call:\n");
    const ppx_att_kind q38[1] = { { 0.0127, 0.0, 0.0 } };
    const double up8 = 343600.0, back = 12.6;
    ppx_pick p = ppx_pass_pick(13746, 2, 16384, up8, back, q38, 1);
    report("Qwen3.8, 8 GB, 13.7k tokens: 2 passes", p.k == 2 && p.pass == 6873, fmt("%u passes of %u, %.2f s", p.k, p.pass, p.us / 1e6));
    p = ppx_pass_pick(13746, 2, 4096, up8, back, q38, 1);
    report("the same under a largest pass of 4096: the fewest that fit, 4", p.k == 4 && p.pass == 3437, fmt("%u passes of %u", p.k, p.pass));
    p = ppx_pass_pick(3889, 2, 16384, up8, back, q38, 1);
    report("Qwen3.8, 8 GB, 3.9k tokens: one pass", p.k == 1 && p.pass == 3889, fmt("%u passes of %u", p.k, p.pass));
    p = ppx_pass_pick(13742, 2, 16384, 24000.0, 0.0, q38, 1);
    report("a fixed part of 24 ms (the model whole on the card): passes near 2k", p.k >= 6 && p.k <= 8 && p.pass >= 1700 && p.pass <= 2300, fmt("%u passes of %u", p.k, p.pass));
    report("the prompt's position does not move a full layer's pick", ppx_pass_pick(13746, 0, 16384, up8, back, q38, 1).k == ppx_pass_pick(13746, 50000, 16384, up8, back, q38, 1).k);
    {   // whole calls measured on the simulated 8 GB card: passes of 512 took 20.0 s, of 2016 12.0 s, of 3520 10.9 s (the first with 2 more layers on the card)
        const double a = ppx_passes_us(13746, 2, 512, up8, back, q38, 1).us, b = ppx_passes_us(13746, 2, 2016, up8, back, q38, 1).us, c = ppx_passes_us(13746, 2, 3520, up8, back, q38, 1).us;
        report("the equation orders the measured sizes 512 > 2016 > 3520", a > b && b > c);
        report("2016 against 3520 within 30% of the measured 1.09 s", std::fabs((b - c) / 1e6 - 1.09) < 0.3 * 1.09, fmt("%.2f s", (b - c) / 1e6));
        report("512 against 2016 within 30% of the measured 7.96 s", std::fabs((a - b) / 1e6 - 7.96) < 0.3 * 7.96, fmt("%.2f s", (a - b) / 1e6));
    }
    const ppx_att_kind g4[2] = { { 0.0138, 0.0, 0.0 }, { 0.069, 1024.0, 512.0 } };
    p = ppx_pass_pick(4338, 2, 8192, 612000.0, 25.6, g4, 2);
    report("Gemma 4, 8 GB, 4.3k tokens: one pass (it ran as two under the ceiling of 4096)", p.k == 1, fmt("%u passes of %u", p.k, p.pass));
    p = ppx_pass_pick(13746, 2, 8192, 612000.0, 25.6, g4, 2);
    report("Gemma 4, 8 GB, 13.7k tokens: 2 passes", p.k == 2, fmt("%u passes of %u", p.k, p.pass));
    const ppx_att_kind ds[1] = { { 0.092, 128.0, 256.0 } };
    p = ppx_pass_pick(13746, 2, 8192, 300000.0, 10.0, ds, 1);
    report("windows only: the fewest passes that fit", p.k == 2, fmt("%u passes of %u", p.k, p.pass));
    report("windows only, the whole prompt fits: one pass", ppx_pass_pick(13746, 2, 16384, 300000.0, 10.0, ds, 1).k == 1);
    {   // DeepSeek V4 Flash, 35849 tokens, two RTX 3090: 43 window layers without blocks of queries at 2.35 ns a cell, 75.17 GB of experts a pass over two links of
        // 26.5 GB/s. Whole prompts: 2 passes 113.8 s, 3 passes 89.2-100.3 s, 5 passes 74.2 s, 9 passes 62.7-71.0 s. The fewest that fit (16384) were 3
        const ppx_att_kind dn[1] = { { 0.101, 128.0, 1e18 } };
        const double up = 1.418e6;
        auto at = [&](uint32_t k) { return ppx_passes_us(35849, 0, (35849 + k - 1) / k, up, 0.0, dn, 1).us / 1e6; };
        p = ppx_pass_pick(35849, 0, 16384, up, 0.0, dn, 1);
        report("DeepSeek, 35.8k tokens, no blocks: 8 to 11 passes, not the fewest 3", p.k >= 8 && p.k <= 11, fmt("%u passes of %u", p.k, p.pass));
        report("the equation orders the measured counts 2 > 3 > 5 > 9", at(2) > at(3) && at(3) > at(5) && at(5) > at(9));
        report("2 against 5 passes within 30% of the measured 39.6 s", std::fabs(at(2) - at(5) - 39.6) < 0.3 * 39.6, fmt("%.1f s", at(2) - at(5)));
        report("DeepSeek, 3.8k tokens on a simulated 8 GB card: one pass", ppx_pass_pick(3770, 0, 3770, 2.95e6, 0.0, dn, 1).k == 1);
    }
    {   // ERNIE 5.5 Flash, 12560 tokens, two RTX 3090, the second at 100 W: 37 window layers (15 on the first card at 2.7 ns a cell, 22 on the second at 8.6), 6
        // full ones up to a gate of 4464 cells, 4.6 s of experts a pass. Whole prompts without blocks of queries: 1 pass 47.0-49.4 s, 2 passes 31.8 s. It ran as 1: no kinds
        const double win = 15 * 0.0027 + 22 * 0.0086;
        const ppx_att_kind whole[2] = { { win, 128.0, 1e18 }, { 6 * 0.0027, 4464.0, 0.0 } }, blocks[2] = { { win, 128.0, 256.0 }, { 6 * 0.0027, 4464.0, 0.0 } };
        auto at = [&](uint32_t k) { return ppx_passes_us(12560, 0, (12560 + k - 1) / k, 4.6e6, 0.0, whole, 2).us / 1e6; };
        p = ppx_pass_pick(12560, 0, 16384, 4.6e6, 0.0, whole, 2);
        report("ERNIE, 12.6k tokens, windows that read their whole pass: more than one pass", p.k >= 2 && p.k <= 3, fmt("%u passes of %u", p.k, p.pass));
        report("1 against 2 passes within 30% of the measured 16.4 s", std::fabs(at(1) - at(2) - 16.4) < 0.3 * 16.4, fmt("%.1f s", at(1) - at(2)));
        report("ERNIE with blocks of 256 queries: one pass", ppx_pass_pick(12560, 0, 16384, 4.6e6, 0.0, blocks, 2).k == 1);
    }
    const ppx_att_kind sp[1] = { { 0.0127, 4096.0, 0.0 } };   // a sparse selection: its cells grow up to the gate, then stay
    p = ppx_pass_pick(16384, 8192, 8192, 300000.0, 0.0, sp, 1);
    report("past a sparse gate: the fewest passes that fit", p.k == 2, fmt("%u passes of %u", p.k, p.pass));
    p = ppx_pass_pick(4000, 0, 8192, 24000.0, 0.0, sp, 1);
    report("under the gate with a small fixed part: more, smaller passes", p.k == 2 && p.pass == 2000, fmt("%u passes of %u", p.k, p.pass));
    report("no tokens or no fit: no pick", ppx_pass_pick(0, 0, 4096, up8, back, q38, 1).pass == 0 && ppx_pass_pick(4096, 0, 0, up8, back, q38, 1).pass == 0);
    report("no kind and no fixed part: the fewest passes", ppx_pass_pick(10000, 0, 4096, 0.0, 0.0, nullptr, 0).k == 3);
    {   // the whole plan: every pass's length, all tokens, none above the fit
        const std::vector<uint32_t> v = ppx_pass_plan(13746, 2, 16384, up8, back, q38, 1), w = ppx_pass_plan(13747, 2, 4096, up8, back, q38, 1);
        report("the plan lists every pass: 6873 6873", v.size() == 2 && v[0] == 6873 && v[1] == 6873);
        report("a plan whose last pass is the rest: 3437 3437 3437 3436", w.size() == 4 && w[0] == 3437 && w[3] == 3436 && w[0] + w[1] + w[2] + w[3] == 13747, fmt("%zu passes, last %u", w.size(), w.empty() ? 0 : w.back()));
        report("no tokens: an empty plan", ppx_pass_plan(0, 0, 4096, up8, back, q38, 1).empty());
    }
    std::mt19937_64 rng(g_seed + 77);
    long bad = 0; std::string first;
    auto fail = [&](const std::string & x) { if (bad++ == 0) { first = x; } };
    for (long it = 0; it < g_iters / 20; ++it) {
        const uint32_t n = 1 + (uint32_t) (rng() % 60000), fit = 64 + (uint32_t) (rng() % 16384);
        const double c0 = (double) (rng() % 100000), fx = (double) (rng() % 2000000), bk = (double) (rng() % 50);
        ppx_att_kind k2[2] = { { (double) (rng() % 300) / 10000.0, 0.0, 0.0 }, { (double) (rng() % 1000) / 10000.0, (double) (128 << (rng() % 5)), (double) (rng() % 2 ? 512 : 0) } };
        const ppx_pick a = ppx_pass_pick(n, c0, fit, fx, bk, k2, 2);
        if (a.pass == 0 || a.pass > fit || (uint64_t) a.k * a.pass < n || (uint64_t) (a.k - 1) * a.pass >= n) { fail(fmt("n %u fit %u: %u passes of %u", n, fit, a.k, a.pass)); continue; }
        const uint32_t kf = (n + fit - 1) / fit;
        if (a.us > ppx_passes_us(n, c0, (n + kf - 1) / kf, fx, bk, k2, 2).us + 1e-6) { fail(fmt("n %u fit %u: slower than the fewest passes", n, fit)); }
        if ((n + a.k) / (a.k + 1) >= 64 && a.us > ppx_passes_us(n, c0, (n + a.k) / (a.k + 1), fx, bk, k2, 2).us + 1e-6) { fail(fmt("n %u fit %u: one more pass is faster than the %u picked", n, fit, a.k)); }
        const ppx_pick b = ppx_pass_pick(n, c0, fit, 2.0 * fx + 1000.0, bk, k2, 2);
        if (b.k > a.k) { fail(fmt("n %u fit %u: a larger fixed part gave more passes (%u after %u)", n, fit, b.k, a.k)); }
    }
    report("random prompts: inside the fit, all tokens, never behind the fewest passes or one more pass, fewer passes with a larger fixed part", bad == 0, first);
}

// ---- Every model's own pick at sampled positions
// ----
// the equation written out a second time, pass by pass: the reference the pick is held against
static double pick_ref_us(uint32_t n, double c0, uint32_t p, double fx, double bk, const ppx_att_kind * a, int na) {
    double t = bk * (double) std::min(n, p);
    for (uint32_t s = 0; s < n; s += p) {
        const uint32_t e = std::min(n, s + p);
        t += fx;
        for (int i = 0; i < na; ++i) {
            double rows = c0 + (double) e;   // a layer that sees the whole context: every cell up to the pass's end
            if (a[i].until > 0.0) { rows = std::min(rows, a[i].until + std::min((double) (e - s), a[i].block)); }
            t += (double) (e - s) * a[i].us_cell * rows;
        }
    }
    return t;
}
// every pass count from the fewest that fit, no early stop
static uint32_t pick_ref(uint32_t n, double c0, uint32_t fit, double fx, double bk, const ppx_att_kind * a, int na, double & us) {
    uint32_t best = 0;
    for (uint32_t k = (n + fit - 1) / fit; k <= n; ++k) {
        const uint32_t p = (n + k - 1) / k;
        if (best > 0 && p < 64) { break; }
        const double t = pick_ref_us(n, c0, p, fx, bk, a, na);
        if (best == 0 || t < us) { best = p; us = t; }
    }
    return best;
}
// A model's attention as its load log prints it (the two-card machine RTX 3090: "split planner: attention layers: ..." and "... us per token per cell"): the layers that
// see the whole context, the sliding-window layers and their window, one layer's ns a token per cell
struct pick_model { const char * name; int full, win; double window, layer_ns; };
static const pick_model k_pick_models[] = {
    { "DeepSeek 4 Flash",      0, 43,  128.0, 2.40 }, { "Inkling 2 mini",       8, 40, 1024.0, 0.26 }, { "Qwen4 35B",            10,  0,    0.0, 0.25 },
    { "Qwen3-Next 80B",       12,  0,    0.0, 0.27 }, { "Muse-Glimmer 1.5 30B", 13, 39, 2048.0, 0.25 }, { "OLMoE",                16,  0,    0.0, 0.28 },
    { "MiMo 2.6",              9, 39,  128.0, 0.58 }, { "Ergo",                 16, 48,  512.0, 0.45 }, { "Qwen3.8 27B",          16,  0,    0.0, 0.48 },
    { "Qwen3 30B",            48,  0,    0.0, 0.26 }, { "ERNIE 5.5",             6, 37,  128.0, 2.23 }, { "Gemma 4 31B",          10, 50, 1024.0, 1.38 },
    { "Hy4",                  12, 30,  512.0, 1.33 }, { "Ling 3.2",              9,  0,    0.0, 2.22 }, { "GLM 5.3",              11,  0,    0.0, 2.27 },
    { "MiniMax M3.1",         60,  0,    0.0, 0.42 }, { "Kimi K3.1",            24,  0,    0.0, 3.29 },
};
static int pick_kinds(const pick_model & m, double block, ppx_att_kind * k) {
    int n = 0;
    if (m.full > 0) { k[n].us_cell = m.layer_ns * 1e-3 * m.full; k[n].until = 0.0; k[n].block = 0.0; n++; }
    if (m.win > 0)  { k[n].us_cell = m.layer_ns * 1e-3 * m.win;  k[n].until = m.window; k[n].block = block; n++; }
    return n;
}
// What whole prompt calls took at a forced pass size (real runs of the on-demand list runs/pass-size-sweep-*.csv with --moe pass-pick=0,pass-max=N; not part of the
// commit tests: its rows are this table). The pick must be the measured best, or within the noise two requests of one cell show
struct pick_run { const char * model; uint32_t n, cells0, fit; double fixed_us, back_us_tok; uint32_t pass; double s1, s2; };
static const pick_run k_pick_runs[] = {
    // Qwen3.8 27B, simulated 8 GB card, 13746 tokens (three builds, not one session: to be replaced by the sweep's rows)
    { "Qwen3.8 27B", 13746, 2, 4096, 343600.0, 12.6,  512, 20.0, 20.0 },
    { "Qwen3.8 27B", 13746, 2, 4096, 343600.0, 12.6, 2016, 12.04, 12.04 },
    { "Qwen3.8 27B", 13746, 2, 4096, 343600.0, 12.6, 3520, 10.95, 10.95 },
};
static void test_pass_pick_models() {
    printf("Testing every model's pass pick at sampled positions:\n");
    static const uint32_t ns[]   = { 1500, 4338, 13746, 35830 };            // tokens of the call
    static const double   c0s[]  = { 0.0, 2000.0, 8000.0, 30000.0 };        // cells before it: empty, and deep in the part where a full layer's cost grows
    static const uint32_t fits[] = { 4096, 8192, 16384 };                   // the largest pass that fits
    static const double   fxs[]  = { 24000.0, 343600.0, 612000.0, 4100000.0 };   // a pass's fixed part, us: a model whole on the card (a decode step), 8 and 14 GiB in RAM, experts from a drive
    long bad = 0, n_samples = 0; std::string first;
    for (const pick_model & m : k_pick_models) {
        for (double block : { 256.0, 512.0, 1e18 }) {   // the block the load probe measured for a window layer; none measured: a window layer reads its whole pass
            ppx_att_kind k[2];
            const int nk = pick_kinds(m, block, k);
            // and the model's own borders: inside its window, at its
            // edge, one block past it (from there a window layer's cost is flat)
            std::vector<double> pos(std::begin(c0s), std::end(c0s));
            if (m.win > 0) { for (double c : { 0.5 * m.window, m.window, m.window + std::min(block, 512.0) }) { pos.push_back(c); } }
            for (uint32_t n : ns) { for (double c0 : pos) { for (uint32_t fit : fits) { for (double fx : fxs) {
                const ppx_pick a = ppx_pass_pick(n, c0, fit, fx, 12.6, k, nk);
                double ref_us = 0.0;
                const uint32_t ref = pick_ref(n, c0, fit, fx, 12.6, k, nk, ref_us);
                n_samples++;
                if (a.pass != ref && std::fabs(a.us - ref_us) > 1e-9 * ref_us) {
                    if (bad++ == 0) { first = fmt("%s, %u tokens after %.0f cells, fit %u, fixed %.0f ms, block %.0f: passes of %u (%.3f s), the reference %u (%.3f s)", m.name, n, c0, fit, fx / 1e3, block, a.pass, a.us / 1e6, ref, ref_us / 1e6); }
                }
            } } } }
        }
    }
    report(fmt("%zu models x positions x fits x fixed parts: the pick is the least of every pass count (%ld samples)", sizeof k_pick_models / sizeof k_pick_models[0], n_samples).c_str(), bad == 0, first);
    {   // DeepSeek: sliding windows only, attended in blocks: a token's cost never grows with the pass, so the largest pass that fits, at every position
        ppx_att_kind k[2];
        const int nk = pick_kinds(k_pick_models[0], 256.0, k);
        long off = 0; std::string f1;
        for (uint32_t n : ns) { for (double c0 : c0s) { for (uint32_t fit : fits) { for (double fx : fxs) {
            const ppx_pick a = ppx_pass_pick(n, c0, fit, fx, 0.0, k, nk);   // no way back: its pool holds experts, no weight leaves for a larger pass
            if (a.k != (n + fit - 1) / fit && off++ == 0) { f1 = fmt("%u tokens after %.0f cells, fit %u, fixed %.0f ms: %u passes of %u", n, c0, fit, fx / 1e3, a.k, a.pass); }
        } } } }
        report("DeepSeek (windows of 128 in blocks, no layer that sees the whole context): the largest pass that fits, everywhere", nk == 1 && off == 0, f1);
    }
    {   // a layer that sees the whole context: the pass near sqrt(2 x fixed / cost per cell) wherever the prompt is long enough for it and it fits
        long off = 0; std::string f1;
        for (const pick_model & m : k_pick_models) {
            if (m.full == 0 || m.win > 0) { continue; }
            ppx_att_kind k[2];
            const int nk = pick_kinds(m, 256.0, k);
            for (double fx : fxs) {
                const double p_best = std::sqrt(2.0 * fx / k[0].us_cell);
                if (p_best > 8192.0 || p_best < 256.0) { continue; }
                const ppx_pick a = ppx_pass_pick(35830, 0.0, 16384, fx, 0.0, k, nk);
                if (((double) a.pass < 0.8 * p_best || (double) a.pass > 1.25 * p_best) && off++ == 0) { f1 = fmt("%s, fixed %.0f ms: passes of %u, the formula %.0f", m.name, fx / 1e3, a.pass, p_best); }
            }
        }
        report("a layer that sees the whole context: the pass within a pass count's rounding of sqrt(2 x fixed / cost per cell)", off == 0, f1);
    }
    {   // the runs: per model and prompt, the measured size nearest the pick against the measured best
        long off = 0; std::string f1; int groups = 0;
        const size_t nr = sizeof k_pick_runs / sizeof k_pick_runs[0];
        for (size_t i = 0; i < nr; ++i) {
            const pick_run & r = k_pick_runs[i];
            if (i > 0 && strcmp(k_pick_runs[i - 1].model, r.model) == 0 && k_pick_runs[i - 1].n == r.n && k_pick_runs[i - 1].cells0 == r.cells0) { continue; }   // one group per model and prompt
            const pick_model * m = nullptr;
            for (const pick_model & q : k_pick_models) { if (strcmp(q.name, r.model) == 0) { m = &q; } }
            if (!m) { off++; f1 = fmt("%s: not in the model table", r.model); continue; }
            ppx_att_kind k[2];
            const int nk = pick_kinds(*m, 512.0, k);
            const ppx_pick a = ppx_pass_pick(r.n, (double) r.cells0, r.fit, r.fixed_us, r.back_us_tok, k, nk);
            double best = 0.0, at_pick = 0.0, noise = 0.0; uint32_t near = 0, best_pass = 0;
            for (size_t j = i; j < nr && strcmp(k_pick_runs[j].model, r.model) == 0 && k_pick_runs[j].n == r.n && k_pick_runs[j].cells0 == r.cells0; ++j) {
                const pick_run & q = k_pick_runs[j];
                const double s = std::min(q.s1, q.s2);
                noise = std::max(noise, std::fabs(q.s1 - q.s2) / s);
                if (best == 0.0 || s < best) { best = s; best_pass = q.pass; }
                const uint32_t d = q.pass > a.pass ? q.pass - a.pass : a.pass - q.pass, dn = near > a.pass ? near - a.pass : a.pass - near;
                if (near == 0 || d < dn) { near = q.pass; at_pick = s; }
            }
            groups++;
            if (at_pick > best * (1.0 + noise) + 1e-9 && off++ == 0) {
                f1 = fmt("%s, %u tokens: the pick %u ran (as %u) in %.2f s, passes of %u in %.2f s (noise %.1f%%)", r.model, r.n, a.pass, near, at_pick, best_pass, best, 100.0 * noise);
            }
        }
        report(fmt("measured prompts (%d): the size nearest the pick is the fastest one measured", groups).c_str(), off == 0, f1);
    }
}

// The wait for uploads every pass pays, and the prompts that ran: GLM 5.3 Flash 3.0bit, 11457 tokens, first card 280 W, second 100 W (logs *-glm-5.3-flash-12k-60-records*)
static void test_pass_uploads() {
    printf("the uploads a pass's compute does not hide, and the plans that ran:\n");
    const double one[2] = { 4890.0e3, 12551.24e3 }, cut[2] = { 7845.49e3, 7772.88e3 }, p1[2] = { 2172.0e3, 2395.0e3 };
    const double w1 = ppx_card_wait_us(17698597.0, one, 2, false), w2 = ppx_card_wait_us(11888333.0, cut, 2, true), w3 = ppx_card_wait_us(4305981.0, p1, 2, true);
    report("one card after the other: 0.26 s of 17.7 s without a kernel", std::fabs(w1 - 257.4e3) < 1e3, fmt("%.0f ms", w1 / 1e3));
    report("cut over the cards: 4.04 s of 11.9 s, 1.91 s of a pass of 3456 tokens", std::fabs(w2 - 4042.8e3) < 1e3 && std::fabs(w3 - 1911.0e3) < 1e3, fmt("%.0f and %.0f ms", w2 / 1e3, w3 / 1e3));
    report("one card alone: its wall time less its kernels", ppx_card_wait_us(5.0e6, one, 1, true) == 110.0e3 && ppx_card_wait_us(5.0e6, one, 1, false) == 110.0e3);
    {   // one card: the whole upload is in the price of every pass (4047 ms), so GLM stays in one pass there with and without the wait
        const ppx_att_kind g[1] = { { 0.0641, 9145.0, 0.0, 1024.0 } };
        report("one card, GLM 11457 tokens: one pass", ppx_pass_pick(11457, 0, 16384, 4047.0e3, 0.0, g, 1).k == 1);
    }
    std::vector<ppx_prompt_run> ran;
    ppx_prompt_run_add(ran, 0, 3456, 4305981.0); ppx_prompt_run_add(ran, 3456, 3228, 4477878.0); ppx_prompt_run_add(ran, 6684, 4773, 5884775.0);
    report("three passes in a row are one prompt: 11457 tokens, 14.67 s", ran.size() == 1 && ran[0].n == 11457 && ran[0].lens.size() == 3 && std::fabs(ran[0].us - 14668634.0) < 1.0);
    report("one pass never ran: the estimate decides", ppx_prompt_run_faster(ran, 11457, 0, 1, 16384).empty() && ppx_prompt_run_faster(ran, 11457, 0, 3, 16384).empty());
    ppx_prompt_run_add(ran, 0, 11457, 11888333.0);
    const std::vector<uint32_t> v = ppx_prompt_run_faster(ran, 11457, 0, 3, 16384), l = ppx_prompt_run_faster(ran, 11500, 0, 3, 16384);
    report("three passes picked, one ran faster: one", v == std::vector<uint32_t> { 11457 } && l == std::vector<uint32_t> { 11500 });
    report("one pass picked, the fastest that ran: it stays", ppx_prompt_run_faster(ran, 11457, 0, 1, 16384).empty());
    report("another size, another place or no room: the estimate decides", ppx_prompt_run_faster(ran, 32679, 0, 3, 16384).empty() && ppx_prompt_run_faster(ran, 11457, 20000, 3, 16384).empty() && ppx_prompt_run_faster(ran, 11457, 0, 3, 8192).empty());
}

// A graph built before a weight or the KV moved never runs. Glimmer 30B on two 8 GB cards: a weight left its block at each of five builds, the fifth graph ran
// all the same and read the old block: NaN from the first matmul of the second card on
static void test_graph_next() {
    const size_t n_weights = 728;
    for (int k = 0; k <= (int) n_weights; ++k) {   // k builds with a move each, then one without
        int attempt = 0;
        while (graph_next_fork(attempt, attempt < k, false, n_weights) == GRAPH_AGAIN) { attempt++; }
        assert(attempt == k && graph_next_fork(attempt, false, false, n_weights) == GRAPH_RUN);
    }
    for (int attempt = 0; attempt < 2000; ++attempt) {
        assert(graph_next_fork(attempt, true, false, n_weights) != GRAPH_RUN);
        assert(graph_next_fork(attempt, true, true,  n_weights) != GRAPH_RUN);
    }
    assert(graph_next_fork(2000, true, false, n_weights) == GRAPH_REFUSE);   // it ends
    assert(graph_next_fork(3, false, true, n_weights) == GRAPH_AGAIN && graph_next_fork(4, false, true, n_weights) == GRAPH_RUN);   // a wish alone never refuses
}
// 3 tokens, 4 experts, 2 lookaheads a row (the second must not count), 2 picks a token: expert 2 three votes, 0 two, 3 one, 1 none
static void test_predlist() {
    const float x[3 * 8] = { 5, 0, 9, 1, 99, 99, 99, 99,   4, 1, 8, 2, 99, 99, 99, 99,   0, 1, 7, 6, 99, 99, 99, 99 };
    // room for all four: the one without a vote follows once each token votes for twice as many; no room: nothing
    if (predlist_by_votes(x, 3, 8, 4, 2, 3) != std::vector<int32_t>({ 2, 0, 3 }) || predlist_by_votes(x, 3, 8, 4, 2, 4) != std::vector<int32_t>({ 2, 0, 3, 1 }) ||
        predlist_by_votes(x, 3, 8, 4, 2, 99).size() != 4 || predlist_by_votes(x, 3, 8, 4, 1, 99) != std::vector<int32_t>({ 2, 0, 3 }) /* never beyond twice */ || !predlist_by_votes(x, 3, 8, 4, 2, 0).empty() || !predlist_by_votes(x, 3, 8, 4, 0, 4).empty()) { printf("test_predlist: wrong list\n"); n_failed++; }
}

int main(int argc, char ** argv) {
    if (argc > 1) { g_iters = atol(argv[1]); }
    if (argc > 2) { g_seed  = (unsigned long) atol(argv[2]); }
    test_hot_cache();
    test_hot_order();
    test_prefetch();
    test_dense_prefetch();
    test_passes();
    test_dense_split();
    test_stream_chunks();
    test_pass_cut();
    test_lend_line();
    test_equal_passes();
    test_split_class();
    test_ring_floor();
    test_refused_rerun();
    test_outputs_rows();
    test_part_cut();
    test_split_points_without_copies();
    test_cap_admits_what_ran();
    test_floor_fallback();
    test_missing_rate_not_free();
    test_bisect_cells();
    test_compute_known();
    test_dec_fixed_known();
    test_cap_with_entries();
    test_refused_pass();
    test_rising_floor();
    test_no_zone_cap();
    test_no_zone_floor();
    test_call_lend_keep();
    test_ssd_rate();
    test_first_wait_copies();
    test_predlist();
    test_run_miss();
    test_graph_next();
    test_att_rows();
    test_pass_pick();
    test_pass_pick_models();
    test_pass_uploads();
    if (n_failed > 0) {
        printf("%d tests failed\n", n_failed);
        return 1;
    }
    printf("All tests passed (seed %lu, %ld iterations)\n", g_seed, g_iters);
    return 0;
}
