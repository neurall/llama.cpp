// Unit test of the server's draft depth pick (common/spec-depth-fork.h). No GPU, no model.
// A simulated slot: a round at depth d costs base, plus inc1 for the first draft (it also pays for having a draft at all: the catch-up call and the calls'
// fixed parts), plus inc for each draft after it (with noise); each draft is accepted with its position's chance when the drafts before it were; the first
// two rounds after a change of depth cost a rebuild each (measured: 137 ms entering one-token calls, 175 ms entering two-token calls, Qwen3.8 Flash Next
// with its MTP draft, one RTX 3090, 2026-11-28); and the first rounds of a request are slower while the expert cache refills what the prompt took (a fifth
// at the start, gone after 20-40 rounds; same model, 12k prompt). The pick must run close to the best fixed depth, on the first request and on the ones after.
// -DSPEC_DEPTH_TEST_OLD runs the same checks on the rule this one replaced (alternating blocks of 8 rounds): it fails them, by the rebuilds.
// build: cmake --build <dir> --target test-spec-depth-fork;  run: ctest -R test-spec-depth-fork
#include "../common/spec-depth-fork.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

struct world {
    const char * name;
    double base_us, inc1_us, inc_us; // a round at depth d: base, + inc1 for the first draft, + inc for each one after it
    double warm;                     // a request's first round costs this share more (the cache refills), falling off over about 12 rounds
    double q[9];                     // [k] chance that draft k is accepted when the drafts before it were
    double pen1_us, pen2_us;         // the first and second round after a change of depth cost this much more
    int    d_max;
    int    starts[3];                // where a slot may start: the size guess for such a model, or a pick stored by an earlier run (-1: no more)
    double rate(int d) const {       // tokens a us at a fixed depth
        double t = 1.0, p = 1.0;
        for (int k = 1; k <= d; ++k) { p *= q[k]; t += p; }
        return t / us(d);
    }
    double us(int d) const { return base_us + (d >= 1 ? inc1_us : 0.0) + std::max(0, d - 1) * inc_us; }
    int best() const { int b = 0; for (int d = 1; d <= d_max; ++d) { if (rate(d) > rate(b)) { b = d; } } return b; }
};

#ifdef SPEC_DEPTH_TEST_OLD
// the rule before (tools/server/server-context.cpp spec_depth_tuner), the clock passed in
struct old_tuner {
    static constexpr int probe = 128;
    enum phase_t { UP, DOWN, REFINE, DONE };
    phase_t phase = UP; int cur = -1, cand = -1, lo = -1, hi = 1 << 30; bool moved = false; int arm = 0, steps = 0, since = 0;
    double t[2] = {0, 0}; int n[2] = {0, 0}; int last_n = 0; int64_t last_t = 0;
    int nx(int d_max) {
        if (phase == UP) { const int c = std::min(cur == 0 ? 1 : 2 * cur, d_max); if (c > cur && c < hi) { return c; } phase = REFINE; }
        if (phase == DOWN) { if (cur > 0 && cur / 2 > lo) { return cur / 2; } phase = REFINE; }
        if (cur + 1 < hi && cur + 1 <= d_max) { return cur + 1; }
        if (cur - 1 > lo && cur - 1 >= 0) { return cur - 1; }
        return -1;
    }
    void begin(int d_max) { t[0] = t[1] = 0; n[0] = n[1] = 0; cand = nx(d_max); if (cand < 0) { phase = DONE; since = 0; } }
    int next(int64_t now, int n_gen, int d_max, int start) {
        if (last_t != 0) { if (phase == DONE) { since += n_gen - last_n; } else { t[arm] += now - last_t; n[arm] += n_gen - last_n; } }
        last_t = now; last_n = n_gen;
        if (cur < 0) { cur = std::min(start, d_max); phase = UP; lo = -1; hi = 1 << 30; moved = false; begin(d_max); }
        if (phase == DONE) { return cur; }
        if (n[0] >= probe && n[1] >= probe) {
            const bool better = n[1] / t[1] > 1.05 * (n[0] / t[0]);
            if (better) { (cand > cur ? lo : hi) = cur; cur = cand; moved = true; }
            else { (cand > cur ? hi : lo) = cand; if (phase == UP) { phase = moved ? REFINE : DOWN; } else if (phase == DOWN) { phase = REFINE; } }
            begin(d_max);
            if (phase == DONE) { return cur; }
        }
        if (++steps >= 8) { steps = 0; arm = n[0] <= n[1] ? 0 : 1; }
        return arm ? cand : cur;
    }
    void begin() { const int c = cur; *this = {}; (void) c; }   // the slot reset it at every request
    int settled() const { return cur; }
};
typedef old_tuner tuner_t;
#else
typedef spec_depth_fork tuner_t;
#endif

struct run_out { double tok_per_us; int changes; int last; };

// one request of n_tok tokens
static run_out request(tuner_t & tn, const world & wd, std::mt19937 & rng, int n_tok, int start, int64_t & now) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> noise(1.0, 0.08);
    tn.begin();
    int n_gen = 0, prev = -1, since = 2, changes = 0, i_round = 0;
    const int64_t t0 = now;
    now += 3000000;   // the prompt
    const int64_t t_dec0 = now;
    (void) t0;
    while (n_gen < n_tok) {
        // as the server does: the pick knows the draft's depth cap only, the room left in the reply is applied behind it
        const int d = std::min(tn.next(now, n_gen, wd.d_max, start), n_tok - n_gen - 1);
        if (d != prev) { if (prev >= 0 && n_tok - n_gen - 1 >= wd.d_max) { changes++; since = 0; } prev = d; }
        int acc = 0;
        while (acc < d && u01(rng) < wd.q[acc + 1]) { acc++; }
        double dt = wd.us(d) * std::max(0.7, noise(rng)) * (1.0 + wd.warm * std::exp(-i_round++ / 12.0));
        if (since == 0 && changes > 0) { dt += wd.pen1_us; }
        if (since == 1 && changes > 0) { dt += wd.pen2_us; }
        since++;
        now   += (int64_t) dt;
        n_gen += acc + 1;
    }
    return { n_gen / (double) (now - t_dec0), changes, prev };
}

int main() {
    const world worlds[] = {
        // measured 2026-11-28 (pinned depths, 12k prompt): rounds 17.8 / 26.7 / 33.4 ms at depth 0 / 1 / 2, drafts accepted 0.76, then 0.66
        { "verify 6.7 ms a draft (Qwen3.8 IQ4_XS, one 3090)", 17800, 8900, 6700,  0.2, { 0, 0.76, 0.66, 0.60, 0.50, 0.45, 0.40, 0.35, 0.30 }, 60000, 75000, 5, { 0, 1, 2 } },
        { "verify 2 ms a draft (every expert on the card)",   17200, 4000, 2000,  0.2, { 0, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45 }, 60000, 75000, 5, { 2, 3, 4 } },
        { "a draft that misses",                              17800, 8900, 6700,  0.2, { 0, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30 }, 60000, 75000, 5, { 0, 1, 2 } },
        { "verify 12 ms a draft (experts on the host)",       17800, 14000, 12000, 0.2, { 0, 0.76, 0.66, 0.60, 0.50, 0.45, 0.40, 0.35, 0.30 }, 60000, 75000, 5, { 0, 1, 2 } },
        { "no refill after the prompt (a short prompt)",      17800, 8900, 6700,  0.0, { 0, 0.76, 0.66, 0.60, 0.50, 0.45, 0.40, 0.35, 0.30 }, 60000, 75000, 5, { 0, 1, 2 } },
    };
    const int n_seed = 48;
    for (const world & wd : worlds) {
        for (int start : wd.starts) {
            const int    best   = wd.best();
            const double r_best = wd.rate(best);
            double first = 0.0, later = 0.0, worst_later = 1e9, ch_first = 0.0, ch_later = 0.0;
            int    n_at_best = 0;
            for (int s = 0; s < n_seed; ++s) {
                std::mt19937 rng(1000 + s);
                tuner_t tn;
                int64_t now = 1;
                const run_out a = request(tn, wd, rng, 1024, start, now);   // a fresh process
                run_out b = { 0, 0, 0 };
                double  sum = 0.0;
                int     chs = 0;
                for (int r = 0; r < 3; ++r) {                               // the requests after it
                    now += 5000000;
                    b    = request(tn, wd, rng, 1024, tn.settled() >= 0 ? tn.settled() : start, now);
                    sum += b.tok_per_us;
                    chs += b.changes;
                }
                first += a.tok_per_us / r_best;
                later += sum / 3.0 / r_best;
                worst_later = std::min(worst_later, sum / 3.0 / r_best);
                ch_first += a.changes;
                ch_later += chs / 3.0;
                // a depth within GAIN of the best is not left by design
                n_at_best += wd.rate(tn.settled()) * spec_depth_fork::GAIN >= r_best;
            }
            first /= n_seed; later /= n_seed; ch_first /= n_seed; ch_later /= n_seed;
            printf("%-50s start %d: best depth %d (%.1f t/s); first request %.3f of it (%.1f changes), later requests %.3f (worst seed %.3f, %.1f changes), "
                   "ends within GAIN of the best in %d of %d seeds\n", wd.name, start, best, r_best * 1e6, first, ch_first, later, worst_later, ch_later, n_at_best, n_seed);
            CHECK(first >= 0.90);          // the first request pays for what it has to measure (a rebuild at each depth on its way)
            CHECK(later >= 0.97);          // later ones run on what was measured
            CHECK(worst_later >= 0.90);    // a depth within GAIN of the best is not left: the worst seed sits there
            CHECK(ch_later <= 2.0);        // a depth that lost is tried again after 256, 512, .. rounds (at depth 0 nothing else tells that the text changed)
            CHECK(n_at_best >= n_seed * 3 / 4);
        }
    }
    // the estimates themselves
    {
        spec_depth_fork t;
        CHECK(t.tokens(0) == 1.0);
        CHECK(t.tokens(1) < 0.0);          // no draft offered yet
        CHECK(t.round_us(0) < 0.0);        // no round yet
        t.cur = 1; t.us = 26700.0 * 30; t.w = 30.0;
        t.tested[1] = 40.0; t.taken[1] = 30.0;
        CHECK(t.tokens(1) == 1.75);
        CHECK(t.tokens(2) == 1.0 + 0.75 + 0.75 * 0.75);   // draft 2 not offered yet: counted as draft 1
        CHECK(t.round_us(2) < 0.0);        // what a draft costs was never measured
        t.inc[1] = 8900.0;
        CHECK(t.round_us(2) < 0.0);        // what the first draft costs says nothing of the second (it pays for having a draft at all)
        CHECK(t.round_us(0) == 26700.0 - 8900.0);
        t.inc[3] = 6700.0;
        CHECK(t.round_us(2) == 26700.0 + 6700.0);         // the nearest measured cost of a draft after the first
        CHECK(t.settled() == 1);
        t.from = 0;
        CHECK(t.settled() == 0);           // a depth still being measured is not stored
    }
    // the cap of an MTP head
    {
#ifdef SPEC_DEPTH_TEST_OLD_CAP
        auto cap = [](int n_max, bool unset, int bell_tok, int) { return unset && bell_tok - 1 > n_max ? bell_tok - 1 : n_max; };   // the rule before
#else
        auto cap = spec_depth_cap_fork;
#endif
        CHECK(cap(3, true,  6, 8) == 5);   // nobody set a cap: the bell's room (Qwen3.8: 6 tokens a call), the context has the outputs
        CHECK(cap(3, true,  6, 4) == 3);   // a context created for 4 outputs: depth 3 at most (depth 4 and 5 aborted in output_reserve)
        CHECK(cap(3, true,  2, 8) == 3);   // a bell of 2 tokens does not lower a cap (the call then runs without the bell)
        CHECK(cap(2, false, 6, 8) == 2);   // a cap somebody set stays
        CHECK(cap(7, false, 6, 4) == 3);   // also one deeper than the context's outputs
        CHECK(cap(3, true,  6, 0) == 5);   // outputs not known: the bell's room
    }
    // the snapshots of the recurrent state for a draft's rollback
    {
#ifdef SPEC_DEPTH_TEST_OLD_RS
        auto rs = [](uint32_t need, int) { return need; };   // the rule before: the configured cap alone
#else
        auto rs = spec_rs_seq_fork;
#endif
        const int sized = spec_depth_cap_fork(3, true, 8, 0);   // an MTP head whose cap nobody set, before the target exists: the most any bell takes
        CHECK(sized == 7);
        CHECK(rs(3, sized) >= 5);    // Qwen3.8's bell takes 6 tokens: drafts of up to 5 rewind through the snapshots (depth 4 and 5 took a checkpoint)
        CHECK(rs(3, 3) == 3);        // a draft model with the configured cap: as configured
        CHECK(rs(16, 7) == 16);      // an n-gram type's longer drafts keep their need
        CHECK(rs(0, 7) == 0);        // no speculative type: no snapshots
    }
    {   // the draft's cache before rows at `first`: the warm-up's 2-token call after its 1-token call (cache at 0, rows from 0) drops from 0, where the
        // pass-by-pass feed dropped nothing and the batch was refused; a continuation drops nothing; a gap empties the sequence; an empty cache: nothing
        CHECK(spec_dft_keep_rows_fork(false, 2048, 5, 5, true, 0) == 2048);    // Muse Glimmer on two cards, or on one it does not fit: every layer looks back 2048 tokens
        CHECK(spec_dft_keep_rows_fork(false, 2048, 5, 5, false, 0) == 0);      // on one card it fits no pass waits for the draft: every row, as before
        CHECK(spec_dft_keep_rows_fork(false, 2048, 5, 4, true, 0) == 0);       // one layer reads the whole context: every row
        CHECK(spec_dft_keep_rows_fork(false, 0, 5, 0, true, 0) == 0);          // no window
        CHECK(spec_dft_keep_rows_fork(true, 1024, 3, 3, false, 512) == 1024);   // the DSV4 ring keeps its own window
        CHECK(spec_dft_keep_rows_fork(false, 2048, 5, 5, false, 512) == 512);   // set by hand
        CHECK(spec_dft_drop_from_fork(0, 0) == 0);
        CHECK(spec_dft_drop_from_fork(5, 0) == 0);        // the first request's first pass after the warm-up left 6 rows
        CHECK(spec_dft_drop_from_fork(99, 40) == 40);     // a request that kept a 40-token prefix
        CHECK(spec_dft_drop_from_fork(99, 100) == -2);    // the next pass
        CHECK(spec_dft_drop_from_fork(99, 300) == -1);    // rows that never reached the draft lie between
        CHECK(spec_dft_drop_from_fork(-1, 0) == -2);
        CHECK(spec_dft_drop_from_fork(-1, 300) == -2);    // an empty cache takes rows from anywhere
    }
    if (g_fail) { fprintf(stderr, "test-spec-depth-fork: %d failed\n", g_fail); return 1; }
    printf("test-spec-depth-fork: ok\n");
    return 0;
}
