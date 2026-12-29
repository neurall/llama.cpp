// the lookup draft's verify window (common/spec-depth-fork.h, spec_window_fork): a simulated slot with a per-row cost and a per-draft acceptance; the pick
// must reach the window with the most tokens per time, and drop drafts that do not pay
#undef NDEBUG   // a release build keeps the asserts
#include "../common/spec-depth-fork.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
static int unbuf = (setvbuf(stdout, nullptr, _IONBF, 0), 0);

// rounds of a simulated reply: round time = base + row * rows (+-noise); draft k holds with chance qk while the ones before it did. Returns tokens per ms.
static double run(double base_us, double row_us, double qk, int prop, bool policy, unsigned seed, int * last_pick) {
    spec_window_fork w;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::normal_distribution<double> noise(0.0, 0.05);
    int64_t now = 1000000;
    int n_gen = 0;
    double t_meas = 0.0; int n_meas = 0;
    for (int r = 0; r < 600; ++r) {
        w.round(now, n_gen);
        const int j = policy ? w.pick(prop) : prop;
        if (!policy) { w.cur_t = j + 1; }
        int acc = 0;
        while (acc < j && u(rng) < qk) { ++acc; }
        const double first = w.seen[j + 1] == 0 ? 12000.0 : 0.0;   // the first round of a size captures its graph
        const double dt = (base_us + row_us * (j + 1)) * (1.0 + noise(rng)) + first;
        now += (int64_t) dt;
        n_gen += 1 + acc;
        if (r >= 300) { t_meas += dt; n_meas += 1 + acc; }
        if (last_pick) { *last_pick = j; }
    }
    return n_meas / (t_meas / 1e3);
}

// an Inkling 2 Mini + DSpark-like slot at 100 W (2026-12-14): round time of t rows (us), the chance of draft k while the ones before held; the first
// round of a size captures its graph. Runs `rounds` rounds on w, returns tokens per ms over them.
static double run_world(spec_window_fork & w, const double * cost_t, const double * qk, int rounds, unsigned seed, const double * qk2 = nullptr, int seg = 0, bool tell = true) {
    std::mt19937 rng(seed); std::uniform_real_distribution<double> u(0.0, 1.0); std::normal_distribution<double> noise(0.0, 0.03);
    int64_t now = 1000000; int n_gen = 0; double t = 0.0; int tok = 0;
    w.begin();
    for (int r = 0; r < rounds; ++r) {
        w.round(now, n_gen);
        const int c = qk2 && seg > 0 ? (r / seg) % 2 : 0;   // the text alternates: seg rounds of qk, seg rounds of qk2
        const double * q = c ? qk2 : qk;
        w.cls = tell ? c : 0;
        const int j = w.pick(5);
        int acc = 0; while (acc < j && u(rng) < q[acc + 1]) { ++acc; }
        const double dt = cost_t[j + 1] * (1.0 + noise(rng)) + (w.seen[j + 1] == 0 ? 12000.0 : 0.0);
        now += (int64_t) dt; n_gen += 1 + acc; t += dt; tok += 1 + acc;
    }
    return tok / (t / 1e3);
}

// drafts that carry the drafter's confidence: each draft's top-1 probability p is drawn per round (code: mostly high, prose: mostly low) and the draft
// holds with chance p^1.5 (a confidence the tuner must calibrate, not trust). use_conf false: the tuner is not told the confidences
static double run_conf(spec_window_fork & w, const double * cost_t, int rounds, unsigned seed, bool use_conf, int seg) {
    std::mt19937 rng(seed); std::uniform_real_distribution<double> u(0.0, 1.0); std::normal_distribution<double> noise(0.0, 0.03);
    int64_t now = 1000000; int n_gen = 0; double t = 0.0; int tok = 0;
    w.begin();
    for (int r = 0; r < rounds; ++r) {
        w.round(now, n_gen);
        const bool code = seg > 0 && (r / seg) % 2 == 1;
        float p[5];
        for (int k = 0; k < 5; ++k) { const double x = u(rng); p[k] = (float) (code ? 0.75 + 0.25 * x : 0.2 + 0.8 * x * x); }
        if (use_conf) { w.set_conf(p, 5); }
        const int j = w.pick(5);
        int acc = 0; while (acc < j && u(rng) < std::pow(p[acc], 1.5)) { ++acc; }
        const double dt = cost_t[j + 1] * (1.0 + noise(rng)) + (w.seen[j + 1] == 0 ? 12000.0 : 0.0);
        now += (int64_t) dt; n_gen += 1 + acc; t += dt; tok += 1 + acc;
    }
    return tok / (t / 1e3);
}

// the warm-up's rounds: the widest one a request can make is among them (Bonsai on 8 GB, 2026-12-23: a 13-token copy after 1 .. 4 had set the KV's room)
static int test_warm_rounds() {
    const auto r = spec_warm_rounds_fork(4, 17), alone = spec_warm_rounds_fork(1, 17), none = spec_warm_rounds_fork(1, 1), wide = spec_warm_rounds_fork(4, 200), deep = spec_warm_rounds_fork(9, 9);
    const bool ok = r == std::vector<int>{1, 2, 3, 4, 17} && r.back() >= 13 && alone == std::vector<int>{1, 17} && none == std::vector<int>{1} && wide.back() == 63 && deep.size() == 9 && deep.back() == 9;
    if (!ok) { printf("FAIL the warm-up's rounds\n"); }
    return ok ? 0 : 1;
}

int main() {
    if (test_warm_rounds() != 0) { return 1; }
    int pick = -1;
    // drafts that mostly hold and rows that cost little: the whole proposal (7 drafts) is worth verifying
    const double good_all = run(17000, 300, 0.9, 7, false, 1, nullptr), good_pol = run(17000, 300, 0.9, 7, true, 1, &pick);
    printf("q 0.9, 0.3 ms a row: all %.3f t/ms, policy %.3f t/ms, last pick %d\n", good_all, good_pol, pick);
    assert(good_pol >= 0.97 * good_all && pick >= 5);
    // drafts that rarely hold and rows that cost much: verifying them loses; the policy must fall back to no drafts
    const double bad_none = run(17000, 3000, 0.1, 0, false, 2, nullptr), bad_all = run(17000, 3000, 0.1, 7, false, 2, nullptr), bad_pol = run(17000, 3000, 0.1, 7, true, 2, &pick);
    printf("q 0.1, 3 ms a row: none %.3f, all %.3f, policy %.3f t/ms, last pick %d\n", bad_none, bad_all, bad_pol, pick);
    assert(bad_pol >= 0.97 * bad_none && bad_pol > bad_all && pick == 0);
    // in between: q 0.6 at 1.5 ms a row: the best fixed window by brute force, the policy within 3% of it
    double best = 0.0; int best_j = 0;
    for (int j = 0; j <= 7; ++j) { const double r = run(17000, 1500, 0.6, j, false, 3, nullptr); if (r > best) { best = r; best_j = j; } }
    const double mid_pol = run(17000, 1500, 0.6, 7, true, 3, &pick);
    printf("q 0.6, 1.5 ms a row: best fixed %d drafts %.3f t/ms, policy %.3f t/ms (last pick %d)\n", best_j, best, mid_pol, pick);
    printf("mid check: %.3f vs %.3f\n", mid_pol, best); assert(mid_pol >= 0.97 * best);
    // the text changes: drafts that never held start to hold (a copy begins); the policy must come back to verifying them
    {
        spec_window_fork w; std::mt19937 rng(4); std::uniform_real_distribution<double> u(0.0, 1.0);
        int64_t now = 1000000; int n_gen = 0, last = -1;
        for (int r = 0; r < 1200; ++r) {
            w.round(now, n_gen);
            const double qk = r < 400 ? 0.05 : 0.95;
            const int j = w.pick(7);
            int acc = 0; while (acc < j && u(rng) < qk) { ++acc; }
            now += (int64_t) (17000 + 1500 * (j + 1) + (w.seen[j + 1] == 1 ? 12000 : 0));
            n_gen += 1 + acc; last = j;
        }
        printf("text turns into a copy at round 400: last pick %d\n", last);
        assert(last >= 5);
    }
    // the answer's first rounds run cold (the decode-start refill, the thread search): its first 8 rounds take 3x their time, whatever the size. A size measured
    // once then kept that cost: W10 Qwen4 + MTP (2026-12-06) measured the 1-row round once, in the refill, and drafted at 32 o/s against 50 without (q 0.8).
    // Here a 2-row round costs 2.1x a 1-row one at q 0.6: verifying the draft loses (1.6 / 2.1 < 1), the policy must settle on no drafts
    {
        spec_window_fork w; std::mt19937 rng(5); std::uniform_real_distribution<double> u(0.0, 1.0);
        int64_t now = 1000000; int n_gen = 0, last = -1, n0 = 0;
        for (int r = 0; r < 600; ++r) {
            w.round(now, n_gen);
            const int j = w.pick(1);
            int acc = 0; while (acc < j && u(rng) < 0.6) { ++acc; }
            const double base = j == 0 ? 20000.0 : 42000.0;
            const double cold = (w.seen[j + 1] == 1 ? 12000.0 : 0.0) + (r < 8 ? 2.0 * base : 0.0);   // graph capture; the answer's first 8 rounds run at a third of the speed
            now += (int64_t) (base + cold);
            n_gen += 1 + acc; last = j;
            if (r >= 300 && j == 0) { n0++; }
        }
        printf("cold first sample, 2-row round 2.1x a 1-row one at q 0.6: last pick %d, %d of the last 300 rounds without drafts\n", last, n0);
        assert(last == 0 && n0 >= 270);
    }
    // the 1-row round measured once while the answer starts cold (its first 3 rounds take 8x), every other size measured warm later: a row costs about a
    // token here (20 ms a row, about as W10 Qwen4 + MTP, 2026-12-06), so drafts at q 0.6 lose; the policy must measure the 1-row round again and drop them
    {
        spec_window_fork w; std::mt19937 rng(6); std::uniform_real_distribution<double> u(0.0, 1.0);
        int64_t now = 1000000; int n_gen = 0, last = -1, n0 = 0;
        for (int r = 0; r < 600; ++r) {
            w.round(now, n_gen);
            const int j = w.pick(3);
            int acc = 0; while (acc < j && u(rng) < 0.6) { ++acc; }
            const double base = 20000.0 * (j + 1);
            now += (int64_t) (base * (r < 3 ? 8.0 : 1.0));
            n_gen += 1 + acc; last = j;
            if (r >= 300 && j == 0) { n0++; }
        }
        printf("1-row round measured cold once, a row costs a token: last pick %d, %d of the last 300 rounds without drafts\n", last, n0);
        assert(n0 >= 270);
    }
    // proposals that say their match length: a short match (3 tokens) holds at 0.1 (one draft pays from 0.15 on), a long one (20) at 0.95, half of each, a row costs 3 ms beside a
    // 17 ms round. Told the length, the policy verifies the long ones whole and drops the short ones; not told, it has one acceptance for both
    {
        double rate[2] = {}; int long_pick = 0, short_pick = 0;
        for (int told = 0; told < 2; ++told) {
            spec_window_fork w; std::mt19937 rng(8); std::uniform_real_distribution<double> u(0.0, 1.0);
            int64_t now = 1000000; int n_gen = 0; double t_meas = 0.0; int n_meas = 0;
            for (int r = 0; r < 1500; ++r) {
                w.round(now, n_gen);
                const bool lng = (rng() & 1) != 0;
                const int j = w.pick(7, told ? (lng ? 20 : 3) : 0);
                int acc = 0; while (acc < j && u(rng) < (lng ? 0.95 : 0.1)) { ++acc; }
                const double dt = 17000 + 3000 * (j + 1) + (w.seen[j + 1] == 0 ? 12000 : 0);
                now += (int64_t) dt; n_gen += 1 + acc;
                if (r >= 500) { t_meas += dt; n_meas += 1 + acc; }
                if (told && r >= 1400) { (lng ? long_pick : short_pick) += j; }
            }
            rate[told] = n_meas / (t_meas / 1e3);
        }
        printf("match length told: %.3f t/ms against %.3f not told; the last 100 rounds verified %d drafts of long matches, %d of short ones\n", rate[1], rate[0], long_pick, short_pick);
        assert(rate[1] > 1.1 * rate[0] && long_pick > 250 && short_pick < 40);
    }
    // a size change costs its first two rounds (the graph taken again: the KV grew past a pad step since the size last ran, or its CUDA graph was evicted;
    // the backend runs it node by node once and captures it on the next pass), and the answer's first 3 rounds run at a third of the speed (the decode-start
    // refill). Once the window drafts, the 1-row round is measured again only between drafting rounds, so each of its samples was a first round after a
    // change: fold, Qwen4 14k at W10 limits (2026-12-07), 1-row rounds 93 ms against 72 ms for 2 rows and 47-49 ms a token without drafts. A 2-row round of
    // 100 ms at q 0.85 loses (54 ms a token against 47): the policy must leave the drafts; at 72 ms they win (39 ms a token) and it must keep them
    for (const double two_us : { 100000.0, 72000.0 }) {
        spec_window_fork w; std::mt19937 rng(9); std::uniform_real_distribution<double> u(0.0, 1.0);
        int64_t now = 1000000; int n_gen = 0, prev = -1, run = 0, n0 = 0;
        for (int r = 0; r < 900; ++r) {
            w.round(now, n_gen);
            const int j = w.pick(1);
            run = j == prev ? run + 1 : 1; prev = j;
            int acc = 0; while (acc < j && u(rng) < 0.85) { ++acc; }
            double dt = j == 0 ? 47000.0 : two_us;
            if (run == 1) { dt = dt * 1.8 + 15000.0; } else if (run == 2) { dt *= 1.3; }
            if (r < 3) { dt *= 3.0; }
            now += (int64_t) dt; n_gen += 1 + acc;
            if (r >= 600 && j == 0) { n0++; }
        }
        printf("size changes cost their first rounds, 2-row round %.0f ms at q 0.85 against 47 ms: %d of the last 300 rounds without drafts\n", two_us / 1e3, n0);
        if (two_us > 90000.0) { assert(n0 >= 270); } else { assert(n0 <= 30); }
    }
    // two sources (spec_keep_lookup_fork): a lookup (free to ask; a proposal in a share of the rounds, long matches hold 0.95, short ones 0.1) and a model
    // draft (0.85 a draft, each draft a 6 ms step). Rows cost 4 ms beside a 40 ms round. Policies: lookup only, model only, the first source with a proposal
    // (before), and the arbiter. The arbiter must reach the best of the others within 3% in each mix, and beat "first source" where short matches are common
    {
        enum { LOOKUP, MODEL, FIRST, ARBITER };
        auto sim = [](int pol, double p_prop, double p_long, unsigned seed) {
            spec_window_fork wl, wm; std::mt19937 rng(seed); std::uniform_real_distribution<double> u(0.0, 1.0);
            int64_t now = 1000000; int n_gen = 0; double t_meas = 0.0; int n_meas = 0;
            for (int r = 0; r < 4000; ++r) {
                wl.round(now, n_gen); wm.round(now, n_gen);
                const bool prop = pol != MODEL && u(rng) < p_prop;
                const bool lng  = u(rng) < p_long;
                const int  m    = lng ? 20 : 3;
                bool use_lookup = prop && (pol == LOOKUP || pol == FIRST || spec_keep_lookup_fork(wl.rate(7, m), wm.rate(3)));
                if (pol == LOOKUP) { use_lookup = true; }
                int j, acc = 0; double dt;
                if (use_lookup) {
                    j = wl.pick(prop ? 7 : 0, prop ? m : 0);
                    while (acc < j && u(rng) < (lng ? 0.95 : 0.1)) { ++acc; }
                    dt = 40000 + 4000 * (j + 1) + (wl.seen[j + 1] == 0 ? 12000 : 0);
                } else {
                    j = wm.pick(3);
                    while (acc < j && u(rng) < 0.85) { ++acc; }
                    dt = 40000 + 4000 * (j + 1) + 6000 * j + (wm.seen[j + 1] == 0 ? 12000 : 0);
                }
                now += (int64_t) dt; n_gen += 1 + acc;
                if (r >= 1000) { t_meas += dt; n_meas += 1 + acc; }
            }
            return n_meas / (t_meas / 1e3);
        };
        const double mixes[3][2] = { { 0.8, 0.8 }, { 0.6, 0.1 }, { 0.6, 0.5 } };   // share of rounds with a proposal, share of those with a long match
        for (int i = 0; i < 3; ++i) {
            double r[4];
            for (int p = 0; p < 4; ++p) { r[p] = sim(p, mixes[i][0], mixes[i][1], 20 + i); }
            const double best = std::max(std::max(r[LOOKUP], r[MODEL]), r[FIRST]);
            printf("two sources, proposals %.0f%%, long %.0f%%: lookup %.4f, model %.4f, first source %.4f, arbiter %.4f t/ms\n",
                   mixes[i][0] * 100, mixes[i][1] * 100, r[LOOKUP], r[MODEL], r[FIRST], r[ARBITER]);
            assert(r[ARBITER] >= 0.97 * best);
            if (i == 1) { assert(r[ARBITER] > 1.05 * r[FIRST]); }
        }
    }
    // copies beside a model draft (Nano, long real source, 2026-12-22: 3 copies kept, 4066 dropped): the copy window timed the round without a draft first,
    // was then worth just that round, lost to the model draft and never ran again. Its round times now start from the model draft's window (beside) and its
    // chances from the match length. Long copies must run in most rounds, short ones that rarely hold must not
    {
        const auto share = [](bool beside, int match, double hold, unsigned seed, int n_copy_max = 8, double * per_ms = nullptr) {
            spec_window_fork wl, wm; std::mt19937 rng(seed); std::uniform_real_distribution<double> u(0.0, 1.0);
            int64_t now = 1000000; int n_gen = 0, n_prop = 0, n_copy = 0;
            for (int r = 0; r < 1500; ++r) {
                wl.round(now, n_gen); wm.round(now, n_gen);
                if (beside) { wl.beside = &wm; }
                const bool prop = r >= 300 && u(rng) < 0.9;
                bool copy = prop && spec_keep_lookup_fork(wl.rate(n_copy_max, match), wm.rate(5));
                if (prop && !copy && beside) { wl.dropped(); }
                int j, acc = 0; double dt;
                if (copy) { j = wl.pick(n_copy_max, match); assert(wl.size_ok(j)); while (acc < j && u(rng) < hold) { ++acc; } dt = 15000 + 2500 * j; }
                else      { j = wm.pick(5);        while (acc < j && u(rng) < 0.78) { ++acc; } dt = 15000 + 3300 * j; }
                wl.why[0] = wm.why[0] = 0;
                now += (int64_t) dt; n_gen += 1 + acc; n_prop += prop; n_copy += copy;
            }
            if (per_ms) { *per_ms = n_gen / ((now - 1000000) / 1e3); }
            return (double) n_copy / n_prop;
        };
        // no model draft at all: the copy window runs on its own times. Long copies must bring speed, copies that never hold may cost at most 3 %
        const auto solo = [](int match, double hold, unsigned seed) {
            spec_window_fork wl, wm; std::mt19937 rng(seed); std::uniform_real_distribution<double> u(0.0, 1.0);
            int64_t now = 1000000; int n_gen = 0; wl.beside = &wm;
            for (int r = 0; r < 1500; ++r) {
                wl.round(now, n_gen); wm.round(now, n_gen);
                int acc = 0; const int j = u(rng) < 0.6 ? wl.pick(16, match) : 0; while (acc < j && u(rng) < hold) { ++acc; }
                wl.why[0] = 0; now += 15000 + 2500 * j; n_gen += 1 + acc;
            }
            return n_gen / ((now - 1000000) / 1e3) * 15.0;   // against a round without drafts
        };
        for (unsigned sd = 1; sd <= 3; ++sd) {
            const double g = solo(40, 0.98, sd), l = solo(3, 0.0, sd);
            printf("copies without a model draft: long ones x%.2f, ones that never hold x%.3f\n", g, l);
            assert(g > 1.8 && l > 0.97);
        }
        for (unsigned sd = 1; sd <= 3; ++sd) {
            const double alone = share(false, 40, 0.98, sd), now = share(true, 40, 0.98, sd), brief = share(true, 3, 0.2, sd);
            printf("copies beside a model draft: long ones run in %.0f%% of the rounds that have one (%.0f%% without the model draft's times), short ones that miss in %.0f%%\n", now * 100, alone * 100, brief * 100);
            assert(now >= 0.9 && alone >= 0.9 && brief <= 0.1);
            double v8 = 0.0, v16 = 0.0, w8 = 0.0, w16 = 0.0;   // copies of up to 16 against up to 8: more where they hold, no loss where one in six fails
            share(true, 40, 0.99, sd, 8, &v8); share(true, 40, 0.99, sd, 16, &v16); share(true, 9, 0.85, sd, 8, &w8); share(true, 9, 0.85, sd, 16, &w16);
            printf("  copies up to 16 against 8 tokens: hold 0.99 x%.2f, hold 0.85 x%.2f\n", v16 / v8, w16 / w8);
            assert(v16 > 1.1 * v8 && w16 > 0.96 * w8);
        }
    }
    // the answer's opening rounds are slow (the decode-start refill after the prompt): one 2-row sample from them must not keep drafting off for the ~90
    // rounds it takes to age. W10 Qwen4 + folded MTP (2026-12-18): 1 row 20.7 ms, 2 rows 24.1 ms, draft 1 holds 0.55; the first 2-row sample was 31.4 ms
    // and 95 of 355 rounds ran without a draft (+6.8% against +20% possible)
    {
        const auto sim = [](bool policy, unsigned seed) {
            spec_window_fork w; std::mt19937 rng(seed); std::uniform_real_distribution<double> u(0.0, 1.0);
            int64_t now = 1000000; int n_gen = 0, rows1 = 0, n_draft = 0;
            int ran[3] = {};
            double t = 0.0;
            while (n_gen < 512) {
                w.round(now, n_gen);
                const int j = policy ? w.pick(1) : 1;
                w.why[0] = 0;   // the server prints the reason and clears it every round
                if (!policy) { w.cur_t = j + 1; }
                int acc = 0;
                if (j > 0) { acc = n_draft++ < 3 ? 0 : (u(rng) < 0.55 ? 1 : 0); }   // the opening drafts miss, as they did on W10
                static const double warm[3] = { 23000.0, 10000.0, 7300.0 };       // a size's first rounds: 47, 34, 31 ms for 2 rows
                const int k = ran[j]++;
                const double dt = (j == 0 ? 20700.0 : 24100.0) + (j == 1 && k < 3 ? warm[k] : 0.0);   // the 1-row graph is warm from the answer before
                now += (int64_t) dt; t += dt; n_gen += 1 + acc; rows1 += j == 0;
            }
            return std::make_pair(n_gen / (t / 1e3), rows1);
        };
        double r_all = 0.0, r_pol = 0.0; int rows1 = 0;   // over 20 answers: one answer's opening luck may rightly stop drafting
        for (unsigned seed = 1; seed <= 20; ++seed) { const auto a = sim(false, seed), p = sim(true, seed); r_all += a.first; r_pol += p.first; rows1 += p.second; }
        printf("slow answer start, 20 answers: always 1 draft %.4f t/ms, policy %.4f t/ms (%.1f rounds an answer without a draft)\n", r_all / 20, r_pol / 20, rows1 / 20.0);
        assert(r_pol >= 0.97 * r_all);
    }
    // a size never run is priced off the line through the measured ones. W10 Inkling 12k + DSpark (2026-12-14): 1 row 31.5 ms and 3 rows 59.7 ms measured,
    // so the line put 4 rows at 73.8 ms, a tie with 3 rows at q 0.85, and 4 to 6 rows were never run in 1500 rounds. A size the line puts within its own
    // error of the best is run once to measure it (an error not known yet counts as large): here 4 rows must be tried
    {
        spec_window_fork w;
        w.cost[1] = 31500; w.cw[1] = 1.0; w.cost[3] = 59700; w.cw[3] = 1.0;
        for (int k = 1; k <= 5; ++k) { w.tested[k] = 20.0; w.taken[k] = 17.0; }
        const int b = w.best(5);
        printf("1 and 3 rows measured, 4 rows on the line at a tie: pick %d drafts (%s)\n", b, w.why);
        assert(b == 3);
    }
    // the same machine in a reply: rows past 3 cost 3 ms each (their experts are mostly the ones the first rows read), the 2-row round is slow. The best
    // fixed window is the whole proposal; the policy must get within 3% of it
    {
        const double row_ms[7] = { 0, 31.5, 52.0, 59.7, 63.0, 66.0, 69.0 };
        auto sim = [&](int fixed, unsigned seed, int * last) {
            spec_window_fork w; std::mt19937 rng(seed); std::uniform_real_distribution<double> u(0.0, 1.0);
            int64_t now = 1000000; int n_gen = 0; double t_meas = 0.0; int n_meas = 0;
            for (int r = 0; r < 1500; ++r) {
                w.round(now, n_gen);
                const int j = fixed >= 0 ? fixed : w.pick(5);
                if (fixed >= 0) { w.cur_t = j + 1; }
                int acc = 0; while (acc < j && u(rng) < 0.85) { ++acc; }
                const double dt = row_ms[j + 1] * 1000.0 + (w.seen[j + 1] == 0 ? 12000 : 0);
                now += (int64_t) dt; n_gen += 1 + acc;
                if (r >= 500) { t_meas += dt; n_meas += 1 + acc; }
                if (last) { *last = j; }
            }
            return n_meas / (t_meas / 1e3);
        };
        double best = 0.0; int best_j = 0, last = -1;
        for (int j = 0; j <= 5; ++j) { const double r = sim(j, 30, nullptr); if (r > best) { best = r; best_j = j; } }
        const double pol = sim(-1, 30, &last);
        printf("rows past 3 cheap, 2 rows slow: best fixed %d drafts %.4f t/ms, policy %.4f t/ms (last pick %d)\n", best_j, best, pol, last);
        assert(pol >= 0.97 * best);
    }
    printf("ok\n");
    {   // the stored prior (save/load): request 1 of a new process starts where an earlier run ended, in ratios and chances only
        const double cost_t[7] = { 0, 87400, 114300, 135000, 155100, 201000, 211000 };
        const double code[6] = { 0, 0.85, 0.82, 0.78, 0.6, 0.5 }, prose[6] = { 0, 0.55, 0.35, 0.25, 0.2, 0.15 };
        spec_window_fork old; run_world(old, cost_t, code, 600, 11);
        const std::string st = old.save();
        printf("saved prior: %s\n", st.c_str());
        assert(!st.empty());
        spec_window_fork chk; assert(chk.load(st.c_str()) && !chk.load("v0 1 2") && !chk.load("v1 1 2 ;"));   // round trip; other formats change nothing
        double cold = 0, warm = 0;
        for (unsigned sd = 20; sd < 30; ++sd) {
            spec_window_fork a; cold += run_world(a, cost_t, code, 150, sd);
            spec_window_fork b; b.load(st.c_str()); warm += run_world(b, cost_t, code, 150, sd);
        }
        printf("first 150 rounds, same text: cold %.6f t/ms, with the prior %.6f t/ms\n", cold / 10, warm / 10);
        assert(warm >= 0.99 * cold);   // on the 12-20 window code (line-priced sizes, draft confidence) the prior is within noise in the simulator (0.019171 vs 0.019216 t/ms); a real request 1 decides
        // the text differs from the run that stored the prior (code then, prose now): the live rounds must win, within 3% of a cold start over 300 rounds
        double cold_p = 0, warm_p = 0;
        for (unsigned sd = 40; sd < 50; ++sd) {
            spec_window_fork a; cold_p += run_world(a, cost_t, prose, 300, sd);
            spec_window_fork b; b.load(st.c_str()); warm_p += run_world(b, cost_t, prose, 300, sd);
        }
        printf("300 rounds of prose after a code prior: cold %.4f t/ms, with the prior %.4f t/ms\n", cold_p / 10, warm_p / 10);
        assert(warm_p >= 0.97 * cold_p);
    }
    {   // prose and code alternate every 40 rounds: told the class, the tuner must beat one chance for both
        const double cost_t[7] = { 0, 87400, 114300, 135000, 155100, 201000, 211000 };
        const double code[6] = { 0, 0.9, 0.88, 0.85, 0.8, 0.75 }, prose[6] = { 0, 0.5, 0.3, 0.2, 0.15, 0.1 };
        double blind = 0, told = 0;
        for (unsigned sd = 60; sd < 70; ++sd) {
            spec_window_fork a; blind += run_world(a, cost_t, prose, 600, sd, code, 40, false);
            spec_window_fork b; told  += run_world(b, cost_t, prose, 600, sd, code, 40, true);
        }
        printf("prose and code every 40 rounds: one chance %.4f t/ms, a chance per class %.4f t/ms (%+.1f%%)\n", blind / 10, told / 10, 100.0 * (told / blind - 1.0));
        assert(told >= blind);
        spec_window_fork w; run_world(w, cost_t, prose, 600, 70, code, 40, true);
        assert(w.ctested[1][1] > 0.0 && w.ctaken[1][1] / w.ctested[1][1] > w.ctaken[0][1] / w.ctested[0][1]);   // code drafts hold more often than prose ones
        spec_window_fork r; assert(r.load(w.save().c_str()) && r.ctested[1][1] > 0.0 && r.ctaken[1][1] / r.ctested[1][1] > r.ctaken[0][1] / r.ctested[0][1]);   // the classes round-trip
    }
    {   // the window weighed with each round's own draft confidences against one learned chance per position
        const double cost_t[7] = { 0, 87400, 114300, 135000, 155100, 201000, 211000 };
        double blind = 0, told = 0;
        for (unsigned sd = 80; sd < 90; ++sd) {
            spec_window_fork a; blind += run_conf(a, cost_t, 600, sd, false, 40);
            spec_window_fork b; told  += run_conf(b, cost_t, 600, sd, true, 40);
        }
        printf("draft confidences, prose and code every 40 rounds: by position %.4f t/ms, by confidence %.4f t/ms (%+.1f%%)\n", blind / 10, told / 10, 100.0 * (told / blind - 1.0));
        assert(told >= 1.03 * blind);
        double b1 = 0, t1 = 0;   // one kind of text: never worse
        for (unsigned sd = 90; sd < 100; ++sd) { spec_window_fork a; b1 += run_conf(a, cost_t, 600, sd, false, 0); spec_window_fork b; t1 += run_conf(b, cost_t, 600, sd, true, 0); }
        printf("draft confidences, prose only: by position %.4f, by confidence %.4f t/ms\n", b1 / 10, t1 / 10);
        assert(t1 >= 0.99 * b1);
    }
    {   // pays(): the verdict a draft is unloaded by. A draft that holds and is cheap pays, one that misses or doubles the round does not, nothing measured: no verdict
        const double cheap[7] = { 0, 50000, 60000, 70000, 80000, 90000, 100000 }, dear[7] = { 0, 50000, 110000, 170000, 230000, 290000, 350000 };
        const double good[6] = { 0, 0.85, 0.8, 0.75, 0.7, 0.65 }, bad[6] = { 0, 0.08, 0.05, 0.05, 0.05, 0.05 };
        spec_window_fork none; assert(none.pays() == 0);
        {   // Glimmer 30B + DFlash, two cards at 100 W, 2026-12-23, two answers of 794 tokens: the best window promises more than the 92.0 ms round once the draft is
            // gone, the answers took 91.9 ms a token, the prompts 9.4 s more. At full power a draft that wins the answers by a third carries the same share of a prompt
            spec_window_fork o; o.cost[1] = 130200.0; o.cw[1] = 1.0; o.own1 = 38200.0; o.cost[2] = 150000.0; o.cw[2] = 1.0; o.seen[2] = 1000; o.n_off[1] = 500; o.n_acc[1] = 390;
            o.on_n = 380; o.on_tok = 760.0; o.on_us = 760.0 * 91900.0; o.all_tok = 794.0;
            assert(o.pays_best(0.0) == 1 && o.pays(0.0, 9.4e6) == -1 && o.pays(0.0, 0.0) == -1);
            o.on_us = 760.0 * 60000.0; assert(o.pays(0.0, 9.4e6) == 1 && o.pays(0.0, 30e6) == -1);
            o.on_n = 40; assert(o.pays(0.0, 9.4e6) == 1);   // too few rounds past the cold start: no verdict from them
        }
        {   // MiniMax M3.1 with a DSpark draft, 3.2x the free VRAM: the old size guess started at 0 and did not load the draft at all
            assert(spec_depth_start_fork(3.2, true) == 1 && spec_depth_start_fork(3.2, false) == 0);
            assert(spec_depth_start_fork(1.9, true) == 2 && spec_depth_start_fork(1.0, true) == 3);
        }
        {   // GLM 5.3, MTP draft of 3 beside copies of up to 16: the 9 rows of a copied round are a step of the answer, a next turn's prompt is not
            assert(!spec_answer_step_fork(true, 3182, 3182, 9, 3, 3));    // the old rule: the draft's own depth only
            assert( spec_answer_step_fork(true, 3182, 3182, 9, 3, 16) && spec_answer_step_fork(true, 3182, 3182, 17, 3, 16));
            assert(!spec_answer_step_fork(true, 3182, 3182, 18, 3, 16) && !spec_answer_step_fork(true, 3000, 3182, 4, 3, 16) && !spec_answer_step_fork(false, 3182, 3182, 1, 3, 16));
        }
        {   // a model draft beside copies: held back to time a 1-row round again, it comes back once the rounds nobody drafted are booked on it (ran(0)), never without
            for (const bool booked : { false, true }) {
                spec_window_fork o; o.begin(); int64_t t = 1000000; int n = 0, held = 0;
                o.round(t, n);
                for (int i = 0; i < 12; ++i) { o.ran(i < 6 ? 0 : 1); t += i < 6 ? 114000 : 180000; n += i < 6 ? 1 : 2; o.round(t, n); }
                o.cost[1] *= 0.05; o.cw[1] *= 0.05;   // aged: counts as not measured
                assert(!o.measured(1));
                for (int i = 0; i < 40; ++i) {
                    const int b = o.best(4);
                    held += b == 0;
                    if (b > 0) { o.ran(1); } else if (booked) { o.ran(0); }
                    t += b > 0 ? 180000 : 114000; n += b > 0 ? 2 : 1; o.round(t, n);
                }
                assert(booked ? held <= 2 * spec_window_fork::STEADY : held == 40);
            }
        }
        {   // GLM 5.3 on 8 GB with 30 % of its draft's experts: 127.1 ms a round without drafts, 18.4 of it the draft's call, 94.9 ms a token with them. The next
            // answer without the draft took 110 ms a token: by the measured times it pays, the forecast of 16.1 ms for the experts back unloaded it
            spec_window_fork o; o.cost[1] = 127100.0; o.cw[1] = 1.0; o.own1 = 18400.0; o.cost[2] = 171400.0; o.cw[2] = 1.0; o.seen[2] = 1000; o.n_off[1] = 100; o.n_acc[1] = 84;
            o.on_n = 85; o.on_tok = 185.0; o.on_us = 185.0 * 94900.0; o.all_tok = 185.0;
            assert(o.pays(0.0, 29000.0) == 1 && o.pays(16100.0, 29000.0) == -1);
        }
        {   // 1-row rounds of 50 ms with 11 ms of the draft's own call in each; a round of 2 rows does not count into it
            spec_window_fork o; o.begin(); int64_t t = 1000000; int n = 0;
            o.round(t, n);
            for (int i = 0; i < 40; ++i) { const int rows = i % 8 == 7 ? 2 : 1; o.cur_t = rows; o.own += rows == 1 ? 11000.0 : 40000.0; t += 50000; n += 1; o.round(t, n); }
            assert(std::fabs(o.own_us() - 11000.0) < 1.0 && std::fabs(o.base_us(0.0) - 39000.0) < 1.0);
        }
        for (const double own : { 6200.0, 16700.0 }) {   // W10 Nano, request 1: 54.2 and 73 ms rounds, draft 1 holds 0.77, the experts would save 4.1 ms: only the catch-up call counted kept the draft, the guess (10.5 ms) too drops it
            spec_window_fork o; o.cost[1] = 54200.0; o.cost[2] = 73000.0; o.cw[1] = o.cw[2] = 1.0; o.own1 = own; o.seen[2] = 1000; o.n_off[1] = 100; o.n_acc[1] = 77;
            assert(o.pays(4100.0) == (own < 10000.0 ? 1 : -1));
        }
        for (unsigned sd = 200; sd < 220; ++sd) {
            spec_window_fork a; run_world(a, cheap, good, 400, sd); assert(a.pays() == 1);
            spec_window_fork b; run_world(b, cheap, bad,  400, sd); assert(b.pays() == -1);
            spec_window_fork c; run_world(c, dear,  good, 400, sd); assert(c.pays() == -1);
            spec_window_fork d; run_world(d, cheap, bad,    3, sd); assert(d.pays() == 0);
            // the VRAM's price: a draft that wins a little (2.5 tokens in 100 ms against 1 in 50 ms) pays at no price, not when the experts would save 20 ms a round (break-even is about 11)
            const double mid[7] = { 0, 50000, 75000, 100000, 125000, 150000, 175000 };
            spec_window_fork e; run_world(e, mid, good, 400, sd); assert(e.pays() == 1 && e.pays(1000.0) == 1 && e.pays(20000.0) != 1);
            // the draft's own call in the 1-row round counts the same way as the experts' part
            spec_window_fork f = e; f.own1 = 20000.0 * f.cw[1]; assert(f.pays() != 1 && std::fabs(f.base_us(0.0) - (f.cost[1] / f.cw[1] - 20000.0)) < 1.0);
        }
    }
    {   // MiMo V2.6 Flash + MTP, two requests (2026-12-23): 18.3 ms a token with the draft, 19.3 without it; the 1-row round 22.4 ms, 4.0 of them the draft's own call
        spec_window_fork m;
        m.cw[1] = m.cw[2] = 1.0; m.cost[1] = 22400.0; m.cost[2] = 28700.0; m.own1 = 4000.0; m.seen[2] = 100;
        m.n_off[1] = 100; m.n_acc[1] = 79; m.on_n = 2315; m.on_tok = 3994.0; m.on_us = 3994.0 * 18300.0; m.all_tok = 3994.0;
        assert(std::fabs(m.base_us(0.0) - 18400.0) < 1.0 && m.pays(0.0, 54000.0) == -1);   // the subtraction alone unloaded it
        m.start1_us = 20300.0; assert(m.pays(0.0, 54000.0) == 1);
        m.start1_us = 30000.0; assert(std::fabs(m.base_us(0.0) - 22400.0) < 1.0);          // a slow start check: never above the round timed with the draft
        m.start1_us = 20300.0; m.on_us = 3994.0 * 21000.0; assert(m.pays(0.0, 54000.0) == -1);   // a draft that loses still goes
    }
    {   // the draft's verdict at the start: measured cells (ms), 2026-12-23
        const double glimmer[] = { 170.2, 222.5 }, ergo[] = { 420.1 }, glm24[] = { 150.0, 187.9, 227.4 }, glm8[] = { 170.6, 234.0, 288.1 }, ds4[] = { 199.5, 231.0, 266.8 }, none[] = { 0.0 };
        assert(!spec_start_pays_fork(92.5, glimmer, 2));
        assert(!spec_start_pays_fork(177.3, ergo, 1));
        assert(spec_start_pays_fork(100.1, glm24, 3));
        assert(!spec_start_pays_fork(98.0, glm8, 3));   // 8.1 o/s with it, 8.7 without
        assert(spec_start_pays_fork(132.6, ds4, 3));
        assert(!spec_start_pays_fork(100.0, none, 1));
        // Qwen3-Next 80B + MTP, 280 W: 171 o/s without the draft, 117 with it: every rejected draft costs a second decode
        const double q3next[] = { 16.9, 11.8, 13.2 };
        assert(spec_start_pays_fork(5.7, q3next, 3) && !spec_start_pays_fork(5.7, q3next, 3, 0.8, true));
        // MiMo V2.6 Flash + MTP: its rounds in the answer, 64% accepted: 53.0 o/s against 52.4
        const double mimo[] = { 33.8, 42.3 };
        assert(!spec_start_pays_fork(18.7, mimo, 2, 0.64));
        const double close[] = { 34.6, 42.0, 57.9 }; assert(!spec_start_pays_fork(20.3, close, 3, 0.76));   // its start check: a close one goes
        const double q3now[] = { 18.1, 11.0, 14.2 }; assert(spec_start_pays_fork(6.0, q3now, 3));
        // drafts that won keep winning at 60%: NemoChonk Nano 1.33x, DeepSeek V4.1 Flash 1.18x
        const double nano[] = { 19.0, 17.2, 24.9 }, ds41[] = { 32.0, 39.5, 63.3 };
        assert(spec_start_pays_fork(10.9, nano, 3, 0.6) && spec_start_pays_fork(22.5, ds41, 3, 0.6));
        assert(spec_start_accept_fork(0, 0) == 0.7 && spec_start_accept_fork(3, 15) < 0.25 && spec_start_accept_fork(6, 15) == 0.7 && spec_start_accept_fork(15, 15) == 0.7);
        const double nano2[] = { 26.0, 18.0, 22.0 }; assert(spec_start_pays_fork(11.0, nano2, 3, spec_start_accept_fork(6, 15)) && !spec_start_pays_fork(11.0, nano2, 3, spec_start_accept_fork(4, 15)));
    }
    {   // Gemma 4 31B on two cards: its rounds pay at 70%; too few countable drafts are no reason to unload, a draft that is never right is
        const double gemma[] = { 33.0, 41.5, 52.1 };
        assert(spec_start_accept_fork(0, 4) == 0.7 && spec_start_accept_fork(0, 5) == 0.0);
        assert(spec_start_pays_fork(26.8, gemma, 3, spec_start_accept_fork(1, 4)) && !spec_start_pays_fork(26.8, gemma, 3, spec_start_accept_fork(1, 9)));
    }
    {   // a rejected draft on a state that cannot be cut back: a round boundary without a token, then the accepted part again. One round, both decodes
        spec_window_fork w; w.begin(); int64_t now = 1000; int n_gen = 1;
        w.round(now, n_gen);
        for (int i = 0; i < 12; ++i) {
            w.ran(2);
            now += 12000; w.round(now, n_gen);   // rejected: nothing generated yet
            now += 11000; n_gen += 2; w.round(now, n_gen);
        }
        assert(w.seen[3] == 12 && w.measured(3) && std::fabs(w.cost[3] / w.cw[3] - 23000.0) < 1.0);
        assert(w.n_off[1] == 12 && w.n_acc[1] == 12 && w.n_off[2] == 12 && w.n_acc[2] == 0);
    }
    {   // --prefer: NemoChonk Flash, 12.7k prompt, 280 W, 2026-12-23: 11.4 s without the draft, 15.2 with it; NemoChonk Nano on 8 GB: 25.2 s and 25.3 s
        double flash = 3.8e6, nano = 0.1e6, none = 0.0, d = flash;
        assert(spec_prefer_drops_fork(true, false, flash, 15.2e6) && flash == 3.8e6);
        assert(!spec_prefer_drops_fork(true, false, nano, 25.3e6) && !spec_prefer_drops_fork(true, false, none, 0.0));
        assert(!spec_prefer_drops_fork(false, false, d, 15.2e6) && d == 3.8e6 && !spec_prefer_drops_fork(true, true, d, 15.2e6) && d == 3.8e6);
        assert(!spec_prefer_drops_fork(false, true, d, 15.2e6) && d == 0.0);
    }
    {   // a copy size whose graph is built again now and then is priced by its rounds alone, one that builds in every round with the build; only a few sizes are used
        const auto price = [](int every) {
            spec_window_fork w; w.scattered = true; w.begin(); int64_t now = 1000, built = 0; int n_gen = 1;
            w.round(now, n_gen, built);
            for (int i = 0; i < 24; ++i) {
                w.ran(2); const bool b = i % every == 0;
                now += 12000 + (b ? 25000 : 0); built += b ? 25000 : 0; n_gen += 2; w.round(now, n_gen, built);
                w.ran(0); now += 7000; n_gen += 1; w.round(now, n_gen, built);
            }
            return w.cost[3] / w.cw[3];
        };
        assert(std::fabs(price(4) - 12000.0) < 1.0 && std::fabs(price(1) - 37000.0) < 1000.0);
        spec_window_fork w; w.scattered = true; int n = 0; for (int j = 0; j <= 16; ++j) { n += w.size_ok(j); }
        assert(n == 6 && w.size_ok(16) && !w.size_ok(3));
    }
    {   // round times from the server's start: no copy is made only to time a size, and the slow first round after a rebuilt plan is not taken as the size's price
        double us[spec_window_fork::T_MAX + 1] = {};
        us[1] = 6700; us[2] = 9100; us[3] = 10200; us[5] = 13300; us[9] = 16800; us[17] = 19700;
        spec_window_fork w; w.scattered = true; w.warmed(us); w.begin();
        int64_t now = 1000, built = 0; int n_gen = 1, copies = 0;
        w.round(now, n_gen, built);
        for (int i = 0; i < 200; ++i) {   // nothing the copy proposes holds
            const int j = w.pick(16, 0);
            assert(std::strstr(w.why, "to measure") == nullptr); w.why[0] = 0;
            const bool first = j > 0 && ++copies == 1;
            now += first ? 27000 : (int64_t) (j > 0 ? us[j + 1] : us[1]); built += first ? 9000 : 0; n_gen += 1;
            w.round(now, n_gen, built);
            if (first) { assert(w.cost_est(j + 1) < 1.1 * us[j + 1]); }
        }
        fprintf(stderr, "times from the start: %d of 200 rounds copied where nothing holds\n", copies);
        assert(copies >= 1 && copies <= 12);
    }
    {   // a size timed while the experts came back after the prompt: DeepSeek V4.1, 2026-12-29, every copy right. Its second 9-row round took 591 ms, 217 later, and
        // that one sample held the answer at 5 rows of 161 ms. Rows of 9 can not cost more than 9/5 of the 5-row round. A size that really is that dear is not tried for ever
        double us[spec_window_fork::T_MAX + 1] = {}, real[spec_window_fork::T_MAX + 1] = {};
        us[1] = 53900; us[2] = 94400; us[3] = 108500;
        real[1] = 55600; real[2] = 94400; real[3] = 108500; real[5] = 161300; real[9] = 217000; real[17] = 285600;
        for (const bool dear : { false, true }) {
            if (dear) { real[9] = 591000; real[17] = 900000; }
            spec_window_fork w; w.scattered = true; w.warmed(us); w.begin();
            int64_t now = 1000; int n_gen = 1, n[spec_window_fork::T_MAX + 1] = {};
            w.round(now, n_gen);
            for (int i = 0; i < 6; ++i) { w.ran(4); now += 161300; n_gen += 5; w.round(now, n_gen); }
            const int64_t t0 = now; const int g0 = n_gen;
            while (n_gen - g0 < 480) {
                const int j = w.pick(16, 20); w.why[0] = 0;
                now += (int64_t) (n[j + 1]++ < 2 && j == 8 ? 591000 : real[j + 1]); n_gen += j + 1;
                w.round(now, n_gen);
            }
            fprintf(stderr, "a slow first sample of 9 rows, %s: %.1f ms a token; rounds of 5, 9, 17 rows: %d, %d, %d\n", dear ? "it is that dear" : "it was the refill", (now - t0) / 1000.0 / (n_gen - g0), n[5], n[9], n[17]);
            if (dear) { assert(n[9] <= 12 && n[5] > 50); } else { assert(n[9] + n[17] > 3 * n[5]); }
        }
    }
    {   // copies come scattered: one round in six has a proposal, each of another length, so no size of 2 rows and more ever runs three times in a row. Its time was
        // never booked and the size was tried again at every proposal: GLM 5.3 3.5-bit, 2026-12-27: 130 of 175 copy rounds were such trials, the answer 4 to 6 % slower
        const auto answer = [](bool scattered, int & trials) {
            spec_window_fork w; w.scattered = scattered; w.begin();
            std::mt19937 rng(7); std::uniform_real_distribution<double> u(0.0, 1.0);
            int64_t now = 1000; int n_gen = 1, tok = 0; double t = 0.0; trials = 0;
            for (int r = 0; r < 1000; ++r) {
                w.round(now, n_gen);
                const int prop = r % 6 == 5 ? 1 + (int) (u(rng) * 16.0) : 0;
                w.why[0] = 0;
                const int j = w.pick(prop);
                trials += j > 0 && strstr(w.why, "to measure") != nullptr;
                int acc = 0; while (acc < j && u(rng) < 0.4) { ++acc; }
                const double dt = 43200.0 + 21000.0 * j;   // a copy never pays here: 1.4 tokens for 64 ms
                now += (int64_t) dt; n_gen += 1 + acc; tok += 1 + acc; t += dt;
            }
            return t / tok / 43200.0;   // time a token against no copies
        };
        int n_old = 0, n_new = 0;
        const double old = answer(false, n_old), now = answer(true, n_new);
        fprintf(stderr, "scattered copies: in a row %.3f of the time without copies, %d trials; counted in all %.3f, %d trials\n", old, n_old, now, n_new);
        assert(n_old > 100 && n_new < 60 && now < 1.01 && now < old);
    }
    return 0;
}
