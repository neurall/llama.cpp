// fork: the window ring of src/llama-idring-fork.h. Its counts of the window's ids must equal a count over a plain deque of the last `cap` tokens,
// through wraparound, tokens with fewer ids, window and k changes, and a reset (--moe req-reset). Standalone: clang++ -std=c++17 tests/test-idring-fork.cpp
#undef NDEBUG   // a release build keeps the asserts
#include "../src/llama-idring-fork.h"
#include <cassert>
#include <cstdio>
#include <deque>
#include <random>
#include <vector>

int main() {
    const int n_exp = 64;
    std::mt19937 rng(7);
    llama_id_ring_fork rc;
    std::vector<int64_t> win(n_exp, 0);   // the ring's counts (as win_count)
    std::deque<std::vector<int32_t>> ref;  // the last cap tokens
    auto leave = [&](int32_t id) { win[id]--; assert(win[id] >= 0); };
    int cap = 0, k = 0, checks = 0;
    for (int phase = 0; phase < 12; ++phase) {
        const int c  = 1 + (int) (rng() % 70);
        const int kk = 1 + (int) (rng() % 8);
        if (phase == 6) {   // reset: the ring empties and the counts start again (req-reset path)
            rc.clear(); std::fill(win.begin(), win.end(), 0); ref.clear();
        }
        rc.fit(c, kk, leave);
        if (c != cap || kk > k) { ref.clear(); cap = c; k = kk; }
        for (int t = 0; t < 3 * c + 5; ++t) {   // 3 windows: every slot wraps
            const int32_t r = rc.push(leave);
            std::vector<int32_t> ids;
            const int m = (int) (rng() % (kk + 1));   // 0..kk ids: skipped ids leave a token short
            for (int i = 0; i < m; ++i) { const int32_t id = (int32_t) (rng() % n_exp); rc.add(r, id); win[id]++; ids.push_back(id); }
            ref.push_back(ids);
            if ((int) ref.size() > cap) { ref.pop_front(); }
            std::vector<int64_t> want(n_exp, 0);
            for (const auto & v : ref) { for (int32_t id : v) { want[id]++; } }
            for (int e = 0; e < n_exp; ++e) {
                if (want[e] != win[e]) { fprintf(stderr, "phase %d token %d expert %d: ring %lld, window %lld\n", phase, t, e, (long long) win[e], (long long) want[e]); return 1; }
            }
            assert(rc.size == (int) ref.size());
            checks++;
        }
    }
    {   // rounds: 1 to 6 rows a round, the repeats counted by the ring equal a count over a deque of the window; a round of 2 rows with one expert is one use, two rounds are two
        llama_id_ring_fork rr; llama_round_uses_fork ru; ru.init(n_exp);
        std::vector<int64_t> cnt(n_exp, 0);
        auto out = [&](int32_t v) { cnt[ru.leave(v)]--; };
        std::deque<std::vector<int32_t>> w;
        const auto run = [&](const std::vector<std::vector<int32_t>> & rows) {
            ru.round++;
            for (const auto & row : rows) {
                rr.fit(64, 4, out);
                const int32_t r = rr.push(out);
                std::vector<int32_t> held;
                for (int32_t id : row) { const int32_t v = ru.use(id); rr.add(r, v); cnt[id]++; held.push_back(v); }
                w.push_back(held);
                if (w.size() > 64) { w.pop_front(); }
            }
        };
        run({ { 5 }, { 5 } });
        assert(cnt[5] == 2 && cnt[5] - ru.again[5] == 1);
        run({ { 5 } });
        assert(cnt[5] - ru.again[5] == 2);
        for (int i = 0; i < 2000; ++i) {
            std::vector<std::vector<int32_t>> rows(1 + rng() % 6);
            for (auto & row : rows) { for (int32_t q = 0; q < 4; ++q) { row.push_back((int32_t) (rng() % 16) * 4 + q); } }   // no expert twice in a row
            run(rows);
            std::vector<int64_t> c(n_exp, 0), a(n_exp, 0);
            for (const auto & row : w) { for (int32_t v : row) { c[v & ~llama_round_uses_fork::AGAIN]++; a[v & ~llama_round_uses_fork::AGAIN] += v >= llama_round_uses_fork::AGAIN; } }
            for (int e = 0; e < n_exp; ++e) { assert(c[e] == cnt[e] && a[e] == (int64_t) ru.again[e] && a[e] <= c[e]); }
        }
    }
    printf("test-idring-fork: %d tokens, counts equal the window's\n", checks);
    return 0;
}
