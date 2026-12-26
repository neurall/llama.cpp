// fork: bell_fetch_copies (src/llama-bellfetch-fork.h): a layer's fetch makes copies only when a slice of a miss is not read in place
// and bell_serve_landing: a layer's experts in RAM are computed while the drive reads the others
#undef NDEBUG   // a release build keeps the asserts
#include "../src/llama-bellfetch-fork.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

// one layer on a clock: pick i's expert is in RAM at land[i], a pick takes `one` on the CPU. old: compute when the last expert is in. Returns the layer's end
static double layer(const std::vector<int32_t> & miss, const std::vector<double> & land, double one, bool old) {
    std::vector<int> todo;
    for (int i = 0; i < (int) miss.size(); ++i) { if (miss[i] >= 0) { todo.push_back(i); } }
    double now = 0;
    std::vector<int> done(miss.size(), 0);
    const auto run = [&](const std::vector<int> & v) { for (int i : v) { assert(land[miss[i]] <= now); done[i]++; } now += one * (double) v.size(); };
    if (old) {
        for (int i : todo) { now = std::max(now, land[miss[i]]); }
        run(todo);
    } else {
        bell_serve_landing(todo, miss.data(), [&](int32_t * ids, int n) {
            double first = land[ids[0]];
            for (int i = 1; i < n; ++i) { first = std::min(first, land[ids[i]]); }
            now = std::max(now, first);
            return (int) (std::stable_partition(ids, ids + n, [&](int32_t e) { return land[e] <= now; }) - ids);
        }, run);
    }
    for (int i = 0; i < (int) miss.size(); ++i) { assert(done[i] == (miss[i] >= 0)); }   // every pick once, never before its expert is in
    return now;
}

int main() {
    // Kimi K3.1's average layer: 12 picks on the CPU at 0.08 ms, one of them from the drive after 2.4 ms: 3.36 ms before, now the 11 others run beside the read
    std::vector<int32_t> miss = { 4, -1, 1, 2, 3, 0, 5, 6, -1, 7, 8, 9, 10, 11 };
    std::vector<double> land(12, 0.0);
    land[4] = 2.4;
    assert(std::abs(layer(miss, land, 0.08, true) - 3.36) < 1e-9);
    assert(std::abs(layer(miss, land, 0.08, false) - 2.48) < 1e-9);
    land[9] = 0.5;   // a second one lands while the others are computed: its turn comes right behind them
    assert(std::abs(layer(miss, land, 0.08, false) - 2.48) < 1e-9);
    for (double & t : land) { t = 1.0; }   // none in RAM: as before
    assert(std::abs(layer(miss, land, 0.08, false) - layer(miss, land, 0.08, true)) < 1e-9);
    miss = { 3, 3, 1 }; land.assign(4, 0.0); land[3] = 1.0;   // two tokens' picks share an expert
    assert(std::abs(layer(miss, land, 0.1, false) - 1.2) < 1e-9);
    assert(bell_serve_landing({}, nullptr, [](int32_t *, int) { return 1; }, [](const std::vector<int> &) { assert(false); }) == 0);

    int asked = 0;
    // every slice in place: no copies (no cap to read, no thread to start), and every slice was asked
    assert(!bell_fetch_copies(3, [&](int, int) { ++asked; return true; }));
    assert(asked == 9);
    // one slice of one miss out of the pool: copies
    assert(bell_fetch_copies(3, [](int k, int sl) { return !(k == 2 && sl == 1); }));
    // no miss: nothing to copy
    assert(!bell_fetch_copies(0, [](int, int) { return false; }));
    printf("test-bellfetch-fork: ok\n");
    return 0;
}
