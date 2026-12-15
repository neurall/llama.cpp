// Unit test of the host's wait for a decode bell (src/llama-bellwait-fork.h). No GPU, no model.
// -DBELLWAIT_TEST_OLD runs the checks on the wait before (no way out but the timeout): the cancelled case then takes the whole timeout and fails.
// build: cmake --build <dir> --target test-bellwait-fork;  run: ctest -R test-bellwait-fork
#include "../src/llama-bellwait-fork.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

static int64_t now_us() { return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::atomic<int> g_cancel{0};
static long             g_polls = 0;

static int wait(const volatile uint32_t * seq, uint32_t seen, int64_t timeout_us) {
#ifdef BELLWAIT_TEST_OLD
    return bell_wait_fork(seq, seen, timeout_us, [] { g_polls++; }, now_us, [] { return false; }, [] { std::this_thread::yield(); });
#else
    return bell_wait_fork(seq, seen, timeout_us, [] { g_polls++; }, now_us, [] { return g_cancel.load() != 0; }, [] { std::this_thread::yield(); });
#endif
}

// one graph run of a card and its host, stepped in a random order: the card rings each node's layer (seq + 1, a miss now and then) and waits at a ring with
// misses until the host's flag names it; the host serves the nodes in order. Splits: the card enters a split once the host served every bell of the one
// before (ggml-backend.cpp's bell_pending), and the host's counts start there. old: the host's rule before (wait for any new seq, take it as served).
// Returns false when neither side can move: the host waits for a ring the card made already
static bool sim_graph(const std::vector<int> & nodes, const std::vector<size_t> & split_at, int n_layer, std::mt19937 & rng, bool old, int lag) {
    std::vector<uint32_t> seq(n_layer), flag(n_layer);
    std::vector<int> miss(n_layer, 0);
    std::vector<bell_count_fork> cnt(n_layer);
    std::vector<uint32_t> seen_old(n_layer);
    for (int l = 0; l < n_layer; ++l) { seq[l] = flag[l] = seen_old[l] = cnt[l].seen = 0xfffffff0u + (uint32_t) l; }   // the counters wrap in the run
    size_t p = 0, h = 0, split = 0;
    bool rung = false, want_set = false, armed = false;
    uint32_t want = 0;
    const size_t n = nodes.size();
    std::uniform_int_distribution<int> coin(0, 99);
    for (int guard = 0; guard < 1000000; ++guard) {
        const size_t s_end = split + 1 < split_at.size() ? split_at[split + 1] : n;
        if (!armed) { for (size_t i = split_at[split]; i < s_end; ++i) { bell_count_arm(cnt[nodes[i]], seq[nodes[i]]); } armed = true; }
        // the card: blocked at a ring with misses until its flag, and at the split's end until the host is through it
        bool card_can = false;
        if (p < s_end) {
            const int l = nodes[p];
            card_can = !rung || !miss[l] || flag[l] == seq[l];
        }
        // the host
        bool host_can = false;
        if (h < s_end) {
            const int l = nodes[h];
            if (old) { host_can = seq[l] != seen_old[l]; }
            else {
                if (!want_set) { want = bell_count_next(cnt[l]); want_set = true; }
                host_can = seq[l] != want - 1;
            }
        }
        if (p == s_end && h == s_end) {   // the split is over: the next one is armed before the card enters it
            if (s_end == n) { return true; }
            split++; armed = false; continue;
        }
        if (!card_can && !host_can) { return false; }
        const bool host_turn = host_can && (!card_can || coin(rng) >= lag);
        if (!host_turn) {
            const int l = nodes[p];
            if (!rung) { seq[l]++; miss[l] = coin(rng) < 30; rung = true; }
            else { p++; rung = false; }
        } else {
            const int l = nodes[h];
            if (old) {
                seen_old[l] = seq[l];
                if (miss[l]) { flag[l] = seq[l]; }
            } else if (bell_count_take(cnt[l], seq[l]) && miss[l]) {
                flag[l] = seq[l];
            }
            h++; want_set = false;
        }
    }
    return false;
}

static void test_count() {
    // Inkling 2's decode graph: layers 4 and 5, the looped layers 6-17 three times, then 18-23 (0-3 have their experts on the card: count only, no ring)
    std::vector<int> nodes = { 4, 5 };
    for (int v = 0; v < 3; ++v) { for (int l = 6; l <= 17; ++l) { nodes.push_back(l); } }
    for (int l = 18; l <= 23; ++l) { nodes.push_back(l); }
    std::mt19937 rng(1);
    int old_stuck = 0;
    for (int it = 0; it < 4000; ++it) {
        const int lag = 20 + (it % 8) * 10;   // how often the card moves when both could: up to a card far ahead of a host that was put to sleep
        std::vector<size_t> splits = { 0 };
        if (it % 3 == 1) { splits.push_back(14); }               // a visit split over two splits
        if (it % 3 == 2) { splits.push_back(14); splits.push_back(26); }
        for (int tok = 0; tok < 3; ++tok) { CHECK(sim_graph(nodes, splits, 24, rng, false, lag)); }
        if (!sim_graph(nodes, splits, 24, rng, true, lag)) { old_stuck++; }
    }
    CHECK(old_stuck > 0);   // the rule before gets stuck: the test sees the bug
    fprintf(stderr, "count: the rule before got stuck in %d of 4000 runs, the counted one in none\n", old_stuck);
    {   // a model without looped layers: one node a layer, the counted rule serves every ring as the rule before did
        std::vector<int> one; for (int l = 0; l < 24; ++l) { one.push_back(l); }
        for (int it = 0; it < 500; ++it) { CHECK(sim_graph(one, { 0 }, 24, rng, false, 50)); CHECK(sim_graph(one, { 0 }, 24, rng, true, 50)); }
    }
    {   // rings nobody served before the split (a graph the host did not watch): the arm starts the count at the card's seq, the stale ring is not served
        bell_count_fork c; c.seen = 5;
        bell_count_arm(c, 9);
        CHECK(bell_count_next(c) == 10);   // waits while seq == 9: the old rule took seq 9 (not served yet) as this node's ring at once
        CHECK(bell_count_take(c, 10));
        CHECK(c.seen == 10);
    }
}

int main() {
    test_count();
    {   // the bell rang before the wait: at once, no poll
        volatile uint32_t seq = 8;
        g_polls = 0;
        CHECK(wait(&seq, 7, 2000000) == 1);
        CHECK(g_polls == 0);
    }
    {   // the card rings a little later
        volatile uint32_t seq = 7;
        std::thread card([&] { std::this_thread::sleep_for(std::chrono::milliseconds(20)); seq = 8; });
        const int64_t t0 = now_us();
        CHECK(wait(&seq, 7, 2000000) == 1);
        CHECK(now_us() - t0 < 1000000);
        CHECK(g_polls > 0);   // the prediction bells are read while it waits
        card.join();
    }
    {   // the launch failed before this layer: the scheduler says so, the wait ends well before its timeout
        volatile uint32_t seq = 7;
        g_cancel = 0;
        std::thread sched([&] { std::this_thread::sleep_for(std::chrono::milliseconds(20)); g_cancel = 1; });
        const int64_t t0 = now_us();
        const int r = wait(&seq, 7, 2000000);
        CHECK(r == -1);
        CHECK(now_us() - t0 < 1000000);
        sched.join();
        g_cancel = 0;
    }
    {   // the launch was given up after this layer's bell kernel ran: the bell counts, its rows are waited for on the card
        volatile uint32_t seq = 7;
        g_cancel = 1;
        std::thread card([&] { std::this_thread::sleep_for(std::chrono::milliseconds(5)); seq = 8; });
        card.join();
        CHECK(wait(&seq, 7, 2000000) == 1);
        g_cancel = 0;
    }
    {   // nothing happens: the timeout
        volatile uint32_t seq = 7;
        const int64_t t0 = now_us();
        CHECK(wait(&seq, 7, 200000) == 0);
        CHECK(now_us() - t0 >= 200000);
    }
    if (g_fail) { fprintf(stderr, "test-bellwait-fork: %d failed\n", g_fail); return 1; }
    printf("test-bellwait-fork: ok\n");
    return 0;
}
