// Unit test of CUDA's room before anything can load a kernel (src/llama-room-fork.h room_lo_before_plan). No GPU, no model.
// The numbers are CUDA0's of the Hy4 start that failed on 2026-11-26 (release b16903, RTX 3090): blocks of 2.43 MiB, a tail area of 132 blocks (every
// kernel of the build, 202 MiB, measured by the probe processes, plus the page tables of the pins still to come, 117 MiB), 4 MiB free beside the pool.
// The order that failed: CUDA's room from the start held the pins' share only (49 blocks), and the first call's scratch plan (the 2-token warmup's flash
// attention) ran before the lend grew the room: it loaded its kernel with what the pins left and aborted, out of memory. The rule: the whole tail area is
// CUDA's before anything can load a kernel (the pool's start, a class not seen yet), from the pool, whatever is free beside it (also 0 MiB).
// The binary runs the checks on the rule and on the old order: the rule must pass all, the old order must fail the kernel checks.
// build: cmake --build <dir> --target test-room-fork;  run: ctest -R test-room-fork
#include "../src/llama-room-fork.h"
#include "../ggml/src/ggml-cuda/load-guard-fork.h"

#include <cstdio>
#include <thread>

static const size_t MiB       = (size_t) 1 << 20;
static const size_t B         = (size_t) (2.43 * MiB);
static const size_t vol_lo    = 18730 * MiB;           // the tail area's first byte, a block edge
static const size_t tail_real = vol_lo + 132 * B;      // the pool's end: 132 blocks of tail area
static const size_t room_max  = tail_real - vol_lo;    // the whole tail area (sized from the kernels and the pins)
static const size_t pins      = 117 * MiB;             // page tables of the pins the loader made after the sizing
static const size_t kernels   = 202 * MiB;             // every kernel of this build loaded (the probe processes)

static size_t lo_of(size_t want, bool seen, size_t rmax = room_max) { return room_lo_before_plan(want, seen, vol_lo, tail_real, rmax, vol_lo, B); }

// the room's first byte at the pool's start and at the first call's plan, by the rule and by the old order
static size_t start_rule()        { return lo_of(tail_real, false); }                 // nothing is seen at the start
static size_t plan_rule(size_t s) { return lo_of(s, false); }                         // the warmup's class is not seen yet
static size_t start_old()         { return tail_real - (pins + B - 1) / B * B; }      // the pins' share (poolx_up(sz_pins, step))
static size_t plan_old(size_t s)  { return s; }                                       // the room grew after the plan

static int failed(size_t (*start)(), size_t (*plan)(size_t)) {
    int n = 0;
    auto check = [&](bool c, const char * what) { if (!c) { n++; fprintf(stderr, "  fails: %s\n", what); } };
    const size_t s = start(), p = plan(s);
    // at the plan CUDA holds the pins' page tables and may load every kernel; the free VRAM beside the pool is not counted on (4 MiB that day, or none)
    for (size_t beside : { 4 * MiB, (size_t) 0 }) {
        check(beside + (tail_real - p) >= pins + kernels, beside ? "first call's plan, 4 MiB beside the pool: every kernel fits" : "first call's plan, 0 MiB beside the pool: every kernel fits");
    }
    check(tail_real - s >= room_max, "the pool's start: the room is the whole tail area");
    check(p == s || tail_real - s < room_max, "the room is enough already at the plan: no extra block");
    check(p >= vol_lo && p <= tail_real && (p - vol_lo) % B == 0, "the room's edge is a block edge in the tail area");
    return n;
}

int main() {
    int n_fn = 0;
    auto check = [&](bool c, const char * what) { if (!c) { n_fn++; fprintf(stderr, "  fails: %s\n", what); } };
    const size_t want = tail_real - 49 * B;   // a room of 49 blocks
    check(lo_of(want, true) == want, "class seen: the room stays (nothing evicted)");
    check(lo_of(want, false) == vol_lo, "class not seen yet: the whole tail area");
    check(lo_of(vol_lo, false) == vol_lo, "the room is the whole area already: no extra block");
    check(lo_of(want, false, 100 * B + B / 2) == tail_real - 101 * B, "room limit 100.5 blocks (the driver's chunks): 101 blocks");
    check(lo_of(vol_lo, false, room_max / 2) == vol_lo, "a larger room than asked stays (the room only grows here)");
    check(lo_of(tail_real, false, 0) == tail_real, "no room on the card (no VMM, --moe room=0): nothing changes");

    {   // Recorded graphs on a card whose cache is full (ERNIE 5.5 on 8 GB, 2026-12-24): one decode graph, a call every 0.3 s. A graph is recorded at its
        // second run as built; a change of the room builds it again; a give-back leaves 63 MiB free, under the 64 the recording rule keeps; a recording made
        // with the room whole takes 65 MiB and leaves its place to the next once it is idle. Returns the first call that replays a recording (-1: none)
        auto first_replay = [](bool hold_on, bool lend_on, bool whole_at_start, int n_calls) {
            const size_t keep = 64 * MiB, gen_b = 65 * MiB, free_whole = 531 * MiB, free_small = 63 * MiB;
            size_t free_b = whole_at_start ? free_whole : free_small;
            bool whole = whole_at_start, lend_due = false, lent = false;
            int  runs = 0, held = 0;                       // runs of the graph as built now, give-backs held in a row
            bool rec = false, old_rec = false;             // the graph as built now is recorded; a recording of an earlier build still holds its place
            int64_t old_used = 0, since = 0, last = 0, now = 0;
            auto rebuilt = [&]() { if (rec) { old_rec = true; old_used = now; } rec = false; runs = 0; };
            for (int c = 0; c < n_calls; ++c, now += 300000) {
                if (lend_due) { lend_due = false; whole = true; free_b += free_whole - free_small; rebuilt(); }   // the lend, before the graph runs
                bool warming = false, asked = false, rec_now = false;
                if (rec) { return c; }
                if (runs == 0) {
                    warming = true;
                } else {
                    const size_t place = old_rec && now - old_used >= GGML_CUDA_GRAPH_BUSY_US ? 1 : 0;
                    if (ggml_cuda_graph_may_record(free_b, keep, place)) {
                        rec = rec_now = true;
                        since = 0;
                        if (place) { old_rec = false; } else { free_b -= gen_b; }
                    } else {
                        since = ggml_cuda_graph_short_since(since, last, now);
                        last  = now;
                        asked = ggml_cuda_graph_asks_room(now - since, old_rec ? 1 : 0);
                    }
                }
                runs++;
                // the watch after the call
                if (rec_now) { lent = false; }
                if (lend_on && poolx_room_graphs_lend(asked, lent)) { lent = true; lend_due = !whole; }
                if (whole && !lend_due) {   // the cache is full: the room's free bytes go back
                    if (hold_on && poolx_room_graphs_hold(warming, held)) { held++; }
                    else { whole = false; free_b = free_small; rebuilt(); }
                }
                if (!warming) { held = 0; }
            }
            return -1;
        };
        check(first_replay(false, false, true, 400) < 0, "graphs: the old rule records nothing in 400 calls (the regression)");
        const int a = first_replay(true, true, true, 400);
        check(a >= 0 && a <= 8, "graphs: the give-back waits for the recording, the next build takes its place: replay within 8 calls");
        check(first_replay(true, false, false, 400) < 0, "graphs: a give-back before the graph's first run: holding alone records nothing");
        const int b = first_replay(true, true, false, 400);
        check(b >= 0 && b <= 16, "graphs: ... the refused recordings ask, the area is lent once more: replay within 16 calls");
        check(first_replay(false, true, false, 400) < 0, "graphs: the lend without the hold is given back before the recording");
        check(!poolx_room_graphs_hold(true, POOLX_ROOM_GRAPH_RUNS) && !poolx_room_graphs_hold(false, 0), "graphs: a graph that is new at every call holds the give-back two calls, no more");
        check(!poolx_room_graphs_lend(true, true) && !poolx_room_graphs_lend(false, false), "graphs: one lend per ask, until a graph was recorded");
    }
    {   // the tail area after the preheat
        const size_t MiB = (size_t) 1 << 20, st = B;
        const size_t a = room_area_after_preheat(38 * MiB, 20 * MiB, 961 * MiB, st);
        check(a >= 58 * MiB && a < 58 * MiB + st && a % st == 0, "preheat: held 38 + largest first run 20 MiB, in whole blocks");
        check(room_area_after_preheat(38 * MiB, 0, 961 * MiB, st) == poolx_up(38 * MiB + st, st), "preheat: no growth measured: one block of headroom");
        check(room_area_after_preheat(900 * MiB, 200 * MiB, 961 * MiB, st) == 961 * MiB, "preheat: never more than the probe's area");
        check(room_area_after_preheat(38 * MiB, 20 * MiB, 961 * MiB, 0) == 961 * MiB, "preheat: no blocks: the area stays");
    }
    {   // the preheat's sizes
        check(room_least_prompt_n() == 129 && poolx_room_class(room_least_prompt_n()) == 256, "preheat: the least prompt shape is 129 tokens (class 256)");
        const std::vector<int32_t> a = room_preheat_sizes(512), b = room_preheat_sizes(128);
        check(a.size() == 5 && a[0] == 129 && a[1] == 129 && a.back() == 1, "preheat: the prompt shape twice, ends on a decode call");
        check(b.size() == 3 && b[0] == 2, "preheat: a micro-batch under the prompt shape: decode shapes only");
        std::vector<poolx_room_lent> pend; std::vector<int64_t> seen, ran;
        std::vector<int32_t> calls = { 2 };   // the probe decode (common_context_can_seq_rm) ran 2 tokens once before the preheat
        calls.insert(calls.end(), a.begin(), a.end());
        for (int32_t n : calls) { const int64_t c = poolx_room_class(n); if (std::find(seen.begin(), seen.end(), c) == seen.end() && std::none_of(pend.begin(), pend.end(), [&](const poolx_room_lent & q) { return q.cls == c; })) { pend.push_back({ c, 0 }); } ran = { c }; poolx_room_after_call(pend, seen, ran); }
        check(pend.empty() && seen.size() == 3, "preheat: every class seen, nothing pending after it");
        std::vector<int64_t> pre;
        for (int32_t n : a) { if (std::find(pre.begin(), pre.end(), poolx_room_class(n)) == pre.end()) { pre.push_back(poolx_room_class(n)); } }
        check(room_preheat_ready(pre, seen), "preheat: ready once its classes are seen");
        pend.push_back({ 4, 1 });   // the 4-token call each request makes, seen only after request 2
        check(room_preheat_ready(pre, seen), "preheat: a class met later does not hold the shrink back");
        check(!room_preheat_ready(pre, { 1, 2 }) && !room_preheat_ready({}, seen), "preheat: not ready before the prompt class is seen, nor without a preheat");
    }
    {   // the RAM pool's size owner (rp_owner): a grow thread against a give, many interleavings
        int both = 0, during = 0, early = 0;
        for (int it = 0; it < 2000; ++it) {
            rp_owner o;
            std::atomic<bool> pinning{false};
            bool pinned = false, cancelled = false;
            rp_owner_grow_start(o, 1 << 20);
            std::thread grow([&] {
                for (int i = 0; i < it % 7; ++i) { std::this_thread::yield(); }   // the room wait, of varying length
                std::unique_lock<std::mutex> lk;
                if (rp_owner_grow_pin(o, lk) > 0) {
                    pinned = true; pinning.store(true);
                    for (int i = 0; i < it % 5; ++i) { std::this_thread::yield(); }   // the pinning
                    pinning.store(false);
                }
                rp_owner_grow_end(o, lk);
            });
            for (int i = 0; i < it % 3; ++i) { std::this_thread::yield(); }
            {
                std::unique_lock<std::mutex> lk = rp_owner_take(o, &cancelled);
                during += pinning.load();   // the give holds the owner: no grow pins beside it
            }
            rp_owner_join(o);
            early += o.growing.load();
            grow.join();
            both += pinned && cancelled;   // neither is allowed: a give after the grow ended finds nothing to cancel
        }
        check(both == 0, "rp_owner: a grow that pinned was never also cancelled");
        check(during == 0, "rp_owner: a give never runs while a grow pins");
        check(early == 0, "rp_owner: join returns only after the grow ended");
        {   // a grow in steps: a give comes in between two chunks, never during one, and the grow pins nothing after it
            int during_step = 0, after_give = 0, gives_between = 0;
            for (int it = 0; it < 500; ++it) {
                rp_owner o;
                rp_owner_grow_start(o, 8);   // eight chunks of 1
                std::atomic<bool> pinning{false}, gave{false};
                std::thread grow([&] {
                    std::unique_lock<std::mutex> lk;
                    for (;;) {
                        if (rp_owner_grow_pin(o, lk) == 0) { break; }
                        pinning = true;
                        if (gave.load()) { after_give++; }
                        for (int i = 0; i < 1 + it % 3; ++i) { std::this_thread::yield(); }
                        pinning = false;
                        rp_owner_grow_took(o, lk, 1);
                    }
                    rp_owner_grow_end(o, lk);
                });
                for (int i = 0; i < it % 11; ++i) { std::this_thread::yield(); }
                {
                    bool c = false;
                    auto lk = rp_owner_take(o, &c);
                    during_step += pinning.load();
                    gives_between += c;
                    gave = true;
                }
                rp_owner_join(o);
                grow.join();
            }
            check(during_step == 0, "rp_owner: a give never runs during a grow's step");
            check(after_give == 0, "rp_owner: after a give the grow pins no further step");
            check(gives_between > 0, "rp_owner: a give gets in between the steps (it waits one chunk, not the whole grow)");
        }
        rp_owner o;
        check(rp_owner_grow_start(o, 1) && !rp_owner_grow_start(o, 1), "rp_owner: one grow thread at a time");
        bool c = false;
        { auto lk = rp_owner_take(o, &c); }
        std::unique_lock<std::mutex> lk;
        check(c && rp_owner_grow_pin(o, lk) == 0, "rp_owner: a grow waiting for room when a give comes pins nothing");
        rp_owner_grow_end(o, lk);
        check(!o.growing.load() && rp_owner_grow_start(o, 1), "rp_owner: after its end a new grow may start");
    }
    fprintf(stderr, "rule:\n");
    const int n_new = failed(start_rule, plan_rule);
    fprintf(stderr, "old order (the pins' share at the start, the room grew after the plan):\n");
    const int n_old = failed(start_old, plan_old);
    printf("test-room-fork: the rule fails %d checks (function %d), the old order %d\n", n_new, n_fn, n_old);
    if (n_new != 0 || n_fn != 0 || n_old == 0) {
        fprintf(stderr, "test-room-fork: FAILED\n");
        return 1;
    }
    printf("test-room-fork: ok\n");
    return 0;
}
