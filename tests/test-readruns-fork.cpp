// fork: cstream's expert reads from the SSD form big runs (src/llama-readruns-fork.h), not one read per slice.
// g++ -std=c++17 -O1 tests/test-readruns-fork.cpp -o test-readruns-fork && ./test-readruns-fork
#undef NDEBUG   // a release build keeps the asserts
#include "../src/llama-readruns-fork.h"

#include <cassert>
#include <cstdio>
#include <vector>

int main() {
    const size_t A = 4096, E = 700 * 1024;   // an expert slice: 0.7 MiB, the next one starts right behind it
    size_t off[8], len[8];
    for (int i = 0; i < 8; ++i) { off[i] = (size_t) i * E + 12345; len[i] = E; }
    // eight neighbours are ONE read (the old rule: eight)
    auto r = rr_build_runs(off, len, 8, A, 64 * 1024, 32u << 20);
    assert(r.size() == 1 && r[0].first == 0 && r[0].count == 8);
    assert(r[0].beg == (off[0] & ~(A - 1)) && r[0].end >= off[7] + len[7] && r[0].end % A == 0);
    // a missing expert between them (a gap of one slice) splits at gap 64 KiB, joins at gap 1 MiB
    size_t off2[3] = { off[0], off[1], off[3] }, len2[3] = { E, E, E };
    r = rr_build_runs(off2, len2, 3, A, 64 * 1024, 32u << 20);
    assert(r.size() == 2 && r[0].count == 2 && r[1].first == 2 && r[1].count == 1);
    r = rr_build_runs(off2, len2, 3, A, 1u << 20, 32u << 20);
    assert(r.size() == 1 && r[0].count == 3);
    // the size limit cuts a run; every slice is in exactly one run, in order
    r = rr_build_runs(off, len, 8, A, 64 * 1024, 2u << 20);
    size_t seen = 0;
    for (const rr_run & x : r) { assert(x.first == seen && x.end - x.beg <= (2u << 20)); seen += x.count; }
    assert(seen == 8 && r.size() == 4);
    // one slice bigger than the limit is one run, nothing is dropped
    r = rr_build_runs(off, len, 1, A, 0, 4096);
    assert(r.size() == 1 && r[0].count == 1);
    assert(rr_build_runs(off, len, 0, A, 0, 4096).empty());
    // cstream's reads in flight: the 32 MiB landing limit over one run's limit, 4 to 8
    assert(rr_slots(4u << 20) == 8 && rr_slots(16u << 20) == 4 && rr_slots(1u << 20) == 8 && rr_slots(6u << 20) == 5);
    {   // started in the order the copies touch them: copy 0 needs (0,0) (1,0), copy 1 needs (1,1), copy 2 (0,1); a run is started once, a copy without a run is skipped
        const auto o = rr_touch_order({ { 0, 0, 1 }, { 0, 1, 1 }, { -1, -1 } }, { 2, 2, 0 });
        const std::vector<std::pair<int, int>> want = { { 0, 0 }, { 1, 0 }, { 1, 1 }, { 0, 1 } };
        assert(o == want);
        assert(rr_touch_order({ {}, {}, {} }, { 0, 0, 0 }).empty());
    }
    // the pool reader's neighbours: queue up e, gate e, down e, up e+1 ... (tensors 0, 1, 2)
    {
        std::vector<rr_cand> q;
        for (long long e = 5; e < 12; ++e) { for (int t = 0; t < 3; ++t) { q.push_back({ t, e, true }); } }   // reader holds (tensor 0, e 4)
        auto p = rr_pick_next(0, 4, q.data(), q.size(), 64, E, E, 32u << 20);
        assert(p.size() == 7 && p[0] == 0 && p[1] == 3 && p[6] == 18);                  // the old rule: no neighbours, 8 reads
        p = rr_pick_next(1, 4, q.data(), q.size(), 64, E, E, 32u << 20);
        assert(p.size() == 7 && p[0] == 1);
        p = rr_pick_next(0, 4, q.data(), q.size(), 64, E, E, 4u << 20);                  // cap: E + 4 x E <= 4 MiB (E = 700 KiB): 4 more
        assert(p.size() == 4 && p.back() == 9);
        q[3].free = false;                                                               // e 6 of tensor 0 is claimed elsewhere: the run ends before it
        p = rr_pick_next(0, 4, q.data(), q.size(), 64, E, E, 32u << 20);
        assert(p.size() == 1 && p[0] == 0);
        q[3].free = true; q[3].e = 7;                                                    // a gap in e
        p = rr_pick_next(0, 4, q.data(), q.size(), 64, E, E, 32u << 20);
        assert(p.size() == 1);
        p = rr_pick_next(0, 4, q.data(), q.size(), 4, E, E, 32u << 20);                  // the window: 4 jobs hold e 5 and no more
        assert(p.size() == 1);
    }
    {   // the RAM pool reader's run limit: one run fills the drive's measured queue (block x in flight), 4..32 MiB; the old limit was one block, so two 0.7 MiB experts never joined
        const size_t K = 1024, M = 1024 * 1024;
        assert(rr_run_cap(1024 * K, 8) == 8 * M);                                       // the 8 GB laptop Micron: 1024K x 8
        assert(rr_run_cap(256 * K, 32) == 8 * M);                                       // the default shape
        assert(rr_run_cap(256 * K, 2) == 4 * M);                                        // a shallow queue: at least 4 MiB
        assert(rr_run_cap(16 * M, 8) == 32 * M);                                        // the landing limit
        const size_t cap = rr_run_cap(1024 * K, 8);
        std::vector<rr_cand> q;
        for (long long e = 5; e < 40; ++e) { for (int t = 0; t < 3; ++t) { q.push_back({ t, e, true }); } }   // up e, gate e, down e, ...
        const auto p = rr_pick_next(0, 4, q.data(), q.size(), 64, E, E, cap);
        assert(p.size() >= 8);                                                          // 0.7 MiB experts: at least 9 in one 8 MiB read
        assert(rr_pick_next(0, 4, q.data(), q.size(), 64, E, E, 1024 * K).empty());      // old cap (one block): no run
    }
    {   // holes: experts already in RAM are not queued; the run reads through a hole of at most gap_bytes (the 8 GB laptop: a third of Qwen3.8's experts sit in RAM, runs ended at ~3)
        std::vector<rr_cand> q;
        for (long long e : { 5LL, 6LL, 8LL, 9LL, 12LL, 13LL }) { for (int t = 0; t < 3; ++t) { q.push_back({ t, e, true }); } }
        auto p = rr_pick_next(0, 4, q.data(), q.size(), 64, E, E, 32u << 20);
        assert(p.size() == 2);                                                           // the old rule: 5, 6, then the hole at 7 ends it
        p = rr_pick_next(0, 4, q.data(), q.size(), 64, E, E, 32u << 20, 1024 * 1024);
        assert(p.size() == 4 && q[p[3]].e == 9);                                         // 1 MiB: reads through 7 (one 0.7 MiB expert), not through 10-11
        p = rr_pick_next(0, 4, q.data(), q.size(), 64, E, E, 32u << 20, 2 * E);
        assert(p.size() == 6 && q[p[5]].e == 13);                                        // two experts' gap: through 10-11 too
        p = rr_pick_next(0, 4, q.data(), q.size(), 64, E, E, 4 * E + E / 2, 1024 * 1024);
        assert(p.size() == 2);                                                           // the hole's bytes count against the cap: 4, 5, 6, 7 (read through), 8 = 5 E > 4.5 E
    }
    {   // the hole read through: the 8 GB laptop Micron shape (1 MiB at 1.52 GB/s, best 3.03 at 16 MiB): about 1 MiB, not the 16 MiB block
        const size_t M = 1u << 20, h = rr_hole_bytes(M, 1.52, 3.03, 16 * M);
        assert(h > M * 95 / 100 && h < M * 105 / 100);
        assert(rr_hole_bytes(M, 3.0, 3.0, 16 * M) == 0);                                 // small requests as fast as big ones: no hole is worth reading
        assert(rr_hole_bytes(M, 0.1, 3.0, 16 * M) == 16 * M);                            // capped at the pick's block
        assert(rr_hole_bytes(M, 0.0, 3.0, 16 * M) == 0);                                 // no measurement: no hole
    }
    {   // the pool-0 CPU hook: tensors that already carry a file location need it too (the old rule counted only the moved ones and left the hook off: access violation at sim-ram 3000)
        assert(!rr_cpu_hook_wanted(false, 0, 0, false));   // nothing without host bytes: kernels read their own pointers
        assert(rr_cpu_hook_wanted(false, 5, 0, false));    // moved out of the mapping just now
        assert(rr_cpu_hook_wanted(false, 0, 72, false));   // the loader left them unmapped already (the 8 GB laptop case)
        assert(rr_cpu_hook_wanted(false, 0, 0, true));     // --moe pool-nomap=1
        assert(!rr_cpu_hook_wanted(true, 72, 72, true));   // a pool serves them: its own hook
    }
    printf("test-readruns-fork: ok\n");
    return 0;
}
