#include <cmath>
// Unit test of the RAM pool's resize (ggml/src/ggml-rampool-fork.cpp: ggml_rampool_grow_fork, ggml_rampool_shrink_fork). No GPU, no model: a file of N elements whose
// bytes name their element, a pool of a quarter of them, then
//   - the misses after a grow land in the new blocks before anything is evicted;
//   - a shrink gives back the last chunk whole, its elements go out, every element still in keeps its own bytes;
//   - an element a reader holds keeps its chunk until it is dropped.
// build: cmake --build <dir> --target test-rampool-fork;  run: ctest -R test-rampool-fork
#include "../ggml/src/ggml-rampool-fork.h"
#include "../ggml/src/ggml-rampool-tune-fork.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

extern "C" size_t ggml_rampool_grow_fork(size_t bytes, ggml_rampool_alloc_t alloc);   // declared where used, as in llama-moecache-fork.cpp
extern "C" size_t ggml_rampool_shrink_fork(size_t bytes, void (*free_chunk)(void * chunk, void * ud));
extern "C" size_t ggml_rampool_repay_fork(size_t bytes, ggml_rampool_alloc_t alloc, uint64_t * queued);
extern "C" size_t ggml_rampool_lend_fork(size_t bytes, void (*free_chunk)(void * chunk, void * ud));
extern "C" void   ggml_rampool_add_stride_fork(const void * key, int fd, size_t file_off, int64_t n, size_t esz, size_t fst, size_t pad, int32_t kind);
// the door's async side (ggml-rampool-fork.cpp): an async copy's source held until the event behind it passed
extern "C" const char * ggml_rampool_async_src_fork(const void * key, int64_t e, ggml_backend_t backend, bool use);
extern "C" void         ggml_rampool_async_flush_fork(void);
extern "C" void         ggml_rampool_async_reap_fork(bool wait);
extern "C" void         ggml_rampool_async_stats_fork(uint64_t * out5);
extern "C" void         ggml_rampool_async_head_fork(char * buf, size_t n);
extern "C" const char * ggml_rampool_hold_fork(const void * key, int64_t e);

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

#ifndef _WIN32
static std::vector<void *> g_live;   // chunks handed out and not given back
static void * t_alloc(size_t n, void *) {
    void * p = nullptr;
    if (posix_memalign(&p, 4096, n) != 0) { return nullptr; }
    g_live.push_back(p);
    return p;
}
static void t_free(void * c, void *) {
    for (size_t i = 0; i < g_live.size(); ++i) {
        if (g_live[i] == c) { free(c); g_live.erase(g_live.begin() + (long) i); return; }
    }
    CHECK(!"a chunk given back that was never handed out");
}
static const int64_t N   = 64;
static const int64_t TN  = 4;                // elements a tensor. The pool keeps a class at 3 x its largest tensor at least (a layer's worth: gate, up, down), so
                                             // one tensor of N elements made every pool hold all N (bug-log 43: 28 checks below failed since that rule)
static const size_t  ESZ = 3 * 4096 + 100;   // no sector multiple: the reader's edge path too
static int g_keys[N / TN];                   // their addresses are the tensors' keys: element e is element e % TN of tensor e / TN
static const void * K(int64_t e) { return &g_keys[e / TN]; }
static int64_t      E(int64_t e) { return e % TN; }
static const char * tab(int64_t e) { return ggml_rampool_table_fork(K(e))[E(e)]; }
static double t_heat(const void * key, int64_t e, void *) {   // element e is expected back at time e: the fill takes the lowest
    const int * k = (const int *) key;
    return (double) (k >= g_keys && k < g_keys + N / TN ? (k - g_keys) * TN + e : e);
}

static bool holds_own_bytes(int64_t e) {
    const char * p = tab(e);
    if (p == nullptr) { return false; }
    for (size_t i = 0; i < ESZ; ++i) { if ((uint8_t) p[i] != (uint8_t) (e * 7 + 1)) { return false; } }
    return true;
}
static void need(int64_t a, int64_t b) {   // elements [a, b) for one graph
    for (int64_t k = a / TN; k * TN < b; ++k) {
        std::vector<int32_t> ids;
        for (int64_t e = std::max(a, k * TN); e < std::min(b, (k + 1) * TN); ++e) { ids.push_back((int32_t) E(e)); }
        const void * keys[1] = { &g_keys[k] };
        ggml_rampool_need_fork(keys, 1, ids.data(), (int) ids.size());
    }
}
static void next_graphs() { ggml_rampool_graph_fork(); ggml_rampool_graph_fork(); }   // what the graphs before asked for may go now
static ggml_rampool_stats stats() { ggml_rampool_stats s; ggml_rampool_stats_fork(&s, false); return s; }

// rows of lazy row tables (PLE, Engram) as pool entries with their histories (ggml-rampool-fork.cpp, rows part)
extern "C" void   ggml_rampool_rows_add_fork(const void * key, size_t rs);
extern "C" size_t ggml_rampool_rows_get_fork(const void * key, const int32_t * rows, size_t n, uint8_t * dst, uint8_t * hit);
extern "C" void   ggml_rampool_rows_put_fork(const void * key, const int32_t * rows, size_t n, const uint8_t * src);
extern "C" void   ggml_rampool_rows_has_fork(const void * key, const int32_t * rows, size_t n, uint8_t * in);
extern "C" void   ggml_rampool_rows_stats_fork(const void * key, uint64_t * v, double * turnover);

static uint8_t row_byte(int32_t r, size_t i) { return (uint8_t) (r * 7 + (int32_t) i); }

// one call of the fill: get, read the misses "from the file" (bytes named by row), put them. Returns the hits; *bad counts hit rows with wrong bytes.
static size_t rows_call(const void * key, size_t rs, std::vector<int32_t> rows, int * bad) {
    std::sort(rows.begin(), rows.end());
    std::vector<uint8_t> dst(rows.size() * rs), hit(rows.size());
    const size_t nh = ggml_rampool_rows_get_fork(key, rows.data(), rows.size(), dst.data(), hit.data());
    std::vector<int32_t> mr;
    std::vector<uint8_t> mb;
    for (size_t k = 0; k < rows.size(); ++k) {
        if (hit[k]) {
            for (size_t i = 0; i < rs; ++i) { if (dst[k * rs + i] != row_byte(rows[k], i)) { (*bad)++; break; } }
            continue;
        }
        mr.push_back(rows[k]);
        for (size_t i = 0; i < rs; ++i) { mb.push_back(row_byte(rows[k], i)); }
    }
    ggml_rampool_rows_put_fork(key, mr.data(), mr.size(), mb.data());
    return nh;
}

// the fill's thread count from its windows (rp_tune_step): Kimi K3.1's drive on the two-card machine, as a rate by threads that keeps rising past the probe's pick:
// 4 threads 4.58 GB/s (the dev fill), 16 threads 5.34 (b15843's fill), flat after that
static double k3_fill_gbs(int n) { return n <= 4 ? 4.58 : n <= 8 ? 5.05 : n <= 16 ? 5.34 : 5.36; }
static void test_tune() {
    rp_thread_tune t; t.n = 4;
    for (int w = 0; w < 10 && !t.settled; ++w) { t = rp_tune_step(t, k3_fill_gbs(t.n), 64); }
    CHECK(t.settled && t.n == 16);   // 4 -> 8 (+10%) -> 16 (+6%) -> 32 (+0.4%: back to 16, b15843's count)
    rp_thread_tune f; f.n = 4;   // a drive that is full at 4 threads: one doubling tried, taken back
    for (int w = 0; w < 10 && !f.settled; ++w) { f = rp_tune_step(f, f.n <= 4 ? 6.27 : 6.30, 64); }
    CHECK(f.settled && f.n == 4);
    rp_thread_tune b; b.n = 4;   // more threads read slower (contention): back to the count before the doubling
    for (int w = 0; w < 10 && !b.settled; ++w) { b = rp_tune_step(b, b.n <= 4 ? 6.0 : 5.0, 64); }
    CHECK(b.settled && b.n == 4);
    rp_thread_tune c; c.n = 32;   // the cap stops it
    for (int w = 0; w < 10 && !c.settled; ++w) { c = rp_tune_step(c, (double) c.n, 64); }
    CHECK(c.settled && c.n == 64);
}

// the pool's start and grows against the RAM a request needed beside it (rp_start_pick, rp_grow_cap, rp_need_now): Kimi K3.1 on the two-card machine (b16041 gainers)
static size_t gib(double g) { return (size_t) (g * 1073741824.0); }
static bool near(size_t a, double g) { const double d = (double) a / 1073741824.0 - g; return d > -0.01 && d < 0.01; }
static void test_start() {
    // the failure: short requests had grown the pool and stored 12.05 GiB kept; the next start took 229.6 GiB (the equation gave 217.0), its 12.5k-token
    // prompt needed 13.3 GiB beside the pool and RAM available fell to 1.5 GiB. No need measured yet: the start stays at the equation
    rp_size_rule r { gib(217.0), gib(241.7), gib(12.05), 0, gib(5.16) };
    CHECK(near(rp_start_pick(r), 217.0));
    // the need of the dev rows' 12.5k prompt at the equation's pool: 241.7 available, pool 217.7, at least 10.73 left
    CHECK(near(rp_need_now(gib(241.7), gib(217.7), gib(10.73)), 13.27));
    CHECK(rp_need_now(gib(241.7), gib(217.7), gib(30.0)) == 0);   // other processes gave RAM back: no need below zero
    // measured: the start keeps it and the grow floor free, above the equation where that leaves room
    r.need = gib(13.27);
    CHECK(near(rp_start_pick(r), 241.7 - 13.27 - 5.16));
    r.kept = gib(25.0);   // the last session left more beside its pool (it gave chunks back): that start
    CHECK(near(rp_start_pick(r), 241.7 - 25.0));
    r.kept = 0;           // no session stored one: the equation
    CHECK(near(rp_start_pick(r), 217.0));
    r.kept = gib(250.0);  // less RAM available than the room to keep: the equation, as before
    CHECK(near(rp_start_pick(r), 217.0));
    // GLM 5.3 3.5-bit on the two-card machine: budget 211.3 GiB, 108.1 GiB really available (128 GiB of 1 GiB pages reserved beside it). The start took the budget,
    // the first two size classes took 104 GiB and the third got 0 of 5472 blocks: the request failed. The start is capped at what is available less the floor,
    // so ggml_rampool_open_fork's share shrinks every class alike
    rp_size_rule g { gib(211.3), gib(108.1), 0, 0, gib(5.16) };
    CHECK(near(rp_start_pick(g), 108.1 - 5.16));
    g.kept = gib(12.0); g.need = gib(13.0);
    CHECK(near(rp_start_pick(g), 108.1 - 13.0 - 5.16));
    g.avail = gib(3.0);   // less than the floor: no pool rather than one the next allocation breaks
    CHECK(rp_start_pick(g) == 0);
    // a grow after short requests stops where the measured need and the floor stay free; with no need measured it is the grow's own
    CHECK(near(rp_grow_cap(gib(2.0), gib(241.7), gib(241.7 - 13.27 - 5.16), gib(13.27), gib(5.16)), 0.0));
    CHECK(near(rp_grow_cap(gib(2.0), gib(241.7), gib(217.0), gib(13.27), gib(5.16)), 2.0));
    CHECK(near(rp_grow_cap(gib(9.0), gib(241.7), gib(217.0), gib(13.27), gib(5.16)), 241.7 - 13.27 - 5.16 - 217.0));
    CHECK(rp_grow_cap(gib(2.0), gib(241.7), gib(230.0), 0, gib(5.16)) == gib(2.0));

    // the 8 GB laptop Qwen3.8: a 0.08 GiB ask took a 1.00 GiB chunk (lowest pressure); the smallest last chunk that covers the ask goes instead
    std::vector<std::pair<size_t, double>> c { { gib(1.00), 0.1 }, { gib(0.17), 0.5 }, { gib(0.83), 0.3 }, { 0, 0.0 } };
    CHECK(rp_pick_shrink(c, gib(0.08)) == 1);
    CHECK(rp_pick_shrink(c, gib(0.36)) == 2);
    CHECK(rp_pick_shrink(c, gib(1.50)) == 0);   // none covers: the lowest pressure, as before
    CHECK(rp_pick_shrink({ { 0, 0.0 } }, gib(1.0)) == -1);
    // the grow takes back the loan of the prompt passes while RAM is free now, past the cap that kept the prompt's peak free (the 8 GB laptop: 10.3 -> 6.0 GiB, never back)
    CHECK(rp_grow_with_loan(0, gib(2.0), gib(4.1), gib(9.0), gib(4.0)) == gib(2.0));
    CHECK(rp_grow_with_loan(0, gib(8.0), gib(4.1), gib(20.0), gib(4.0)) == gib(4.1));
    CHECK(rp_grow_with_loan(0, gib(8.0), gib(4.1), gib(5.0), gib(4.0)) == gib(0.5));   // half of what is free above the floor
    CHECK(rp_grow_with_loan(gib(1.0), gib(8.0), 0, gib(20.0), gib(4.0)) == gib(1.0));   // no loan: the cap's own
    // the need beside the pool counts the loan as pool (the 8 GB laptop: pool 11.0 GiB lent 4.1 to a pass, RAM at its lowest 0.5 of 16.2 available at the start)
    CHECK(near(rp_need_now(gib(16.2), gib(11.0 - 4.1) + gib(4.1), gib(0.5)), 4.7));
    // the 8 GB laptop Inkling 12k: five passes took the pool 4.4 -> 1.0 GiB. With the passes' host buffer released at decode start the whole loan comes back,
    // where the grow's rule (half above the 4 GiB grow floor) gave a part of it, and only after the request
    CHECK(rp_repay_bytes(gib(3.4), gib(6.0), gib(0.1)) == gib(3.4));
    CHECK(rp_grow_with_loan(0, SIZE_MAX, gib(3.4), gib(6.0), gib(4.0)) == gib(1.0));
    CHECK(near(rp_repay_bytes(gib(3.4), gib(2.0), gib(0.5)), 1.5));   // less RAM came back than was lent: what is above the floor and the decode buffer
    CHECK(rp_repay_bytes(gib(3.4), gib(0.3), gib(0.5)) == 0);
    // request start (rp_begin_ask): K3.1 32k on the two-card machine: 9.6 GiB free after the fill, 3.6 at the first request (the context's buffers took 6.0),
    // the prompt took 3 GiB more and the guard killed the server at 0.7. The start now gives back floor + 6.0 - 3.6 = 6.2 GiB
    CHECK(near(rp_begin_grow(false, 0, gib(9.6), gib(3.6)), 6.0));
    CHECK(near(rp_begin_ask(gib(3.6), gib(3.77), rp_begin_grow(false, 0, gib(9.6), gib(3.6))), 6.17));
    CHECK(rp_begin_grow(true, gib(2.5), gib(9.6), gib(3.6)) == gib(2.5));
    CHECK(rp_begin_grow(true, 0, gib(9.6), gib(3.6)) == 0);   // a request that held nothing: no fall back to the load fall (bug-log 33 review)   // a request measured: its fall, not the load's
    CHECK(rp_begin_ask(gib(20.0), gib(3.77), gib(2.5)) == 0);          // room enough: nothing given back
    // bug-log 33: Qwen4 8 GB request 1: 8.9 GiB at its start, 4.87 at its lowest, 5.35 at its end: 0.48 held for a while, 3.55 kept (in the next start's RAM)
    CHECK(near(rp_request_transient(gib(5.35), gib(4.87)), 0.48));
    CHECK(rp_begin_ask(gib(4.12), gib(3.77), rp_request_transient(gib(5.35), gib(4.87))) < gib(0.2));   // was 3.68 asked from the whole fall
    CHECK(rp_request_transient(gib(3.0), gib(3.5)) == 0);
    CHECK(rp_repay_bytes(0, gib(6.0), gib(0.1)) == 0);
}

// two size classes: a loan goes back to the class that lent it. The repay's pressure rule alone put it in the class the prompt read from (here A), and B's
// experts stayed out of RAM; the class's own record (lend) brings B's blocks and, by the refill, its hottest elements back
static void test_repay_classes(int fd) {
    static int ka = 0, kb = 0;
    const size_t esz_b = 2 * 4096 + 300;
    std::vector<char> el(esz_b);
    for (int64_t e = 0; e < N; ++e) {
        memset(el.data(), (int) (uint8_t) (e * 5 + 3), esz_b);
        if (pwrite(fd, el.data(), esz_b, (off_t) (N * ESZ + e * esz_b)) != (ssize_t) esz_b) { CHECK(!"write failed"); return; }
    }
    auto in_b = [&](int64_t e) {
        const char * q = ggml_rampool_table_fork(&kb)[e];
        if (q == nullptr) { return false; }
        for (size_t i = 0; i < esz_b; ++i) { if ((uint8_t) q[i] != (uint8_t) (e * 5 + 3)) { return false; } }
        return true;
    };
    auto count = [&](const int * key) { int64_t n = 0; for (int64_t e = 0; e < N; ++e) { n += ggml_rampool_table_fork(key)[e] != nullptr; } return n; };
    ggml_rampool_add_fork(&ka, fd, 0, N, ESZ, 0, 0);
    ggml_rampool_add_fork(&kb, fd, (size_t) N * ESZ, N, esz_b, 0, 0);
    CHECK(ggml_rampool_open_fork((size_t) N / 4 * (ESZ + esz_b), t_alloc, t_heat, nullptr, 2));
    ggml_rampool_evict_fork(true);
    ggml_rampool_fill_fork();
    const int64_t a0 = count(&ka), b0 = count(&kb);
    CHECK(a0 > 0 && b0 > 0);
    next_graphs();
    const size_t lent = ggml_rampool_lend_fork(1, t_free);   // the smallest last chunk that covers the ask: B's
    CHECK(lent > 0 && count(&kb) == 0 && count(&ka) == a0);
    std::vector<int32_t> ids;
    for (int32_t e = 40; e < 45; ++e) { ids.push_back(e); }
    const void * keys[1] = { &ka };
    ggml_rampool_need_fork(keys, 1, ids.data(), (int) ids.size());   // the prompt reads A: A has the pressure
    uint64_t queued = 0;
    CHECK(ggml_rampool_repay_fork(lent, t_alloc, &queued) == lent);
    CHECK((int64_t) queued == b0);
    bool landed = false;
    for (int w = 0; w < 500 && !landed; ++w) { landed = count(&kb) == b0; if (!landed) { usleep(10000); } }
    CHECK(landed);
    for (int64_t e = 0; e < b0; ++e) { CHECK(in_b(e)); }
    CHECK(count(&ka) == a0);
    ggml_rampool_close_fork();
    for (void * q : g_live) { free(q); }
    g_live.clear();
}

// a repay at a request's start whose first call runs prompt passes: the chunks come back empty (no refill reads), so the pass's borrow right after takes
// them back whole. With the refill queued, every block of the repaid chunks was RP_READING and the borrow got 0 (the 8 GB laptop Qwen3.8 14k: 0.00 of 0.21
// GiB, the pass cut from 3776 to 32 tokens, 12 i/s against 194)
static void test_repay_then_borrow(int fd) {
    static int ka = 0;
    ggml_rampool_add_fork(&ka, fd, 0, N, ESZ, 0, 0);
    CHECK(ggml_rampool_open_fork((size_t) N / 4 * ESZ, t_alloc, t_heat, nullptr, 2));
    ggml_rampool_evict_fork(true);
    ggml_rampool_fill_fork();
    next_graphs();
    const size_t lent = ggml_rampool_lend_fork(1, t_free);
    CHECK(lent > 0);
    CHECK(ggml_rampool_repay_fork(lent, t_alloc, nullptr) == lent);   // no refill
    next_graphs();
    CHECK(ggml_rampool_lend_fork(lent, t_free) == lent);   // the next pass borrows it all back at once
    ggml_rampool_close_fork();
    for (void * q : g_live) { free(q); }
    g_live.clear();
}

// bug-log 48: a repay asked for exactly the RAM room (rp_repay_bytes: the RAM over the floor) while the allocator refuses what passes the room. The chunk is its
// blocks plus one pad block: the first ask was refused, and the refusal ended the whole repay (0.00 GiB added of 0.53 asked, rg8g-qwen4-12k request 2)
// A stream upload the admission declines takes no RAM block, so the residents a pass needs later stay (Kimi K3.1 4k edit: 130 GB read twice);
// a CPU demand still takes one: its kernel reads the bytes from the pool
extern "C" void ggml_rampool_need_up_fork(const void * const * keys, int nk, const int32_t * ids, int n);
extern "C" void ggml_rampool_admit_fork(bool (*admit)(const void * key, int64_t e, double victim, void * ud));
static void test_need_up(int fd) {
    for (int64_t k = 0; k < N / TN; ++k) { ggml_rampool_add_fork(&g_keys[k], fd, (size_t) (k * TN) * ESZ, TN, ESZ, 0, 0); }
    CHECK(ggml_rampool_open_fork((size_t) N / 4 * ESZ, t_alloc, t_heat, nullptr, 2));
    ggml_rampool_evict_fork(true);
    ggml_rampool_fill_fork();   // the elements expected back first
    ggml_rampool_admit_fork([](const void *, int64_t, double, void *) { return false; });
    next_graphs();
    std::vector<char> was;
    for (int64_t e = 0; e < N; ++e) { was.push_back(tab(e) != nullptr); }
    const int64_t e = N - 1;
    CHECK(!was[(size_t) e]);
    const void * keys[1] = { K(e) };
    const int32_t id = (int32_t) E(e);
    const uint64_t cold = stats().cold;
    ggml_rampool_need_up_fork(keys, 1, &id, 1);
    CHECK(stats().cold == cold);
    for (int64_t x = 0; x < N; ++x) { CHECK((tab(x) != nullptr) == (was[(size_t) x] != 0)); }   // nobody read, nobody evicted
    ggml_rampool_need_fork(keys, 1, &id, 1);
    CHECK(stats().cold == cold + 1);
    CHECK(tab(e) != nullptr && holds_own_bytes(e));
    ggml_rampool_close_fork();
    for (void * q : g_live) { free(q); }
    g_live.clear();
}
static size_t g_room = 0;
static void * t_alloc_room(size_t n, void * ud) {
    if (n > g_room) { return nullptr; }
    void * p = t_alloc(n, ud);
    if (p) { g_room -= n; }
    return p;
}
static void test_repay_room(int fd) {
    static int ka = 0;
    ggml_rampool_add_fork(&ka, fd, 0, N, ESZ, 0, 0);
    CHECK(ggml_rampool_open_fork((size_t) N / 4 * ESZ, t_alloc, t_heat, nullptr, 2));
    ggml_rampool_evict_fork(true);
    ggml_rampool_fill_fork();
    next_graphs();
    const size_t lent = ggml_rampool_lend_fork(1, t_free);
    CHECK(lent >= 2 * ESZ);
    g_room = lent;   // the room holds the loan's blocks, not the pad block on top
    uint64_t queued = 0;
    const size_t added = ggml_rampool_repay_fork(lent, t_alloc_room, &queued);
    CHECK(added > 0);                    // the old rule: 0
    CHECK(added == lent - ESZ);         // all but the one block the pad takes
    ggml_rampool_close_fork();
    for (void * q : g_live) { free(q); }
    g_live.clear();
}

static void test_rows() {
    // a pass's rows: none in RAM the first time, all the second time (free blocks take anyone), each with its own bytes
    {
        static int key = 0;
        const size_t rs = 90;
        ggml_rampool_rows_add_fork(&key, rs);
        std::vector<int32_t> rows;
        for (int32_t r = 0; r < 100; ++r) { rows.push_back(r * 1000003 % 320000000); }
        int bad = 0;
        CHECK(rows_call(&key, rs, rows, &bad) == 0);
        CHECK(rows_call(&key, rs, rows, &bad) == 100);
        CHECK(bad == 0);
        std::vector<uint8_t> in(rows.size());
        std::sort(rows.begin(), rows.end());
        ggml_rampool_rows_has_fork(&key, rows.data(), rows.size(), in.data());
        for (uint8_t x : in) { CHECK(x == 1); }
        uint64_t v[10]; double turn = 0;
        ggml_rampool_rows_stats_fork(&key, v, &turn);
        CHECK(v[0] == 100 && v[2] == 1000 && v[3] == 100 && v[4] == 100 && v[5] == 100);
        // admissions per row recalled, by rows: 100 of 100, then 100 hits (the first faded by e^-0.1): a stay lasts about 2105 rows recalled
        CHECK(turn > 2000 && turn < 2200);
        // 50 decode-sized calls of 2 rows that all hit weigh 100 rows, not 50 calls: the stay grows only to about 3000
        std::vector<int32_t> two(rows.begin(), rows.begin() + 2);
        for (int c = 0; c < 50; ++c) { rows_call(&key, rs, two, &bad); }
        ggml_rampool_rows_stats_fork(&key, v, &turn);
        CHECK(turn > 2500 && turn < 3500);
    }
    // amnesia: the tier is full of rows read once. A hot set that starts later is declined at its first recall (nothing known) but remembered, so its second
    // recall gets it in over the one-offs (they served nothing), and from then on it hits. One-offs never hit. Calls of 300 rows: capacity 3000.
    {
        static int key = 0;
        const size_t rs = 144;
        ggml_rampool_rows_add_fork(&key, rs);
        int32_t next = 100000000;
        size_t hot_hits = 0, other_hits = 0;
        int bad = 0;
        for (int c = 0; c < 40; ++c) {
            std::vector<int32_t> rows;
            const bool hot = c >= 20;
            if (hot) { for (int32_t r = 0; r < 50; ++r) { rows.push_back(r); } }
            while (rows.size() < 300) { rows.push_back(next++); }
            std::vector<int32_t> h(rows.begin(), rows.begin() + (hot ? 50 : 0));
            std::sort(h.begin(), h.end());
            std::vector<uint8_t> in_before(h.size());
            ggml_rampool_rows_has_fork(&key, h.data(), h.size(), in_before.data());
            const size_t nh = rows_call(&key, rs, rows, &bad);
            size_t hh = 0;
            for (uint8_t x : in_before) { hh += x; }
            hot_hits += hh;
            other_hits += nh - hh;
            if (c == 20 || c == 21) { CHECK(hh == 0); }   // first recall declined, second admitted (a miss that is read and kept)
        }
        CHECK(bad == 0);
        CHECK(hot_hits == 50 * 18);   // calls 22..39
        CHECK(other_hits == 0);
        uint64_t v[10]; double turn = 0;
        ggml_rampool_rows_stats_fork(&key, v, &turn);
        CHECK(v[2] == 3000 && v[0] == 3000);
        printf("rows, amnesia check: hot hits %zu of %d, one-off hits %zu, in RAM %llu of %llu, entries %llu, admitted %llu, declined %llu, evicted %llu, forgotten %llu, %.1f KiB\n",
               hot_hits, 50 * 18, other_hits, (unsigned long long) v[0], (unsigned long long) v[2], (unsigned long long) v[1], (unsigned long long) v[5],
               (unsigned long long) v[6], (unsigned long long) v[7], (unsigned long long) v[8], v[9] / 1024.0);
    }
}

// the two halves of a fused tensor ([gate | up] per expert in the file, Inkling 2's gate_up experts) as two pool tensors with a file stride of both halves:
// every element read in (fill and miss) holds its own half's bytes, never the other half's, and the bytes past it (pad) are zeros, not the other half
static void test_stride(int fd, size_t base) {
    static int kg = 0, ku = 0;
    const size_t half = 4096 + 50, pad = 64;
    std::vector<char> el(2 * half);
    for (int64_t e = 0; e < N; ++e) {
        memset(el.data(), (int) (uint8_t) (e * 3 + 11), half);
        memset(el.data() + half, (int) (uint8_t) (e * 3 + 12), half);
        if (pwrite(fd, el.data(), 2 * half, (off_t) (base + e * 2 * half)) != (ssize_t) (2 * half)) { CHECK(!"write failed"); return; }
    }
    auto own = [&](const int * key, int64_t e, uint8_t v) {
        const char * q = ggml_rampool_table_fork(key)[e];
        if (q == nullptr) { return -1; }
        for (size_t i = 0; i < half; ++i) { if ((uint8_t) q[i] != v) { return 0; } }
        for (size_t i = half; i < half + pad; ++i) { if (q[i] != 0) { return 0; } }
        return 1;
    };
    ggml_rampool_add_stride_fork(&kg, fd, base, N, half, 2 * half, pad, 0);
    ggml_rampool_add_stride_fork(&ku, fd, base + half, N, half, 2 * half, pad, 0);
    CHECK(ggml_rampool_open_fork((size_t) N * (half + pad), t_alloc, t_heat, nullptr, 2));
    ggml_rampool_evict_fork(true);
    ggml_rampool_fill_fork();
    int n_in = 0, n_bad = 0;
    for (int64_t e = 0; e < N; ++e) {
        const int g = own(&kg, e, (uint8_t) (e * 3 + 11)), u = own(&ku, e, (uint8_t) (e * 3 + 12));
        n_in += (g > 0) + (u > 0); n_bad += (g == 0) + (u == 0);
    }
    printf("  stride, fill: %d halves in, %d with wrong bytes\n", n_in, n_bad);
    CHECK(n_in > 0 && n_bad == 0);
    next_graphs();
    std::vector<int32_t> ids;
    for (int32_t e = 40; e < 56; ++e) { ids.push_back(e); }   // past the fill (it took the lowest elements first): misses read by the readers, neighbours queued together (the run path)
    const void * keys[2] = { &kg, &ku };
    ggml_rampool_need_fork(keys, 2, ids.data(), (int) ids.size());
    n_in = 0; n_bad = 0;
    for (int64_t e = 40; e < 56; ++e) {
        const int g = own(&kg, e, (uint8_t) (e * 3 + 11)), u = own(&ku, e, (uint8_t) (e * 3 + 12));
        n_in += (g > 0) + (u > 0); n_bad += (g == 0) + (u == 0);
    }
    printf("  stride, misses: %d of 32 halves in, %d with wrong bytes\n", n_in, n_bad);
    CHECK(n_in == 32 && n_bad == 0);
    ggml_rampool_close_fork();
    for (void * q : g_live) { free(q); }
    g_live.clear();
}

static int test_ahead_budget() {
    int fail = 0;
    if (std::fabs(rp_ahead_budget(4.0, 1.0, 0.1, 0.1) - 0.26e9) > 1e3) { fprintf(stderr, "FAIL ahead budget: 4 GB/s drive, decode 1: 0.26 GB a 0.1 s window\n"); fail++; }
    if (rp_ahead_budget(4.0, 3.8, 0.1, 0.1) != 0.0) { fprintf(stderr, "FAIL ahead budget: decode inside the reserve leaves nothing\n"); fail++; }
    if (rp_ahead_budget(0.0, 0.0, 0.1, 0.1) != 0.0) { fprintf(stderr, "FAIL ahead budget: unknown drive\n"); fail++; }
    return fail;
}

static int test_rehot_pairs() {
    int fail = 0;
    const double out_h[] = { 1.0, 2.0, 5.0, 9.0 };       // hottest outside first
    const double in_h[]  = { 1e300, 8.0, 3.0, 0.5 };     // coldest resident first (1e300: a card holds it)
    if (rp_rehot_pairs(out_h, 4, in_h, 4) != 2) { fprintf(stderr, "FAIL rehot: 2 swaps expected\n"); fail++; }
    if (rp_rehot_pairs(out_h, 0, in_h, 4) != 0) { fprintf(stderr, "FAIL rehot: no candidates\n"); fail++; }
    const double cold[] = { 0.1 };                         // every resident hotter than every candidate: nothing moves
    if (rp_rehot_pairs(out_h, 4, cold, 1) != 0) { fprintf(stderr, "FAIL rehot: hot residents stay\n"); fail++; }
    return fail;
}

int main() {
    char path[] = "/tmp/test-rampool-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) { fprintf(stderr, "no temp file\n"); return 1; }
    unlink(path);
    std::vector<char> el(ESZ);
    for (int64_t e = 0; e < N; ++e) {
        memset(el.data(), (int) (uint8_t) (e * 7 + 1), ESZ);
        if (write(fd, el.data(), ESZ) != (ssize_t) ESZ) { fprintf(stderr, "write failed\n"); return 1; }
    }

    for (int64_t k = 0; k < N / TN; ++k) { ggml_rampool_add_fork(&g_keys[k], fd, (size_t) (k * TN) * ESZ, TN, ESZ, 0, 0); }
    CHECK(ggml_rampool_open_fork((size_t) N / 4 * ESZ, t_alloc, t_heat, nullptr, 2));
    ggml_rampool_evict_fork(true);
    ggml_rampool_fill_fork();
    const ggml_rampool_stats s0 = stats();
    const int64_t n0 = (int64_t) (s0.bytes / ESZ);   // the fill's blocks (a quarter, less the extra block a chunk keeps)
    CHECK(n0 > 0 && n0 < N / 2);
    for (int64_t e = 0; e < n0; ++e) { CHECK(holds_own_bytes(e)); }

    // misses with the pool full: they evict, and give the class its pressure
    next_graphs();
    need(40, 45);
    CHECK(stats().evicted - s0.evicted == 5);
    for (int64_t e = 40; e < 45; ++e) { CHECK(holds_own_bytes(e)); }

    // a shrink that is not the resize (a door ask: the host pin hook) keeps the class's pressure: the resize after it still grows (bug-log 46: the
    // old rule zeroed every class's file reads on any shrink, even one that gave nothing, and the resize added 0 of 0.79 GiB)
    CHECK(ggml_rampool_shrink_fork(1, t_free) == 0);   // 40..44 read this graph: their chunk stays
    // grow: empty blocks; the next misses take them, nothing is evicted
    const size_t add = ggml_rampool_grow_fork((size_t) 16 * ESZ, t_alloc);
    CHECK(add == (size_t) 16 * ESZ);
    CHECK(stats().bytes == s0.bytes + add);
    CHECK(g_live.size() == 2);
    const uint64_t ev1 = stats().evicted;
    next_graphs();
    need(20, 36);
    CHECK(stats().evicted == ev1);
    for (int64_t e = 20; e < 36; ++e) { CHECK(holds_own_bytes(e)); }
    CHECK(ggml_rampool_grow_fork((size_t) 16 * ESZ, t_alloc) == (size_t) 16 * ESZ);   // pressure again (the 16 reads): one more chunk
    CHECK(g_live.size() == 3);

    // a held element keeps its chunk: the last chunk is empty but for it
    next_graphs();
    const char * held = ggml_rampool_take_fork(K(50), E(50));
    CHECK(held != nullptr);
    next_graphs();
    CHECK(ggml_rampool_shrink_fork(1, t_free) == 0);
    CHECK(g_live.size() == 3);
    ggml_rampool_drop_fork(K(50), E(50));

    // shrink: the last chunk goes whole, its element out; the rest keep their bytes
    const size_t before = (size_t) stats().bytes;
    const size_t got = ggml_rampool_lend_fork(1, t_free);   // a prompt pass's give (rp_give): the same shrink, counted as lent
    CHECK(got == (size_t) 16 * ESZ);
    CHECK(stats().bytes == before - got);
    CHECK(g_live.size() == 2);
    CHECK(tab(50) == nullptr);
    for (int64_t e = 20; e < 36; ++e) { CHECK(holds_own_bytes(e)); }
    // and the chunk before it, holding 20..35: recently read elements keep it until two graphs passed
    need(20, 21);
    CHECK(ggml_rampool_shrink_fork(1, t_free) == 0);
    next_graphs();
    std::vector<int64_t> was;   // in RAM before the shrink
    for (int64_t e = 0; e < N; ++e) { if (tab(e)) { was.push_back(e); } }
    CHECK(ggml_rampool_lend_fork(1, t_free) == (size_t) 16 * ESZ);
    {   // the chunk goes, not its residents as such: the 16 coldest of the pool leave (t_heat: the highest numbers), a hotter resident of the freed chunk moves
        // into a colder element's block of a chunk that stays (the 5 blocks 40..44 took above), with its bytes
        int64_t hottest_out = N, coldest_in = -1, n_out = 0;
        for (int64_t e : was) { if (tab(e)) { coldest_in = std::max(coldest_in, e); } else { hottest_out = std::min(hottest_out, e); n_out++; } }
        CHECK(n_out == 16);
        CHECK(coldest_in < hottest_out);
        if (!(coldest_in < hottest_out)) { fprintf(stderr, "  the shrink kept element %lld and dropped the hotter %lld\n", (long long) coldest_in, (long long) hottest_out); }
    }
    // the fill's chunk is left: its elements still read right, a miss evicts again
    int64_t in = 0;
    for (int64_t e = 0; e < N; ++e) { if (tab(e)) { in++; CHECK(holds_own_bytes(e)); } }
    CHECK(in > 0 && in <= n0);

    // a prompt pass's loan back at decode start (the two gives above, then ggml_rampool_repay_fork): the give's shrink zeroed every class's file reads, so the grow's own rule
    // gives nothing back, and it adds one chunk per class a call; the repay takes the whole loan (two chunks of 16 blocks here) and queues the elements expected
    // back soonest (t_heat: the lowest numbers) into its empty blocks, read behind any demand
    CHECK(ggml_rampool_grow_fork((size_t) 32 * ESZ, t_alloc) == 0);
    std::vector<int64_t> out;
    for (int64_t e = 0; e < N; ++e) { if (!tab(e)) { out.push_back(e); } }
    CHECK(out.size() >= 32);
    const size_t pool0 = (size_t) stats().bytes;
    uint64_t queued = 0;
    CHECK(ggml_rampool_repay_fork((size_t) 32 * ESZ, t_alloc, &queued) == (size_t) 32 * ESZ);
    CHECK(stats().bytes == pool0 + (size_t) 32 * ESZ);
    CHECK(g_live.size() == 3);
    CHECK(queued == 32);
    bool landed = false;
    for (int w = 0; w < 500 && !landed; ++w) {   // the readers' queue: at most 5 s
        landed = true;
        for (size_t i = 0; i < 32; ++i) { landed = landed && tab(out[i]) != nullptr; }
        if (!landed) { usleep(10000); }
    }
    CHECK(landed);
    for (size_t i = 0; i < 32; ++i) { CHECK(holds_own_bytes(out[i])); }
    for (size_t i = 32; i < out.size(); ++i) { CHECK(tab(out[i]) == nullptr); }   // nothing hotter was left out, nothing else came

    // one tier per expert: an element a card took gives its block back once no graph can read it; the next miss takes that block, evicting nothing
    {
        const int64_t up = out[0];
        need(up, up + 1);   // this graph asked for it: the block stays while it may be read
        ggml_rampool_free_fork(K(up), E(up));
        CHECK(tab(up) != nullptr);
        next_graphs();
        CHECK(tab(up) == nullptr);
        const uint64_t ev = stats().evicted;
        const int64_t miss = out[32];
        need(miss, miss + 1);
        CHECK(holds_own_bytes(miss));
        ggml_rampool_free_fork(K(0), -1);  // out of range: ignored
        ggml_rampool_free_fork(K(0), TN);
    }

    // the card gives an element back while its free still waits for the graphs reading it: the free is cancelled, RAM keeps it (the 8 GB laptop Inkling: the
    // give-back saw "in RAM already", the deferred free ran after it, and the element was nowhere: 84 slices read from the drive again in request 2)
    {
        const int64_t x = out[4];
        CHECK(holds_own_bytes(x));
        need(x, x + 1);                                        // a graph reads it
        ggml_rampool_free_fork(K(x), E(x));                    // the card took it: the free waits
        CHECK(tab(x) != nullptr);
        CHECK(ggml_rampool_put_begin_fork(K(x), E(x)) == nullptr);   // the card gives it back: in RAM already, nothing to copy
        next_graphs(); next_graphs();
        CHECK(tab(x) != nullptr && holds_own_bytes(x));        // old rule: freed here, the element lost
    }

    // the door (bug-log class "uncoordinated access to pool memory", G2): an upload queued from a RAM block reads it after the call returns. The old rule
    // (a use stamps, nothing holds) lets the block go two graphs later, a lend or a card's give-back with it, while the copy may still be queued: the card
    // gets another element's bytes. Through the door (async_src) the block is held until the event behind the copy passed: graphs, a lend and the give-back
    // leave it, and it goes once the flush sealed it (the CPU backend has no events: its copies are done at the seal) and the reap saw that.
    {
        ggml_backend_load_all();   // the release build keeps the CPU backend in a module: through the registry, not linked in
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        CHECK(cpu != nullptr);
        const int64_t a = out[1], o = out[2], h = out[3];
        CHECK(holds_own_bytes(a) && holds_own_bytes(o) && holds_own_bytes(h));
        const char * pa = ggml_rampool_async_src_fork(K(a), E(a), cpu, true);   // an upload of a queued from its block, not sealed yet
        CHECK(pa != nullptr);
        CHECK(ggml_rampool_use_fork(K(o), E(o)) != nullptr);                    // the old rule's source: stamped, not held
        const char * ph = ggml_rampool_hold_fork(K(h), E(h));                    // a blocking copy's source (a worker job until its sync)
        CHECK(ph != nullptr);
        ggml_rampool_free_fork(K(a), E(a));   // the card took all three: their blocks go back once nothing reads them
        ggml_rampool_free_fork(K(o), E(o));
        ggml_rampool_free_fork(K(h), E(h));
        next_graphs(); next_graphs();        // graphs ran on, the copies still queued
        CHECK(tab(o) == nullptr);                  // the old rule: o's block went under its queued copy (the bug the door closes)
        CHECK(tab(a) == pa && holds_own_bytes(a)); // the door: a's block stays, with a's bytes
        CHECK(tab(h) == ph && holds_own_bytes(h));
        ggml_rampool_lend_fork((size_t) N * ESZ, t_free);                       // a lend of everything it can: not a held block's chunk
        CHECK(tab(a) == pa && holds_own_bytes(a));
        CHECK(tab(h) == ph && holds_own_bytes(h));
        uint64_t st[5] = {};
        ggml_rampool_async_stats_fork(st);
        CHECK(st[4] == 1);                   // one read held, not sealed
        {   // the head-of-line diagnostic names it (bug-log 44: the request-end line says why holds stay)
            char hb[512];
            ggml_rampool_async_head_fork(hb, sizeof(hb));
            CHECK(strstr(hb, "1 holds not sealed") != nullptr);
            char tiny[8];
            ggml_rampool_async_head_fork(tiny, sizeof(tiny));   // a short buffer: cut, terminated, no write past it
            CHECK(strlen(tiny) < sizeof(tiny));
        }
        ggml_rampool_async_reap_fork(false); // a reap between seals asks only sealed events: the hold stays (no event recorded mid-graph)
        ggml_rampool_async_stats_fork(st);
        CHECK(st[4] == 1);
        CHECK(tab(a) == pa && holds_own_bytes(a));
        ggml_rampool_async_flush_fork();     // the scheduler after the graph: one event behind the copies (none on the CPU: done at the seal)
        ggml_rampool_async_reap_fork(false);
        ggml_rampool_async_stats_fork(st);
        CHECK(st[4] == 0);
        next_graphs();
        CHECK(tab(a) == nullptr);                  // given back once its copy was done
        CHECK(tab(h) == ph);                       // the blocking hold stays until its drop
        ggml_rampool_drop_fork(K(h), E(h));
        next_graphs();
        CHECK(tab(h) == nullptr);
        CHECK(ggml_rampool_async_src_fork(K(a), E(a), cpu, true) == nullptr);   // not in RAM: no hold, nothing pending
        ggml_rampool_async_stats_fork(st);
        CHECK(st[4] == 0);
        ggml_rampool_async_flush_fork();
        ggml_backend_free(cpu);
    }

    ggml_rampool_close_fork();
    for (void * p : g_live) { free(p); }
    g_live.clear();
    test_repay_classes(fd);
    test_need_up(fd);
    test_repay_room(fd);
    test_repay_then_borrow(fd);
    test_stride(fd, (size_t) N * ESZ + (size_t) N * (2 * 4096 + 300));
    close(fd);

    test_rows();
    test_tune();
    test_start();
    g_fail += test_rehot_pairs();
    g_fail += test_ahead_budget();
    if (g_fail) { fprintf(stderr, "%d checks failed\n", g_fail); return 1; }
    printf("test-rampool-fork: all checks passed\n");
    return 0;
}
#else
int main() { printf("test-rampool-fork: skipped on Windows (POSIX temp file)\n"); return 0; }
#endif
