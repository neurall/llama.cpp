// Unit test of the RAM pool under a layer-by-layer prompt (ggml/src/ggml-rampool-fork.cpp). No GPU, no model: a file of L layers x 3 tensors x S slices, a pool of about
// 45 % of them, and a prompt that walks the layers in order, each layer in 3 chunks of 8 stream entries, every chunk uploading the whole layer again (the card holds none
// of it from chunk to chunk). Kimi K3.1 (2026-12-26, 507.9 GiB of slices, 220-227 GiB of pool): 422 to 817 GiB read a prompt where one read of every slice out of RAM is 280.
// The calls are the engine's, in its order (llama-moecache-fork.cpp): lm_read_ahead at a layer's start; per chunk the reap of landed copies, cs_release_pool(0); per entry
// cs_release_pool(1), cs_read_ahead, ggml_rampool_need_up_fork, use, and a hold per upload that lasts until the next graph's reap (ggml_rampool_async_src_fork takes the
// same hold and stamp; it needs a card's events, so the test takes ggml_rampool_hold_fork).
// The callbacks copy rp_heat and rp_admit: a slice a card holds HUGE_VAL, the running layer -1, else its expected next use; the running layer always admitted, others by
// use count and next use. Left out: the visit rings (a fixed random next use an expert), decode between the walks, lends, the second size class.
#include "../ggml/src/ggml-rampool-fork.h"
#include "../ggml/src/ggml-rampool-tune-fork.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>

extern "C" int  ggml_rampool_ahead_fork(const void * const * keys, int nk, const int32_t * ids, int n, bool upto);   // declared where used, as in llama-moecache-fork.cpp
extern "C" void ggml_rampool_done_fork(const void * const * keys, int nk, const int32_t * ids, int n);
extern "C" void ggml_rampool_need_up_fork(const void * const * keys, int nk, const int32_t * ids, int n);
extern "C" const char * ggml_rampool_hold_fork(const void * key, int64_t e);
extern "C" void ggml_rampool_admit_fork(bool (*admit)(const void * key, int64_t e, double victim, void * ud));

extern "C" void ggml_rampool_walk_fork(int lo, int hi, bool last, int (*layer_of)(const void * key, void * ud));

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

static const int    L = 40, S = 64, K = 3, CHUNKS = 3, ENT = 8, WALKS = 6;
static const size_t ESZ = 4096;
static int    g_key[L][K];
static int    g_cur = -1;            // the layer in work (llama_lm_cur_layer_fork)
static bool   g_on_card[L][S];       // expert_slot >= 0 of the layer's own entry
static double g_next[L][S];          // expected next use; >= 1e15: never visited
static int    g_uses[L][S];          // uses in the last 64 tokens
static int    layer_of(const void * key) { return (int) (((const int *) key - &g_key[0][0]) / K); }

static double t_heat(const void * key, int64_t e, void *) {
    const int l = layer_of(key);
    if (g_on_card[l][e]) { return HUGE_VAL; }
    if (l == g_cur) { return -1.0; }
    return g_next[l][e];
}
static bool t_admit(const void * key, int64_t e, double victim, void *) {
    const int l = layer_of(key);
    if (l == g_cur) { return true; }
    return g_uses[l][e] >= 2 && g_next[l][e] < victim;
}
static void * t_alloc(size_t n, void *) { void * p = nullptr; return posix_memalign(&p, 4096, n) == 0 ? p : nullptr; }

struct rel { int l; std::vector<int32_t> ids; };
static void keys_of(int l, const void ** k) { for (int i = 0; i < K; ++i) { k[i] = &g_key[l][i]; } }

struct walk_read { double pool = 0, straight = 0; std::vector<double> layer; };   // in slices' bytes / a layer's bytes
static int t_layer(const void * key, void *) { return layer_of(key); }
static walk_read walk_once(bool rule) {   // rule: --moe rp-layer-walk (the pool is told the layer and the chunk)
    walk_read w;
    std::deque<rel> q;
    std::vector<std::pair<const void *, int64_t>> held;
    const auto reap = [&] { for (const auto & h : held) { ggml_rampool_drop_fork(h.first, h.second); } held.clear(); };
    const auto release = [&](size_t keep) { while (q.size() > keep) { const void * k[K]; keys_of(q.front().l, k); ggml_rampool_done_fork(k, K, q.front().ids.data(), (int) q.front().ids.size()); q.pop_front(); } };
    const double LB = (double) S * K * ESZ;
    ggml_rampool_stats st;
    ggml_rampool_stats_fork(&st, true);
    for (int l = 0; l < L; ++l) {
        double straight = 0;
        g_cur = l;
        if (rule) { reap(); ggml_rampool_walk_fork(l, l + 1, false, t_layer); }
        for (int d = 0; d < 2 && l + d < L; ++d) {   // lm_read_ahead
            std::vector<int32_t> ids;
            for (int e = 0; e < S; ++e) { if (!g_on_card[l + d][e]) { ids.push_back(e); } }
            const void * k[K]; keys_of(l + d, k);
            if (!ids.empty() && ggml_rampool_ahead_fork(k, K, ids.data(), (int) ids.size(), true) > 0) { break; }
        }
        for (int c = 0; c < CHUNKS; ++c) {
            if (rule) { ggml_rampool_walk_fork(l, l + 1, c == CHUNKS - 1, t_layer); }
            reap();         // a graph starts: the uploads of the one before have landed
            release(0);
            for (int n = 0; n < ENT; ++n) {
                const int e0 = n * S / ENT, e1 = (n + 1) * S / ENT;
                if (n == 0) { for (int e = e0; e < e1; ++e) { g_on_card[l][e] = true; } }   // the plan names the block before the copy; entries 1.. are shadows, rp_heat does not see them
                if (n == 2) {   // the ring takes the first entry's blocks: evict_to_ram, then out of the table
                    for (int e = 0; e < S / ENT; ++e) {
                        for (int i = 0; i < K; ++i) {
                            if (char * dst = ggml_rampool_put_begin_fork(&g_key[l][i], e)) { memset(dst, (l * K + i) * 7 + e, ESZ); ggml_rampool_put_end_fork(&g_key[l][i], e, true); }
                        }
                        g_on_card[l][e] = false;
                    }
                }
                release(1);
                const void * k[K]; keys_of(l, k);
                std::vector<int32_t> ids;
                for (int e = e1; e < S; ++e) { if (!g_on_card[l][e]) { ids.push_back(e); } }   // cs_read_ahead: the next entries
                if (!ids.empty()) { ggml_rampool_ahead_fork(k, K, ids.data(), (int) ids.size(), true); }
                ids.clear();
                for (int e = e0; e < e1; ++e) { ids.push_back(e); }
                ggml_rampool_need_up_fork(k, K, ids.data(), (int) ids.size());
                q.push_back({ l, ids });
                for (int32_t e : ids) {
                    for (int i = 0; i < K; ++i) {
                        if (!ggml_rampool_use_fork(k[i], e)) { straight += ESZ; continue; }   // from the drive straight to the card
                        const char * p = ggml_rampool_hold_fork(k[i], e);
                        CHECK(p != nullptr && (uint8_t) p[0] == (uint8_t) ((l * K + i) * 7 + e) && (uint8_t) p[ESZ - 1] == (uint8_t) ((l * K + i) * 7 + e));
                        held.push_back({ k[i], e });
                    }
                }
            }
        }
        ggml_rampool_stats_fork(&st, true);
        w.pool += (double) st.cold_bytes / LB; w.straight += straight / LB;
        w.layer.push_back(((double) st.cold_bytes + straight) / LB);
    }
    reap();
    release(0);
    g_cur = -1;
    if (rule) { ggml_rampool_walk_fork(-1, -1, false, t_layer); }
    for (int i = 0; i < 3; ++i) { ggml_rampool_graph_fork(); }   // the answer: its steps move the graph counter (inside the walk nothing does: the call is one step)
    return w;
}

static std::vector<double> run(int walks, bool rule) {
    char path[4096];
    snprintf(path, sizeof path, "%s/rampool-walk-XXXXXX", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp");
    const int fd = mkstemp(path);
    CHECK(fd >= 0);
    std::vector<char> b(ESZ);
    for (int t = 0; t < L * K; ++t) { for (int e = 0; e < S; ++e) { memset(b.data(), t * 7 + e, ESZ); CHECK(write(fd, b.data(), ESZ) == (ssize_t) ESZ); } }
    std::mt19937 rng(1);
    for (int l = 0; l < L; ++l) { for (int e = 0; e < S; ++e) { const bool seen = rng() % 100 < 60; g_on_card[l][e] = false; g_next[l][e] = seen ? 1000.0 + rng() % 100000 : 1e15 + rng() % 1000000; g_uses[l][e] = seen ? (int) (rng() % 4) : 0; } }
    for (int t = 0; t < L * K; ++t) { ggml_rampool_add_fork(&g_key[t / K][t % K], fd, (size_t) t * S * ESZ, S, ESZ, 0, 0); }
    CHECK(ggml_rampool_open_fork((size_t) (0.45 * L * K * S) * ESZ, t_alloc, t_heat, nullptr, 4));
    ggml_rampool_fill_fork();
    ggml_rampool_evict_fork(true);
    ggml_rampool_admit_fork(t_admit);
    ggml_rampool_stats st;
    ggml_rampool_stats_fork(&st, true);
    const double miss = L - (double) st.bytes / ((double) S * K * ESZ);
    printf("rp-layer-walk=%d: model %d layers, pool %.2f layers: a walk needs %.2f layers from the drive\n", rule, L, L - miss, miss);
    std::vector<double> out;
    for (int i = 0; i < walks; ++i) {
        const walk_read w = walk_once(rule);
        out.push_back(w.pool + w.straight - miss);
        printf("walk %d: %6.2f layers read (%.2f into the pool, %.2f straight to the card), %+.2f over the need; by layer:", i + 1, w.pool + w.straight, w.pool, w.straight, out.back());
        for (double x : w.layer) { printf(" %.1f", x); }
        printf("\n");
    }
    ggml_rampool_close_fork();
    close(fd); unlink(path);
    return out;
}

// whose block a missing slice may take: the walk runs layer 10 of a model (rp_walk_victim)
static void test_rule() {
    struct { bool last; int need; bool ahead; int vic; bool fresh; int want; const char * what; } const T[] = {
        { false, 10, false,  9, true,  2, "a finished layer's slice that came in during this walk: first" },
        { false, 10, false,  9, false, 1, "a finished layer's resident" },
        { false, 10, false, 10, true,  0, "the running layer's own slice: the next chunk uploads it again" },
        { false, 10, false, 10, false, 0, "the running layer's resident" },
        { false, 10, false, 11, false, 0, "a resident of a layer to come" },
        { false, 10, false, 11, true,  0, "a slice read ahead for a layer to come" },
        { false, 10, false, -1, false, 0, "a tensor of no layer" },
        { true,  10, false,  9, true,  0, "first uploaded in the last chunk: straight to the card" },
        { true,  10, true,   9, true,  2, "read ahead in the last chunk (or the only one)" },
        { true,  11, true,   9, false, 1, "the next layer's read ahead in the last chunk" },
        { false, 11, true,  10, false, 0, "the next layer's read ahead never takes the running layer's" },
    };
    for (const auto & t : T) {
        const int got = rp_walk_victim(10, 11, t.last, t.need, t.ahead, t.vic, t.fresh);
        printf("rule: %-90s %d\n", t.what, got);
        CHECK(got == t.want);
    }
    CHECK(rp_walk_victim(0, 1, false, 0, false, 0, false) == 0 && rp_walk_victim(0, 1, false, 0, false, 1, false) == 0);   // the first layer: no layer is finished
}

int main() {
    test_rule();
    const std::vector<double> off = run(WALKS, false), on = run(WALKS, true);
    for (double o : off) { CHECK(o > 20.0); }   // the old numbers: most of the model read again
    // not one layer over the need: the first layers find no finished layer, so each of their chunks reads what is missing, and with no answer between the walks one more
    // layer at the front is empty every time (+1.2 layers in walk 1, +10.9 in walk 6; the old rule +38)
    for (int i = 0; i < WALKS; ++i) { CHECK(on[i] < off[i] / 3); }
    CHECK(on[0] <= 2.0);
    printf(g_fail ? "%d checks FAILED\n" : "all checks passed\n", g_fail);
    return g_fail ? 1 : 0;
}
#else
int main() { return 0; }
#endif
