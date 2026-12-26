// Unit test of the RAM pool in the answer (ggml/src/ggml-rampool-fork.cpp). No GPU, no model: a file of L layers x 3 tensors x S slices and a pool of about half of them.
// 1. A read ahead of the next layer's predicted picks that the admission declines takes a waiting block (one that came in on probation and nobody asked again), never a
//    resident's. With the rule of 2026-12-05 (--moe rp-ahead-wait=0) it got no block: Kimi K3.1, 2026-12-26, 253336 of 297098 slices refused, their layers waited for the drive.
// 2. A demand without the wait (ggml_rampool_need_start_fork): the elements in RAM come back at once, the others as they land, every byte right.
#include "../ggml/src/ggml-rampool-fork.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef _WIN32
#include <unistd.h>

extern "C" int  ggml_rampool_ahead_fork(const void * const * keys, int nk, const int32_t * ids, int n, bool upto);   // declared where used, as in llama-moecache-fork.cpp
extern "C" int  ggml_rampool_need_start_fork(const void * const * keys, int nk, const int32_t * ids, int n);
extern "C" int  ggml_rampool_need_next_fork(const void * const * keys, int nk, int32_t * ids, int n);
extern "C" void ggml_rampool_ahead_wait_fork(bool on);
extern "C" int  ggml_rampool_state_fork(const void * key, int64_t e);
extern "C" void ggml_rampool_phase_fork(bool decode);
extern "C" void ggml_rampool_admit_fork(bool (*admit)(const void * key, int64_t e, double victim, void * ud));

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

static const int    L = 4, S = 64, K = 3;
static const size_t ESZ = 4096;
static int g_key[L][K];
static double t_heat(const void * key, int64_t e, void *) { return 1000.0 + (double) (((const int *) key - &g_key[0][0]) / K * S + e); }   // lower = asked again sooner
static bool   t_admit(const void *, int64_t, double, void *) { return false; }   // every newcomer on probation
static void * t_alloc(size_t n, void *) { void * p = nullptr; return posix_memalign(&p, 4096, n) == 0 ? p : nullptr; }
static void keys_of(int l, const void ** k) { for (int i = 0; i < K; ++i) { k[i] = &g_key[l][i]; } }
static bool in_ram(int l, int e) { for (int i = 0; i < K; ++i) { if (ggml_rampool_state_fork(&g_key[l][i], e) != 2) { return false; } } return true; }
static bool right(int l, int e) {
    for (int i = 0; i < K; ++i) { const char * p = ggml_rampool_get_fork(&g_key[l][i], e); if (!p || (uint8_t) p[0] != (uint8_t) ((l * K + i) * 7 + e) || (uint8_t) p[ESZ - 1] != (uint8_t) p[0]) { return false; } }
    return true;
}
static int residents(int l) { int n = 0; for (int e = 0; e < S; ++e) { n += in_ram(l, e); } return n; }

// the slices of 6 predicted experts that got a block, and the residents of the layers in RAM before and after
static void ahead(bool rule) {
    ggml_rampool_ahead_wait_fork(rule);
    const void * k[K];
    std::vector<int32_t> cold, next;
    for (int e = 0; e < S && cold.size() < 8; ++e) { if (!in_ram(2, e)) { cold.push_back(e); } }
    for (int e = 0; e < S && next.size() < 6; ++e) { if (!in_ram(3, e)) { next.push_back(e); } }
    CHECK(cold.size() == 8 && next.size() == 6);
    keys_of(2, k);
    ggml_rampool_need_fork(k, K, cold.data(), (int) cold.size());   // 8 misses of a layer: on probation, their blocks from the coldest residents
    for (int32_t e : cold) { CHECK(right(2, e)); }
    for (int i = 0; i < 3; ++i) { ggml_rampool_graph_fork(); }       // three tokens later nobody has asked for them again
    const int r0 = residents(0) + residents(1);
    keys_of(3, k);
    const int refused = ggml_rampool_ahead_fork(k, K, next.data(), (int) next.size(), false);
    printf("rp-ahead-wait=%d: %zu experts read ahead, %d refused\n", rule, next.size(), refused);
    CHECK(refused == (rule ? 0 : 6));
    ggml_rampool_stats st;
    ggml_rampool_stats_fork(&st, true);
    ggml_rampool_need_fork(k, K, next.data(), (int) next.size());    // the layer asks for them
    ggml_rampool_stats_fork(&st, false);
    printf("rp-ahead-wait=%d: %llu slices still to read when their layer asks\n", rule, (unsigned long long) st.cold);
    CHECK((int) st.cold == (rule ? 0 : 6 * K));
    for (int32_t e : next) { CHECK(right(3, e)); }
    if (rule) { CHECK(residents(0) + residents(1) == r0); }          // no resident went for a guess
    for (int i = 0; i < 3; ++i) { ggml_rampool_graph_fork(); }
}

static void landing() {
    const void * k[K];
    keys_of(3, k);
    std::vector<int32_t> ids;
    int n_in = 0, n_out = 0;
    for (int e = S - 1; e >= 0; --e) { const bool in = in_ram(3, e); if (in ? n_in < 3 : n_out < 5) { (in ? n_in : n_out)++; ids.push_back(e); } }
    CHECK(n_in == 3 && n_out == 5);
    std::vector<int32_t> was_in;
    for (int32_t e : ids) { if (in_ram(3, e)) { was_in.push_back(e); } }
    CHECK(ggml_rampool_need_start_fork(k, K, ids.data(), (int) ids.size()) == 5 * K);
    std::vector<int32_t> got;
    int rounds = 0;
    while (!ids.empty()) {
        const int m = ggml_rampool_need_next_fork(k, K, ids.data(), (int) ids.size());
        CHECK(m >= 1 && m <= (int) ids.size());
        if (rounds++ == 0) { CHECK(m >= 3); for (int32_t e : was_in) { bool f = false; for (int i = 0; i < m; ++i) { f = f || ids[i] == e; } CHECK(f); } }   // the ones in RAM do not wait
        for (int i = 0; i < m; ++i) { CHECK(right(3, ids[i])); got.push_back(ids[i]); }
        ids.erase(ids.begin(), ids.begin() + m);
    }
    CHECK(got.size() == 8);
    printf("demand without the wait: 3 experts in RAM, 5 on the drive: %d rounds\n", rounds);
}

int main() {
    char path[4096];
    snprintf(path, sizeof path, "%s/rampool-answer-XXXXXX", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp");
    const int fd = mkstemp(path);
    CHECK(fd >= 0);
    std::vector<char> b(ESZ);
    for (int t = 0; t < L * K; ++t) { for (int e = 0; e < S; ++e) { memset(b.data(), t * 7 + e, ESZ); CHECK(write(fd, b.data(), ESZ) == (ssize_t) ESZ); } }
    for (int t = 0; t < L * K; ++t) { ggml_rampool_add_fork(&g_key[t / K][t % K], fd, (size_t) t * S * ESZ, S, ESZ, 0, 0); }
    CHECK(ggml_rampool_open_fork((size_t) (L * K * S / 2 + 1) * ESZ, t_alloc, t_heat, nullptr, 4));   // the heat fills it with the layers 0 and 1
    ggml_rampool_fill_fork();
    ggml_rampool_evict_fork(true);
    ggml_rampool_admit_fork(t_admit);
    ggml_rampool_phase_fork(true);   // the answer
    printf("in RAM by layer: %d %d %d %d of %d\n", residents(0), residents(1), residents(2), residents(3), S);
    ahead(false);
    ahead(true);
    landing();
    ggml_rampool_close_fork();
    close(fd); unlink(path);
    printf(g_fail ? "%d checks FAILED\n" : "all checks passed\n", g_fail);
    return g_fail ? 1 : 0;
}
#else
int main() { return 0; }
#endif
