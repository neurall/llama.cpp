// Unit tests of the KV fallback ladder (qkv-ram-fallback): f16 -> q8_0 -> q4_0 in the pool -> RAM. Which tier a request gets, that only the tiers the user allowed
// (--moe kv-fallback=f16,k8v8,k4v4,ram | none; a tier not listed is off) are ever used, that every tier is reachable, that a KV that fills up moves up and never down, the capacity formula
// and the host buffer of the RAM tier. Pure functions of the tier capacities (src/llama-kvtier-fork.h); no GPU, no model.
//
// build: cmake --build <dir> --target test-kvtier-fork;  run: ctest -R test-kvtier-fork   or   test-kvtier-fork [iterations] [seed]
#include "../src/llama-kvtier-fork.h"

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <map>
#include <set>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

static int  n_failed = 0;
static long g_iters  = 20000;
static unsigned long g_seed = 1;

static std::string fmt(const char * f, ...) __attribute__((format(printf, 1, 2)));
static std::string fmt(const char * f, ...) {
    char b[512]; va_list a; va_start(a, f); vsnprintf(b, sizeof b, f, a); va_end(a); return b;
}
static void report(const char * what, bool ok, const std::string & why = "") {
    printf("  %-62s %s%s%s\n", what, ok ? "OK" : "FAILED", why.empty() ? "" : "  ", why.c_str());
    if (!ok) { n_failed++; }
}

struct caps_t { size_t f16, k8v8, k4v4, ram, k8v4 = 0, k8tq = 0, tq = 0; };   // the new tiers (k8v4, k8tq, tq) hold nothing unless a test sets them
static size_t cap_of(const caps_t & c, int t) { return t == 0 ? c.f16 : t == 1 ? c.k8v8 : t == 2 ? c.k4v4 : c.ram; }

static void test_drop_unbuilt() {
    const std::vector<int> all = { KVX_F16, KVX_K8V8, KVX_K8V4, KVX_K8TQ, KVX_K4V4, KVX_TQ, KVX_RAM };
    // the default release list: no tbq3_0 pair, so k8tq and tq go; f16 and RAM always stay
    std::vector<int> dropped;
    const auto a = kvx_drop_unbuilt(all, "q4_0-q4_0,q8_0-q8_0,q8_0-q4_0,q4_0-q8_0,f16-f16,bf16-bf16", &dropped);
    report("drop_unbuilt: tbq3_0 tiers dropped", a == std::vector<int>({ KVX_F16, KVX_K8V8, KVX_K8V4, KVX_K4V4, KVX_RAM }));
    report("drop_unbuilt: dropped ones reported", dropped == std::vector<int>({ KVX_K8TQ, KVX_TQ }));
    // the stale the 8 GB laptop list (no mixes): k8v4 goes too
    report("drop_unbuilt: no mixes", kvx_drop_unbuilt(all, "q4_0-q4_0,q8_0-q8_0,f16-f16,bf16-bf16,f8_e4m3-f8_e4m3") == std::vector<int>({ KVX_F16, KVX_K8V8, KVX_K4V4, KVX_RAM }));
    // no CUDA (empty) or "all": nothing dropped; separators and spaces as CMake passes them
    report("drop_unbuilt: empty or all keeps every tier", kvx_drop_unbuilt(all, "") == all && kvx_drop_unbuilt(all, "all") == all);
    report("drop_unbuilt: ';' list and spaces", kvx_pair_built(" q8_0-q8_0 ; tbq3_0-tbq3_0", KVX_TQ) && !kvx_pair_built("q8_0-q8_0", KVX_K4V4));
}

static void test_list() {
    printf("Testing the kv-fallback list:\n");
    auto eq = [](std::vector<int> a, std::vector<int> b) { return a == b; };
    report("default f16,k8v8,k4v4 allows f16, q8_0, q4_0 and RAM last", eq(kvx_allowed(KVX_DEFAULT), { 0, 1, 2, 3 }));
    report("none is f16 only, no RAM after it", eq(kvx_allowed("none"), { 0 }));
    report("each alone, RAM always last: f16 -> 0,3, k8v8 -> 1,3, k4v4 -> 2,3, ram -> 3", eq(kvx_allowed("f16"), { 0, 3 }) && eq(kvx_allowed("k8v8"), { 1, 3 }) && eq(kvx_allowed("k4v4"), { 2, 3 }) && eq(kvx_allowed("ram"), { 3 }));
    report("unknown words and an empty list leave f16 and RAM", eq(kvx_allowed("q5_0,foo"), { 0, 3 }) && eq(kvx_allowed(""), { 0, 3 }));
    {   // a word that is no tier is reported, not silently read as "no fallback"; case and blanks do not matter
        std::vector<std::string> u;
        const auto a = kvx_allowed("RAM, k8v8,q8", &u);
        report("unknown words are reported (q8), case and blanks ignored (RAM, k8v8 -> tiers 1 and 3)", eq(a, { 1, 3 }) && u.size() == 1 && u[0] == "q8");
        std::vector<std::string> e;
        kvx_allowed("", &e);
        report("an empty list is reported", e.size() == 1);
        std::vector<std::string> n;
        kvx_allowed("none", &n);
        report("none is a list, not an error", n.empty());
    }
    report("the order of the list does not matter, a repeat counts once", eq(kvx_allowed("ram,k8v8,ram"), { 1, 3 }));
    report("a wrong word between right ones is skipped", eq(kvx_allowed("k8v8,xx,ram"), { 1, 3 }));
}

static void test_start_opt() {
    printf("Testing --moe kv-start / kv-q8-start:\n");
    report("each in-place word gives its tier", kvx_start_opt("f16", nullptr) == KVX_F16 && kvx_start_opt("k8v8", nullptr) == KVX_K8V8 && kvx_start_opt("k4v4", nullptr) == KVX_K4V4
           && kvx_start_opt("k8v4", nullptr) == KVX_K8V4 && kvx_start_opt("k8tq", nullptr) == KVX_K8TQ && kvx_start_opt("tq", nullptr) == KVX_TQ);
    report("case and blanks ignored: ' K8V4' -> k8v4", kvx_start_opt(" K8V4", nullptr) == KVX_K8V4);
    {
        std::string bad;
        const int t = kvx_start_opt("q8", nullptr, &bad);
        report("unknown word -> -1, reported", t == -1 && bad == "q8");
        std::string bad2;
        report("ram is no start tier -> -1, reported", kvx_start_opt("ram", nullptr, &bad2) == -1 && bad2 == "ram");
        std::string none;
        report("nothing given -> -1, nothing reported", kvx_start_opt(nullptr, nullptr, &none) == -1 && none.empty());
    }
    report("alias kv-q8-start=0 -> f16, =1 -> k8v8, =2 -> -1", kvx_start_opt(nullptr, "0") == KVX_F16 && kvx_start_opt(nullptr, "1") == KVX_K8V8 && kvx_start_opt(nullptr, "2") == -1);
    report("kv-start wins over kv-q8-start", kvx_start_opt("tq", "1") == KVX_TQ);
    report("listed start tier is kept", kvx_start_allowed(KVX_K4V4, kvx_allowed(KVX_DEFAULT)) == KVX_K4V4);
    report("k8v4 (rank 2) off f16,k8v8,k4v4: nearest k8v8 (rank 1)", kvx_start_allowed(KVX_K8V4, kvx_allowed(KVX_DEFAULT)) == KVX_K8V8);
    report("tq (rank 5) off the default list: k4v4 (rank 4)", kvx_start_allowed(KVX_TQ, kvx_allowed(KVX_DEFAULT)) == KVX_K4V4);
    report("k8tq (rank 3) between k8v4 (2) and k4v4 (4): the tie takes k8v4", kvx_start_allowed(KVX_K8TQ, kvx_allowed("k8v4,k4v4")) == KVX_K8V4);
    report("none (f16 only): k8v8 start falls to f16", kvx_start_allowed(KVX_K8V8, kvx_allowed("none")) == KVX_F16);
    report("ram alone: no in-place tier -> -1", kvx_start_allowed(KVX_K8V8, kvx_allowed("ram")) == -1);
}

static void test_select_properties() {
    printf("Testing the tier choice (only allowed tiers, the lowest that holds the request):\n");
    std::mt19937_64 rng(g_seed);
    long bad = 0, hit[4] = { 0, 0, 0, 0 }, none = 0; std::string first;
    auto fail = [&](const std::string & s) { if (bad++ == 0) { first = s; } };
    for (long it = 0; it < g_iters; ++it) {
        caps_t c; c.f16 = rng() % 5000; c.k8v8 = c.f16 + rng() % 5000; c.k4v4 = c.k8v8 + rng() % 8000; c.ram = c.k4v4 + rng() % 100000;
        if (rng() % 8 == 0) { c.ram = rng() % 1000; }   // a RAM tier that holds less than the pool (little free RAM)
        const unsigned mask = (unsigned) (rng() % 16);   // which of f16, k8v8, k4v4, ram the user allowed
        std::string list; for (int t = 0; t < 4; ++t) { if (mask >> t & 1) { list += (list.empty() ? "" : ","); list += t == 0 ? "f16" : t == 1 ? "k8v8" : t == 2 ? "k4v4" : "ram"; } }
        const auto allowed = kvx_allowed(mask ? list : "none");
        const int kv_tier = (int) (rng() % 4), min_tier = (int) (rng() % 5) - 1;
        const size_t n = rng() % 120000;
        const int t = kvx_select(c, allowed, kv_tier, min_tier, n);
        const int lo = min_tier < 0 ? std::min(kv_tier + 1, 3) : min_tier;
        auto is_allowed = [&](int x) { return std::find(allowed.begin(), allowed.end(), x) != allowed.end(); };
        // eligible tiers: the allowed tiers at or above lo (f16 only when listed)
        int expect = -1;
        for (int x = 0; x < 4 && expect < 0; ++x) { if (is_allowed(x) && x >= lo && n <= cap_of(c, x)) { expect = x; } }
        if (t != expect) { fail(fmt("n %zu caps %zu/%zu/%zu/%zu list '%s' tier %d min %d: got %d, expected %d", n, c.f16, c.k8v8, c.k4v4, c.ram, list.c_str(), kv_tier, min_tier, t, expect)); }
        if (t >= 0) {
            if (!is_allowed(t)) { fail(fmt("tier %d chosen but not allowed (list '%s')", t, list.c_str())); }
            if (n > cap_of(c, t)) { fail("the chosen tier does not hold the request"); }
            if (t < lo) { fail(fmt("tier %d below the lowest allowed %d", t, lo)); }
            hit[t]++;
        } else { none++; }
    }
    report("the chosen tier is allowed, holds the request, is the lowest that does", bad == 0, first);
    report("the run chose every tier and refused some requests", hit[0] > 50 && hit[1] > 50 && hit[2] > 50 && hit[3] > 50 && none > 100, fmt("%ld/%ld/%ld/%ld, refused %ld", hit[0], hit[1], hit[2], hit[3], none));
}

static void test_ladder() {
    printf("Testing the ladder end to end (a request grows past every tier, and what each list allows):\n");
    const caps_t c = { 1000, 1900, 3500, 20000 };   // f16 holds 1000 tokens, q8_0 1900, q4_0 3500, RAM 20000
    struct step { size_t n; int expect_all, expect_k8only, expect_k4only, expect_ramonly, expect_none; };
    const step steps[] = {
        {   500,  0,  0,  0,  0,  0 },
        {  1000,  0,  0,  0,  0,  0 },
        {  1500,  1,  1,  2,  3, -1 },
        {  1900,  1,  1,  2,  3, -1 },
        {  3000,  2,  3,  2,  3, -1 },   // RAM is the last resort of every list but none
        {  3500,  2,  3,  2,  3, -1 },
        { 10000,  3,  3,  3,  3, -1 },
        { 20000,  3,  3,  3,  3, -1 },
        { 20001, -1, -1, -1, -1, -1 },
    };
    bool ok_all = true; std::string why;
    // a new request (the server asks with min_tier 0): the lowest allowed tier that holds it
    for (const auto & s : steps) {
        const int got[5] = { kvx_select(c, kvx_allowed("f16,k8v8,k4v4,ram"), 0, 0, s.n), kvx_select(c, kvx_allowed("f16,k8v8"), 0, 0, s.n), kvx_select(c, kvx_allowed("f16,k4v4"), 0, 0, s.n),
                             kvx_select(c, kvx_allowed("f16,ram"), 0, 0, s.n), kvx_select(c, kvx_allowed("none"), 0, 0, s.n) };
        const int want[5] = { s.expect_all, s.expect_k8only, s.expect_k4only, s.expect_ramonly, s.expect_none };
        for (int i = 0; i < 5; ++i) { if (got[i] != want[i]) { ok_all = false; why = fmt("%zu tokens, list %d: got %d expected %d", s.n, i, got[i], want[i]); } }
    }
    report("a new request lands on the lowest allowed tier that holds it, every list", ok_all, why);
    report("a list without f16 starts at its first tier (k8v8,ram: q8_0 for a short request)", kvx_select(c, kvx_allowed("k8v8,ram"), 0, 0, 500) == 1);
    report("the list 'ram' alone: RAM from the first token, every layer, refused above it",
           kvx_select(c, kvx_allowed("ram"), 0, 0, 500) == 3 && kvx_select(c, kvx_allowed("ram"), 0, 0, 20001) == -1 &&
           kvx_ram_only(kvx_allowed("ram")) && !kvx_ram_only(kvx_allowed("f16,ram")) && !kvx_ram_only(kvx_allowed(KVX_DEFAULT)));
    // the KV fills up mid-answer (min_tier -1): the cache goes above the tier it has, step by step, to RAM, then stays in RAM
    {
        const auto all = kvx_allowed("f16,k8v8,k4v4,ram");
        int tier = 0; std::vector<int> path;
        for (size_t n : { (size_t) 1100, (size_t) 2000, (size_t) 4000, (size_t) 6000 }) { const int t = kvx_select(c, all, tier, -1, n); if (t < 0) { break; } tier = t; path.push_back(t); }
        report("a KV that fills up climbs f16 -> q8_0 -> q4_0 -> RAM", path == std::vector<int>({ 1, 2, 3, 3 }), path.size() ? fmt("path %d %d %d %d", path[0], path.size() > 1 ? path[1] : -1, path.size() > 2 ? path[2] : -1, path.size() > 3 ? path[3] : -1) : "no path");
        report("full in RAM and still too small: refused, not looped", kvx_select(c, all, 3, -1, 30000) == -1);
    }
    {   // fill-up with q8_0 not allowed skips it; with nothing allowed it is refused
        report("fill-up from f16 with q8_0 off goes straight to q4_0", kvx_select(c, kvx_allowed("f16,k4v4,ram"), 0, -1, 1100) == 2);
        report("fill-up from f16 with only RAM allowed goes to RAM", kvx_select(c, kvx_allowed("f16,ram"), 0, -1, 1100) == 3);
        report("fill-up with the list 'none': refused", kvx_select(c, kvx_allowed("none"), 0, -1, 1100) == -1);
    }
    report("RAM takes q4_0 first when the list has it and the cache is below q4_0",
           kvx_ram_needs_q4(kvx_allowed("k8v8,k4v4,ram"), 0) && kvx_ram_needs_q4(kvx_allowed("k4v4,ram"), 1) && !kvx_ram_needs_q4(kvx_allowed("k4v4,ram"), 2) &&
           !kvx_ram_needs_q4(kvx_allowed("k8v8,ram"), 0) && !kvx_ram_needs_q4(kvx_allowed("ram"), 0));
}

static void test_capacity_and_host() {
    printf("Testing capacities and the host buffer of the RAM tier:\n");
    // the cells grow as the row shrinks: q8_0 rows are 34/64 of f16, q4_0 18/64 (per value: 2 bytes, 34/32, 18/32 -> 1.0 : 0.53 : 0.28)
    const size_t tail = 10000000, lend0 = 400000, F = 50000, R16 = 4000, pc = 0;
    const size_t c16 = kvx_cells(tail, lend0, F, R16, pc), c8 = kvx_cells(tail, lend0, F, R16 * 34 / 64, pc), c4 = kvx_cells(tail, lend0, F, R16 * 18 / 64, pc);
    report("cells grow down the ladder: f16 < q8_0 < q4_0 (about 1.9x and 3.5x)", c16 < c8 && c8 < c4 && c8 * 10 > c16 * 17 && c4 * 10 > c16 * 33, fmt("%zu / %zu / %zu", c16, c8, c4));
    report("a lend that grows per cell (the attention's f16 copies of quantized K/V) takes cells off", kvx_cells(tail, lend0, F, R16, 2000) < c16);
    report("no room behind the lend and the fixed part: 0 cells", kvx_cells(1000, 5000, 0, 100, 0) == 0 && kvx_cells(1000, 500, 600, 100, 0) == 0 && kvx_cells(1000, 0, 0, 0, 0) == 0);
    {   // beside a 6000-token pass whose lend grows 1 byte a token and cell above 10000 cells (250000 -> 380000 bytes a token at 140000): 3 GB pool, 10 kB rows
        const size_t tl = 3000000000ull, Rg = 10000, plain = kvx_cells(tl, 6000 * 250000, 0, Rg, 0);   // 150000: the lend kept at its 10000-cell size
        const size_t g = kvx_cells_grow(tl, 0, Rg, 0, 6000.0, 250000.0, 380000.0, 10000, 140000, plain);
        const double at = 6000.0 * (250000.0 + ((double) g - 10000.0)) + (double) g * Rg;   // the pass and the KV at those cells
        report("a pass that grows with the cells leaves the KV fewer cells, and pass + KV fill the pool there", plain == 150000 && g == 97500 && at <= (double) tl && at > 0.999 * (double) tl, fmt("%zu -> %zu", plain, g));
        report("no growth line (or the pass alone): the plain answer", kvx_cells_grow(tl, 0, Rg, 0, 6000.0, 250000.0, 250000.0, 10000, 140000, plain) == plain && kvx_cells_grow(tl, 0, Rg, 0, 0.0, 250000.0, 380000.0, 10000, 140000, plain) == plain);
        const size_t small = kvx_cells(1550000000ull, 6000 * 250000, 0, Rg, 0);   // 5000 cells: below the line's start, the plain answer holds
        report("under the line's first probe: the plain answer", kvx_cells_grow(1550000000ull, 0, Rg, 0, 6000.0, 250000.0, 380000.0, 10000, 140000, small) == small && small == 5000);
        report("the fixed part counts (the dense split's copies): fewer cells", kvx_cells_grow(tl, 500000000, Rg, 0, 6000.0, 250000.0, 380000.0, 10000, 140000, plain) < g);
    }
    std::mt19937_64 rng(g_seed + 1);
    long bad = 0; std::string first;
    for (long it = 0; it < g_iters; ++it) {
        const size_t n_seg = rng() % 200, r_all = 1 + rng() % 400000, budget = rng() % ((size_t) 64 << 30), cmax = 1 + rng() % 2000000;
        const size_t hc = kvx_host_cells(budget, n_seg, r_all, cmax);
        if (hc > cmax) { bad++; first = "more cells than the model's context"; }
        if (hc > 0 && kvx_host_size(hc, r_all, n_seg) > budget) { bad++; first = fmt("buffer %zu over the budget %zu", kvx_host_size(hc, r_all, n_seg), budget); }
        if (hc > 0 && hc < cmax && kvx_host_size(hc + 1, r_all, n_seg) <= budget) { bad++; first = "room for one more cell"; }
        // the arrays: n_seg strides summing to r_all, each padded to 256: they fit the buffer (GGML_ASSERT(hused <= hsize) in the engine)
        std::vector<size_t> st; size_t left = r_all;
        for (size_t i = 0; i < n_seg && left > 0; ++i) { const size_t x = i + 1 == n_seg ? left : 1 + rng() % left; st.push_back(x); left -= x; }
        if (left > 0 && n_seg == 0) { continue; }
        if (n_seg > 0 && kvx_host_used(hc, st) > kvx_host_size(hc, r_all, n_seg)) { bad++; first = fmt("arrays use %zu of a %zu buffer", kvx_host_used(hc, st), kvx_host_size(hc, r_all, n_seg)); }
    }
    report("host buffer: inside the budget, at most the context, all arrays fit it", bad == 0, first);
    report("a budget below the padding slack holds no cells", kvx_host_cells(100, 10, 50, 1000) == 0);

    // never the whole context: Llama 4 Scout (10485760 cells) pinned 67.5 GB for a 1085-cell request; the old rule sized by cmax alone
    const size_t ctx = 10485760, need = 1085, r_all = 3456, n_seg = 96, budget = (size_t) 110 << 30;
    const size_t old_hc = kvx_host_cells(budget, n_seg, r_all, ctx);
    const size_t new_hc = kvx_host_cells(budget, n_seg, r_all, std::min(ctx, kvx_host_grow(need)));
    report("host buffer: sized by the cells needed, not the context (old rule held the whole budget)", new_hc >= need && new_hc <= 4096 && old_hc > 100000,
            fmt("new %zu, old %zu cells", new_hc, old_hc));
    bool grow_ok = true;
    for (size_t n : { (size_t) 1, (size_t) 4096, (size_t) 4097, (size_t) 100000, (size_t) 10485760 }) {
        const size_t g = kvx_host_grow(n);
        grow_ok = grow_ok && g >= n && g >= 4096 && (g <= 4096 || g < 2 * n);
    }
    report("recurrent snapshots: a one-token call gets a pass longer than the kept tail", rs_pass_least_fork(1, 16, 4096) == 18 && rs_pass_least_fork(2048, 16, 4096) == 2048 &&
            rs_pass_least_fork(1, 0, 4096) == 1 && rs_pass_least_fork(8, 16, 12) == 12);
    report("host buffer growth: holds the request, at least 4096, under 2x past it", grow_ok);
    report("size alarm: the old 67.5 GB buffer for 1085 cells rings", size_unreasonable(kvx_host_size(old_hc, r_all, n_seg), kvx_host_size(need, r_all, n_seg), budget));
    report("size alarm: the new buffer does not ring", !size_unreasonable(kvx_host_size(new_hc, r_all, n_seg), kvx_host_size(need, r_all, n_seg), budget));
    report("size alarm: a graph bigger than its card rings", size_unreasonable((size_t) 28 << 30, (size_t) 28 << 30, (size_t) 24 << 30));
    {   // Llama 4 under the pipeline: the line through the 512- and 1024-token probes rules out the 16384-token probe before it is asked for
        const size_t MiB = (size_t) 1 << 20, card = 24118 * MiB;
        const double p16k = probe_predict_fork(512, 14000 * MiB, 1024, 15900 * MiB, 16384);
        report("probe line: 16384 tokens predicted above a 24 GB card (skipped, no SIZE ALARM)", p16k > (double) card);
        report("probe line: 1536 tokens predicted inside the card (probed)", probe_predict_fork(512, 14000 * MiB, 1024, 15900 * MiB, 1536) < (double) card);
        report("probe line: one size probed twice: a small pass is still probed", probe_predict_fork(16384, 100000 * MiB, 16384, 100100 * MiB, 1024) < (double) card &&
                probe_predict_fork(16384, 100000 * MiB, 16384, 100100 * MiB, 8192) > (double) card);
        report("probe line: a falling line stays flat", probe_predict_fork(512, 9000 * MiB, 1024, 8000 * MiB, 16384) == (double) (8000 * MiB));
    }
    {   // Llama 4: the pipeline's start-up estimate of 64.5 GB at 16384 tokens must not survive the retry without it; a graph that ran stays
        std::map<int32_t, size_t> tok { { 512, (size_t) 28 << 30 }, { 16384, (size_t) 64 << 30 }, { 2048, (size_t) 300 << 20 } };
        std::map<int32_t, size_t> cells { { 512, 2048 }, { 16384, 2048 }, { 2048, 1024 } };
        std::set<int32_t> est { 512, 16384 };
        auto keep_max = [&](int32_t n, size_t b) { size_t & v = tok[n]; v = std::max(v, b); };
        auto old_tok = tok; auto old_est = est;
        keep_max(16384, (size_t) 4242 << 20);   // the old rule: the re-measured smaller graph cannot replace the stale one
        report("old rule: the stale 64 GB estimate stays after the retry", tok[16384] == ((size_t) 64 << 30));
        tok = old_tok; est = old_est;
        const size_t n = need_drop_estimates(tok, cells, est);
        keep_max(16384, (size_t) 4242 << 20);
        report("retry: both estimates dropped", n == 2 && est.empty() && !cells.count(512));
        report("retry: the re-measured graph stands", tok[16384] == ((size_t) 4242 << 20) && !tok.count(512));
        report("retry: a graph that ran is kept", tok[2048] == ((size_t) 300 << 20) && cells[2048] == 1024);
    }
}

// the tier beside a prompt pass of the wanted size: quant tiers before the passes shrink, RAM last
static void test_select_pass() {
    printf("Testing the tier beside a prompt pass (layers ahead kept):\n");
    std::mt19937_64 rng(g_seed + 7);
    long bad = 0; std::string first;
    for (long it = 0; it < g_iters; ++it) {
        caps_t c; c.f16 = rng() % 5000; c.k8v8 = c.f16 + rng() % 5000; c.k4v4 = c.k8v8 + rng() % 8000; c.ram = c.k4v4 + rng() % 100000;
        caps_t w = c; w.f16 = c.f16 * (rng() % 101) / 100; w.k8v8 = c.k8v8 * (rng() % 101) / 100; w.k4v4 = c.k4v4 * (rng() % 101) / 100;   // beside the pass: never more
        const unsigned mask = (unsigned) (rng() % 16);
        std::string list; for (int t = 0; t < 4; ++t) { if (mask >> t & 1) { list += (list.empty() ? "" : ","); list += t == 0 ? "f16" : t == 1 ? "k8v8" : t == 2 ? "k4v4" : "ram"; } }
        const auto allowed = kvx_allowed(mask ? list : "none");
        const size_t n = rng() % 120000;
        const int t = kvx_select_pass(w, c, allowed, 0, 0, n), t0 = kvx_select(c, allowed, 0, 0, n);
        const auto cap = [](const caps_t & x, int k) { return k == 0 ? x.f16 : k == 1 ? x.k8v8 : k == 2 ? x.k4v4 : x.ram; };
        bool ok = (t < 0) == (t0 < 0);                                       // it holds the request exactly when some tier holds it at all
        if (ok && t >= 0) {
            ok = n <= cap(c, t);                                             // the tier holds it
            if (t < 3 && n > cap(w, t)) {                                    // not beside the wanted pass: then no in-place tier is, and none below it holds it at all
                for (int k : allowed) { if (k < 3 && (n <= cap(w, k) || (k > t && n <= cap(c, k)))) { ok = false; } }
            }
            if (t < 3 && n <= cap(w, t)) { for (int k : allowed) { if (k < t && n <= cap(w, k)) { ok = false; } } }   // the lowest that holds it beside the pass
            if (t == 3) { for (int k : allowed) { if (k < 3 && n <= cap(c, k)) { ok = false; } } }                      // RAM only when no in-place tier holds it
        }
        if (!ok && bad++ == 0) { first = fmt("n %zu list %s: tier %d (least pass %d)", n, list.c_str(), t, t0); }
    }
    report("holds it; lowest tier beside the pass, else the smallest KV in place, RAM last", bad == 0, first);
    caps_t c { 275200, 376576, 572160, 1000000 }, w { 40000, 90000, 160000, 1000000 };   // Qwen3.6 at 4.5 GiB a card: what a break-even pass leaves
    const auto all = kvx_allowed("f16,k8v8,k4v4");
    report("137k tokens: q4_0 beside the pass (f16 alone held it with 64-token passes); 30k: f16; 80k: q8_0; 300k: q4_0 with smaller passes",
            kvx_select_pass(w, c, all, 0, 0, 137000) == 2 && kvx_select(c, all, 0, 0, 137000) == 0 && kvx_select_pass(w, c, all, 0, 0, 30000) == 0 &&
            kvx_select_pass(w, c, all, 0, 0, 80000) == 1 && kvx_select_pass(w, c, all, 0, 0, 300000) == 2);
}

// the fallback beside the pass: the cheapest tier whose largest pass runs the call in the fewest passes
static void test_fewest_passes() {
    printf("Testing the fewest-passes fallback:\n");
    const auto all = kvx_allowed("f16,k8v8,k4v4");
    // a tier holds n beside a pass p while n * row(t) + p * 300 <= 6e6 (row: 120 f16, 64 q8_0, 36 q4_0 bytes a token, made up)
    auto mk = [](size_t n) { return [n](int t, size_t p) { const double row = t == 0 ? 120 : t == 1 ? 64 : 36; return (double) n * row + (double) p * 300 <= 6e6; }; };
    // 15.5k tokens, passes at most 9120 (the micro-batch): f16 pass 13800 -> 9120, 2 passes; q4_0 also 2: f16 (b17360 took q4_0)
    const int a = kvx_fewest_passes(all, 0, 15500, 9120, mk(15500));
    // 40k tokens: f16 pass 4000 (10 passes), q8_0 11466 (4 passes of 9120 cap -> 5), q4_0 15200 -> 9120 (5): q8_0
    const int b = kvx_fewest_passes(all, 0, 40000, 9120, mk(40000));
    // 49k: f16 cannot hold it beside 64 tokens (49000*120 + 64*300 > 6e6): q8_0 or later
    const int c = kvx_fewest_passes(all, 0, 49900, 9120, mk(49900));
    const int d = kvx_fewest_passes(all, 1, 15500, 9120, mk(15500));   // min tier 1: f16 not allowed
    report("15.5k: f16 (same 2 passes as q4_0); 40k: q8_0; 49.9k: not f16; min tier 1: q8_0", a == 0 && b == 1 && c >= 1 && d == 1,
            fmt("got %d %d %d %d", a, b, c, d));
}

// the bug (b17360, Qwen3.8 IQ4_XS 15.5k prompt at 8 GB simulated): the real caps of that run's log lines. Request 1 asked beside a 15494-token pass
// (compute not measured yet): no tier there, kvx_select_pass took q4_0; request 2 (pass 4097 measured) kept f16; same pass count, different first tokens.
static void test_kv_type_request1() {
    printf("Testing the KV type of request 1 at 8 GB (b17360 bug):\n");
    const auto all = kvx_allowed("f16,k8v8,k4v4");
    caps_t cp; cp.f16 = 100096; cp.k8v8 = 129280; cp.k4v4 = 194048; cp.ram = 0;   // "f16 holds 100096, q8_0 129280, q4_0 194048"
    caps_t cw; cw.f16 = 0; cw.k8v8 = 0; cw.k4v4 = 0; cw.ram = 0;                 // beside a pass of 15494: "f16 0, q8_0 0, q4_0 0"
    // beside a pass of 4097: "f16 44032, q8_0 51968, q4_0 65536"; in between the line through the logged points, 0 at 15494 and past it
    auto caps_at = [&](size_t p) {
        caps_t c; c.ram = 0;
        auto at = [&](double c0, double c1) { const double v = p <= 4097 ? c0 + (c1 - c0) * (double) p / 4097.0 : c1 * (15494.0 - (double) p) / (15494.0 - 4097.0); return (size_t) std::max(0.0, v); };
        c.f16 = at(100096, 44032); c.k8v8 = at(129280, 51968); c.k4v4 = at(194048, 65536);
        return c;
    };
    const size_t n = 15494, ub = 9120;
    const int old_rule = kvx_select_pass(cw, cp, all, 0, 0, n);   // min tier 0: the server's call at a request's start
    const int new_rule = kvx_select_pass_fewest(cw, cp, all, 0, 0, n, ub, caps_at);
    report("old rule took q4_0 (the bug)", old_rule == 2, fmt("got %d", old_rule));
    report("new rule: f16, as request 2 (no fewer passes at q4_0)", new_rule == 0, fmt("got %d", new_rule));
    // 64k on the same card: f16 runs it in 25 passes (2638 tokens), q8_0 in 19, q4_0 in 15 (4364): the quant tier stays where it cuts passes
    const size_t n64 = 64000;
    int t64 = kvx_select_pass_fewest(caps_at(std::min<size_t>(n64, ub)), cp, all, 0, 0, n64, ub, caps_at);
    report("64k at 8 GB: a quant tier (fewer passes), not f16", t64 == 2, fmt("got %d", t64));
    const auto q8only = kvx_allowed("f16,k8v8");
    t64 = kvx_select_pass_fewest(caps_at(std::min<size_t>(n64, ub)), cp, q8only, 0, 0, n64, ub, caps_at);
    report("64k at 8 GB, list f16,k8v8: q8_0", t64 == 1, fmt("got %d", t64));
    // a request the KV holds only quantized keeps its quant tier (Qwen3.6 128k case still q4_0 or q8_0, never f16 there)
    caps_t c2 { 275200, 376576, 572160, 1000000 }, w2 { 40000, 90000, 160000, 1000000 };
    const int big = kvx_select_pass_fewest(w2, c2, all, 0, 0, 137000, 9120, [&](size_t) { return w2; });
    report("137k (Qwen3.6 4.5 GiB): q4_0 beside the pass, unchanged", big == 2, fmt("got %d", big));
}

static void test_keep_experts() {
    printf("kv-keep-experts:\n");
    // the 8 GB laptop Inkling 12k request 2: f16 needs 290 blocks of experts more, q8_0 none (the zone already holds it)
    const size_t blk = 3u << 20;
    {   // q8_0 from the start when a quarter of the context takes more than a quarter of the card
        const size_t GiB = (size_t) 1 << 30;
        report("Ergo on a 24 GiB card: 262144 tokens x 32768 B + 1.6 GiB ring = 9.6 GiB > 6 GiB: q8_0 from the start", kvx_start_tier(262144ull * 32768 + 1650ull * 1048576, 24 * GiB) == 1);
        report("256k model, 65536 tokens x 15360 B = 0.94 GiB on 24 GiB: f16", kvx_start_tier(65536ull * 15360, 24 * GiB) == 0);
        report("the same on an 8 GiB card (25% = 2 GiB): f16", kvx_start_tier(65536ull * 15360, 8 * GiB) == 0);
        report("65536 tokens x 32768 B = 2 GiB on 8 GiB: exactly a quarter is not more: f16", kvx_start_tier(65536ull * 32768, 8 * GiB) == 0);
        report("one byte more than a quarter: q8_0", kvx_start_tier(2 * GiB + 1, 8 * GiB) == 1);
        report("no card size known: f16", kvx_start_tier(9 * GiB, 0) == 0);
    }
    report("f16 that evicts experts gives q8_0", kvx_keep_experts(0, 290 * blk, 0, true) == 1);
    report("old rule kept f16 there (tier unchanged when off)", kvx_keep_experts(0, 0, 0, true) == 0);
    report("f16 in free blocks stays f16", kvx_keep_experts(0, 0, 0, true) == 0);
    report("q8_0 not holding the request: f16 stays", kvx_keep_experts(0, 290 * blk, 0, false) == 0);
    report("both evict the same: f16 stays", kvx_keep_experts(0, 5 * blk, 5 * blk, true) == 0);
    report("a quant tier is never moved", kvx_keep_experts(1, 9 * blk, 0, true) == 1 && kvx_keep_experts(2, 9 * blk, 0, true) == 2);
    {   // no time estimate: the format in force stays (GLM 5.3 Flash on two 24 GB cards: "f16 takes 159 MiB of experts, q8_0 132 MiB: q8_0 (no time
        // estimate: no attention probe; the byte rule)", answers 23.9 -> 23.1 o/s)
        const size_t MiB = 1ull << 20;
        report("the byte rule took q8_0 for 27 MiB of experts", kvx_keep_experts(0, 159 * MiB, 132 * MiB, true) == 1);
        report("no time estimate: f16 stays", kvx_keep_no_estimate(0, 159 * MiB, 132 * MiB, true, false) == 0);
        report("no time estimate on a tight card: f16 stays too (the estimate decides there, not bytes)", kvx_keep_no_estimate(0, 290 * blk, 0, true, false) == 0);
        report("--moe kv-byte-rule=1: the byte rule as before", kvx_keep_no_estimate(0, 159 * MiB, 132 * MiB, true, true) == 1);
        report("a quant tier is never moved without an estimate", kvx_keep_no_estimate(1, 9 * blk, 0, true, false) == 1 && kvx_keep_no_estimate(2, 9 * blk, 0, true, true) == 2);
    }
}

// kv-keep-experts by time: the measured cases. Inputs: (log) read from a server log, (A/B) back-derived from a measured on/off pair, (assumed) no source yet.
// The q8_0 attention points are no probe yet (the probe is new): back-derived from the 12k A/B.
struct keep_case {
    const char * name;
    double evict_f16, evict_q8;   // expert bytes each tier's KV takes (log)
    int    want;                  // the faster tier by the A/B
    double n_prompt, n_dec, n_pass, pass_tok;
    int    n_blk; double blk_b, gbs;   // the cache: blocks, bytes per block, service rate GB/s
    double p_cold, p_step;        // the coldest block's ask rate per token, its rise per block up the ranking
    double att_scale;             // the card's attention against the two-card machine's probe
    int    n_att; double gate;    // full-attention layers, the sparse gate (cells)
};
static const double MiB = 1048576.0;
// the two-card machine Qwen3.8 IQ4_XS 12k (rel_ernie6-qni4.server.log): kv-keep-experts: 14810 tokens: f16 takes 136 MiB of experts, q8_0 71 MiB (log); one prompt pass of 13782 (log);
// 18435 blocks of 2.24 MiB, 26.6 GB/s (log); hit 99.1% (log), so the coldest blocks are asked ~0.002 per token (assumed); 12 full-attention layers, sparse gate
// 19490 cells (log). A/B: f16 2491/2788 i/s 80.4/81.0 o/s, q8_0 2123/2299 i/s 78.6/79.6 o/s: f16 faster in both
static const keep_case PC1_QWEN_12K { "two-card box Qwen3.8 12k: f16 (136 vs 71 MiB of 40 GiB)", 136 * MiB, 71 * MiB, 0,
                                      13782, 1024, 1, 13782, 18435, 2.24 * MiB, 26.6, 0.002, 2e-5, 1.0, 12, 19490 };
// the same at pf60k (68276 prompt tokens): kv-keep-experts: 69300 tokens: f16 takes 1732 MiB of experts, q8_0 1428 MiB (log); passes of up to 16384 (ubatch, log): 5.
// A/B: f16 2523/2871 i/s 66.3 o/s, q8_0 2247/2416 i/s 50.0/67.1 o/s
static const keep_case PC1_QWEN_60K { "two-card box Qwen3.8 60k: f16 (1732 vs 1428 MiB)", 1732 * MiB, 1428 * MiB, 0,
                                      68276, 1024, 5, 13656, 18435, 2.24 * MiB, 26.6, 0.002, 2e-5, 1.0, 12, 19490 };
// the 8 GB laptop RTX 4060 8 GB Inkling 2 Mini 12k request 2: f16 takes 290 blocks of 3 MiB more than q8_0 (log, todo.md rows 38290-38295), prompt 18642 tokens in passes of 459
// (log): 41; upload 12 GB/s (assumed, PCIe 4.0 x8); the 290 coldest of a small cache asked 0.022..0.051 per token, 0.036 on average (A/B: 2.7 ms per token at 12 GB/s); attention at half
// the two-card machine's speed, 12 full layers, no gate (assumed). A/B: q8_0 380.8 i/s 28.68 o/s, f16 332.5 i/s 26.59 o/s
static const keep_case W10_INK_12K { "8 GB laptop Inkling 12k: q8_0 (290 blocks)", 290 * 3 * MiB, 0, 1,
                                     18642, 1024, 41, 459, 1200, 3 * MiB, 12.0, 0.022, 1e-4, 2.0, 12, 0 };

// the two-card machine's probe (log, CUDA0, layer 3, 512 tokens): f16 606/2221/8426 us at 2k/8k/32k. q8_0 prompt: f16 + 2990 us (A/B 12k: 70 us per token over 12 layers);
// decode one token f16 10/25/80 us (assumed), q8_0 1.3x (assumed)
static kvx_att_pts pc1_pts(double scale) {
    kvx_att_pts a;
    const double pp[3] = { 606, 2221, 8426 }, dec[3] = { 10, 25, 80 }, C[3] = { 2048, 8192, 32768 };
    a.n = 3;
    for (int k = 0; k < 3; ++k) {
        a.C[k] = C[k];
        a.pp[0][k] = scale * pp[k];  a.pp[1][k]  = scale * (pp[k] + 2990);
        a.dec[0][k] = scale * dec[k]; a.dec[1][k] = scale * dec[k] * 1.3;
    }
    return a;
}

struct keep_est { double miss_pp, miss_dec, att_pp, att_dec; int pick; };
static keep_est estimate(const keep_case & c) {
    std::vector<kvx_blk> blk;
    for (int i = 0; i < c.n_blk; ++i) { blk.push_back({ c.p_cold + c.p_step * i, c.blk_b, 1.0 / (c.gbs * 1e3) }); }
    keep_est e;
    kvx_miss_ms(blk, c.evict_f16 - c.evict_q8, c.n_pass, c.pass_tok, c.n_dec, e.miss_pp, e.miss_dec);
    kvx_att_extra_ms(pc1_pts(c.att_scale), std::vector<double>(c.n_att, 0.0), c.gate, c.n_prompt, c.n_dec, e.att_pp, e.att_dec);
    e.pick = kvx_keep_by_time(0, true, e.miss_pp + e.miss_dec, e.att_pp + e.att_dec);
    return e;
}

static void test_keep_cases() {
    printf("kv-keep-experts, measured cases:\n");
    for (const keep_case * c : { &PC1_QWEN_12K, &PC1_QWEN_60K, &W10_INK_12K }) {
        const int old = kvx_keep_experts(0, (size_t) c->evict_f16, (size_t) c->evict_q8, true);
        const keep_est e = estimate(*c);
        report(c->name, e.pick == c->want, fmt("got %s (byte rule %s): f16 misses %.0f + %.0f ms, q8_0 attention %.0f + %.0f ms (prompt + answer)", e.pick == 0 ? "f16" : "q8_0",
                old == 0 ? "f16" : "q8_0", e.miss_pp, e.miss_dec, e.att_pp, e.att_dec));
    }
    // 256k on the two-card machine: f16 takes 4608 B per token more than q8_0 over both cards (15360 against 13056 B per cell per card, log; 65 MiB at 14810 and 304 MiB at 69300 tokens
    // agree): 1152 MiB at 262144. Not asserted: at 248042 tokens the capacity rule already picks q4_0 (pf225k log), kv-keep-experts is not asked there
    keep_case big = PC1_QWEN_60K;
    big.name = "two-card box Qwen3.8 256k"; big.n_prompt = 261120; big.n_pass = 16; big.pass_tok = 16320; big.evict_f16 = 1152 * MiB; big.evict_q8 = 0;
    const keep_est e = estimate(big);
    printf("  %s (no A/B yet): %s: f16 misses %.0f + %.0f ms, q8_0 attention %.0f + %.0f ms\n", big.name, e.pick == 0 ? "f16" : "q8_0", e.miss_pp, e.miss_dec, e.att_pp, e.att_dec);
    // properties: the miss time grows with the bytes taken; the attention never falls with the cells (past the last probe point too); no bytes, f16
    double a0, d0, a1, d1;
    std::vector<kvx_blk> blk;
    for (int i = 0; i < 1000; ++i) { blk.push_back({ 0.001 * (i % 97), MiB, 1e-4 }); }
    kvx_miss_ms(blk, 10 * MiB, 1, 512, 1000, a0, d0);
    kvx_miss_ms(blk, 100 * MiB, 1, 512, 1000, a1, d1);
    report("more bytes taken, more miss time", a1 + d1 > a0 + d0);
    kvx_miss_ms(blk, 0, 1, 512, 1000, a0, d0);
    report("no bytes taken: no miss time, f16", a0 + d0 == 0.0 && kvx_keep_by_time(0, true, 0.0, 0.0) == 0);
    const kvx_att_pts a = pc1_pts(1.0);
    bool mono = true;
    for (double c = 1024; c < 300000; c *= 1.5) { mono = mono && kvx_att_at(a.C, a.pp[0], a.n, c * 1.5) >= kvx_att_at(a.C, a.pp[0], a.n, c); }
    report("attention does not fall with the cells (to 300k)", mono, fmt("%.0f us at 32k, %.0f at 256k", kvx_att_at(a.C, a.pp[0], a.n, 32768), kvx_att_at(a.C, a.pp[0], a.n, 262144)));
    const double C5[5] = { 2048, 8192, 32768, 131072, 262144 }, t5[5] = { 1, 4, 16, 70, 150 };
    report("five timed points: each point exact, linear between", kvx_att_at(C5, t5, 5, 131072) == 70 && kvx_att_at(C5, t5, 5, 196608) == 110,
           fmt("%.1f at 128k, %.1f at 192k", kvx_att_at(C5, t5, 5, 131072), kvx_att_at(C5, t5, 5, 196608)));
    report("size buckets: 12k 1, 60k 4, 256k 6", kvx_bucket(14810) == 1 && kvx_bucket(69300) == 4 && kvx_bucket(262144) == 6 && kvx_bucket(100) == 0);
    kvx_meas m = kvx_meas_add(kvx_meas_add({}, 400.0, 12000.0), 500.0, 0.0);
    report("measured mean: two prompts, one answer", m.n == 2 && m.pp == 450.0 && m.dec == 12000.0, fmt("%.0f %.0f n=%d", m.pp, m.dec, m.n));
    // the workload ring: the same request (18642 prompt tokens, max_tokens 4096) after document-heavy and after generation-heavy requests. Per token (the 8 GB laptop-like):
    // f16 misses 0.05 ms per prompt token and 2.8 ms per answer token, q8_0 attention 0.14 and 0.36 ms: the prompt favours f16, the answer q8_0
    {
        kvx_ring docs, gen, none;
        for (int i = 0; i < 12; ++i) { kvx_ring_add(docs, 30000 + 100 * i, 40 + i); kvx_ring_add(gen, 300 + i, 3000 + 10 * i); }
        auto pick = [](const kvx_ring & r) {
            const double n_dec = kvx_ring_answer(r, 4096), np = 18642;
            return kvx_keep_by_time(0, true, np * 0.05 + n_dec * 2.8, np * 0.14 + n_dec * 0.36);
        };
        double wi, wo, wi2, wo2;
        kvx_ring_weights(docs, 18642, 4096, wi, wo);
        kvx_ring_weights(gen, 18642, 4096, wi2, wo2);
        report("ring keeps the last 10", docs.n == 10 && docs.a[(docs.at + 9) % 10] == 51);
        report("documents: answer 46.5 tokens (median of the last 10), prompt-weighted, f16", kvx_ring_answer(docs, 4096) == 46.5 && wi > 0.99 && pick(docs) == 0,
               fmt("answer %.1f, weights %.3f / %.3f", kvx_ring_answer(docs, 4096), wi, wo));
        report("generation: answer 3065 tokens, answer-weighted, q8_0", kvx_ring_answer(gen, 4096) == 3065 && wo2 > 0.9 && pick(gen) == 1,
               fmt("answer %.1f, weights %.3f / %.3f", kvx_ring_answer(gen, 4096), wi2, wo2));
        report("the median is capped by max_tokens", kvx_ring_answer(gen, 1000) == 1000);
        kvx_ring_weights(none, 18642, 4096, wi, wo);
        report("empty ring: the request's prompt and max_tokens", kvx_ring_answer(none, 4096) == 4096 && std::abs(wi - 18642.0 / 22738.0) < 1e-12);
    }
    {   // --prefer
        kvx_prefer p;
        std::string bad;
        report("prefer: speed,output parses", kvx_prefer_parse("speed,output", p) && p.set && p.speed && p.out && !p.in && !p.quality);
        report("prefer: Quality+Input parses", kvx_prefer_parse("Quality+Input", p) && p.quality && p.in);
        report("prefer: empty is unset", kvx_prefer_parse("", p) && !p.set);
        report("prefer: an unknown word is refused and named", !kvx_prefer_parse("speed,fast", p, &bad) && bad == "fast" && !p.set);
        report("prefer: speed and quality together are refused", !kvx_prefer_parse("speed,quality", p, &bad));
        kvx_prefer_parse("quality", p);
        const std::vector<int> all = { 0, 1, 2, 3 }, q = kvx_prefer_allowed(p, all);
        report("quality allows f16 and q8_0 only", q == std::vector<int>({ 0, 1 }));
        report("quality keeps f16 where 8 GB laptop would take q8_0", kvx_keep_prefer(p, 0, true, 3117, 2837, 2613, 365) == 0);
        kvx_prefer_parse("speed", p);
        report("speed allows every tier", kvx_prefer_allowed(p, all) == all);
        // the same request priced by its parts: f16 cheaper in the prompt, q8_0 in the answer
        kvx_prefer_parse("input", p);
        const int pin = kvx_keep_prefer(p, 0, true, 50, 2800, 140, 360);
        kvx_prefer_parse("output", p);
        const int pout = kvx_keep_prefer(p, 0, true, 50, 2800, 140, 360);
        kvx_prefer_parse("", p);
        const int pnone = kvx_keep_prefer(p, 0, true, 50, 2800, 140, 360);
        report("input: f16, output: q8_0, unset: the whole request (q8_0)", pin == 0 && pout == 1 && pnone == 1);
    }
    report("q8_0 not holding the request: f16 stays", kvx_keep_by_time(0, false, 1e9, 0.0) == 0);
    report("a quant tier is never moved", kvx_keep_by_time(1, true, 0.0, 1e9) == 1 && kvx_keep_by_time(2, true, 0.0, 1e9) == 2);
}

// the mixed and 3-bit tiers (k8v4, k8tq, tq) slot in by bytes a cell; ids 0-3 keep their meaning
static void test_new_tiers() {
    printf("Testing the k8v4 / k8tq / tq tiers:\n");
    caps_t c = { 1000, 1900, 3500, 20000 }; c.k8v4 = 2400; c.k8tq = 2700; c.tq = 4400;   // holds grow as bytes a cell shrink
    const auto all = kvx_allowed("f16,k8v8,k8v4,k8tq,k4v4,tq,ram");
    report("all words read, tried by bytes a cell: f16 k8v8 k8v4 k8tq k4v4 tq ram",
           all == std::vector<int>({ KVX_F16, KVX_K8V8, KVX_K8V4, KVX_K8TQ, KVX_K4V4, KVX_TQ, KVX_RAM }));
    int tier = KVX_F16; std::vector<int> path;
    for (size_t n : { (size_t) 1500, (size_t) 2200, (size_t) 2600, (size_t) 3000, (size_t) 4000, (size_t) 9000 }) {
        const int t = kvx_select(c, all, tier, -1, n); if (t < 0) { break; } tier = t; path.push_back(t);
    }
    report("a KV that fills up climbs f16 -> q8_0 -> k8v4 -> k8tq -> q4_0 -> tq -> RAM",
           path == std::vector<int>({ KVX_K8V8, KVX_K8V4, KVX_K8TQ, KVX_K4V4, KVX_TQ, KVX_RAM }));
    report("a new request takes the first that holds it (2200 tokens: k8v4)", kvx_select(c, all, KVX_F16, 0, 2200) == KVX_K8V4);
    report("never back down a rank once above it (cache at k8tq, 2000 tokens, decode-time call: q4_0)", kvx_select(c, all, KVX_K8TQ, -1, 2000) == KVX_K4V4);
    report("the default list leaves the new tiers off", kvx_select(c, kvx_allowed(KVX_DEFAULT), KVX_F16, 0, 2200) == KVX_K4V4);
    report("RAM after k8tq takes the KV to q4_0 first when listed; after tq not",
           kvx_ram_needs_q4(all, KVX_K8TQ) && !kvx_ram_needs_q4(all, KVX_TQ) && !kvx_ram_needs_q4(kvx_allowed("f16,k8v4,ram"), KVX_K8V4));
    report("names of every tier", std::string(KVX_NAME[KVX_K8V4]) == "q8_0/q4_0" && std::string(KVX_NAME[KVX_TQ]) == "tbq3_0/tbq3_0");
    // the pass rule with the new tiers: the cheapest in-place tier beside the wanted pass, else the smallest KV in place, RAM last
    caps_t w = c; w.f16 = 500; w.k8v8 = 900; w.k8v4 = 1300; w.k8tq = 1500; w.k4v4 = 2000; w.tq = 2600;
    report("beside a wanted pass: k8tq holds 1400 (f16, q8_0, k8v4 do not)", kvx_select_pass(w, c, all, KVX_F16, 0, 1400) == KVX_K8TQ);
    report("nothing in place holds 3000 beside the pass: the smallest that holds it beside the least pass (tq)", kvx_select_pass(w, c, all, KVX_F16, 0, 3000) == KVX_TQ);
}

// User: f16, q8_0, q4_0, then a dense model's layers leave the card, the KV in RAM last
static void test_layers_after_q4() {
    const auto all = kvx_allowed(KVX_DEFAULT), q8 = kvx_allowed("f16,k8v8"), none = kvx_allowed("none");
    const caps_t kept = { 4000, 7500, 14000, 0 }, whole = { 60000, 110000, 210000, 900000 };   // Qwen3.8 27B on a card with little room beside its layers
    const auto pick = [&](const std::vector<int> & list, size_t n) { return kvx_select_layers(kept, list, kvx_select(whole, list, 0, 0, n), n); };
    report("layers: f16 while it fits beside every layer", pick(all, 4000) == KVX_F16);
    report("layers: then q8_0, then q4_0, no layer leaves", pick(all, 4001) == KVX_K8V8 && pick(all, 7501) == KVX_K4V4 && pick(all, 14000) == KVX_K4V4);
    report("layers: past q4_0 beside every layer they leave, the KV stays q4_0 on the card", pick(all, 14001) == KVX_K4V4 && pick(all, 210000) == KVX_K4V4);
    report("layers: the KV goes to RAM only when q4_0 in the whole pool is too small", pick(all, 210001) == KVX_RAM && pick(all, 900001) == -1);
    report("layers: a list without q4_0 sends them away after q8_0 (the order until 2026-12-26)", pick(q8, 7501) == KVX_K8V8 && pick(q8, 110000) == KVX_K8V8);
    report("layers: a list of f16 only sends them away for f16", pick(none, 50000) == KVX_F16);
    report("refused: after f16 comes q8_0, after q8_0 q4_0, after q4_0 RAM", kvx_next_step(KVX_F16) == KVX_K8V8 && kvx_next_step(KVX_K8V8) == KVX_K4V4 && kvx_next_step(KVX_K4V4) == KVX_RAM);
    const auto step = [](int next, bool layer) { return kvx_refused_step(false, 512, 64, 64, next, layer); };
    report("refused: q8_0 and q4_0 before a layer", step(KVX_K8V8, true) == KVX_STEP_FORMAT && step(KVX_K4V4, true) == KVX_STEP_FORMAT);
    report("refused: a layer before RAM, RAM with no layer left, then stop", step(KVX_RAM, true) == KVX_STEP_LAYER && step(KVX_RAM, false) == KVX_STEP_FORMAT && step(-1, true) == KVX_STEP_LAYER &&
           step(-1, false) == KVX_STEP_STOP);
}

int main(int argc, char ** argv) {
    test_drop_unbuilt();
    test_layers_after_q4();
    test_new_tiers();
    if (argc > 1) { g_iters = atol(argv[1]); }
    if (argc > 2) { g_seed  = (unsigned long) atol(argv[2]); }
    test_list();
    test_start_opt();
    test_select_properties();
    test_select_pass();
    test_fewest_passes();
    test_kv_type_request1();
    test_ladder();
    test_capacity_and_host();
    test_keep_experts();
    test_keep_cases();
    if (n_failed > 0) {
        printf("%d tests failed\n", n_failed);
        return 1;
    }
    {   // kvx_miss_us: 1 MB at the CPU's measured 8 GB/s, not at the link's 13.4; the link when the CPU computes no miss; the drive when it is slower
        if (std::fabs(kvx_miss_us(1e6, 13.4, 8.0, 0.0, 3.0) - 125.0) > 1e-9 || std::fabs(kvx_miss_us(1e6, 10.0, 0.0, 0.0, 3.0) - 100.0) > 1e-9 ||
            std::fabs(kvx_miss_us(1e6, 13.4, 8.0, 1e6, 2.0) - 500.0) > 1e-9) { printf("FAIL kvx_miss_us\n"); return 1; }
    }
    {   // kvx_fill_ms: room for two blocks takes the two hottest missing experts, a block that does not fit ends it, no room saves nothing
        std::vector<kvx_blk> b = { { 0.1, 100, 10 }, { 0.5, 100, 10 }, { 0.3, 100, 10 } };   // a miss: 1 ms
        if (std::fabs(kvx_fill_ms(b, 250) - 0.8) > 1e-9 || kvx_fill_ms(b, 50) != 0.0 || std::fabs(kvx_fill_ms(b, 1e9) - 0.9) > 1e-9) { printf("FAIL kvx_fill_ms\n"); return 1; }
    }
    printf("All tests passed (seed %lu, %ld iterations)\n", g_seed, g_iters);
    return 0;
}
