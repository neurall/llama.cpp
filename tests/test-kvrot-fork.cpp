// KV conversion round trip over every cache kind (bug-log class kv-type-change, entries 15 and 16). Rows go through the engine's rules
// (src/llama-kvrot-fork.h): the writer stores a row rotated or plain by the type of the moment, in-place conversions change the type of the rows already in,
// new rows keep coming, and every read turns rows back by the reader's rule. A row read back must equal the row written, up to the quantization of the
// types it passed through. The rotation is a real normalized Hadamard (its own inverse, as the engine's); quantization is rounding to a grid per type.
//
// Kinds: plain (no rotation), base (always rotated), tier (rotated while quantized), the DeepSeek 4 compressed cache (readers ignore the rotation tensors:
// tier must be off for it) and an indexer cache (never converted). Fails on the rule before cd4e970ae (tier rotation on for a cache whose readers ignore it).
//
// build: cmake --build <dir> --target test-kvrot-fork;  run: ctest -R test-kvrot-fork
#include "../src/llama-kvrot-fork.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

static int n_failed = 0;
static void report(const std::string & what, bool ok, const std::string & why = "") {
    printf("  %-70s %s%s%s\n", what.c_str(), ok ? "OK" : "FAILED", why.empty() ? "" : "  ", why.c_str());
    if (!ok) { n_failed++; }
}

enum ty { F16 = 0, Q8 = 1, Q4 = 2 };
static const char * tname[] = { "f16", "q8_0", "q4_0" };
static bool quant(int t) { return t != F16; }
static double step(int t) { return t == F16 ? 1.0 / 4096 : t == Q8 ? 1.0 / 64 : 1.0 / 8; }
static constexpr int D = 8;   // a row: 8 values, one rotation block of 8
using row = std::vector<double>;

static row hadamard(const row & x) {   // normalized 8x8 Sylvester Hadamard: H*H = I
    row y(D, 0.0);
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) { y[i] += (__builtin_popcount(i & j) & 1 ? -1.0 : 1.0) * x[j]; }
    for (double & v : y) { v /= std::sqrt((double) D); }
    return y;
}
static row store(const row & x, int t) { row y = x; for (double & v : y) { v = std::round(v / step(t)) * step(t); } return y; }

struct kind {
    std::string name;
    bool base, tier_opt, idx_cache, readers_honor_rot;
    bool shared = false;   // shared cells: the reader is another cache over the same rows (a draft over the target's KV); it copies the source's rotation flags
};

struct cache {
    kind k; bool tier; int type;
    bool reader_tier = false;   // the tier flag the reader holds (a shared-cells cache: what its constructor copied from the source)
    std::vector<row> rows;   // as stored
    std::vector<row> truth;  // as written
    double err = 0;          // the quantization a row may carry: the coarsest step it went through
    std::vector<double> row_err;
};

static void write_row(cache & c, const row & x) {
    const bool rot = kvrot_stored_rotated(c.k.base, c.tier, quant(c.type));   // the graph rotates the new row before the store (get_k_rot)
    c.rows.push_back(store(rot ? hadamard(x) : x, c.type));
    c.truth.push_back(x);
    c.row_err.push_back(step(c.type));
}
static void convert(cache & c, int t_new) {   // in place, every row (kv_convert_run)
    if (c.k.idx_cache) { return; }            // an indexer's cache is never converted (reg.convertible)
    const bool r = kvrot_convert_rotates(c.k.base, c.tier, quant(c.type), quant(t_new));
    for (size_t i = 0; i < c.rows.size(); ++i) {
        c.rows[i] = store(r ? hadamard(c.rows[i]) : c.rows[i], t_new);
        c.row_err[i] = std::max(c.row_err[i], step(t_new));
    }
    c.type = t_new;
}
static row read_row(const cache & c, size_t i) {   // the reader turns back by the cache's rotation tensors, if it honors them
    const bool back = c.k.readers_honor_rot && kvrot_stored_rotated(c.k.base, c.k.shared ? c.reader_tier : c.tier, quant(c.type));
    return back ? hadamard(c.rows[i]) : c.rows[i];
}
// a reader that ignores the rotation tensors still expects what its own graph wrote: the base rotation applied by its own graph (deepseek41 comp_k)
static row expect(const cache & c, size_t i) { return c.k.readers_honor_rot || !c.k.base ? c.truth[i] : hadamard(c.truth[i]); }

static bool walk(const kind & k, bool tier, std::mt19937 & rng, std::string & why, bool copy_tier = true) {
    cache c { k, tier, F16, {}, {} };
    c.reader_tier = copy_tier ? tier : false;
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::uniform_int_distribution<int> pick(0, 2), act(0, 2);
    auto add = [&](int n) { for (int j = 0; j < n; ++j) { row x(D); for (double & v : x) { v = u(rng); } write_row(c, x); } };
    std::string path = "f16";
    add(4);
    for (int s = 0; s < 12; ++s) {
        if (act(rng) == 0) { add(2); path += "+"; }
        else { const int t = pick(rng); convert(c, t); path += std::string(" ") + tname[t]; }
        for (size_t i = 0; i < c.rows.size(); ++i) {
            const row got = read_row(c, i), want = expect(c, i);
            double e = 0; for (int d = 0; d < D; ++d) { e = std::max(e, std::fabs(got[d] - want[d])); }
            // a rotated row's rounding spreads over the block: up to sqrt(D)/2 steps of the coarsest type it passed through, per pass
            const double tol = 4.0 * std::sqrt((double) D) * c.row_err[i];
            if (e > tol) {
                char b[200]; snprintf(b, sizeof b, "row %zu off by %.3f (allowed %.3f) after %s", i, e, tol, path.c_str());
                why = b; return false;
            }
        }
    }
    return true;
}

int main() {
    const std::vector<kind> kinds = {
        { "plain (no rotation, tier off)",            false, false, false, true  },
        { "tier (rotated while quantized)",           false, true,  false, true  },
        { "base (attention rotation, every type)",    true,  true,  false, true  },
        { "indexer cache (never converted)",          false, true,  true,  true  },
        { "DeepSeek 4 compressed (readers ignore it)", false, true,  false, false },
        { "shared cells (a draft reads the target's cache)", false, true, false, true, true },
    };
    std::mt19937 rng(7);
    printf("KV conversion round trip, every cache kind through 300 random walks of type changes and appends:\n");
    for (const auto & k : kinds) {
        const bool tier = kvrot_tier_on(/*kv_tail =*/ true, k.tier_opt, /*attn_rot_disable =*/ false, k.idx_cache, k.readers_honor_rot) && !k.base;
        bool ok = true; std::string why;
        for (int w = 0; w < 300 && ok; ++w) { ok = walk(k, tier, rng, why); }
        report(k.name + (tier ? " [tier on]" : " [tier off]"), ok, why);
    }
    // the rule before cd4e970ae: the tier rotation went on whatever the readers did; the compressed cache must fail with it (the test sees the bug)
    {
        const kind k = kinds[4];
        bool ok = true; std::string why;
        for (int w = 0; w < 300 && ok; ++w) { ok = walk(k, /*tier =*/ true, rng, why); }
        report("old rule: DeepSeek 4 compressed with the tier rotation fails", !ok, ok ? "it passed: the test cannot see entry 16" : "");
    }
    // shared cells before the fix: the reader copied n_rot_k / n_rot_v but not the tier flags (llama_kv_cache's `other` branch)
    {
        const kind k = kinds.back();
        bool ok = true; std::string why;
        for (int w = 0; w < 300 && ok; ++w) { ok = walk(k, /*tier =*/ true, rng, why, /*copy_tier =*/ false); }
        report("old rule: shared cells without the source's tier flag fails", !ok, ok ? "it passed: the test cannot see the shared-cells case" : "");
    }
    // the rules themselves
    report("convert rotates only across float <-> quantized under tier", kvrot_convert_rotates(false, true, false, true) && !kvrot_convert_rotates(false, true, true, true) &&
           !kvrot_convert_rotates(false, true, false, false));
    report("a base-rotated cache never rotates in a conversion", !kvrot_convert_rotates(true, true, false, true) && !kvrot_convert_rotates(true, false, true, false));
    report("tier off when a reader ignores the rotation", !kvrot_tier_on(true, true, false, false, false));
    printf("%s\n", n_failed ? "FAILED" : "all passed");
    return n_failed ? 1 : 0;
}
