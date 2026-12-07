// fork: the expert cache's miss split (src/llama-misssplit-fork.h): which missed experts are uploaded, which the CPU computes
#include "../src/llama-misssplit-fork.h"

#include <cstdio>
#include <cstdlib>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

// m misses of S bytes, each routed to tok tokens; link rl GB/s, CPU rc GB/s alone, rcc GB/s beside uploads; fix_us per upload
static moe_miss_split_in_fork mk(int m, double S, int tok, double rl, double rc, double rcc, double fix_us = 0.0) {
    moe_miss_split_in_fork in;
    for (int i = 0; i < m; ++i) { in.cpu_eq.push_back(tok * S); in.up_us.push_back(S / (rl * 1e3) + fix_us); }
    in.rc = rc * 1e3; in.rcc = rcc * 1e3;
    return in;
}

int main() {
    const double S = 6e6;   // a ~3B-active MoE's expert (three slices), bytes

    // no miss: nothing to upload
    CHECK(moe_miss_split_fork(mk(0, S, 1, 24, 40, 30)) == 0);

    // decode, CPU faster than the link: every miss on the CPU (stock's choice), never an upload
    CHECK(moe_miss_split_fork(mk(1, S, 1, 12, 40, 30)) == 0);
    CHECK(moe_miss_split_fork(mk(8, S, 1, 12, 40, 30)) <= 2);   // side by side a few may go up, most stay

    // a prompt pass: an expert routed to 500 tokens costs the CPU 500x its bytes, one upload: all go up
    CHECK(moe_miss_split_fork(mk(8, S, 500, 24, 40, 30)) == 8);

    // an expert only the SSD has (the CPU cannot compute it): it goes up whatever the rates
    {
        auto in = mk(3, S, 1, 2, 100, 100);
        in.cpu_eq[0] = 1e300;
        CHECK(moe_miss_split_fork(in) >= 1);
    }

    // the CPU unmeasured (rc 0): the layer's time on the CPU is unbounded, all go up
    CHECK(moe_miss_split_fork(mk(4, S, 1, 24, 0, 0)) == 4);

    // a fixed cost per upload (launch, the wait for the copy) larger than the CPU's time for the expert: decode keeps it on the CPU
    // (S at 40 GB/s = 150 us on the CPU; the link at 24 GB/s = 250 us + 200 us fixed)
    CHECK(moe_miss_split_fork(mk(1, S, 1, 24, 40, 30, 200.0)) == 0);
    // with 4 such misses one may still go up: it runs beside the CPU's other 3 (450 us vs 562 us on the CPU alone), never more than that one
    CHECK(moe_miss_split_fork(mk(4, S, 1, 24, 40, 30, 200.0)) <= 1);
    // ... while the same fixed cost is nothing beside a prompt pass's CPU time
    CHECK(moe_miss_split_fork(mk(4, S, 500, 24, 40, 30, 200.0)) == 4);

    // monotone: a faster link never uploads fewer, a faster CPU never uploads more
    for (int tok : { 1, 2, 8, 64 }) {
        int last = -1;
        for (double rl : { 2.0, 6.0, 12.0, 24.0, 48.0 }) { const int k = moe_miss_split_fork(mk(16, S, tok, rl, 40, 30)); CHECK(k >= last); last = k; }
        last = 1 << 30;
        for (double rc : { 5.0, 10.0, 20.0, 40.0, 80.0 }) { const int k = moe_miss_split_fork(mk(16, S, tok, 24, rc, rc * 0.75)); CHECK(k <= last); last = k; }
    }

    // the chosen split is never slower than either end (all on the CPU = stock, all uploaded)
    for (int tok : { 1, 3, 30 }) for (double rl : { 3.0, 24.0 }) for (double rc : { 10.0, 60.0 }) {
        auto in = mk(12, S, tok, rl, rc, rc * 0.7, 30.0);
        const int k = moe_miss_split_fork(in);
        std::vector<double> ct(13, 0.0), uh(13, 0.0);
        for (int i = 11; i >= 0; --i) { ct[i] = ct[i + 1] + in.cpu_eq[i]; }
        for (int i = 0; i < 12; ++i) { uh[i + 1] = uh[i] + in.up_us[i]; }
        const double t = moe_miss_layer_us_fork(in, k, ct, uh);
        CHECK(t <= moe_miss_layer_us_fork(in, 0, ct, uh) && t <= moe_miss_layer_us_fork(in, 12, ct, uh));
    }

    // decode: a miss the CPU can compute stays there whatever the link (upload = the same RAM read + the link); only an SSD-only one goes up
    {
        auto in = mk(6, S, 1, 48, 10, 8); in.decode = true;
        CHECK(moe_miss_split_fork(in) == 0);
        in.cpu_eq[0] = in.cpu_eq[1] = 1e300;
        CHECK(moe_miss_split_fork(in) == 2);
        in.rc = 0; CHECK(moe_miss_split_fork(in) == 6);   // the CPU unmeasured: all up, as before
        auto pp = mk(6, S, 500, 24, 40, 30); pp.decode = false;
        CHECK(moe_miss_split_fork(pp) == 6);              // a prompt pass keeps the time model
    }

    // nothing to fetch: all layers hold every expert -> no chain cut; one uncached expert anywhere -> the chain may be needed
    CHECK(moe_all_resident_fork({ { 0, 1, 2 }, { 3, 4, 5 } }));
    CHECK(!moe_all_resident_fork({ { 0, 1, 2 }, { 3, -1, 5 } }));
    CHECK(moe_all_resident_fork({}));
    // the override keeps a layer-parallel pick (both cards compute, nothing fetched); any other pick with nothing to fetch becomes one batched graph
    CHECK(moe_no_fetch_override_fork(true, false));
    CHECK(!moe_no_fetch_override_fork(true, true));
    CHECK(!moe_no_fetch_override_fork(false, false));

    if (fails) { fprintf(stderr, "%d checks failed\n", fails); return 1; }
    printf("test-misssplit-fork: OK\n");
    return 0;
}
