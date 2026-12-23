// fork: the draft-length rule (common/spec-cum-fork.h)
#undef NDEBUG   // a release build keeps the asserts
#include "../common/spec-cum-fork.h"
#include <cassert>
#include <cstdio>

// drafts a round offers for a chain of equal probability p
static int offered(const spec_cum_fork & c, float p, int n_max) {
    double E = 1.0, ch = 1.0; int k = 0;
    while (k < n_max) {
        ch *= c.rate(p);
        if (!c.offer(k, E, ch)) { break; }
        E += ch; ++k;
    }
    return k;
}

int main() {
    assert(spec_cum_fork::bin(0.2f) == 0 && spec_cum_fork::bin(0.6f) == 1 && spec_cum_fork::bin(0.9f) == 3 && spec_cum_fork::bin(1.0f) == 7);
    // nothing timed: sizes get tried (an extra draft is assumed cheap), a hopeless draft still is not offered
    { spec_cum_fork c; assert(offered(c, 0.999f, 5) == 5); }
    // the measured case of 2026-11-28: a verify of 2 tokens costs 2.2 rounds of one: no draft pays, however sure
    { spec_cum_fork c; c.observe_round(0, 18.0); c.observe_round(1, 39.0); assert(offered(c, 0.999f, 5) == 0); }
    // an extra row costs 15%: sure drafts go to the cap, drafts of 0.6 (rate 0.625) stop early, weak ones are not offered
    {
        spec_cum_fork c;
        for (int k = 0; k <= 5; ++k) { c.observe_round(k, 20.0 * (1.0 + 0.15 * k)); }
        assert(offered(c, 0.999f, 5) == 5);
        const int mid = offered(c, 0.6f, 5);
        assert(mid >= 1 && mid <= 3);
        assert(offered(c, 0.05f, 5) <= 1);
    }
    // learning: drafts of 0.6 always rejected stop being offered; the draft after the first rejected one is not counted
    {
        spec_cum_fork c;
        for (int k = 0; k <= 5; ++k) { c.observe_round(k, 20.0 * (1.0 + 0.15 * k)); }
        const float p2[2] = { 0.6f, 0.999f };
        const float sure = c.rate(0.999f);
        for (int i = 0; i < 300; ++i) { c.observe(p2, 2, 0); }
        assert(offered(c, 0.6f, 5) == 0);
        assert(c.rate(0.999f) == sure);
    }
    // a size whose time said no is tried again after REPROBE rounds, and a gap (prompt, idle) does not count as a round
    {
        spec_cum_fork c; c.observe_round(0, 18.0); c.observe_round(1, 39.0);
        c.observe_round(0, 5000.0);
        assert(c.t[0] == 18.0);
        for (int i = 0; i < spec_cum_fork::REPROBE; ++i) { c.observe_round(0, 18.0); }
        assert(offered(c, 0.999f, 1) == 1);
        c.observe_round(1, 39.0);
        assert(offered(c, 0.999f, 1) == 0);
    }
    printf("test-spec-cum-fork: OK\n");
    return 0;
}
