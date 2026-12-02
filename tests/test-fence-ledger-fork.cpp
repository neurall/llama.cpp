// Unit tests of the fence ledger (ggml/src/ggml-fence-ledger-fork.h): which other owners' fences a scheduler waits for before its graph uses a range. No GPU.
#include "../ggml/src/ggml-fence-ledger-fork.h"

#include <cstdio>

static int g_fail = 0;
static void check(const char * what, bool ok) {
    if (!ok) { printf("FAIL %s\n", what); g_fail++; }
}

int main() {
    int d0 = 0, d1 = 0;                          // two devices
    int sa = 0, sb = 0, sc = 0;                  // three schedulers
    int ea = 0, eb = 0, ec = 0, ba = 0;          // their events, and A's backend
    const void * D0 = &d0, * D1 = &d1;
    const void * A = &sa, * B = &sb, * C = &sc;
    const fence_ledger::fence FA = { &ea, &ba }, FB = { &eb, nullptr }, FC = { &ec, nullptr };
    const uintptr_t M = 1u << 20;

    {   // the 2-card MTP crash: the draft's catch-up scheduler and its decode scheduler both place their graphs at the start of the draft area
        fence_ledger l; std::vector<fence_ledger::hit> w;
        l.claim(D1, 20*M, 1272*M, A, FA, w);
        check("the first graph in an area waits for nobody", w.empty());
        l.claim(D1, 20*M, 1272*M, B, FB, w);
        check("the decode scheduler waits for the catch-up's fence (the old rule waited for its own events only)", w.size() == 1 && w[0].f.ev == &ea && w[0].f.be == &ba);
        check("the hit names the catch-up and the shared bytes", w.size() == 1 && w[0].owner == A && w[0].lo == 20*M && w[0].hi == 1272*M);
        w.clear();
        l.claim(D1, 20*M, 1272*M, A, FA, w);
        check("the catch-up again waits for the decode graph", w.size() == 1 && w[0].f.ev == &eb);
        w.clear();
        l.claim(D1, 20*M, 1272*M, A, FA, w);
        check("the same scheduler again: no wait (its own stream and copy events order it)", w.empty());
    }
    {   // disjoint, adjacent and other-device ranges never wait
        fence_ledger l; std::vector<fence_ledger::hit> w;
        l.claim(D1, 0, 100, A, FA, w);
        l.claim(D1, 100, 200, B, FB, w);
        check("adjacent ranges: no wait", w.empty());
        l.claim(D1, 300, 400, B, FB, w);
        check("disjoint ranges: no wait", w.empty());
        l.claim(D0, 0, 100, B, FB, w);
        check("the same offsets on another card: no wait", w.empty());
        l.claim(D1, 50, 50, C, FC, w);
        check("an empty range: no wait, nothing recorded", w.empty() && l.owned(D1, 0, 400, C) == 0);
    }
    {   // a partial overlap: the overlapped part changes owner, the rest stays with the old one
        fence_ledger l; std::vector<fence_ledger::hit> w;
        l.claim(D1, 0, 1000, A, FA, w);
        l.claim(D1, 400, 600, B, FB, w);
        check("a range inside another's: waits for it", w.size() == 1 && w[0].f.ev == &ea);
        check("A keeps both sides", l.owned(D1, 0, 1000, A) == 800 && l.owned(D1, 0, 400, A) == 400 && l.owned(D1, 600, 1000, A) == 400);
        check("B holds the middle", l.owned(D1, 0, 1000, B) == 200);
        w.clear();
        l.claim(D1, 900, 1100, C, FC, w);
        check("the right side of A's: waits for A only", w.size() == 1 && w[0].f.ev == &ea);
        w.clear();
        l.claim(D1, 500, 950, C, FC, w);
        check("over B's middle, A's right side and C's own: B and A, once each", w.size() == 2 && w[0].f.ev != w[1].f.ev);
        check("C now holds 500..1100", l.owned(D1, 0, 2000, C) == 600 && l.owned(D1, 0, 2000, A) == 400 + 0 && l.owned(D1, 0, 2000, B) == 100);
    }
    {   // a chain: C waits for B, who waited for A; A's fence is not C's to wait for where B took the bytes over
        fence_ledger l; std::vector<fence_ledger::hit> w;
        l.claim(D1, 0, 100, A, FA, w);
        l.claim(D1, 0, 100, B, FB, w);
        w.clear();
        l.claim(D1, 0, 100, C, FC, w);
        check("the last user's fence only (it is behind the one before)", w.size() == 1 && w[0].f.ev == &eb);
    }
    {   // one owner's fence over several ranges is waited for once
        fence_ledger l; std::vector<fence_ledger::hit> w;
        l.claim(D1, 0, 100, A, FA, w);
        l.claim(D1, 200, 300, A, FA, w);
        l.claim(D1, 0, 300, B, FB, w);
        check("two ranges of A under one claim: one wait", w.size() == 1 && w[0].f.ev == &ea);
        check("its range spans both", w.size() == 1 && w[0].lo == 0 && w[0].hi == 300);
    }
    {   // a freed scheduler leaves nothing to wait for
        fence_ledger l; std::vector<fence_ledger::hit> w;
        l.claim(D1, 0, 100, A, FA, w);
        l.claim(D1, 100, 200, B, FB, w);
        l.release(A);
        l.claim(D1, 0, 200, C, FC, w);
        check("released A: only B's fence", w.size() == 1 && w[0].f.ev == &eb);
        check("nothing of A left", l.owned(D1, 0, 1000, A) == 0);
    }

    printf(g_fail ? "%d failed\n" : "fence ledger: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
