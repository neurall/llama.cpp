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

    {   // the staging slots: uploads on a queue of their own, over the bytes of one scheduler (Gemma 4 31B, garbage in warm requests, 2026-12-27)
        fence_ledger l; std::vector<fence_ledger::hit> w;
        int s0 = 0, s1 = 0;
        const fence_ledger::fence F0 = { &s0, &ba }, F1 = { &s1, &ba };
        l.claim(D1, 0, 1000, A, FA, w);                          // A's graph
        l.claim(D1, 1000, 1100, &s0, F0, w, A, true);
        l.claim(D1, 1100, 1200, &s1, F1, w, A, true);
        check("slots nobody used before: no wait", w.empty());
        l.claim(D1, 1000, 1100, &s0, F0, w, A, true);
        check("the same slot at the same place: its own last reader only", w.size() == 1 && w[0].f.ev == &s0);
        w.clear();
        l.claim(D1, 0, 950, A, FA, w);
        l.claim(D1, 0, 1200, A, FA, w);
        check("the scheduler's own graph over its own slots: no wait, one queue", w.empty());
        l.claim(D1, 1000, 1100, &s0, F0, w, A, true);
        l.claim(D1, 1100, 1200, &s1, F1, w, A, true);
        w.clear();
        l.claim(D1, 0, 900, A, FA, w);                           // a smaller graph: the slots move down, over the graph before and over the other slot
        l.claim(D1, 950, 1050, &s0, F0, w, A, true);
        check("a slot that moved waits for the graph before and for the slot that lay there", w.size() == 2 && w[0].f.ev != w[1].f.ev);
        w.clear();
        l.claim(D1, 1050, 1150, &s1, F1, w, A, true);
        check("the next one too: both slots it lies over", w.size() == 2);
        w.clear();
        l.claim(D1, 1000, 1100, B, FB, w);
        check("another scheduler over the slots waits for their last readers", w.size() == 2);
        w.clear();
        l.claim(D1, 950, 1050, &s0, F0, w, A, true);
        check("and the slot after it for that scheduler", w.size() == 2 && (w[0].f.ev == &eb || w[1].f.ev == &eb));
        l.release(A);
        check("a freed scheduler takes its slots along", l.owned(D1, 0, 2000, &s0) == 0 && l.owned(D1, 0, 2000, &s1) == 0 && l.owned(D1, 0, 2000, B) == 50);
    }

    printf(g_fail ? "%d failed\n" : "fence ledger: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
