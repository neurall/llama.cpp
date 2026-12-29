// the pieces of a long prompt while other users' answers run (tools/server/server-pause-fork.h)
#include "../tools/server/server-pause-fork.h"

#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdio>

int main() {
    server_pause_fork p;
    assert(p.piece(0, 13742) == 13742);       // off
    assert(p.piece(1000, 900) == 900);        // short prompts stay whole
    assert(p.piece(1000, 13742) == 3584);     // nothing known: about a quarter
    double a, b;
    p.add(13742, 3750); assert(!p.fit(a, b)); // one length says nothing about the fixed part
    p.add(27484, 6250);                       // Qwen3.6, two cards
    assert(p.fit(a, b) && std::fabs(a - 1250) < 1 && std::fabs(b - 0.1819) < 0.001);
    assert(p.piece(3000, 13742) == 6912);     // two pieces of about 2.5 s
    assert(p.piece(500, 13742) == 6912);      // a wish below the fixed part: half of the round at most is lost
    assert(p.piece(9000, 13742) == 13742);    // the whole prompt is short enough
    server_pause_fork g;                      // experts uploaded for every call: a cut only repeats the upload
    g.add(4000, 18000); g.add(12434, 20900);
    assert(g.piece(1000, 12434) == 12434);
    for (int i = 0; i < 100; ++i) { g.add(2000 + 10 * i, 100 + i); }
    assert(g.rounds.size() == 16);
    for (int left = 1; left < 60000; left += 37) {   // always ends, never more than what is left
        int n = left, k = 0;
        while (n > 0) { const int m = p.piece(2000, n); assert(m > 0 && m <= n); n -= m; ++k; }
        assert(k < 60);
    }
    printf("ok\n");
}
