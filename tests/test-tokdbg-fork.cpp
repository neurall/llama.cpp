// fork: the token debugger's rules (src/llama-tokdbg-fork.h): where a call stops, how long the server's call may be, and a segment's figures. No GPU.
#include "../src/llama-tokdbg-fork.h"

#include <cmath>
#include <cstdio>

static int bad = 0;
static void check(bool ok, const char * what) {
    if (!ok) { bad++; printf("FAIL: %s\n", what); }
}
static bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

int main() {
    // no breakpoint: nothing stops, nothing is cut
    check(!tdb_stops(-1, 0) && !tdb_stops(-1, 100000), "no breakpoint, no stop");
    check(tdb_cap(-1, 0) == 0, "no breakpoint, no cap");
    // the call that starts at or after the breakpoint stops; one that starts before it does not
    check(!tdb_stops(1000, 999) && tdb_stops(1000, 1000) && tdb_stops(1000, 1001), "stop at or after the breakpoint");
    check(tdb_stops(0, 0), "a breakpoint at 0 stops the first call");
    // the server's call ends on the breakpoint: from 0 to a breakpoint at 1000 at most 1000 tokens; on or behind it no cap
    check(tdb_cap(1000, 0) == 1000 && tdb_cap(1000, 936) == 64 && tdb_cap(1000, 1000) == 0 && tdb_cap(1000, 1200) == 0, "cap to the breakpoint");

    // a segment of four one-token calls from position 100: entries at 0, 20, 45, 60 ms, the stop at 100 ms and position 104
    std::vector<tdb_call> c = { { 100, 1, 0, 15000 }, { 101, 1, 20000, 18000 }, { 102, 1, 45000, 10000 }, { 103, 1, 60000, 37000 } };
    tdb_seg s = tdb_figures(c, 100000, 104);
    check(s.pos0 == 100 && s.pos1 == 104 && s.tokens == 4 && s.calls == 4, "positions, tokens and calls");
    check(near(s.ms, 100.0) && near(s.ms_tok, 25.0), "25 ms a token over the whole segment");
    check(near(s.med_ms_call, 22.5), "the median of the calls' times 20, 25, 15, 40 ms is 22.5");
    check(near(s.in_ms_tok, 20.0) && near(s.host_ms_tok, 5.0), "20 ms until the result, 5 ms on the host");

    // a draft's verify call: 8 rows sent, 3 accepted (the next call starts 3 positions on): the tokens are the positions gained
    std::vector<tdb_call> d = { { 500, 8, 0, 30000 }, { 503, 8, 40000, 30000 } };
    s = tdb_figures(d, 90000, 508);
    check(s.tokens == 8 && s.calls == 2 && near(s.ms_tok, 11.25), "tokens are the positions gained, not the rows sent");
    check(near(s.med_ms_call, 45.0), "the median of two calls is their mean");

    // no call between two stops, and a segment that gained nothing: no division by zero
    s = tdb_figures({}, 1000, 7);
    check(s.calls == 0 && s.tokens == 0 && s.ms_tok == 0.0, "an empty segment");
    s = tdb_figures({ { 50, 1, 0, 0 } }, 5000, 50);
    check(s.tokens == 0 && s.ms_tok == 0.0 && near(s.ms, 5.0), "a call that gained no position");

    printf(bad ? "%d checks failed\n" : "token debugger rules: all checks passed\n", bad);
    return bad ? 1 : 0;
}
