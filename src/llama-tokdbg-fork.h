// fork: the token debugger's pure parts (user 2026-12-26: "set breakpoint at token pos 10, server waits for instructions, you change params, call continue
// and set the next breakpoint, server runs and reports per token times, and the cycle repeats"). The state and the wait are in src/llama-moestate-fork.cpp,
// the server's GET/POST /moe/debug drives them, tests/test-tokdbg-fork.cpp tests the rules here.
// A position is the number of cells the context holds before a decode call: the call that starts at or after the breakpoint stops before anything of it runs.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

// one decode call of the main context: the position of its first token, its tokens, its entry time, and the time from its entry until its result was on the
// host (0: no result was waited for before the next call)
struct tdb_call { int64_t pos; int32_t n; int64_t t0_us; int64_t in_us; };

// does the call that starts at pos stop? (at < 0: no breakpoint)
static inline bool tdb_stops(int64_t at, int64_t pos) { return at >= 0 && pos >= at; }

// the most tokens the server may put into the call that starts at pos, so that a call starts exactly on the breakpoint (0: no limit). Without it a prompt
// call of thousands of tokens would run through the breakpoint and stop only behind it
static inline int64_t tdb_cap(int64_t at, int64_t pos) { return at > pos ? at - pos : 0; }

// what the calls between two stops took. tokens = the positions gained (a draft's verify call of n rows gains only the accepted ones), ms = from the first
// call's entry to end_us (the entry of the call that stopped), so the host's work between calls (sampling, the server's loop, a draft's own calls) is inside.
// in = entry until the result was on the host, host = the rest. median: of the calls' own times, a single slow call does not move it
struct tdb_seg {
    int64_t pos0 = -1, pos1 = -1, tokens = 0, calls = 0, t0_us = 0, t1_us = 0;
    double  ms = 0.0, ms_tok = 0.0, med_ms_call = 0.0, in_ms_tok = 0.0, host_ms_tok = 0.0;
};

static inline tdb_seg tdb_figures(const std::vector<tdb_call> & c, int64_t end_us, int64_t pos_end) {
    tdb_seg s;
    if (c.empty()) { return s; }
    s.pos0 = c.front().pos; s.pos1 = pos_end; s.calls = (int64_t) c.size(); s.t0_us = c.front().t0_us; s.t1_us = end_us;
    s.tokens = std::max<int64_t>(0, pos_end - s.pos0);
    s.ms = (double) (end_us - s.t0_us) / 1e3;
    std::vector<double> each;
    double in_us = 0.0;
    for (size_t i = 0; i < c.size(); ++i) {
        each.push_back((double) ((i + 1 < c.size() ? c[i + 1].t0_us : end_us) - c[i].t0_us) / 1e3);
        in_us += (double) c[i].in_us;
    }
    std::sort(each.begin(), each.end());
    s.med_ms_call = each.size() % 2 ? each[each.size() / 2] : 0.5 * (each[each.size() / 2 - 1] + each[each.size() / 2]);
    if (s.tokens > 0) {
        s.ms_tok      = s.ms / (double) s.tokens;
        s.in_ms_tok   = in_us / 1e3 / (double) s.tokens;
        s.host_ms_tok = s.ms_tok - s.in_ms_tok;
    }
    return s;
}
