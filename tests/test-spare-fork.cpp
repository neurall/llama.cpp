// Unit tests of the prompt cache's spare buffer rules (tools/server/server-spare-fork.h), from the Inkling 2 Mini case of 2026-11-30: a 103.6 MiB prompt
// save paid 26576 page faults on its fresh buffer. Run with the argument "old" to check the old rule (no spare: every save allocates fresh): the case fails.
//
// build: c++ -std=c++17 -O2 tests/test-spare-fork.cpp -o test-spare-fork;  run: test-spare-fork [old]
#include "../tools/server/server-spare-fork.h"

#include <cstdio>
#include <cstring>
#include <string>

static int n_failed = 0;
static void report(const char * what, bool ok, const std::string & why = "") {
    printf("  %-74s %s%s%s\n", what, ok ? "OK" : "FAILED", why.empty() ? "" : "  ", why.c_str());
    if (!ok) { n_failed++; }
}

int main(int argc, char ** argv) {
    const bool old = argc > 1 && strcmp(argv[1], "old") == 0;
    printf("test-spare-fork (%s rule)\n", old ? "old: no spare" : "new");
    auto bytes = [&](size_t need, size_t have, size_t cache, size_t limit, bool short_) { return old ? 0 : server_spare_bytes_fork(need, have, cache, limit, short_); };
    auto take  = [&](size_t have, size_t need) { return !old && server_spare_take_fork(have, need); };

    const size_t MiB = 1 << 20, state = (size_t) (103.6 * MiB), limit = 8192 * MiB;
    {   // request 1 ends with 533 tokens in the slot; request 2's save writes that same state
        const size_t spare = bytes(state, 0, 6 * MiB, limit, false);
        const size_t faults = take(spare, state) ? 0 : state / 4096;
        char why[96];
        snprintf(why, sizeof(why), "spare %.1f MiB, save faults %zu", spare / (double) MiB, faults);
        report("Inkling request 2: the save lands in a spare, no page faults", spare == state && faults == 0, why);
    }
    report("a spare as big as the state stays (no new one)", bytes(state, state, 200 * MiB, limit, false) == 0);
    report("a smaller spare is replaced by one of the state's size", bytes(state, 6 * MiB, 200 * MiB, limit, false) == state);
    report("no spare where it takes a prompt pass's RAM (ram_short)", bytes(state, 0, 0, limit, true) == 0);
    report("no spare beyond the cache limit (no eviction for it)", bytes(state, 0, limit - 50 * MiB, limit, false) == 0);
    report("the old spare's bytes count as free for the new one", bytes(state, 50 * MiB, limit - 60 * MiB, limit, false) == state);
    report("no limit: a spare of any size", bytes(state, 0, 1 << 30, 0, false) == state);
    report("a spare too big for the state is replaced", bytes(6 * MiB, state, 200 * MiB, limit, false) == 6 * MiB);
    report("an empty slot: no spare", bytes(0, 0, 0, limit, false) == 0);
    // another slot's save: a 6.5 MiB state does not take the 103.6 MiB spare (97 MiB unused), a 60 MiB one does
    report("a much smaller state leaves the spare alone", !take(state, (size_t) (6.5 * MiB)));
    report("a state of at least half the spare takes it", take(state, 60 * MiB));
    report("a state larger than the spare does not take it", !take(state, state + 1));
    printf("%s\n", n_failed ? "FAILED" : "all passed");
    return n_failed ? 1 : 0;
}
