// fork: cstream's expert reads from the SSD form big runs (src/llama-readruns-fork.h), not one read per slice.
// g++ -std=c++17 -O1 tests/test-readruns-fork.cpp -o test-readruns-fork && ./test-readruns-fork
#include "../src/llama-readruns-fork.h"

#include <cassert>
#include <cstdio>

int main() {
    const size_t A = 4096, E = 700 * 1024;   // an expert slice: 0.7 MiB, the next one starts right behind it
    size_t off[8], len[8];
    for (int i = 0; i < 8; ++i) { off[i] = (size_t) i * E + 12345; len[i] = E; }
    // eight neighbours are ONE read (the old rule: eight)
    auto r = rr_build_runs(off, len, 8, A, 64 * 1024, 32u << 20);
    assert(r.size() == 1 && r[0].first == 0 && r[0].count == 8);
    assert(r[0].beg == (off[0] & ~(A - 1)) && r[0].end >= off[7] + len[7] && r[0].end % A == 0);
    // a missing expert between them (a gap of one slice) splits at gap 64 KiB, joins at gap 1 MiB
    size_t off2[3] = { off[0], off[1], off[3] }, len2[3] = { E, E, E };
    r = rr_build_runs(off2, len2, 3, A, 64 * 1024, 32u << 20);
    assert(r.size() == 2 && r[0].count == 2 && r[1].first == 2 && r[1].count == 1);
    r = rr_build_runs(off2, len2, 3, A, 1u << 20, 32u << 20);
    assert(r.size() == 1 && r[0].count == 3);
    // the size limit cuts a run; every slice is in exactly one run, in order
    r = rr_build_runs(off, len, 8, A, 64 * 1024, 2u << 20);
    size_t seen = 0;
    for (const rr_run & x : r) { assert(x.first == seen && x.end - x.beg <= (2u << 20)); seen += x.count; }
    assert(seen == 8 && r.size() == 4);
    // one slice bigger than the limit is one run, nothing is dropped
    r = rr_build_runs(off, len, 1, A, 0, 4096);
    assert(r.size() == 1 && r[0].count == 1);
    assert(rr_build_runs(off, len, 0, A, 0, 4096).empty());
    printf("test-readruns-fork: ok\n");
    return 0;
}
