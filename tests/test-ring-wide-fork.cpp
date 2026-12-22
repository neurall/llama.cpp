// ds on a simulated 8 GB card (2026-12-14): the ring reserve fits no cut of 1..8 chunks, 12 and 16 fit (cs_cand_wide in llama-moecache-fork.cpp).
// The classes are the ones the server logged: E experts a layer, block bytes, grid blocks, grid start, tail area start 2324 MiB.
#include "../src/llama-passplan-fork.h"
#include <cstdio>
struct rc_t { int32_t pcls, E, gn; size_t B, gbase, members; };
struct sg_t { size_t base; int n; size_t B; };
static const double MiB = 1048576.0;
int main() {
    struct { double B; int gn; double gb; } cl[] = { {9.54, 243, 0}, {9.76, 165, 706}, {7.84, 198, 764}, {9.09, 161, 859}, {8.71, 149, 1022}, {8.98, 115, 1283}, {8.26, 93, 1553}, {7.38, 84, 1999} };
    std::vector<rc_t> r; std::vector<sg_t> sg;
    for (auto & c : cl) { r.push_back({0, 384, c.gn, (size_t) (c.B * MiB), (size_t) (c.gb * MiB), 1}); sg.push_back({ (size_t) (c.gb * MiB), c.gn, (size_t) (c.B * MiB) }); }
    const size_t tail = (size_t) (2324 * MiB);
    int bad = 0;
    for (int N : { 1, 2, 3, 4, 6, 8, 12, 16 }) {
        size_t fe = 0; const bool ok = ppx_ring_floor(r, sg, tail, N, fe);
        const bool want = N >= 12;
        printf("N=%2d fits=%d (want %d) floor %.0f MiB\n", N, ok, want, fe / MiB);
        bad += ok != want;
    }
    printf(bad ? "FAIL\n" : "ok\n");
    return bad != 0;
}
