// The fill's pick (ggml/src/ggml-rampool-tune-fork.h, rp_fill_pick). Standalone: clang++ -std=c++17 -O1 -I ggml/src tests/test-rampool-fill-fork.cpp
#include "ggml-rampool-tune-fork.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

int main() {
    // Ergo 2026-12-04: 2966 slices on the cards, 836 of them also read into the blocks left over (RAM + VRAM dupes)
    std::vector<rp_fill_el> v;
    for (int e = 0; e < 10; ++e) { v.push_back({ e < 3 ? HUGE_VAL : (double) e, 0, e }); }   // elements 0-2: a card holds them
    std::vector<rp_fill_el> a = v;
    rp_fill_pick(a, 100);   // room for all: the old rule read the card's 3 into the spare blocks
    CHECK(a.size() == 7);
    for (const auto & x : a) { CHECK(x.h != HUGE_VAL); }
    std::vector<rp_fill_el> b = v;
    rp_fill_pick(b, 4);     // room for 4: the hottest 4 that no card holds (heat 3, 4, 5, 6), in file order
    CHECK(b.size() == 4 && b[0].e == 3 && b[1].e == 4 && b[2].e == 5 && b[3].e == 6);
    std::vector<rp_fill_el> c = { { 2.0, 1, 5 }, { 1.0, 0, 9 }, { 3.0, 0, 2 } };
    rp_fill_pick(c, 3);     // file order: tensor, then element
    CHECK(c[0].t == 0 && c[0].e == 2 && c[1].t == 0 && c[1].e == 9 && c[2].t == 1);
    printf("ok: the fill reads no slice a card holds, the hottest others up to the free blocks, in file order\n");
    return 0;
}
