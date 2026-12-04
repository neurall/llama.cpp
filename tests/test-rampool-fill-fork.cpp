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
    // class sizes from heat, not the GGUF ratio: class 0 (size 2) 10 elements, cards hold 6 of them; class 1 (size 1) 10 elements, cards hold none
    std::vector<rp_want_el> w;
    for (int e = 0; e < 10; ++e) { w.push_back({ e < 6 ? HUGE_VAL : (double) e, 0 }); w.push_back({ (double) e + 0.5, 1 }); }
    std::vector<uint64_t> k = rp_class_want(w, { 2, 1 }, 18 + 4, { 0, 0 });   // all 14 non-card fit (8 + 10 bytes), 4 bytes left -> class 0 (cards hold it): 2 more
    CHECK(k[0] == 4 + 2 && k[1] == 10);   // the old same-share rule: 22 of 30 bytes = 73%: class 0 got 7, class 1 got 7, so class 1 was short by 3
    k = rp_class_want(w, { 2, 1 }, 9, { 0, 0 });   // does not fit: hottest first (h 0.5,1.5,..,5.5 class 1; 6,7,.. class 0): 6 of class 1, then class 0 at h 6 (2 bytes), then 1 more of class 1
    CHECK(k[0] == 1 && k[1] == 7);
    k = rp_class_want(w, { 2, 1 }, 9, { 3, 0 });   // floor: class 0 keeps 3 (6 bytes), 3 bytes for the hottest of class 1
    CHECK(k[0] == 3 && k[1] == 3);
    printf("ok: class sizes come from the heat after the cards' share; the fill reads no slice a card holds, the hottest others up to the free blocks, in file order\n");
    return 0;
}
