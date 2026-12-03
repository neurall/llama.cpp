// Unit tests of the layer-major half dense plan (src/llama-lmhalf-fork.h, --moe lm-half-dense): which dense matrices run in two row halves on two cards, and where
// each layer's bottom halves sit in the slot of the card that does not hold the layer. CPU only, no model.
//
// build: cmake --build <dir> --target test-lmhalf-fork;  or alone: clang++ -std=c++17 -O1 tests/test-lmhalf-fork.cpp -o /tmp/t && /tmp/t
#include "../src/llama-lmhalf-fork.h"

#include <cstdio>
#include <string>

static int g_fail = 0;
static void check(const char * what, bool ok, const std::string & why = "") {
    printf("  %-96s %s%s%s\n", what, ok ? "OK" : "FAILED", why.empty() ? "" : "  ", why.c_str());
    g_fail += ok ? 0 : 1;
}

static const size_t MiB = 1048576;

static lmhd_w w_of(int il, int home, int64_t ne1, bool mat, size_t bytes) {
    lmhd_w w;
    w.il = il; w.home = home; w.ne1 = ne1; w.mat = mat; w.bytes = bytes; w.half_b = bytes / 2;
    return w;
}

// four layers, 0-1 on card 0 and 2-3 on card 1 (a plain layer split); per layer a 16 MiB projection, a 12 MiB one, a norm and a router (not matrices the halves
// take), a matrix with an odd row count and one under the size floor
static void test_split_two_cards() {
    printf("split: layers 0-1 on card 0, 2-3 on card 1\n");
    std::vector<lmhd_w> ws;
    for (int il = 0; il < 4; ++il) {
        const int home = il < 2 ? 0 : 1;
        ws.push_back(w_of(il, home, 4096, true, 16 * MiB));   // 0 mod 6
        ws.push_back(w_of(il, home, 2048, true, 12 * MiB));   // 1
        ws.push_back(w_of(il, home, 1, false, 16 * 1024));    // 2: norm
        ws.push_back(w_of(il, home, 256, false, 6 * MiB));    // 3: router
        ws.push_back(w_of(il, home, 4097, true, 16 * MiB));   // 4: odd rows
        ws.push_back(w_of(il, home, 512, true, 2 * MiB));     // 5: under the floor
    }
    const lmhd_layout p = lmhd_plan(ws, 4 * MiB, 256);
    int taken = 0;
    for (size_t i = 0; i < ws.size(); ++i) { taken += p.take[i]; }
    check("two matrices a layer split, 8 in all", taken == 8, std::to_string(taken));
    bool kinds = true;
    for (size_t i = 0; i < ws.size(); ++i) { kinds = kinds && (p.take[i] == 1) == (i % 6 < 2); }
    check("norm, router, odd rows and small ones stay whole", kinds);
    check("layer 0's halves from the start of card 1's slot", p.off[0] == 0 && p.off[1] == 8 * MiB);
    check("layer 1's halves from the start again (one layer staged at a time)", p.off[6] == 0 && p.off[7] == 8 * MiB);
    check("layers 2-3's halves in card 0's slot", p.off[12] == 0 && p.off[13] == 8 * MiB && p.off[18] == 0);
    check("each slot is one layer's halves: 8 + 6 MiB", p.slot[0] == 14 * MiB && p.slot[1] == 14 * MiB,
          std::to_string(p.slot[0]) + " " + std::to_string(p.slot[1]));
}

// the slot is the largest layer, every half on an align multiple; the size floor is inclusive; no card or no layer: whole
static void test_edges() {
    printf("edges\n");
    std::vector<lmhd_w> ws;
    ws.push_back(w_of(0, 0, 64, true, 4 * MiB));          // at the floor: splits, half 2 MiB
    lmhd_w odd = w_of(0, 0, 64, true, 4 * MiB);
    odd.half_b = 1000;                                    // a half that is not an align multiple
    ws.push_back(odd);
    ws.push_back(w_of(0, 0, 64, true, 4 * MiB));          // behind it: 2 MiB + 1024
    ws.push_back(w_of(1, 0, 64, true, 4 * MiB - 1));      // under the floor
    ws.push_back(w_of(1, -1, 64, true, 64 * MiB));        // on neither card (host memory, a third card)
    ws.push_back(w_of(-1, 0, 64, true, 64 * MiB));        // not a trunk layer
    ws.push_back(w_of(2, 1, 64, true, 32 * MiB));         // a bigger layer on the other card
    const lmhd_layout p = lmhd_plan(ws, 4 * MiB, 256);
    check("at the floor splits, under it does not", p.take[0] == 1 && p.take[3] == 0);
    check("a 1000-byte half takes 1024 bytes", p.off[1] == 2 * MiB && p.off[2] == 2 * MiB + 1024, std::to_string(p.off[2]));
    check("no card, no layer: whole", p.take[4] == 0 && p.take[5] == 0);
    check("card 1's slot: layer 0's three halves", p.slot[1] == 4 * MiB + 1024, std::to_string(p.slot[1]));
    check("card 0's slot: layer 2's half", p.slot[0] == 16 * MiB, std::to_string(p.slot[0]));
}

// one card holds every layer (the other holds none): its slot stays empty, the other card's slot is the largest layer
static void test_one_sided() {
    printf("one-sided: every layer on card 1\n");
    std::vector<lmhd_w> ws;
    for (int il = 0; il < 3; ++il) { ws.push_back(w_of(il, 1, 1024, true, (size_t) (il + 1) * 8 * MiB)); }
    const lmhd_layout p = lmhd_plan(ws, 4 * MiB, 256);
    check("card 1 receives nothing", p.slot[1] == 0);
    check("card 0's slot: the largest layer's half (12 MiB)", p.slot[0] == 12 * MiB, std::to_string(p.slot[0]));
}

int main() {
    test_split_two_cards();
    test_edges();
    test_one_sided();
    if (g_fail > 0) {
        printf("%d tests failed\n", g_fail);
        return 1;
    }
    printf("All tests passed\n");
    return 0;
}
