#pragma once
// Layer-major half dense (--moe lm-half-dense=1, two GPUs; llama-dsplit-fork.cpp, llm_graph_context::mm_half_fork): in a layer-major call with the FFN halves, every
// dense matrix of the layer being computed runs in two row halves: the top half on the card that holds the layer (a view of the weight), the bottom half on the other
// card, from a copy staged there when the layer's attention half starts. A card's slot holds one layer's halves of the OTHER card's layers, so the cards keep their
// own layers whole (decode as before) and no full copies are made. Which matrices split and where their halves sit in the slots: pure, tests/test-lmhalf-fork.cpp.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

struct lmhd_w {
    int     il     = -1;     // trunk layer (-1: not one)
    int     home   = -1;     // card 0 or 1 that holds it in a plain device buffer (-1: neither)
    int64_t ne1    = 0;      // rows (output features)
    bool    mat    = false;  // a 2D weight a matmul reads (not a routed expert tensor, not the router: build_moe_ffn keeps its own nodes)
    size_t  bytes  = 0;      // the whole tensor
    size_t  half_b = 0;      // its bottom half as the other card allocates it (row padding included)
};
struct lmhd_layout {
    std::vector<int>    take;              // per weight: 1 = splits
    std::vector<size_t> off;               // per weight taken: where its half starts in the other card's slot
    size_t              slot[2] = { 0, 0 };   // per card: the largest layer's halves (the slot's size)
};

// A weight splits when it is a matrix of a layer on one of the two cards, with an even row count (the halves are equal) and at least min_b bytes (below that the
// two hand-offs cost more than half the matmul). Each layer's halves are laid out from the slot's start on the card that does not hold the layer, every half at an
// align multiple; the slot is the largest layer. align > 0.
static inline lmhd_layout lmhd_plan(const std::vector<lmhd_w> & ws, size_t min_b, size_t align) {
    lmhd_layout p;
    p.take.assign(ws.size(), 0);
    p.off.assign(ws.size(), 0);
    std::map<int, size_t> used[2];   // per card, per layer: the bytes laid out so far
    for (size_t i = 0; i < ws.size(); ++i) {
        const lmhd_w & w = ws[i];
        if (!w.mat || w.il < 0 || (w.home != 0 && w.home != 1) || w.ne1 < 2 || w.ne1 % 2 != 0 || w.bytes < min_b || w.half_b == 0) { continue; }
        const int c = 1 - w.home;
        size_t & u = used[c][w.il];
        p.take[i] = 1;
        p.off[i]  = u;
        u += (w.half_b + align - 1) / align * align;
        p.slot[c] = std::max(p.slot[c], u);
    }
    return p;
}
