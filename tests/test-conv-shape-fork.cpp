// The block shape of a 3x3 convolution is calculated from the card's own numbers (ggml/src/ggml-cuda/conv-shape-fork.h). With "table": the shape for each card and map.
#include "../ggml/src/ggml-cuda/conv-shape-fork.h"

#include <cstdio>
#include <cstring>

#undef NDEBUG
#include <cassert>

int main(int argc, char ** argv) {
    // what the driver says: SMs, shared memory and threads of an SM, threads of a warp. Only for this test, the engine asks the card that it runs on
    static const struct { const char * name; conv2d_card_fork c; } cards[] = {
        { "RTX 2060",    {  30,  65536, 1024, 32 } },
        { "RTX 3060",    {  28, 102400, 1024, 32 } },
        { "RTX 3090",    {  82, 102400, 1024, 32 } },
        { "RTX 4060",    {  24, 102400, 1024, 32 } },
        { "RTX 4090",    { 128, 102400, 1024, 32 } },
        { "20 KiB",      {   4,  20480, 1024, 32 } },
    };
    static const struct { int64_t w, h, c, batch, k; } maps[] = {
        { 416, 240,  256, 1,  256 * 9 },
        { 208, 120,  512, 1,  512 * 9 },
        { 104,  60, 1024, 2, 1024 * 9 },
        {  52,  30, 1024, 1, 1024 * 9 },
        { 416, 240,   12, 1,  256 * 9 },
    };
    const bool table = argc > 1 && !strcmp(argv[1], "table");
    for (const auto & card : cards) {
        for (const auto & m : maps) {
            const auto   s    = conv2d_best_shape_fork(card.c, m.w * m.h, m.c, m.batch, m.k);
            const double cost = conv2d_shape_cost_fork(s, card.c, m.w * m.h, m.c, m.batch, m.k, 1);
            for (const auto & o : conv2d_shapes_fork) {
                assert(cost <= conv2d_shape_cost_fork(o, card.c, m.w * m.h, m.c, m.batch, m.k, 1));
            }
            if (table) {
                printf("%-9s %4d x %3d, %4d channels, batch %d: %3d x %3d, %2d deep, reads %.2f of 64 x 64\n", card.name, (int) m.w, (int) m.h, (int) m.c, (int) m.batch, s.bm, s.bn, s.bk,
                    cost / conv2d_shape_cost_fork({}, card.c, m.w * m.h, m.c, m.batch, m.k, 1));
            }
        }
    }
    for (const auto & s : conv2d_shapes_fork) {
        assert(s.shared() <= 48 * 1024); // what every card gives a block without asking
        assert(s.bm % 32 == 0 && s.bn % 32 == 0 && s.bk % 16 == 0);
    }
    // a large map takes a large block, a map with few channels no block that is half empty along them
    assert(conv2d_best_shape_fork(cards[2].c, 416 * 240, 256, 1, 256 * 9).bm == 128);
    assert(conv2d_best_shape_fork(cards[2].c, 416 * 240, 12, 1, 256 * 9).bm == 64);
    // a card whose shared memory holds only the small block
    assert(conv2d_best_shape_fork(cards[5].c, 416 * 240, 256, 1, 256 * 9).shared() <= 20480);
    printf("test-conv-shape-fork: ok\n");
    return 0;
}
