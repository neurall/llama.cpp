// tests for src/llama-kvborder-fork.h (--moe kv-border, bug-log 29): a write outside a graph's own rows, a change between graphs, a dirty pad row
#include "../src/llama-kvborder-fork.h"
#include <cstdio>
#include <random>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

int main() {
    const size_t R = 17408, unit = 256, rows = 600, used = 400;   // Ergo's combined row; 400 cells in use, 200 pad rows behind them
    std::vector<uint8_t> kv(rows * R, 0);
    std::mt19937_64 rng(7);
    for (size_t i = 0; i < used * R; ++i) { kv[i] = (uint8_t) rng(); }
    auto take = [&](kvb::snap & s) { s.reset(rows, (R + unit - 1) / unit, unit); kvb::add_rows(s, kv.data(), 0, rows / 2, R); kvb::add_rows(s, kv.data() + rows / 2 * R, rows / 2, rows - rows / 2, R); };
    kvb::snap a, b;
    take(a);
    CHECK(kvb::first_nonzero(a, used) == rows);   // the pad is clean
    // a graph writing its own rows [300, 400): allowed
    for (size_t i = 300 * R; i < 400 * R; i += 97) { kv[i] ^= 0x5A; }
    take(b);
    CHECK(!kvb::diff(a, b, 300, 400).found);
    // one byte of row 123, record column 40 (byte 40*256+7): named exactly
    kv[123 * R + 40 * unit + 7] ^= 1;
    take(b);
    { const kvb::hit h = kvb::diff(a, b, 300, 400); CHECK(h.found && h.row == 123 && h.col == 40 && h.n_rows == 1); }
    // a dirty pad row (an overrun past the cells)
    kv[450 * R + 3] = 9;
    take(b);
    CHECK(kvb::first_nonzero(b, used) == 450);
    // the last, short column of the row is hashed too (R is not a multiple of unit here: 17408 = 68 * 256, so make a row of 17000)
    {
        const size_t R2 = 17000; std::vector<uint8_t> k2(4 * R2, 1);
        kvb::snap x, y; x.reset(4, (R2 + unit - 1) / unit, unit); y.reset(4, x.cols, unit);
        kvb::add_rows(x, k2.data(), 0, 4, R2);
        k2[2 * R2 + R2 - 1] = 2;
        kvb::add_rows(y, k2.data(), 0, 4, R2);
        const kvb::hit h = kvb::diff(x, y, 0, 0);
        CHECK(h.found && h.row == 2 && h.col == x.cols - 1);
    }
    if (g_fail) { fprintf(stderr, "%d failures\n", g_fail); return 1; }
    printf("test-kvborder-fork: all passed\n");
    return 0;
}
