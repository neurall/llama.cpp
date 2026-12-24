// The distinct attention shapes the load probes time (src/llama-attshape-fork.h). Standalone: clang++ -std=c++17 -O1 -I src tests/test-attshape-fork.cpp -o tas && ./tas
// "./tas old" runs the same checks on the rule of --moe att-shapes=0 (the first full-attention layer stands for all): it fails at the first Gemma check.
#include "../src/llama-attshape-fork.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static att_layer full(int head, int card = 0) { att_layer l; l.n_head = 16; l.n_head_kv = 8; l.head_k = l.head_v = head; l.card = card; return l; }
static att_layer swa(int head, int card = 0)  { att_layer l = full(head, card); l.swa = true; return l; }
static att_layer recr()                       { att_layer l; l.recr = true; return l; }

int main(int argc, char ** argv) {
    const bool per_shape = !(argc > 1 && strcmp(argv[1], "old") == 0);
    const std::vector<int64_t> ladder = { 2048, 8192, 32768, 131072, 262144 };   // the KV probe's cell counts
    const int64_t limit = 3 * (int64_t) 536870912;                                  // its record limit, 1.5 GiB
    {   // Gemma 4 31B on two cards: 60 layers, layers 5, 11, ..., 59 full attention with 512-wide heads, the others sliding-window (1024) with 256-wide heads;
        // the first 31 layers on card 0, the other 29 on card 1
        std::vector<att_layer> L;
        for (int i = 0; i < 60; ++i) { L.push_back(i % 6 == 5 ? full(512, i < 31 ? 0 : 1) : swa(256, i < 31 ? 0 : 1)); }
        std::vector<int> of;
        {   // --moe att-shapes=0, the old rule: one shape, the first full layer's, for all 60 layers; the KV probe's record of card 0 is 31 layers of 512-wide heads,
            // 507904 B a cell in f16, and holds one cell count under 1.5 GiB: no curve (the two-card log of 2026-12-24: four lines at 2048 cells, no result)
            std::vector<int> of0;
            const std::vector<att_shape> o = att_shapes(L, &of0, false);
            CHECK(o.size() == 1 && o[0].head_k == 512 && o[0].layer() == 5 && o[0].n_full == 10 && o[0].n_swa == 50 && o[0].on_card[0] == 31 && o[0].on_card[1] == 29);
            CHECK(of0[0] == 0 && of0[5] == 0 && of0[59] == 0);
            const int64_t row = (int64_t) o[0].on_card[0] * (o[0].head_k + o[0].head_v) * o[0].n_head_kv * 2;
            CHECK(row == 507904 && att_probe_cells(ladder, 262144, row, limit, false) == std::vector<int64_t>({ 2048 }));
        }
        const std::vector<att_shape> s = att_shapes(L, &of, per_shape);
        CHECK(s.size() == 2);   // the old rule (the first full layer stands for all) has one
        CHECK(s[0].head_k == 256 && s[0].head_v == 256 && s[0].first == 0 && s[0].first_full == -1 && s[0].layer() == 0 && s[0].n_full == 0 && s[0].n_swa == 50);
        CHECK(s[1].head_k == 512 && s[1].head_v == 512 && s[1].first == 5 && s[1].first_full == 5 && s[1].layer() == 5 && s[1].n_full == 10 && s[1].n_swa == 0);
        CHECK(s[0].on_card.size() == 2 && s[0].on_card[0] == 26 && s[0].on_card[1] == 24);
        CHECK(s[1].on_card.size() == 2 && s[1].on_card[0] == 5 && s[1].on_card[1] == 5);
        CHECK(of.size() == 60 && of[0] == 0 && of[4] == 0 && of[5] == 1 && of[6] == 0 && of[59] == 1);
        // an answer token at 16384 cells, each layer from its own shape's measured cost (RTX 3090: a full layer 174 us at 16384 cells, a window layer 41 us at
        // its 1536): 10 x 174 + 50 x 41 = 3790 us. The full layer's 0.0106 us a cell on the window layers too gave 10 x 174 + 50 x 16.3 = 2556 us.
        const double us_cell[2] = { 41.0 / 1536.0, 174.0 / 16384.0 };
        double us = 0.0;
        for (int i = 0; i < 60; ++i) { us += us_cell[of[i]] * (L[i].swa ? 1536.0 : 16384.0); }
        CHECK(std::fabs(us - 3790.0) < 1e-6);
        // the KV probe's record of a shape: the card's layers of that shape at its own heads (f16: 2 B an element); the full shape up to the context, the window
        // shape up to its window and a pass of 4096 tokens: both have at least two cell counts under the limit
        for (int card = 0; card < 2; ++card) {
            const int64_t row_w = (int64_t) s[0].on_card[card] * (s[0].head_k + s[0].head_v) * s[0].n_head_kv * 2;
            const int64_t row_f = (int64_t) s[1].on_card[card] * (s[1].head_k + s[1].head_v) * s[1].n_head_kv * 2;
            CHECK(row_w == (card == 0 ? 26 : 24) * 8192 && row_f == 5 * 16384);
            const std::vector<int64_t> cw = att_probe_cells(ladder, 1024 + 4096, row_w, limit, true), cf = att_probe_cells(ladder, 262144, row_f, limit, false);
            CHECK(cw == std::vector<int64_t>({ 2048, 5120 }) && cw.back() * row_w <= limit);
            CHECK(cf == std::vector<int64_t>({ 2048, 8192 }) && cf.back() * row_f <= limit);
        }
        // the card's real window record, 425984 B a cell (26 layers of 16 KV heads): the window and a pass are above the limit, the last count is what it holds
        CHECK(att_probe_cells(ladder, 5120, 425984, limit, true) == std::vector<int64_t>({ 2048, 3584 }) && limit / 425984 == 3780);   // the limit holds 3780 cells: 14 whole strides of 256
        CHECK(att_probe_cells(ladder, 128 + 4096, 8192, limit, true) == std::vector<int64_t>({ 2048, 4352 }));   // a window of 128 and a pass: rounded up to whole strides, as the cache does
        for (const int64_t row : { (int64_t) 425984, (int64_t) 393216, (int64_t) 819200, (int64_t) 40960, (int64_t) 8192 }) { for (const int64_t most : { (int64_t) 5120, (int64_t) 4224, (int64_t) 1536, (int64_t) 12288 }) { for (const int64_t c : att_probe_cells(ladder, most, row, limit, true)) { CHECK(c > 0 && c % ATT_CELL_STRIDE == 0 && c * row <= limit); } } }
        CHECK(att_probe_cells(ladder, 1536, 8192, limit, true) == std::vector<int64_t>({ 256, 1536 }));   // below the ladder: a ladder step (4) under the count
    }
    {   // Qwen3.8 27B: 64 layers, every fourth full attention, the other 48 recurrent: one shape, the recurrent layers have none; the same on both rules
        std::vector<att_layer> L;
        for (int i = 0; i < 64; ++i) { L.push_back(i % 4 == 3 ? full(128) : recr()); }
        std::vector<int> of;
        const std::vector<att_shape> s = att_shapes(L, &of, per_shape);
        // a shape that sees the whole context: the ladder up to the context, ending before the first count above the limit, as the probe always did
        CHECK(att_probe_cells(ladder, 262144, 16 * 2048 * 2, limit, false) == std::vector<int64_t>({ 2048, 8192 }));
        CHECK(att_probe_cells(ladder, 40960, 4096, limit, false) == std::vector<int64_t>({ 2048, 8192, 32768 }));
        CHECK(att_probe_cells(ladder, 262144, 4096, limit, false) == ladder);
        CHECK(s.size() == 1 && s[0].layer() == 3 && s[0].n_full == 16 && s[0].n_swa == 0 && s[0].n() == 16 && s[0].on_card.size() == 1 && s[0].on_card[0] == 16);
        CHECK(of[0] == -1 && of[3] == 0 && of[62] == -1 && of[63] == 0);
    }
    {   // 48 full-attention layers: one shape, probed at layer 0 as before
        const std::vector<att_shape> s = att_shapes(std::vector<att_layer>(48, full(128)));
        CHECK(s.size() == 1 && s[0].layer() == 0 && s[0].n_full == 48 && s[0].n_swa == 0 && s[0].n_head == 16 && s[0].n_head_kv == 8 && s[0].head_k == 128);
    }
    {   // only window layers: one shape, probed at its first layer (no full layer to take)
        const std::vector<att_shape> s = att_shapes(std::vector<att_layer>(43, swa(128)));
        CHECK(s.size() == 1 && s[0].first_full == -1 && s[0].layer() == 0 && s[0].n_full == 0 && s[0].n_swa == 43);
    }
    {   // window and full layers with the same heads: one shape, probed at the first full layer (the layer the one-layer probe took and its log line names)
        std::vector<att_layer> L;
        for (int i = 0; i < 34; ++i) { L.push_back(i % 6 == 5 ? full(256) : swa(256)); }
        const std::vector<att_shape> s = att_shapes(L);
        CHECK(s.size() == 1 && s[0].first == 0 && s[0].layer() == 5 && s[0].n_full == 5 && s[0].n_swa == 29);
    }
    {   // no attention layer, no layer: no shape
        CHECK(att_shapes(std::vector<att_layer>(8, recr())).empty());
        CHECK(att_shapes({}).empty());
    }
    printf("test-attshape-fork: OK\n");
    return 0;
}
