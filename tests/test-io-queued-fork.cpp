// A state saved between two passes of a running prompt (src/llama-io-queued-fork.h): a tensor's rows at one distance go as one copy, and every byte lands where a copy per
// row put it. Muse Glimmer 30B, 2026-12-26: 78 tensors x 2047 window cells of the pool's record (all layers' rows of a cell side by side) were 159666 copies, 33.5 s of the
// host while both cards stood still. No GPU.
#include "../src/llama-io-queued-fork.h"
#include "ggml.h"
#include <cstdio>

static int bad = 0;
static void check(bool ok, const char * what) { printf("  %-90s %s\n", what, ok ? "OK" : "FAIL"); bad += !ok; }

// n_tensors rows of `row` bytes a cell, one record of all of them a cell; the state asks for the cells in `cells`, tensor after tensor, a header of 12 bytes before each
static void record_case(const char * what, int n_tensors, size_t row, const std::vector<size_t> & cells, size_t n_cells, bool whole, size_t most) {
    const size_t rec = row * n_tensors;
    std::vector<uint8_t> mem((whole ? row : rec) * n_cells * (whole ? n_tensors : 1));
    for (size_t i = 0; i < mem.size(); ++i) { mem[i] = (uint8_t) (i * 2654435761u >> 13); }
    std::vector<ggml_tensor> ts(n_tensors);
    const size_t step = whole ? row : rec;   // whole: each tensor's rows without a gap, one piece a range
    for (int i = 0; i < n_tensors; ++i) { ts[i] = {}; ts[i].data = mem.data() + (whole ? i * row * n_cells : i * row); }

    const size_t need = n_tensors * (12 + row * cells.size());
    std::vector<uint8_t> want, got(need, 0);
    llama_io_write_queued io(got.data(), got.size());
    for (int i = 0; i < n_tensors; ++i) {
        uint8_t head[12]; memset(head, i + 1, sizeof(head));
        io.write(head, sizeof(head)); want.insert(want.end(), head, head + sizeof(head));
        if (whole) { io.write_tensor(&ts[i], cells[0] * step, cells.size() * row); }
        for (size_t c : cells) {
            if (!whole) { io.write_tensor(&ts[i], c * step, row); }
            const uint8_t * p = (const uint8_t *) ts[i].data + c * step;
            want.insert(want.end(), p, p + row);
        }
    }
    size_t rows = 0;
    const size_t n = io.queue([&](const ggml_tensor * t, uint8_t * dst, size_t offset, size_t size, size_t k, size_t from, size_t to) {
        for (size_t i = 0; i < k; ++i) { memcpy(dst + i * to, (const uint8_t *) t->data + offset + i * from, size); }
        rows += k;
    });
    char s[200];
    snprintf(s, sizeof(s), "%s: %zu pieces in %zu copies (at most %zu)", what, io.n_pieces(), n, most);
    check(n <= most && rows == io.n_pieces(), s);
    snprintf(s, sizeof(s), "%s: every byte as with a copy a row, %zu bytes", what, io.n_bytes());
    check(io.n_bytes() == need && got == want, s);
}

int main() {
    std::vector<size_t> window(2047), two, one = { 5 };
    for (size_t i = 0; i < window.size(); ++i) { window[i] = 9473 + i; }
    for (size_t i = 0; i < 300; ++i) { two.push_back(i < 100 ? i : 700 + i); }   // a ring that wrapped: two ranges of cells
    record_case("the pool's record, a window's cells", 78, 512, window, 12000, false, 78);
    record_case("the pool's record, cells in two ranges", 20, 64, two, 1100, false, 40);
    record_case("the pool's record, one cell", 6, 256, one, 9, false, 6);
    record_case("rows without a gap", 8, 128, window, 12000, true, 8);
    bool thrown = false;
    uint8_t small[8];
    llama_io_write_queued io(small, sizeof(small));
    try { io.write(small, 4); ggml_tensor t = {}; io.write_tensor(&t, 0, 5); } catch (const std::exception &) { thrown = true; }
    check(thrown, "a state larger than its place is refused");
    printf("test-io-queued-fork: %s\n", bad ? "FAILED" : "all passed");
    return bad ? 1 : 0;
}
