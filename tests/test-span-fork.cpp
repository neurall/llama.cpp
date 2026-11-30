// Unit tests of the span copy of a batch of tensor parts (ggml/src/ggml-span-fork.h, ggml_backend_tensor_get_n / set_n), from the Inkling 2 Mini prompt save
// of 2026-11-30: 534 cells x 48 layers x (K, V) = 51264 parts of 2048 B in two kv-tail records (8 full-attention layers, 32768 B a row, 1048576 rows; 40
// sliding-window layers, 163840 B a row, 17408 rows), cell c in row size-1-c. Part by part it took 97.0 ms.
// Run with the argument "old" to check the old rule (every part its own copy): the case then fails.
//
// build: c++ -std=c++17 -O2 -Iggml/include -Iggml/src tests/test-span-fork.cpp -o test-span-fork;  run: test-span-fork [old]
#include "../ggml/src/ggml-span-fork.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int n_failed = 0;
static void report(const char * what, bool ok, const std::string & why = "") {
    printf("  %-74s %s%s%s\n", what, ok ? "OK" : "FAILED", why.empty() ? "" : "  ", why.c_str());
    if (!ok) { n_failed++; }
}

// copies a plan makes: one per landing piece of each span, one per part outside the spans
static size_t n_copies(const std::vector<ggml_span_part_fork> & parts, const std::vector<ggml_span_fork> & spans) {
    size_t n = parts.size();
    for (const auto & s : spans) { n += (s.end - s.begin + GGML_SPAN_LANDING_FORK - 1) / GGML_SPAN_LANDING_FORK; n -= s.parts.size(); }
    return n;
}
// the rule's own cost model: a call each, the spans' bytes twice at BW (copy and host memcpy), the other parts' bytes once
static double est_ms(const std::vector<ggml_span_part_fork> & parts, const std::vector<ggml_span_fork> & spans) {
    double bytes = 0;
    for (const auto & p : parts) { bytes += p.size; }
    for (const auto & s : spans) { bytes += s.end - s.begin; }
    return 1e3 * (n_copies(parts, spans) * GGML_SPAN_CALL_S_FORK + bytes / GGML_SPAN_BW_FORK);
}

int main(int argc, char ** argv) {
    const bool   old  = argc > 1 && strcmp(argv[1], "old") == 0;
    const size_t call = old ? 0 : GGML_SPAN_CALL_BYTES_FORK;
    printf("test-span-fork (%s rule, CALL_BYTES %zu)\n", old ? "old: part by part" : "new", call);

    // the Inkling case, in the order the state write emits it: per layer K of every cell, then per layer V of every cell
    const size_t n_cells = 534, n_layer = 48, row_b = 2048;
    const size_t full_row = 8 * 2 * row_b, swa_row = 40 * 2 * row_b, full_size = 1048576, swa_size = 17408;
    std::vector<ggml_span_part_fork> parts;
    for (int kv = 0; kv < 2; kv++) {
        for (size_t il = 0, i_full = 0, i_swa = 0; il < n_layer; il++) {
            const bool full = il % 6 == 5;
            const size_t slot = full ? i_full++ : i_swa++;   // the layer's place in its record's row
            for (size_t c = 0; c < n_cells; c++) {
                const size_t row = (full ? full_size : swa_size) - 1 - c;
                parts.push_back({ (uintptr_t) (full ? 1 : 2), row * (full ? full_row : swa_row) + (2 * slot + kv) * row_b, row_b });
            }
        }
    }
    {
        const auto spans = ggml_span_plan_fork(parts, call, false);
        const size_t n = n_copies(parts, spans);
        const double t_old = parts.size() * GGML_SPAN_CALL_S_FORK * 1e3, t_new = est_ms(parts, spans);
        char why[160];
        snprintf(why, sizeof(why), "%zu parts -> %zu spans, %zu copies, est %.1f ms (part by part %.1f ms)", parts.size(), spans.size(), n, t_new, t_old);
        report("save: 51264 parts in 2 records -> 2 spans, at most 8 copies", spans.size() == 2 && n <= 8 && t_new < t_old, why);
        size_t covered = 0;
        for (const auto & s : spans) { covered += s.parts.size(); }
        report("save: the spans hold every part", covered == parts.size());
        report("save: worth planning (no 2D runs: 51264 runs)", ggml_span_worth_fork(parts.size(), parts.size() * row_b, call));
    }
    {
        const auto spans = ggml_span_plan_fork(parts, call, true);
        bool tiles = spans.size() == 2;
        for (const auto & s : spans) {
            size_t b = 0;
            for (size_t i : s.parts) { b += parts[i].size; }
            tiles = tiles && b == s.end - s.begin;
        }
        report("load: the parts tile 2 spans exactly (nothing else written)", tiles);
    }
    {   // the load with one cell missing in a record: its row's bytes belong to another sequence, so no span crosses it
        std::vector<ggml_span_part_fork> p2;
        for (const auto & p : parts) { if (!(p.key == 1 && p.dev / full_row == full_size - 1 - 100)) { p2.push_back(p); } }
        const auto spans = ggml_span_plan_fork(p2, call, true);
        bool gap_free = true;
        for (const auto & s : spans) { gap_free = gap_free && !(s.key == 1 && s.begin < (full_size - 100) * full_row && s.end > (full_size - 101) * full_row); }
        report("load: a missing cell splits the span (no write over it)", spans.size() == 3 && gap_free);
    }
    // the cases that keep their own copies
    {
        std::vector<ggml_span_part_fork> far;
        for (size_t i = 0; i < 1000; i++) { far.push_back({ 1, i * ((size_t) 1 << 20), row_b }); }
        report("parts 1 MiB apart: no span", ggml_span_plan_fork(far, call, false).empty());
        std::vector<ggml_span_part_fork> big;
        for (size_t i = 0; i < 1000; i++) { big.push_back({ 1, i * 65536, 65536 }); }
        report("parts of 64 KiB, side by side: no span", ggml_span_plan_fork(big, call, false).empty());
        std::vector<ggml_span_part_fork> keys = { { 1, 0, row_b }, { 2, row_b, row_b } };
        report("parts of two allocations: no span", ggml_span_plan_fork(keys, call, false).empty());
        // kv-token-major=1, not reversed: one 2D run per layer and K/V, 96 runs, which the backends copy well already
        report("96 2D runs of 100 MiB: not worth planning", !ggml_span_worth_fork(96, parts.size() * row_b, call));
    }
    printf("%s\n", n_failed ? "FAILED" : "all passed");
    return n_failed ? 1 : 0;
}
