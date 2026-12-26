#pragma once
// fork: a model's matrices and its KV lie whole on their cards for the prompt and in parts on every card for the answer, in the same memory (user 2026-12-25: whole or halves, never both).
//
// A group is n equal tensors, the j-th whole on card j. In parts, card j's memory holds the j-th n-th of every tensor of the group: as many bytes as its whole one. So the cards exchange:
//   cut by rows, or cut by columns where the readers take rows with gaps (a KV): the k-th n-th of card j's tensor changes place with the j-th n-th of card k's. The way back is the same
//   cut by columns, rows without gaps (a matrix): a group's parts go to the memory the group before it has just left, the first group's to a spare as large as the largest tensor
//
// Pure functions: the engine (llama-matrix-split-fork.cpp) and tests/test-matrix-split-fork.cpp run the same steps.
#include <algorithm>
#include <cstddef>
#include <vector>

// t[j]: the caller's number of the tensor on card j; rows of row_b bytes; use: the rows in use (a KV), the others are not moved; stride[j]: from one row of card j's tensor to the next
// (a KV in the pool: a card's row holds the cells of all its layers), none: row_b
struct halves_group { std::vector<int> t; size_t rows = 0, row_b = 0, use = 0; bool columns = false, gaps = false; std::vector<size_t> stride; };
constexpr int HALVES_SPARE = -1;
// where a part lies: in the memory of tensor `area` (HALVES_SPARE: the card's spare), from byte `at`, its rows row_b bytes apart
struct halves_place { int area; size_t at, row_b; };
// n rows of `width` bytes from one card's memory to another's (or its own)
struct halves_copy { size_t from, to; int from_area, to_area; size_t from_at, to_at, width, n, from_row, to_row; };

static inline bool halves_chained(const halves_group & g) { return g.columns && !g.gaps; }
static inline size_t halves_stride(const halves_group & g, size_t j) { return g.stride.empty() ? g.row_b : g.stride[j]; }

// The copies of card j's part of a tensor that is cut inside blocks and lies whole on card `home`: a piece of every block (cut: msplit_part_cut, llama-passplan-fork.h) is one, its rows
// the blocks
template <typename cut_t>
static inline void halves_blocks(const cut_t & cut, size_t home, size_t j, int whole, int part, bool to_parts, std::vector<halves_copy> & out) {
    for (const auto & b : cut.piece) {
        if (to_parts) { out.push_back({ home, j, whole, part, b.off, b.at, b.bytes, cut.count, cut.run, cut.part_run }); }
        else          { out.push_back({ j, home, part, whole, b.at, b.off, b.bytes, cut.count, cut.part_run, cut.run }); }
    }
}

// Any copies, in their order, as steps of at most `most` bytes each: a large one goes in pieces, by rows, and a row longer than a step in pieces of its width.
static inline std::vector<std::vector<halves_copy>> halves_pack(const std::vector<halves_copy> & copies, size_t most) {
    std::vector<std::vector<halves_copy>> out;
    size_t left = 0;   // of the last step
    for (const halves_copy & c : copies) {
        for (size_t x = 0; x < c.width; x += std::min(most, c.width - x)) {
            const size_t w = std::min(most, c.width - x);
            for (size_t r = 0; r < c.n; ) {
                if (left < w) { out.emplace_back(); left = most; }
                const size_t m = std::min(c.n - r, left / w);
                out.back().push_back({ c.from, c.to, c.from_area, c.to_area, c.from_at + x + r * c.from_row, c.to_at + x + r * c.to_row, w, m, c.from_row, c.to_row });
                left -= m * w;
                r += m;
            }
        }
    }
    return out;
}

// the order the functions below take the groups in: the chained ones last, the largest first, so each fits the memory of the one before it
static inline void halves_sort(std::vector<halves_group> & gs) {
    std::stable_sort(gs.begin(), gs.end(), [](const halves_group & a, const halves_group & b) {
        const bool ca = halves_chained(a), cb = halves_chained(b);
        return ca != cb ? cb : ca && a.rows * a.row_b > b.rows * b.row_b;
    });
}

// the bytes of a card's spare
static inline size_t halves_spare(const std::vector<halves_group> & gs) {
    size_t b = 0;
    for (const auto & g : gs) { if (halves_chained(g)) { b = std::max(b, g.rows * g.row_b); } }
    return b;
}

// card j's part of the tensor that lies whole on card k
static inline halves_place halves_part(const std::vector<halves_group> & gs, size_t g, size_t j, size_t k) {
    const halves_group & G = gs[g];
    const size_t n = G.t.size();
    if (!G.columns) { return { G.t[j], k * (G.rows / n) * G.row_b, G.row_b }; }
    if (G.gaps)     { return { G.t[j], k * (G.row_b / n), halves_stride(G, j) }; }
    return { g > 0 && halves_chained(gs[g - 1]) ? gs[g - 1].t[j] : HALVES_SPARE, k * G.rows * (G.row_b / n), G.row_b / n };
}

// The copies from whole to parts, or back. Those of one step are all read before any of them is written; the reads of a step may run beside the writes of the step before.
// most: the bytes on their way in one step.
// shortcut: with more than two cards the pairs of an exchange go one after the other; pairs without a common card could go together
static inline std::vector<std::vector<halves_copy>> halves_steps(const std::vector<halves_group> & gs, size_t most, bool to_parts) {
    std::vector<std::vector<halves_copy>> out;
    for (size_t i = 0; i < gs.size(); ++i) {
        const size_t g = to_parts ? i : gs.size() - 1 - i;   // the way back frees the groups' memory from the last to the first
        const halves_group & G = gs[g];
        const size_t n = G.t.size();
        if (halves_chained(G)) {
            const size_t w = G.row_b / n, step = std::max<size_t>(1, most / (n * G.row_b));
            for (size_t r = 0; r < G.rows; r += step) {
                const size_t m = std::min(step, G.rows - r);
                std::vector<halves_copy> s;
                for (size_t k = 0; k < n; ++k) {
                    for (size_t j = 0; j < n; ++j) {
                        const halves_place p = halves_part(gs, g, j, k);
                        if (to_parts) { s.push_back({ k, j, G.t[k], p.area, r * G.row_b + j * w, p.at + r * w, w, m, G.row_b, w }); }
                        else          { s.push_back({ j, k, p.area, G.t[k], p.at + r * w, r * G.row_b + j * w, w, m, w, G.row_b }); }
                    }
                }
                out.push_back(std::move(s));
            }
            continue;
        }
        const size_t w = G.columns ? G.row_b / n : G.row_b, rows = G.columns ? G.use : G.rows / n, step = std::max<size_t>(1, most / (2 * w));
        for (size_t a = 0; a < n; ++a) {
            for (size_t b = a + 1; b < n; ++b) {
                const size_t in_a = halves_part(gs, g, a, b).at, in_b = halves_part(gs, g, b, a).at;   // card a's part of b's tensor, card b's of a's
                const size_t sa = halves_stride(G, a), sb = halves_stride(G, b);
                for (size_t r = 0; r < rows; r += step) {
                    const size_t m = std::min(step, rows - r);
                    out.push_back({ { a, b, G.t[a], G.t[b], in_a + r * sa, in_b + r * sb, w, m, sa, sb }, { b, a, G.t[b], G.t[a], in_b + r * sb, in_a + r * sa, w, m, sb, sa } });
                }
            }
        }
    }
    return out;
}
