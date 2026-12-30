#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <tuple>
#include <vector>

// The upscaler's attention: a cell of the picture reads only the cells of a window around it, in the planes of several frames. The cells are computed
// in tiles; a tile gathers the cells that any of its own reads, and a mask leaves out those that lie outside the window of the single cell.
// Away from the edges all tiles have the same mask, and it is there once: one for each tile was 1 GB for a frame of 3072 x 2048.

struct upscale_plane {
    int  rows, cols; // of the window
    bool shifts;     // at the edge of the picture the window keeps its size and moves inside, else it is cut off there
};

struct upscale_tile {
    int x, y, w, h;
    std::vector<int32_t> cells, reads; // reads: cells of all planes behind each other
    int mask = -1;                     // which of the masks, -1: every cell reads all
};

struct upscale_tiling {
    std::vector<upscale_tile> tiles;
    std::vector<std::vector<float>> masks; // [reads, cells]: 0, or minus infinity
};

struct upscale_range { int from, to; };

inline upscale_range upscale_reads(int at, int size, int window, bool shifts) {
    if (!shifts) {
        return { std::max(0, at - window / 2), std::min(size, at + window / 2) };
    }
    window = std::min(window, size);
    const int from = std::clamp(at - window / 2, 0, size - window);
    return { from, from + window };
}

inline upscale_tiling upscale_tiles(int w, int h, const std::vector<upscale_plane> & planes, int side = 16) {
    upscale_tiling res;
    std::map<std::vector<int>, int> known; // the windows of a tile's rows and columns, counted from where it begins to read: they make its mask
    for (int y = 0; y < h; y += side) {
        for (int x = 0; x < w; x += side) {
            upscale_tile t { x, y, std::min(side, w - x), std::min(side, h - y), {}, {}, -1 };
            struct part { int rows, cols; std::vector<upscale_range> row, col; }; // of a plane
            std::vector<part> parts;
            std::vector<int> key = { t.w, t.h };
            bool all = true;
            for (int p = 0; p < (int) planes.size(); p++) {
                const auto & a = planes[p];
                const upscale_range rows = { upscale_reads(y, h, a.rows, a.shifts).from, upscale_reads(y + t.h - 1, h, a.rows, a.shifts).to };
                const upscale_range cols = { upscale_reads(x, w, a.cols, a.shifts).from, upscale_reads(x + t.w - 1, w, a.cols, a.shifts).to };
                for (int r = rows.from; r < rows.to; r++) {
                    for (int c = cols.from; c < cols.to; c++) {
                        t.reads.push_back((p * h + r) * w + c);
                    }
                }
                part of { rows.to - rows.from, cols.to - cols.from, {}, {} };
                key.insert(key.end(), { of.rows, of.cols });
                const auto add = [&](std::vector<upscale_range> & to, upscale_range k, int from, int n) {
                    to.push_back({ k.from - from, k.to - from });
                    key.insert(key.end(), { k.from - from, k.to - from });
                    all = all && k.from == from && k.to == from + n;
                };
                for (int i = 0; i < t.h; i++) { add(of.row, upscale_reads(y + i, h, a.rows, a.shifts), rows.from, of.rows); }
                for (int i = 0; i < t.w; i++) { add(of.col, upscale_reads(x + i, w, a.cols, a.shifts), cols.from, of.cols); }
                parts.push_back(std::move(of));
            }
            for (int i = 0; i < t.w * t.h; i++) { t.cells.push_back((y + i / t.w) * w + x + i % t.w); }
            if (!all) {
                const auto [it, is_new] = known.try_emplace(key, (int) res.masks.size());
                t.mask = it->second;
                if (is_new) {
                    std::vector<float> mask(t.reads.size() * t.cells.size(), -INFINITY);
                    float * to = mask.data();
                    for (int i = 0; i < t.w * t.h; i++) {
                        for (const auto & of : parts) {
                            const auto rows = of.row[i / t.w], cols = of.col[i % t.w];
                            for (int r = rows.from; r < rows.to; r++) { std::fill(to + r * of.cols + cols.from, to + r * of.cols + cols.to, 0.0f); }
                            to += (size_t) of.rows * of.cols;
                        }
                    }
                    res.masks.push_back(std::move(mask));
                }
            }
            res.tiles.push_back(std::move(t));
        }
    }
    return res;
}

// the tiles of all frames of a request: they are alike, and making them takes longer than some graphs
struct upscale_windows {
    std::map<std::tuple<int, int, std::vector<int>>, upscale_tiling> made;
    const upscale_tiling & of(int w, int h, const std::vector<upscale_plane> & planes) {
        std::vector<int> key;
        for (const auto & p : planes) { key.insert(key.end(), { p.rows, p.cols, p.shifts }); }
        const auto [it, is_new] = made.try_emplace({ w, h, key });
        if (is_new) { it->second = upscale_tiles(w, h, planes); }
        return it->second;
    }
};
