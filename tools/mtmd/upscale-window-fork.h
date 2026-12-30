#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <tuple>
#include <vector>

// The upscaler's attention: a cell of the picture reads only the cells of a window around it, in the planes of several frames. The cells are computed
// in tiles; a tile gathers the cells that any of its own reads, and a mask leaves out those that lie outside the window of the single cell.

struct upscale_plane {
    int  rows, cols; // of the window
    bool shifts;     // at the edge of the picture the window keeps its size and moves inside, else it is cut off there
};

struct upscale_tile {
    int x, y, w, h;
    std::vector<int32_t> cells, reads; // reads: cells of all planes behind each other
    std::vector<float>   mask;         // [reads, cells]: 0, or minus infinity
    bool all = true;                   // the mask leaves out nothing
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

inline std::vector<upscale_tile> upscale_tiles(int w, int h, const std::vector<upscale_plane> & planes, int side = 16) {
    std::vector<upscale_tile> res;
    for (int y = 0; y < h; y += side) {
        for (int x = 0; x < w; x += side) {
            upscale_tile t { x, y, std::min(side, w - x), std::min(side, h - y), {}, {}, {}, true };
            struct read { int plane, x, y; };
            std::vector<read> reads;
            for (int p = 0; p < (int) planes.size(); p++) {
                const auto & a = planes[p];
                const upscale_range rows = { upscale_reads(y, h, a.rows, a.shifts).from, upscale_reads(y + t.h - 1, h, a.rows, a.shifts).to };
                const upscale_range cols = { upscale_reads(x, w, a.cols, a.shifts).from, upscale_reads(x + t.w - 1, w, a.cols, a.shifts).to };
                for (int r = rows.from; r < rows.to; r++) {
                    for (int c = cols.from; c < cols.to; c++) {
                        reads.push_back({ p, c, r });
                        t.reads.push_back((p * h + r) * w + c);
                    }
                }
            }
            t.mask.reserve(reads.size() * t.w * t.h);
            for (int qy = y; qy < y + t.h; qy++) {
                for (int qx = x; qx < x + t.w; qx++) {
                    t.cells.push_back(qy * w + qx);
                    for (const auto & k : reads) {
                        const auto & a = planes[k.plane];
                        const auto rows = upscale_reads(qy, h, a.rows, a.shifts), cols = upscale_reads(qx, w, a.cols, a.shifts);
                        const bool in = k.y >= rows.from && k.y < rows.to && k.x >= cols.from && k.x < cols.to;
                        t.mask.push_back(in ? 0.0f : -INFINITY);
                        t.all = t.all && in;
                    }
                }
            }
            res.push_back(std::move(t));
        }
    }
    return res;
}

// the tiles of all frames of a request: they are alike, and making them takes longer than some graphs
struct upscale_windows {
    std::map<std::tuple<int, int, std::vector<int>>, std::vector<upscale_tile>> made;
    const std::vector<upscale_tile> & of(int w, int h, const std::vector<upscale_plane> & planes) {
        std::vector<int> key;
        for (const auto & p : planes) { key.insert(key.end(), { p.rows, p.cols, p.shifts }); }
        const auto [it, is_new] = made.try_emplace({ w, h, key });
        if (is_new) { it->second = upscale_tiles(w, h, planes); }
        return it->second;
    }
};
