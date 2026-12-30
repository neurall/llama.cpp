// the tiles of the upscaler's attention (tools/mtmd/upscale-window-fork.h): each cell is computed once and reads exactly the cells of its own window
#undef NDEBUG
#include "../tools/mtmd/upscale-window-fork.h"

#include <cassert>
#include <cstdio>
#include <set>

int main() {
    for (auto [w, h] : { std::pair<int, int>{ 1, 1 }, { 40, 22 }, { 60, 34 }, { 17, 50 } }) {
        for (const auto & planes : { std::vector<upscale_plane>{ { 22, 40, true }, { 22, 40, true } }, { { 48, 48, false }, { 48, 48, false }, { 24, 24, false } } }) {
            std::set<int> seen;
            bool all = true;
            const auto made = upscale_tiles(w, h, planes);
            for (const auto & t : made.tiles) {
                assert((int) t.cells.size() == t.w * t.h && (t.mask < 0 || made.masks[t.mask].size() == t.cells.size() * t.reads.size()));
                all = all && t.mask < 0;
                for (size_t i = 0; i < t.cells.size(); i++) {
                    const int x = t.cells[i] % w, y = t.cells[i] / w;
                    assert(seen.insert(t.cells[i]).second);
                    std::set<int> got, want;
                    for (size_t k = 0; k < t.reads.size(); k++) { if (t.mask < 0 || made.masks[t.mask][i * t.reads.size() + k] == 0.0f) { assert(got.insert(t.reads[k]).second); } }
                    for (int p = 0; p < (int) planes.size(); p++) {
                        const auto & a = planes[p];
                        int r0 = y - a.rows / 2, r1 = y + a.rows / 2, c0 = x - a.cols / 2, c1 = x + a.cols / 2;
                        if (a.shifts) { // whole windows as long as the picture has the room
                            if (r1 > h) { r0 -= r1 - h; } if (r0 < 0) { r0 = 0; } r1 = r0 + a.rows;
                            if (c1 > w) { c0 -= c1 - w; } if (c0 < 0) { c0 = 0; } c1 = c0 + a.cols;
                        }
                        for (int r = std::max(0, r0); r < std::min(h, r1); r++) { for (int c = std::max(0, c0); c < std::min(w, c1); c++) { want.insert((p * h + r) * w + c); } }
                    }
                    assert(got == want && !got.empty());
                }
            }
            assert((int) seen.size() == w * h);
            if (planes[0].shifts) { assert(all == (w <= 40 && h <= 22)); }
        }
    }
    {   // a frame of 3072 x 2048 has 96 tiles, and the masks do not grow with it
        const std::vector<upscale_plane> planes = { { 48, 48, false }, { 48, 48, false }, { 24, 24, false }, { 24, 24, false } };
        const auto large = upscale_tiles(192, 128, planes), larger = upscale_tiles(384, 256, planes);
        assert(large.tiles.size() == 96 && larger.tiles.size() == 384 && large.masks.size() == larger.masks.size() && large.masks.size() <= 25);
    }
    printf("ok\n");
}
