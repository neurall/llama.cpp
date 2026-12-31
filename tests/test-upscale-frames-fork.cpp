// the pictures on both sides of the upscaler (tools/mtmd/upscale-frames-fork.h)
#undef NDEBUG
#include "../tools/mtmd/upscale-frames-fork.h"

#include <cassert>
#include <cstdio>

int main() {
    for (int scale : { 2, 4 }) {
        const int w = 21, h = 13, pw = upscale_padded(w, scale), ph = upscale_padded(h, scale);
        assert(pw * scale % 32 == 0 && pw >= w && (pw - w) * scale < 32);
        std::vector<uint8_t> rgba(w * h * 4), out(rgba.size() * scale * scale);
        for (size_t i = 0; i < rgba.size(); i++) { rgba[i] = (uint8_t) (i % 4 == 3 ? 255 : 40 + 30 * (i % 4)); }
        const auto in = upscale_input(rgba.data(), w, h, scale);
        assert((int) in.size() == pw * ph * 3);
        for (bool cubic : { true, false }) { // the weights of a pixel sum to one, so a flat picture stays flat up to its edges
            for (const auto & r : upscale_reaches(pw, scale, cubic)) {
                float sum = 0;
                for (float v : r.weights) { sum += v; }
                assert(std::fabs(sum - 1.0f) < 1e-5f && r.first >= 0 && r.first + (int) r.weights.size() <= pw);
            }
        }
        std::vector<float> more((size_t) pw * ph * scale * scale * 3, 0.0f);
        upscale_output(in, more, w, h, scale, out.data());
        for (size_t i = 0; i < out.size(); i++) { assert(std::abs((int) out[i] - (int) rgba[i % 4]) <= 1); }

        // what is added to a pixel of one color changes that one only
        const int W = pw * scale, x = 19, y = 18, c = 1;
        more[(size_t) (y / 16 * (W / 16) + x / 16) * 768 + (c * 16 + y % 16) * 16 + x % 16] = 0.5f;
        auto changed = out;
        upscale_output(in, more, w, h, scale, changed.data());
        for (size_t i = 0; i < out.size(); i++) { assert((changed[i] != out[i]) == (i == (size_t) (y * w * scale + x) * 4 + c)); }

        // the squares hold every value once
        std::vector<float> numbers(in.size());
        for (size_t i = 0; i < numbers.size(); i++) { numbers[i] = (float) i; }
        if (scale == 2) {
            auto s = upscale_squares(numbers, pw, ph, scale);
            assert(s[0] == 0.0f && s[1] == 8.0f && s[(size_t) (pw / 8) * (ph / 8)] == 1.0f); // the next cell is 8 pixels on, the next value one pixel
            std::sort(s.begin(), s.end());
            assert(s == numbers);
        }
    }
    std::vector<float> x(8 * 6 * 5);
    for (size_t i = 0; i < x.size(); i++) { x[i] = (float) i; }
    const auto t = upscale_tokens(x, 8, 6, 5, false);
    assert(t[1] == 48.0f && t[5] == 1.0f && t[10] == 8.0f && t[20] == 2.0f); // value, column, row, token
    assert(upscale_tokens(t, 8, 6, 5, true) == x);

    for (int n = 1; n < 80; n++) { // each frame comes, a run starts where the one before ended
        const auto runs = upscale_runs(n);
        assert(runs[0].first == 0 && runs.back().first + runs.back().second == n);
        for (size_t i = 1; i < runs.size(); i++) { assert(runs[i].first == runs[i - 1].first + runs[i - 1].second - 1 && runs[i].second > 1); }
    }
    // tiles of a fixed size: they cover every pixel, share a quarter with the next one, and what they give to a pixel makes 1
    assert(upscale_tile_places(100, 256) == std::vector<int>{ 0 } && upscale_tile_places(256, 256) == std::vector<int>{ 0 });
    assert((upscale_tile_places(257, 256) == std::vector<int>{ 0, 1 }) && (upscale_tile_places(1024, 512) == std::vector<int>{ 0, 384, 512 }) && (upscale_tile_places(896, 512) == std::vector<int>{ 0, 384 }));
    for (int length : { 8, 9, 14, 23, 40 }) {
        const auto places = upscale_tile_places(length, 8);
        const auto shares = upscale_tile_shares(places, 8, 4);
        std::vector<float> sum(length * 4, 0.0f);
        for (size_t i = 0; i < places.size(); i++) {
            for (int x = 0; x < 32; x++) { sum[places[i] * 4 + x] += shares[i][x]; }
        }
        for (float v : sum) { assert(std::fabs(v - 1.0f) < 1e-5f); }
    }
    {   // a picture of 5 x 11 that is grey comes out in one grey, whatever lies behind its edges
        const int width = 5, height = 11, side = 8, scale = 2;
        const std::vector<uint8_t> rgba((size_t) width * height * 4, 102);
        const auto xs = upscale_tile_places(side, side), ys = upscale_tile_places(height, side);
        const auto share_x = upscale_tile_shares(xs, side, scale), share_y = upscale_tile_shares(ys, side, scale);
        std::vector<float> large((size_t) width * height * scale * scale * 3, 0.0f);
        for (size_t y = 0; y < ys.size(); y++) {
            auto tile = upscale_tile_of(rgba.data(), width, height, 0, ys[y], side, scale);
            assert(upscale_tile_add(large, width * scale, height * scale, tile.data(), 0, ys[y] * scale, share_x[0], share_y[y]));
            tile[7] = NAN;
            auto broken = large;
            assert(!upscale_tile_add(broken, width * scale, height * scale, tile.data(), 0, ys[y] * scale, share_x[0], share_y[y]));
        }
        for (float v : large) { assert(std::fabs(v - 0.4f) < 1e-5f); }
    }
    {   // windows: each cell lies in one, its place in there is counted from the corner of the window, and the sizes add up
        using groups = std::vector<std::pair<int, int>>;
        assert((restore_windows_of(80, 45, 1, 58, false).groups == groups{ { 390, 3 }, { 405, 6 } }));
        for (const auto & [w, h, t] : { std::array<int, 3>{ 80, 45, 1 }, { 32, 24, 1 }, { 128, 128, 1 }, { 104, 60, 6 }, { 7, 90, 2 }, { 1, 1, 1 } }) {
            for (bool moved : { false, true }) {
                const auto p = restore_windows_of(w, h, t, 58, moved);
                const int n = w * h * t;
                int at = 0;
                assert((int) p.order.size() == n && (int) p.pos[2].size() == n);
                for (int i = 0; i < n; i++) { assert(p.back[p.order[i]] == i); }
                for (const auto & [size, count] : p.groups) {
                    for (int k = 0; k < count; k++, at += size) {
                        const int first = p.order[at];
                        for (int i = at; i < at + size; i++) {
                            const int cell = p.order[i];
                            assert(p.pos[0][i] - 58 == cell / (w * h) - first / (w * h) && p.pos[1][i] == cell / w % h - first / w % h && p.pos[2][i] == cell % w - first % w);
                        }
                    }
                }
                assert(at == n);
            }
        }
    }
    {   // any size: an even picture stays even, a slope stays a slope, twice as large is what upscale_plain gives
        const int w = 40, h = 24;
        std::vector<float> slope((size_t) w * h * 3);
        for (size_t i = 0; i < slope.size(); i++) { slope[i] = (float) (i % w); }
        for (const auto & [W, H] : { std::pair<int, int>{ 80, 48 }, { 100, 64 }, { 20, 12 }, { 13, 7 }, { 40, 24 } }) {
            for (float v : upscale_to_size(std::vector<float>(slope.size(), 0.3f), w, h, W, H)) { assert(std::fabs(v - 0.3f) < 1e-5f); }
            const auto got = upscale_to_size(slope, w, h, W, H);
            assert(got.size() == (size_t) W * H * 3);
            for (int x = W / 4; x < W - W / 4; x++) { assert(std::fabs(got[(size_t) W * (H / 2) + x] - ((x + 0.5f) * w / W - 0.5f)) < 0.15f); }
        }
        const auto same = upscale_plain(slope, w, h, 2, true), other = upscale_to_size(slope, w, h, 2 * w, 2 * h);
        for (size_t i = 0; i < same.size(); i++) { assert(std::fabs(same[i] - other[i]) < 1e-3f); }
    }
    {   // colours: a drift over the whole picture goes, a fine pattern stays
        const int w = 96, h = 64;
        std::vector<float> like((size_t) w * h * 3, 0.2f), drawn = like;
        for (size_t i = 0; i < drawn.size(); i++) { drawn[i] += 0.1f + (i % 2 ? 0.05f : -0.05f); }
        upscale_recolour(drawn, like, w, h);
        for (size_t i = 0; i < drawn.size(); i++) { const size_t x = i % w; if (x > 0 && x < (size_t) w - 1) { assert(std::fabs(drawn[i] - 0.2f - (i % 2 ? 0.05f : -0.05f)) < 0.01f); } }
    }
    assert(upscale_level(2, 0.5f) == 0.15f && upscale_level(4, 0.5f) == 0.244f && upscale_level(4, 0.0f) == 0.17f && upscale_level(2, 1.0f) == 0.30f);
    printf("ok\n");
}
