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
    printf("ok\n");
}
