// the turn of int8 convrot matrices (tools/mtmd/convrot-fork.h) against the product with the whole matrix
#undef NDEBUG
#include "../tools/mtmd/convrot-fork.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    static const float H4[4][4] = { { 1, 1, 1, -1 }, { 1, 1, -1, 1 }, { 1, -1, 1, 1 }, { -1, 1, 1, 1 } };
    for (int group : { 4, 16, 256 }) {
        const int n = 2 * group;
        std::vector<int8_t> in(n);
        for (int i = 0; i < n; i++) { in[i] = (int8_t) ((i * 37 + 11) % 255 - 127); }
        std::vector<float> got(n), want(n), back;
        convrot_row(in.data(), 0.25f, n, group, got.data());
        for (int i = 0; i < n; i++) {
            double sum = 0;
            for (int j = 0; j < group; j++) {
                double h = 1;
                for (int a = i % group, b = j, k = group; k > 1; a /= 4, b /= 4, k /= 4) { h *= 0.5 * H4[a % 4][b % 4]; }
                sum += h * 0.25 * in[i / group * group + j];
            }
            want[i] = (float) sum;
        }
        for (int i = 0; i < n; i++) { assert(std::fabs(got[i] - want[i]) < 1e-3f); }
        back = got;
        convrot_turn(back.data(), n, group); // twice is nothing
        for (int i = 0; i < n; i++) { assert(std::fabs(back[i] - 0.25f * in[i]) < 1e-3f); }
    }
    std::vector<float> row(64);
    for (auto [n, group] : { std::pair<int, int>{ 64, 8 }, { 60, 16 }, { 64, 0 } }) { // no power of four, a rest, no group
        bool thrown = false;
        try { convrot_turn(row.data(), n, group); } catch (const std::exception &) { thrown = true; }
        assert(thrown);
    }
    printf("ok\n");
}
