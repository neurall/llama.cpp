// UniRig: what stands around its networks, without a model
#undef NDEBUG
#include "../tools/mtmd/mesh-skin-fork.h"

#include <cassert>
#include <cstdio>

namespace sk = mesh_skin;

// a closed bar from -1 to 1 along x with n pieces, h high and deep
static voxel_mesh bar(int n, float h) {
    voxel_mesh m;
    for (int i = 0; i <= n; i++) { for (int k = 0; k < 4; k++) { m.vertices.push_back({ -1.0f + 2.0f * i / n, k == 1 || k == 2 ? h : -h, k >= 2 ? h : -h }); } }
    const auto quad = [&](int a, int b, int c, int d) { m.faces.push_back({ (uint32_t) a, (uint32_t) b, (uint32_t) c }); m.faces.push_back({ (uint32_t) a, (uint32_t) c, (uint32_t) d }); };
    for (int i = 0; i < n; i++) { for (int k = 0; k < 4; k++) { quad(4 * i + k, 4 * i + (k + 1) % 4, 4 * i + 4 + (k + 1) % 4, 4 * i + 4 + k); } }
    quad(0, 1, 2, 3); quad(4 * n, 4 * n + 3, 4 * n + 2, 4 * n + 1);
    return m;
}

int main() {
    { // curves: each cube once, and the Hilbert curve goes from cube to cube without a jump
        std::vector<voxel> at;
        for (int x = 0; x < 8; x++) { for (int y = 0; y < 8; y++) { for (int z = 0; z < 8; z++) { at.push_back({ x, y, z }); } } }
        for (int curve = 0; curve < 4; curve++) {
            const auto numbers = sk::along(at, curve);
            const auto order = sk::order_of(numbers);
            for (int i = 0; i < 512; i++) {
                assert(numbers[order[0][i]] == (uint64_t) i && order[1][order[0][i]] == i);
                if (i > 0 && curve >= 2) {
                    const auto & a = at[order[0][i - 1]], & b = at[order[0][i]];
                    assert(std::abs(a[0] - b[0]) + std::abs(a[1] - b[1]) + std::abs(a[2] - b[2]) == 1);
                }
            }
        }
        assert(sk::along({ { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 }, { 2, 0, 0 } }, 0) == (std::vector<uint64_t> { 4, 2, 1, 32 }));
        assert(sk::along({ { 1, 0, 0 }, { 0, 1, 0 } }, 1) == (std::vector<uint64_t> { 2, 4 }));
        const auto by_3 = sk::neighbours_of(at, 3);
        assert(by_3 == voxel_neighbours(at));
        const auto by_5 = sk::neighbours_of(at, 5);
        const int i = 3 * 64 + 3 * 8 + 3;
        assert(by_5[i * 125 + 62] == i && by_5[i * 125 + 63] == i + 1 && by_5[i * 125 + 0] == 1 * 64 + 1 * 8 + 1 && by_5[0] == 512);
    }
    const auto m = bar(40, 0.2f);
    { // points: the first ones are corners, all of them lie where their parts say
        const auto p = sk::points_of(m, 1000, 50, 1);
        assert(p.at.size() == 1000 && p.normals.size() == 1000 && p.parts.size() == 1000);
        for (size_t i = 0; i < 1000; i++) {
            float sum = 0.0f;
            sk::place q = { 0, 0, 0 };
            for (int k = 0; k < 3; k++) { sum += p.parts[i][k]; for (int c = 0; c < 3; c++) { q[c] += p.parts[i][k] * m.vertices[p.corners[i][k]][c]; } }
            assert(std::fabs(sum - 1.0f) < 1e-5f && sk::apart(q, p.at[i]) < 1e-5f && (i < 50) == (p.parts[i][0] == 1.0f && p.corners[i][0] == p.corners[i][1]));
            assert(std::fabs(sk::apart(p.normals[i], { 0, 0, 0 }) - 1.0f) < 1e-4f);
        }
    }
    { // the nearest points are the same as by looking at all
        const auto p = sk::points_of(m, 500, 0, 2);
        const sk::finder f(p.at, 0.05f);
        for (const sk::place & q : { sk::place { 0.1f, 0.1f, 0.0f }, sk::place { -0.9f, 0.2f, 0.2f }, sk::place { 7.0f, 7.0f, 7.0f } }) {
            std::vector<std::pair<float, int32_t>> all;
            for (size_t i = 0; i < p.at.size(); i++) { all.push_back({ sk::apart(q, p.at[i]), (int32_t) i }); }
            std::sort(all.begin(), all.end());
            all.resize(7);
            assert(f.nearest(q, 7) == all);
        }
    }
    { // inside: the cubes of the bar and no others
        const auto in = sk::inside_of(m, 20); // cubes of 0.1: 4 of them over the bar's height
        assert(in.size() == 20u * 4 * 4);
        for (const auto & v : in) { assert(v[1] >= 8 && v[1] < 12 && v[2] >= 8 && v[2] < 12); }
    }
    { // a bone at each end and one in the middle: each corner follows the nearest one most
        const std::vector<sk::place> joints = { { 0.0f, 0.0f, 0.0f }, { -0.9f, 0.0f, 0.0f }, { 0.9f, 0.0f, 0.0f } };
        const auto s = sk::by_distance(m, joints, 40);
        for (size_t i = 0; i < m.vertices.size(); i++) {
            const float x = m.vertices[i][0];
            assert(std::fabs(s[0][i] + s[1][i] + s[2][i] - 1.0f) < 1e-4f);
            if (x < -0.6f) { assert(s[1][i] > s[0][i] && s[0][i] > s[2][i]); }
            if (x >  0.6f) { assert(s[2][i] > s[0][i] && s[0][i] > s[1][i]); }
            if (std::fabs(x) < 0.3f) { assert(s[0][i] > s[1][i] && s[0][i] > s[2][i]); }
        }
        // back from points to corners: what was whole stays whole, small parts go, each corner sums to 1
        const auto p = sk::points_of(m, 4000, 0, 3);
        std::vector<float> skin;
        for (const auto & q : p.at) { const int b = q[0] < -0.5f ? 1 : q[0] > 0.5f ? 2 : 0; for (int k = 0; k < 3; k++) { skin.push_back(k == b ? 0.98f : 0.01f); } }
        const auto back = sk::to_corners(m, p.at, skin, { -1, 0, 0 });
        for (size_t i = 0; i < m.vertices.size(); i++) {
            const float x = m.vertices[i][0];
            assert(std::fabs(back[0][i] + back[1][i] + back[2][i] - 1.0f) < 1e-5f);
            if (x < -0.7f) { assert(back[1][i] == 1.0f); }
            if (x >  0.7f) { assert(back[2][i] == 1.0f); }
            if (std::fabs(x) < 0.3f) { assert(back[0][i] == 1.0f); }
        }
    }
    { // a piece that no way leads to follows what is near through the air
        auto two = m;
        const uint32_t n = (uint32_t) two.vertices.size();
        for (const auto & v : bar(2, 0.02f).vertices) { two.vertices.push_back({ 0.9f + v[0] * 0.05f, 0.9f + v[1], v[2] }); }
        for (const auto & f : bar(2, 0.02f).faces) { two.faces.push_back({ f[0] + n, f[1] + n, f[2] + n }); }
        const auto s = sk::by_distance(two, { { -0.9f, 0.0f, 0.0f }, { 0.9f, 0.0f, 0.0f } }, 40);
        for (size_t i = n; i < two.vertices.size(); i++) { assert(s[1][i] > s[0][i] && std::isfinite(s[0][i])); }
    }
    { // hip, shoulder, elbow, hand: a point at the hand goes with the hand, though the network takes the hip beside it. A point at the hip stays with the hip
        std::vector<float> skin = { 0.6f, 0.1f, 0.1f, 0.2f }, close = { 0.02f, 0.02f, 0.06f, 0.9f };
        sk::keep_near(skin.data(), close.data(), { -1, 0, 1, 2 });
        assert(skin[0] < 0.01f && skin[2] + skin[3] > 0.98f);
        skin = { 0.6f, 0.1f, 0.1f, 0.2f }, close = { 0.9f, 0.06f, 0.02f, 0.02f };
        sk::keep_near(skin.data(), close.data(), { -1, 0, 1, 2 });
        assert(skin[0] > 0.98f);
    }
    std::printf("ok\n");
    return 0;
}
