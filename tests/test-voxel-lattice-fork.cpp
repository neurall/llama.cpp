#include "../tools/mtmd/voxel-lattice-fork.h"

#undef NDEBUG
#include <cassert>
#include <random>
#include <set>

static int apart(const voxel & a, const voxel & b) { int d = 0; for (int c = 0; c < 3; c++) { d += std::abs(a[c] - b[c]); } return d; }

int main() {
    // the curve: as the reference gives it, and through a full cube each step goes to a voxel beside the last one
    assert(hilbert_place(1, 2, 3) == 36 && hilbert_place(100, 7, 45) == 1843930 && hilbert_place(127, 127, 0) == 1123474 && hilbert_place(64, 0, 5) == 1975509);
    std::vector<voxel> cube;
    for (int i = 0; i < 512; i++) { cube.push_back({ i / 64, i / 8 % 8, i % 8 }); }
    const auto order = hilbert_order(cube, false, 0), other = hilbert_order(cube, true, 0);
    for (size_t i = 1; i < order.size(); i++) { assert(apart(cube[order[i - 1]], cube[order[i]]) == 1); }
    for (size_t i = 0; i < order.size(); i++) { const auto & a = cube[order[i]], & b = cube[other[i]]; assert(a[0] == b[1] && a[1] == b[0] && a[2] == b[2]); }

    // growing: against the slow way, over the border of a word of 64 bits and at the border of the grid
    std::mt19937 draw(1);
    for (int n : { 5, 64, 70, 129 }) {
        std::vector<voxel> at;
        for (int i = 0; i < 40; i++) { at.push_back({ (int) (draw() % n), (int) (draw() % n), (int) (draw() % n) }); }
        at.push_back({ n - 1, n - 1, n - 1 }); at.push_back({ 0, 0, 0 }); at.push_back({ n / 2, 0, std::min(63, n - 1) });
        for (int below : { 0, 1 }) { for (int above : { 0, 1 }) {
            std::set<voxel> want;
            for (const auto & v : at) {
                for (int x = -below; x <= above; x++) { for (int y = -below; y <= above; y++) { for (int z = -below; z <= above; z++) {
                    const voxel o = { v[0] + x, v[1] + y, v[2] + z };
                    if (std::min({ o[0], o[1], o[2] }) >= 0 && std::max({ o[0], o[1], o[2] }) < n) { want.insert(o); }
                } } }
            }
            assert(voxels_grown(at, n, below, above) == std::vector<voxel>(want.begin(), want.end()));
        } }
    }

    // as many voxels as asked, each once: of many those far apart, of few more beside them
    const auto few = voxels_apart(cube, 8, 8, [&]() { return (uint64_t) draw(); });
    assert(few.size() == 8 && std::set<voxel>(few.begin(), few.end()).size() == 8);
    for (const auto & a : few) { for (const auto & b : few) { assert(a == b || apart(a, b) >= 4); } }
    const auto many = voxels_apart({ { 4, 4, 4 } }, 100, 16, [&]() { return (uint64_t) draw(); });
    assert(many.size() == 100 && std::set<voxel>(many.begin(), many.end()).size() == 100 && std::is_sorted(many.begin(), many.end()));
    for (const auto & v : many) { for (int c : v) { assert(c >= 2 && c <= 6); } }
    assert(voxels_apart({}, 5, 8, []() { return uint64_t(0); }).empty() && voxels_apart({ { 0, 0, 0 } }, 9, 2, []() { return uint64_t(0); }).empty());

    // a corner reads 8 voxels, then two shells of 24
    const auto & reach = corner_reach();
    assert(reach.size() == 56 && reach[0][0] * reach[0][0] == 1 && reach[7][1] * reach[7][1] == 1);
    for (int i = 8; i < 56; i++) { const auto & r = reach[i]; assert(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] == (i < 32 ? 11 : 19)); }
    std::vector<int32_t> rows;
    std::vector<int8_t> which;
    const voxel_index index(cube);
    corner_voxels(index, { { 4, 4, 4 }, { 0, 0, 0 }, { 20, 20, 20 } }, 32, rows, which);
    for (int i = 0; i < 32; i++) {
        assert(rows[i] >= 0 && which[i] == i && rows[64 + i] == -1);
        for (int c = 0; c < 3; c++) { assert(2 * cube[rows[i]][c] + 1 - 8 == reach[which[i]][c]); }
    }
    assert(rows[32] == 0 && std::count_if(rows.begin() + 32, rows.begin() + 64, [](int32_t r) { return r >= 0; }) == 7); // itself, three beside it and three behind two others
    return 0;
}
