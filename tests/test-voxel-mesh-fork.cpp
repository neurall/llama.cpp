#include "../tools/mtmd/object-picture-fork.h"
#include "../tools/mtmd/voxel-mesh-fork.h"

#include <map>

#undef NDEBUG
#include <cassert>

// the object of a picture whose background its colour tells
static object_square cut_by_colour(std::vector<unsigned char> rgba, int w, int h) {
    const auto mask = object_mask_by_colour(rgba.data(), w, h);
    for (size_t i = 0; i < mask.size(); i++) { rgba[4 * i + 3] = (unsigned char) (255 * mask[i]); }
    return object_cut(rgba.data(), w, h);
}

// a ball: the voxels that its surface passes, with the edges that it crosses
static void ball(int n, std::vector<voxel> & at, std::vector<float> & made) {
    auto inside = [&](int x, int y, int z) { const float c = n / 2.0f, r = 0.35f * n; return (x - c) * (x - c) + (y - c) * (y - c) + (z - c) * (z - c) < r * r; };
    for (int x = 0; x < n; x++) for (int y = 0; y < n; y++) for (int z = 0; z < n; z++) {
        int sum = 0;
        for (int c = 0; c < 8; c++) { sum += inside(x + (c & 1), y + (c >> 1 & 1), z + (c >> 2)); }
        if (sum == 0 || sum == 8) { continue; }
        at.push_back({ x, y, z });
        // an edge belongs to the voxel at its low side, the four around it are this one and those behind it: the edge lies at the far corner
        const bool corner = inside(x + 1, y + 1, z + 1);
        const float edges[3] = { inside(x, y + 1, z + 1) != corner ? 1.0f : -1.0f, inside(x + 1, y, z + 1) != corner ? 1.0f : -1.0f, inside(x + 1, y + 1, z) != corner ? 1.0f : -1.0f };
        for (float v : { 0.0f, 0.0f, 0.0f, edges[0], edges[1], edges[2], 0.0f }) { made.push_back(v); }
    }
}

// a red box of 20 x 40 at (30, 10), on white, on transparent, and with a hole in the colour of the background
static void picture() {
    for (int how = 0; how < 3; how++) {
        const int w = 100, h = 60;
        std::vector<unsigned char> rgba;
        for (int i = 0; i < w * h; i++) {
            const int x = i % w - 30, y = i / w - 10;
            const bool box = x >= 0 && x < 20 && y >= 0 && y < 40, hole = how == 2 && x > 5 && x < 10 && y > 5 && y < 10;
            for (int v : { box && !hole ? 200 : 250, box && !hole ? 0 : 250, box && !hole ? 0 : 250, box || how != 1 ? 255 : 0 }) { rgba.push_back((unsigned char) v); }
        }
        const auto cut = how == 1 ? object_cut(rgba.data(), w, h) : cut_by_colour(rgba, w, h);
        assert(cut.side == 39);
        auto red = [&](int x, int y) { const float * p = &cut.rgb[3 * ((size_t) y * cut.side + x)]; return p[0] > 0.7f && p[1] < 0.1f; };
        auto black = [&](int x, int y) { const float * p = &cut.rgb[3 * ((size_t) y * cut.side + x)]; return p[0] + p[1] + p[2] == 0.0f; };
        assert(red(19, 20) && red(19, 38) && black(2, 20) && black(36, 20));
        if (how == 2) { assert(!black(17, 8)); } // what the object goes around is a part of it
        const auto p = object_patches(cut, 32);
        assert(p.size() == 4 * 768 && std::fabs(p[256] - (0.0f - 0.456f) / 0.224f) < 1e-3f); // the corner is black, its green lies behind 256 values of red
    }
    {   // the colours of an object before it has its own: red above green, its lower right quarter not there
        const int w = 50, h = 40;
        std::vector<unsigned char> rgba;
        for (int i = 0; i < w * h; i++) {
            const int x = i % w - 10, y = i / w - 5;
            const bool thing = x >= 0 && x < 20 && y >= 0 && y < 30 && (x < 10 || y < 15);
            for (int v : { y < 15 ? 255 : 0, y < 15 ? 0 : 255, 0, thing ? 255 : 0 }) { rgba.push_back((unsigned char) v); }
        }
        const auto front = object_front(rgba.data(), w, h, 8);
        auto is = [&](int x, int y, float r, float g) { const float * p = &front[3 * ((size_t) y * 8 + x)]; return p[0] == r && p[1] == g && p[2] == 0.0f; };
        assert(front.size() == 192 && is(0, 0, 1, 0) && is(7, 3, 1, 0) && is(0, 4, 0, 1) && is(3, 7, 0, 1));
        assert(is(4, 7, 0, 1) && is(7, 7, 0, 1)); // what is not there has the colour beside it
        assert(object_front(std::vector<unsigned char>(16, 0).data(), 2, 2, 8).empty());
        std::vector<unsigned char> rimmed; // red with a green rim, as thin as what a cut leaves of the background: nothing of it is shown
        for (int i = 0; i < 100 * 100; i++) {
            const bool rim = i % 100 == 0 || i % 100 == 99 || i / 100 == 0 || i / 100 == 99;
            for (int v : { rim ? 0 : 255, rim ? 255 : 0, 0, 255 }) { rimmed.push_back((unsigned char) v); }
        }
        const auto clean = object_front(rimmed.data(), 100, 100, 128);
        for (size_t i = 0; i < clean.size(); i += 3) { assert(clean[i] == 1.0f && clean[i + 1] == 0.0f); }
        const auto line = object_front(std::vector<unsigned char>(4, 255).data(), 1, 1, 128);
        assert(line.size() == 128 * 128 * 3 && line[0] == 1.0f);
    }
    {   // a blue background that gets lighter downwards behind a thing that is red with a white half
        const int w = 100, h = 80;
        std::vector<unsigned char> rgba;
        for (int i = 0; i < w * h; i++) {
            const int x = i % w, y = i / w;
            const bool box = x >= 30 && x < 50 && y >= 20 && y < 60;
            const int back[] = { 70 + y, 190 + y / 3, 255 };
            for (int c = 0; c < 3; c++) { rgba.push_back((unsigned char) (box ? (c == 0 || y < 40 ? 230 : 10) : back[c])); }
            rgba.push_back(255);
        }
        const auto cut = cut_by_colour(rgba, w, h);
        assert(cut.side == 39); // the box alone
    }
    const std::vector<unsigned char> empty(4 * 16 * 16, 255);
    assert(cut_by_colour(empty, 16, 16).side == 0);
    const auto same = object_resize(std::vector<float>(30 * 20 * 3, 0.5f), 30, 20, 3, 77, 9);
    assert(same.size() == 77 * 9 * 3);
    for (float v : same) { assert(std::fabs(v - 0.5f) < 1e-5f); }
}

int main() {
    picture();
    {
        const std::vector<voxel> at = { { 5, 5, 5 }, { 6, 5, 5 }, { 5, 5, 4 }, { 1048575, 0, 0 } };
        const auto cells = voxel_neighbours(at);
        auto reads = [&](int x, int y, int z, int i) { return cells[(x + 1) * 9 + (y + 1) * 3 + z + 1 + 27 * i]; };
        for (int i = 0; i < 4; i++) { assert(reads(0, 0, 0, i) == i); }
        assert(reads(1, 0, 0, 0) == 1 && reads(-1, 0, 0, 1) == 0 && reads(0, 0, -1, 0) == 2 && reads(1, 0, 1, 2) == 1);
        assert(reads(0, 1, 0, 0) == 4 && reads(-1, 0, 0, 3) == 4);
    }
    {
        std::vector<float> flags(16, -1.0f);
        flags[1] = flags[6] = flags[8 + 4] = 0.5f;
        const auto s = voxel_halves({ { 1, 2, 3 }, { 0, 0, 0 } }, flags);
        assert((s.at == std::vector<voxel>{ { 3, 4, 6 }, { 2, 5, 7 }, { 0, 0, 1 } }));
        assert((s.from == std::vector<int32_t>{ 1, 6, 12 }));
    }
    {   // slices: each voxel is the own one of one slice, and all that a chain of reach neighbour reads needs is in it
        std::vector<voxel> at;
        for (int x = 0; x < 40; x++) { for (int y = 0; y < 9; y++) { for (int z = 0; z < 9; z++) { if ((x * 7 + y * 5 + z * 3) % 4) { at.push_back({ z, x, y }); } } } }
        const int reach = 3;
        auto spread = [&](const std::vector<voxel> & at, std::vector<double> v) {
            const auto cells = voxel_neighbours(at);
            for (int k = 0; k < reach; k++) {
                v.push_back(0.0);
                std::vector<double> next(at.size());
                for (size_t i = 0; i < at.size(); i++) { for (int c = 0; c < 27; c++) { next[i] += (c + 1) * v[cells[27 * i + c]]; } }
                v = next;
            }
            return v;
        };
        std::vector<double> x(at.size());
        for (size_t i = 0; i < x.size(); i++) { x[i] = (double) (i * 31 % 17); }
        const auto whole = spread(at, x);
        for (int n : { 1, 2, 5, 64 }) {
            const auto slices = voxel_slices(at, n, reach);
            assert(slices.size() == (size_t) std::min(n, 40));
            std::vector<int> seen(at.size());
            for (const auto & s : slices) {
                std::vector<voxel> at_s;
                std::vector<double> x_s;
                for (int32_t r : s.rows) { at_s.push_back(at[r]); x_s.push_back(x[r]); }
                const auto part = spread(at_s, x_s);
                for (size_t i = 0; i < s.n_own; i++) { seen[s.rows[i]]++; assert(part[i] == whole[s.rows[i]]); }
            }
            for (int k : seen) { assert(k == 1); }
        }
    }
    assert((voxel_coarse({ { 511, 0, 8 }, { 7, 7, 7 }, { 0, 0, 0 } }, 512, 64) == std::vector<voxel>{ { 0, 0, 0 }, { 63, 0, 1 } }));
    assert((voxel_coarse({ { 1, 2, 3 } }, 64, 64) == std::vector<voxel>{ { 1, 2, 3 } }));

    std::vector<voxel> at;
    std::vector<float> made;
    ball(24, at, made);
    const auto mesh = voxel_surface(at, made, 24);
    std::map<std::pair<uint32_t, uint32_t>, int> edges;
    double area = 0.0;
    for (const auto & f : mesh.faces) {
        for (int i = 0; i < 3; i++) { edges[std::minmax(f[i], f[(i + 1) % 3])]++; }
        double a[3], b[3];
        for (int c = 0; c < 3; c++) { a[c] = mesh.vertices[f[1]][c] - mesh.vertices[f[0]][c]; b[c] = mesh.vertices[f[2]][c] - mesh.vertices[f[0]][c]; }
        area += 0.5 * std::sqrt(std::pow(a[1] * b[2] - a[2] * b[1], 2) + std::pow(a[2] * b[0] - a[0] * b[2], 2) + std::pow(a[0] * b[1] - a[1] * b[0], 2));
    }
    for (const auto & [e, n] : edges) { assert(n % 2 == 0); } // closed: no side of a triangle lies open
    std::printf("ball: %zu voxels, %zu triangles, area %.3f\n", at.size(), mesh.faces.size(), area);
    assert(area > 1.4 && area < 2.4); // 1.539 for the true ball, more for one of steps

    { // holes: small ones are closed, the large one is an opening
        voxel_mesh torn = mesh;
        std::vector<float> c(6 * torn.vertices.size(), 0.25f);
        const auto opened = [](const voxel_mesh & m) {
            std::map<std::pair<uint32_t, uint32_t>, int> n;
            for (const auto & f : m.faces) { for (int i = 0; i < 3; i++) { n[std::minmax(f[i], f[(i + 1) % 3])]++; } }
            return std::count_if(n.begin(), n.end(), [](const auto & e) { return e.second == 1; });
        };
        assert(mesh_mend(torn, c, 0.2f) == 0);
        torn.faces.erase(std::remove_if(torn.faces.begin(), torn.faces.end(), [&](const auto & f) { return torn.vertices[f[0]][2] > 0.3f; }), torn.faces.end());
        const auto wide = opened(torn);
        const size_t n_all = torn.faces.size();
        torn.faces.erase(torn.faces.begin() + n_all / 2);
        torn.faces.erase(torn.faces.begin() + 10, torn.faces.begin() + 12);
        assert(opened(torn) > wide);
        const size_t n_closed = mesh_mend(torn, c, 0.5f);
        assert((n_closed == 2 || n_closed == 3) && opened(torn) == wide && c.size() == 6 * torn.vertices.size() && std::fabs(c.back() - 0.25f) < 1e-6f);
        // the new triangles look outside, as those around them
        for (size_t i = n_all - 3; i < torn.faces.size(); i++) {
            const auto & f = torn.faces[i];
            const auto & p = torn.vertices[f[0]], & q = torn.vertices[f[1]], & r = torn.vertices[f[2]];
            const float n[3] = { (q[1] - p[1]) * (r[2] - p[2]) - (q[2] - p[2]) * (r[1] - p[1]), (q[2] - p[2]) * (r[0] - p[0]) - (q[0] - p[0]) * (r[2] - p[2]), (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]) };
            const float out = n[0] * p[0] + n[1] * p[1] + n[2] * p[2], old = [&] { const auto & g = torn.faces[0]; const auto & a = torn.vertices[g[0]], & b = torn.vertices[g[1]], & d = torn.vertices[g[2]];
                return a[0] * ((b[1] - a[1]) * (d[2] - a[2]) - (b[2] - a[2]) * (d[1] - a[1])) + a[1] * ((b[2] - a[2]) * (d[0] - a[0]) - (b[0] - a[0]) * (d[2] - a[2])) + a[2] * ((b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0])); }();
            assert(out * old > 0);
        }
    }
    { // a finer ball with fewer triangles: still round, still closed enough to have the same area
        std::vector<voxel> many;
        std::vector<float> m;
        ball(96, many, m);
        auto fine = voxel_surface(many, m, 96);
        std::vector<float> c(6 * fine.vertices.size(), 0.25f);
        const size_t before = fine.faces.size();
        mesh_fewer(fine, c, before);
        assert(fine.faces.size() == before);
        mesh_fewer(fine, c, before / 10);
        assert(fine.faces.size() < before / 8 && fine.faces.size() > before / 14 && c.size() == 6 * fine.vertices.size() && std::fabs(c[7] - 0.25f) < 1e-5f);
        for (const auto & f : fine.faces) {
            for (uint32_t v : f) {
                const auto & p = fine.vertices[v];
                assert(std::fabs(std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) - 0.35f) < 0.03f);
            }
        }
        std::printf("fewer: %zu of %zu triangles\n", fine.faces.size(), before);
    }

    const auto path = (std::filesystem::temp_directory_path() / "test-voxel-mesh-fork.glb").string();
    std::vector<float> looks;
    for (size_t i = 0; i < at.size(); i++) { for (float v : { 1.0f, 0.5f, 0.0f, 0.0f, 0.8f, 1.0f }) { looks.push_back(v); } }
    assert(write_glb(path, mesh, looks) && !write_glb(path + ".no", {}, {}));
    std::ifstream f(path, std::ios::binary);
    uint32_t head[5];
    f.read((char *) head, sizeof(head));
    assert(head[0] == 0x46546C67u && head[2] == std::filesystem::file_size(path) && head[3] % 4 == 0);
    f.close();
    if (!std::getenv("KEEP_GLB")) { std::filesystem::remove(path); }
    std::printf("ok\n");
}
