#include "../tools/mtmd/voxel-mesh-fork.h"

#include <map>

#undef NDEBUG
#include <cassert>

// a ball: the voxels that its surface passes, with the edges that it crosses
static void ball(int n, std::vector<voxel> & at, std::vector<float> & made) {
    auto inside = [&](int x, int y, int z) { const float c = n / 2.0f, r = 0.35f * n; return (x - c) * (x - c) + (y - c) * (y - c) + (z - c) * (z - c) < r * r; };
    for (int x = 0; x < n; x++) for (int y = 0; y < n; y++) for (int z = 0; z < n; z++) {
        int sum = 0;
        for (int c = 0; c < 8; c++) { sum += inside(x + (c & 1), y + (c >> 1 & 1), z + (c >> 2)); }
        if (sum == 0 || sum == 8) { continue; }
        at.push_back({ x, y, z });
        // an edge belongs to the voxel at its low side, the four around it are this one and those behind it: the edge lies at the far corner
        const bool far = inside(x + 1, y + 1, z + 1);
        const float edges[3] = { inside(x, y + 1, z + 1) != far ? 1.0f : -1.0f, inside(x + 1, y, z + 1) != far ? 1.0f : -1.0f, inside(x + 1, y + 1, z) != far ? 1.0f : -1.0f };
        for (float v : { 0.0f, 0.0f, 0.0f, edges[0], edges[1], edges[2], 0.0f }) { made.push_back(v); }
    }
}

int main() {
    {
        const std::vector<voxel> at = { { 5, 5, 5 }, { 6, 5, 5 }, { 5, 5, 4 }, { 1048575, 0, 0 } };
        const auto near = voxel_neighbours(at);
        auto reads = [&](int x, int y, int z, int i) { return near[((x + 1) * 9 + (y + 1) * 3 + z + 1) * 4 + i]; };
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
