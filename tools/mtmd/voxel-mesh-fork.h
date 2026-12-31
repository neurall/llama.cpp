#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

// 3D objects as voxels that lie near a surface, and the mesh made of them. A network works on the rows of these voxels; which rows are neighbours is found here.

using voxel = std::array<int32_t, 3>;

// the row of a voxel, -1: there is none
struct voxel_index {
    explicit voxel_index(const std::vector<voxel> & at) : at(at) {
        size_t n = 16;
        while (n < 2 * at.size()) { n *= 2; }
        slots.assign(n, -1);
        for (size_t i = 0; i < at.size(); i++) {
            size_t s = slot(at[i]);
            while (slots[s] >= 0) { s = (s + 1) & (n - 1); }
            slots[s] = (int32_t) i;
        }
    }
    int32_t find(const voxel & v) const {
        for (size_t s = slot(v); slots[s] >= 0; s = (s + 1) & (slots.size() - 1)) {
            if (at[slots[s]] == v) { return slots[s]; }
        }
        return -1;
    }
private:
    const std::vector<voxel> & at;
    std::vector<int32_t> slots;
    size_t slot(const voxel & v) const {
        uint64_t h = ((uint64_t) (uint32_t) v[0] << 42) ^ ((uint64_t) (uint32_t) v[1] << 21) ^ (uint32_t) v[2];
        h *= 0x9E3779B97F4A7C15ull;
        return (h ^ h >> 32) & (slots.size() - 1);
    }
};

// f(from, to) for all of n, on some threads
template <typename F> inline void voxel_threads(size_t n, F && f) {
    const size_t n_threads = std::clamp<size_t>(std::min<size_t>(n / 4096, std::thread::hardware_concurrency()), 1, 16);
    std::vector<std::thread> threads;
    for (size_t i = 1; i < n_threads; i++) { threads.emplace_back([&f, n, i, n_threads] { f(n * i / n_threads, n * (i + 1) / n_threads); }); }
    f(size_t(0), n / n_threads);
    for (auto & t : threads) { t.join(); }
}

// for each voxel the rows at the 27 places of a 3 x 3 x 3 kernel around it (x slowest, as its weights lie); the row behind the last one, which holds zeros, where no voxel is
inline std::vector<int32_t> voxel_neighbours(const std::vector<voxel> & at) {
    const voxel_index index(at);
    const size_t n = at.size();
    std::vector<int32_t> res(27 * n);
    voxel_threads(n, [&](size_t from, size_t to) {
        for (size_t i = from; i < to; i++) {
            for (int k = 0; k < 27; k++) {
                const int32_t j = index.find({ at[i][0] + k / 9 - 1, at[i][1] + k / 3 % 3 - 1, at[i][2] + k % 3 - 1 });
                res[27 * i + k] = j < 0 ? (int32_t) n : j;
            }
        }
    });
    return res;
}

// each voxel becomes those of its 8 halves whose value is above 0: their places, and for each the part of the row before that it takes (8 parts a row)
struct voxel_split {
    std::vector<voxel>   at;
    std::vector<int32_t> from;
};
inline voxel_split voxel_halves(const std::vector<voxel> & at, const std::vector<float> & flags) {
    voxel_split res;
    for (size_t i = 0; i < at.size(); i++) {
        for (int c = 0; c < 8; c++) {
            if (flags[8 * i + c] > 0.0f) {
                res.at.push_back({ 2 * at[i][0] + (c & 1), 2 * at[i][1] + (c >> 1 & 1), 2 * at[i][2] + (c >> 2) });
                res.from.push_back((int32_t) (8 * i + c));
            }
        }
    }
    return res;
}

// the voxels of a grid with n_to places a side that hold these of a grid with n_from, each once, x slowest
inline std::vector<voxel> voxel_coarse(std::vector<voxel> at, int n_from, int n_to) {
    for (auto & v : at) {
        for (auto & c : v) { c = (int32_t) (((int64_t) 2 * c + 1) * n_to / (2 * n_from)); }
    }
    std::sort(at.begin(), at.end());
    at.erase(std::unique(at.begin(), at.end()), at.end());
    return at;
}

struct voxel_mesh {
    std::vector<std::array<float, 3>>    vertices; // one a voxel
    std::vector<std::array<uint32_t, 3>> faces;
};

// made: 7 values a voxel: where its vertex lies in it, whether the surface crosses its edge along x, y and z, and a weight for the diagonal. The four voxels around such an edge make two triangles
inline voxel_mesh voxel_surface(const std::vector<voxel> & at, const std::vector<float> & made, int n_grid) {
    static constexpr int around[3][4][3] = {
        { { 0, 0, 0 }, { 0, 0, 1 }, { 0, 1, 1 }, { 0, 1, 0 } },
        { { 0, 0, 0 }, { 1, 0, 0 }, { 1, 0, 1 }, { 0, 0, 1 } },
        { { 0, 0, 0 }, { 0, 1, 0 }, { 1, 1, 0 }, { 1, 0, 0 } },
    };
    auto softplus = [](float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); };
    const voxel_index index(at);
    voxel_mesh res;
    res.vertices.resize(at.size());
    for (size_t i = 0; i < at.size(); i++) {
        for (int c = 0; c < 3; c++) { res.vertices[i][c] = (at[i][c] + 2.0f / (1.0f + std::exp(-made[7 * i + c])) - 0.5f) / n_grid - 0.5f; }
        for (int axis = 0; axis < 3; axis++) {
            if (!(made[7 * i + 3 + axis] > 0.0f)) { continue; }
            int32_t q[4];
            for (int j = 0; j < 4; j++) { q[j] = index.find({ at[i][0] + around[axis][j][0], at[i][1] + around[axis][j][1], at[i][2] + around[axis][j][2] }); }
            if (*std::min_element(q, q + 4) < 0) { continue; }
            auto weight = [&](int j) { return softplus(made[7 * (size_t) q[j] + 6]); };
            const uint32_t v[4] = { (uint32_t) q[0], (uint32_t) q[1], (uint32_t) q[2], (uint32_t) q[3] };
            if (weight(0) * weight(2) > weight(1) * weight(3)) {
                res.faces.push_back({ v[0], v[1], v[2] });
                res.faces.push_back({ v[0], v[2], v[3] });
            } else {
                res.faces.push_back({ v[0], v[1], v[3] });
                res.faces.push_back({ v[3], v[1], v[2] });
            }
        }
    }
    return res;
}

// A GLB file. looks: 6 values from 0 to 1 a vertex: red, green, blue as on a screen, metal, rough, alpha.
// shortcut: a colour a vertex and one metal and roughness for all; a texture needs the surface laid out flat, do it when smaller files are asked for
inline bool write_glb(const std::string & path, const voxel_mesh & mesh, const std::vector<float> & looks) {
    const size_t n = mesh.vertices.size();
    if (n == 0 || mesh.faces.empty() || looks.size() != 6 * n) { return false; }
    std::vector<uint32_t> row(n, UINT32_MAX); // vertices that no triangle uses stay out
    std::vector<uint32_t> used;
    for (const auto & f : mesh.faces) {
        for (uint32_t v : f) {
            if (row[v] == UINT32_MAX) { row[v] = (uint32_t) used.size(); used.push_back(v); }
        }
    }
    std::string bin;
    bin.reserve(used.size() * 20 + mesh.faces.size() * 12);
    auto put = [&](const void * p, size_t size) { bin.append((const char *) p, size); };
    float least[3], most[3];
    std::fill(least, least + 3, std::numeric_limits<float>::max());
    std::fill(most, most + 3, -std::numeric_limits<float>::max());
    double metal = 0.0, rough = 0.0;
    for (uint32_t v : used) {
        const float p[3] = { mesh.vertices[v][0], mesh.vertices[v][2], -mesh.vertices[v][1] }; // up is y in such a file
        for (int c = 0; c < 3; c++) { least[c] = std::min(least[c], p[c]); most[c] = std::max(most[c], p[c]); }
        put(p, sizeof(p));
        metal += std::clamp(looks[6 * (size_t) v + 3], 0.0f, 1.0f);
        rough += std::clamp(looks[6 * (size_t) v + 4], 0.0f, 1.0f);
    }
    for (uint32_t v : used) {
        uint16_t c[4] = { 0, 0, 0, 65535 };
        for (int i = 0; i < 3; i++) {
            const float s = std::clamp(looks[6 * (size_t) v + i], 0.0f, 1.0f);
            c[i] = (uint16_t) std::lround(65535.0f * (s <= 0.04045f ? s / 12.92f : std::pow((s + 0.055f) / 1.055f, 2.4f))); // colours of vertices are linear in light
        }
        put(c, sizeof(c));
    }
    for (const auto & f : mesh.faces) {
        const uint32_t t[3] = { row[f[0]], row[f[1]], row[f[2]] };
        put(t, sizeof(t));
    }
    char text[2048];
    const size_t m = used.size(), n_index = 3 * mesh.faces.size();
    std::snprintf(text, sizeof(text), "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0}],"
        "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"COLOR_0\":1},\"indices\":2,\"material\":0}]}],"
        "\"materials\":[{\"doubleSided\":true,\"pbrMetallicRoughness\":{\"metallicFactor\":%.4f,\"roughnessFactor\":%.4f}}],"
        "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\",\"min\":[%.7g,%.7g,%.7g],\"max\":[%.7g,%.7g,%.7g]},"
        "{\"bufferView\":1,\"componentType\":5123,\"normalized\":true,\"count\":%zu,\"type\":\"VEC4\"},{\"bufferView\":2,\"componentType\":5125,\"count\":%zu,\"type\":\"SCALAR\"}],"
        "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":%zu,\"target\":34962},{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34963}],\"buffers\":[{\"byteLength\":%zu}]}",
        metal / m, rough / m, m, least[0], least[1], least[2], most[0], most[1], most[2], m, n_index, 12 * m, 12 * m, 8 * m, 20 * m, 4 * n_index, bin.size());
    std::string json = text;
    json.resize((json.size() + 3) / 4 * 4, ' ');
    if (bin.size() + json.size() + 28 > UINT32_MAX) { return false; }
    const uint32_t head[5] = { 0x46546C67u, 2, (uint32_t) (28 + json.size() + bin.size()), (uint32_t) json.size(), 0x4E4F534Au }, second[2] = { (uint32_t) bin.size(), 0x004E4942u };
    std::ofstream f(std::filesystem::u8path(path), std::ios::binary);
    f.write((const char *) head, sizeof(head));
    f.write(json.data(), (std::streamsize) json.size());
    f.write((const char *) second, sizeof(second));
    f.write(bin.data(), (std::streamsize) bin.size());
    f.close();
    return f.good();
}
