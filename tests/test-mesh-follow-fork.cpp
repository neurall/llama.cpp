// an object follows points that a model moves: tools/mtmd/mesh-follow-fork.h
#undef NDEBUG
#include "../tools/mtmd/mesh-follow-fork.h"

#include <cassert>
#include <cstdio>

using namespace mesh_follow;

// a beam of n rings of four corners, from 0 to 2 along the third side, which is up
static voxel_mesh beam(int n) {
    voxel_mesh m;
    for (int i = 0; i < n; i++) { for (int c = 0; c < 4; c++) { m.vertices.push_back({ c == 0 || c == 3 ? -0.1f : 0.1f, c < 2 ? -0.1f : 0.1f, 2.0f * i / (n - 1) }); } }
    for (uint32_t i = 0; i + 1 < (uint32_t) n; i++) {
        for (uint32_t c = 0; c < 4; c++) {
            const uint32_t a = 4 * i + c, b = 4 * i + (c + 1) % 4;
            m.faces.push_back({ a, b, b + 4 });
            m.faces.push_back({ a, b + 4, a + 4 });
        }
    }
    return m;
}
static float off(const vec & a, const vec & b) { return length(a - b); }

int main() {
    // the turn that points made
    for (float angle : { 0.0f, 0.4f, -1.5f, 3.0f }) {
        const mat t = body_motion::turn_about(body_motion::unit({ 1, 2, -1 }), angle);
        mat s = {};
        for (const vec & p : { vec{ 1, 0, 0 }, vec{ 0, 2, 0.3f }, vec{ -0.4f, 0, 1 } }) { const vec q = t * p; for (int r = 0; r < 3; r++) { for (int c = 0; c < 3; c++) { s[3 * r + c] += q[r] * p[c]; } } }
        const mat made = turn_from(s, body_motion::same);
        for (int i = 0; i < 9; i++) { assert(std::fabs(made[i] - t[i]) < 2e-3f); }
    }

    const auto dir = std::filesystem::temp_directory_path();
    const std::string plain = (dir / "test-mesh-follow-plain.glb").string(), boned = (dir / "test-mesh-follow-bones.glb").string(), out = (dir / "test-mesh-follow-out.glb").string();
    const voxel_mesh mesh = beam(41);
    assert(write_glb(plain, mesh, std::vector<float>(6 * mesh.vertices.size(), 0.5f)));
    const glb_file object(plain);

    // few points: each corner keeps its place as long as they do, and who is beside whom goes both ways
    for (size_t n_most : { (size_t) 4096, (size_t) 60 }) {
        const auto r = rough_of(object.mesh, n_most);
        assert(r.points.size() <= n_most && r.corners.size() == object.mesh.vertices.size());
        const auto same = corners_at(r, r.points);
        for (size_t i = 0; i < same.size(); i++) { assert(off(same[i], glb_file::glb_axes(object.mesh.vertices[i])) < 1e-4f); }
        auto moved = r.points;
        for (auto & p : moved) { p = p + vec{ 1, 2, 3 }; }
        const auto there = corners_at(r, moved);
        for (size_t i = 0; i < there.size(); i++) { assert(off(there[i], same[i] + vec{ 1, 2, 3 }) < 1e-4f); }
        const auto s = strangers_of(r);
        const size_t n = r.points.size();
        for (size_t a = 0; a < n; a++) { assert(s[a * n + a]); size_t near_by = 0; for (size_t b = 0; b < n; b++) { assert(s[a * n + b] == s[b * n + a]); near_by += !s[a * n + b]; } assert(near_by >= 2); }
    }
    {   // the farthest ones first
        const std::vector<float> rows = { 0, 1, 10, 9, 5 };
        assert(far_apart(rows, 1, 3) == (std::vector<int32_t>{ 0, 2, 4 }) && far_apart(rows, 1, 9).size() == 5);
    }

    // the upper half bends over at the middle, and all of it goes aside
    const auto r = rough_of(object.mesh);
    std::vector<std::vector<vec>> points;
    for (int f = 0; f < 16; f++) {
        const mat t = body_motion::turn_about({ 1, 0, 0 }, f * 0.05f);
        auto p = r.points;
        for (auto & x : p) { if (x[1] > 1) { x = vec{ 0, 1, 0 } + t * (x - vec{ 0, 1, 0 }); } x = x + vec{ f * 0.1f, 0, 0 }; }
        points.push_back(p);
    }
    assert(write(object, r, points, out));
    {
        const glb_file made(out);
        const auto & part = made.about.at("meshes").at(made.pieces.at(0).mesh).at("primitives").at(0);
        assert(part.at("targets").size() == 16 && made.about.at("animations").at(0).at("channels").at(0).at("target").at("path") == "weights");
        const auto last = made.values_of(part.at("targets").at(15).at("POSITION"), "VEC3");
        const auto want = corners_at(r, points[15]);
        for (size_t i = 0; i < last.n; i++) { vec d; std::memcpy(d.data(), last.at + i * last.step, sizeof(d)); assert(off(glb_file::glb_axes(object.mesh.vertices[i]) + d, want[i]) < 1e-4f); }
        assert(made.values_of(made.about["animations"][0]["samplers"][0]["output"], "SCALAR").n == 16 * 16);
    }
    {   // two bones: the lower one stands, the upper one turns
        std::vector<std::vector<float>> skin(2);
        for (const auto & v : object.mesh.vertices) { skin[0].push_back(v[2] <= 1.0f); skin[1].push_back(v[2] > 1.0f); }
        assert(object.write(boned, { { 0, 0, 0 }, { 0, 0, 1 } }, { -1, 0 }, skin));
        const glb_file figure(boned);
        assert(write(figure, rough_of(figure.mesh), points, out));
        const glb_file made(out);
        const auto s = mesh_move::skeleton_of(made);
        const auto m = mesh_move::moves_of(made, s, 0);
        assert(m.times.size() == 16 && std::fabs(m.times[1] - 1 / fps) < 1e-6f);
        const mat want = body_motion::turn_about({ 1, 0, 0 }, 15 * 0.05f);
        for (int i = 0; i < 9; i++) { assert(std::fabs(m.turns[15][1][i] - want[i]) < 0.03f && std::fabs(m.turns[15][0][i] - body_motion::same[i]) < 0.03f); }
        assert(off(m.hips[15] - m.hips[0], { 1.5f, 0, 0 }) < 0.02f);
    }
    for (const auto & f : { plain, boned, out }) { std::filesystem::remove(f); }
    std::puts("ok");
}
