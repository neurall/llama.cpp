#include "../tools/mtmd/mesh-bones-fork.h"

#undef NDEBUG
#include <cassert>

using w = bone_words;

static bool refused(const std::vector<int> & words) { try { bones_of_words(words); return false; } catch (const std::exception &) { return true; } }

int main(int argc, char ** argv) {
    // a body with two joints in a row and a branch from the first one, four words of skin for each
    std::vector<int> words = { 261, 128, 128, 0, 128, 128, 200, w::branch, 128, 129, 1, 255, 128, 0, w::end_of_bones };
    for (int i = 0; i < 12; i++) { words.push_back(w::skin + i); }
    words.push_back(w::end);
    const auto b = bones_of_words(words);
    assert(b.joints.size() == 3 && b.parents == (std::vector<int>{ -1, 0, 0 }) && b.skin.size() == 3 && b.skin[2][3] == 11);
    assert(std::fabs(b.joints[0][2] - (0.5f / 128 - 1)) < 1e-6f && std::fabs(b.joints[2][0] - (255.5f / 128 - 1)) < 1e-6f);
    auto fewer = words; fewer.erase(fewer.end() - 2);
    assert(refused(fewer) && refused({ 1, 2 }) && refused({ 1, 2, 300 }) && refused({ w::end_of_bones }) && refused({ 1, 2, 3, w::branch, 4, 5, 6, w::end_of_bones }));
    assert(skin_values(0)[0] == -1.0f && skin_values(7 + 8 * 4)[0] == 0.75f && skin_values(7 + 8 * 4)[1] == 0.0f && skin_values(w::n_skin - 1)[4] == 0.75f);

    // UniRig's text ends behind the bones
    const std::vector<int> alone(words.begin(), words.begin() + 15);
    assert(bones_of_words(alone, true).parents == b.parents && bones_of_words(alone, true).skin.empty() && refused(alone));

    // the search ends and keeps to the order of the words, whatever the model says, and finds what the model wants
    for (auto [n, bones_alone] : { std::pair<int, bool> { 1, false }, { 4, false }, { 4, true } }) {
        bone_search s(n, 7);
        if (bones_alone) { s.n_all = w::skin; s.heat = 1.5f; for (auto & t : s.texts) { t.grammar.bones_alone = true; } }
        const int n_all = s.n_all;
        std::vector<float> logits((size_t) n * n_all);
        std::mt19937 draw(3);
        int steps = 0;
        for (; !s.over() && steps < 400; steps++) {
            for (auto & x : logits) { x = (draw() % 1000) * 0.001f; }
            for (int i = 0; i < n; i++) { logits[(size_t) i * n_all + w::end_of_bones] = steps > 20 ? 20.0f : -20.0f; }
            const auto from = s.step(logits.data());
            assert(from.size() == s.texts.size());
            for (const auto & t : s.texts) { assert((int) t.words.size() == steps + 1); }
        }
        assert(steps < 400 && !s.done.empty());
        for (size_t i = 0; i < s.done.size(); i++) { bones_of_words(s.done[i].words, bones_alone); assert(i == 0 || s.done[i - 1].score >= s.done[i].score); }
    }

    // a box: points on it, far from each other
    voxel_mesh box;
    for (int i = 0; i < 8; i++) { box.vertices.push_back({ i & 1 ? 1.0f : -1.0f, i & 2 ? 1.0f : -1.0f, i & 4 ? 3.0f : -1.0f }); }
    box.faces = { { 0, 2, 1 }, { 1, 2, 3 }, { 4, 5, 6 }, { 5, 7, 6 }, { 0, 1, 4 }, { 1, 5, 4 }, { 2, 6, 3 }, { 3, 6, 7 }, { 0, 4, 2 }, { 2, 4, 6 }, { 1, 3, 5 }, { 3, 7, 5 } };
    const auto p = points_on_mesh(box, 20000, 1);
    size_t above = 0;
    for (size_t i = 0; i < p.at.size(); i++) {
        int n_on = 0;
        for (int c = 0; c < 3; c++) {
            const float most = c == 2 ? 3.0f : 1.0f;
            if (std::fabs(p.normals[i][c]) > 0.99f) { n_on++; assert(std::fabs(p.at[i][c] - (p.normals[i][c] > 0 ? most : -1.0f)) < 1e-5f); } // outside is outside
        }
        assert(n_on == 1);
        above += p.normals[i][2] > 0.99f;
    }
    assert(p.at.size() == 20000 && above > 1700 && above < 2300); // 4 of 40
    const auto apart = points_apart(p, 100, 1);
    float least = 9;
    for (size_t i = 0; i < 100; i++) { for (size_t j = 0; j < i; j++) { least = std::min(least, std::hypot(std::hypot(apart.at[i][0] - apart.at[j][0], apart.at[i][1] - apart.at[j][1]), apart.at[i][2] - apart.at[j][2])); } }
    assert(apart.at.size() == 100 && least > 0.35f);
    const auto plain = point_waves({ { 0.5f, 0, 0 } }, { { 0, 0, 1 } }, false), phased = point_waves({ { 0.5f, 0, 0 } }, { { 0, 0, 1 } }, true);
    assert(plain.size() == 54 && plain[0] == 0.5f && std::fabs(plain[4] - std::sin(1.0f)) < 1e-6f && plain[27] == std::cos(0.5f) && plain[53] == 1.0f);
    const double phase = 2 * 3.14159265358979 * (std::pow(8.0, 0.875) + 0.125);
    assert(std::fabs(phased[3] - (std::sin(3.14159265358979 * 0.5) + std::sin(3.14159265358979 * 0.25 + phase))) < 1e-5);

    // a file gets bones and keeps what it had
    const std::string a = "test-mesh-bones-a.glb", c = "test-mesh-bones-b.glb";
    assert(write_glb(a, box, std::vector<float>(6 * 8, 0.5f)));
    const glb_file in(a);
    assert(in.mesh.vertices.size() == 8 && in.mesh.faces.size() == 12);
    float top = -9;
    for (const auto & v : in.mesh.vertices) { top = std::max(top, v[2]); }
    assert(top == 3.0f);
    std::vector<std::vector<float>> skin(3, std::vector<float>(8));
    for (int i = 0; i < 8; i++) { skin[0][i] = 0.25f; skin[1][i] = in.mesh.vertices[i][2] > 0 ? 0.75f : 0.0f; }
    assert(in.write(c, { { 0, 0, 0 }, { 0, 0, 2 }, { 1, 0, 2 } }, { -1, 0, 1 }, skin));
    const glb_file out(c);
    assert(out.mesh.vertices == in.mesh.vertices && out.mesh.faces == in.mesh.faces);
    const auto & node = out.about["nodes"][0];
    const auto & bone = out.about["nodes"][2];
    assert(node["skin"] == 0 && out.about["skins"][0]["joints"].size() == 3 && bone["translation"][1] == 2.0f && bone["children"][0] == 3 && out.about["scenes"][0]["nodes"].size() == 2);
    const auto & has = out.about["meshes"][node["mesh"].get<size_t>()]["primitives"][0]["attributes"];
    assert(has.contains("COLOR_0") && has.contains("JOINTS_0"));
    const auto & view = out.about["bufferViews"][out.about["accessors"][has["WEIGHTS_0"].get<size_t>()]["bufferView"].get<size_t>()];
    float weights[8][4];
    std::memcpy(weights, out.bin.data() + view["byteOffset"].get<size_t>(), sizeof(weights));
    for (int i = 0; i < 8; i++) { assert(weights[i][0] == (in.mesh.vertices[i][2] > 0 ? 0.75f : 1.0f) && std::fabs(weights[i][0] + weights[i][1] + weights[i][2] + weights[i][3] - 1) < 1e-6f); }
    { std::ofstream f(a, std::ios::binary); f << "glTF, or not"; }
    bool no = false;
    try { glb_file bad(a); } catch (const std::exception &) { no = true; }
    assert(no);
    std::filesystem::remove(a);
    std::filesystem::remove(c);
    for (int i = 1; i < argc; i++) { const glb_file f(argv[i]); std::printf("%s: %zu vertices, %zu triangles\n", argv[i], f.mesh.vertices.size(), f.mesh.faces.size()); }
    std::printf("ok\n");
    return 0;
}
