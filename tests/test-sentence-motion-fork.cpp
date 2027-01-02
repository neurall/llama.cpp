// What stands behind the network of HY-Motion: smoothing, the wooden figure on the ground, the .glb. Numbers of scipy.signal.savgol_filter where they are given

#undef NDEBUG
#include "../tools/mtmd/sentence-motion-fork.h"

#include <cassert>
#include <cstdio>

namespace sm = sentence_motion;
namespace bm = body_motion;

static bool close_to(float a, float b, float d = 1e-4f) { return std::abs(a - b) < d; }

int main() {
    { // columns of a turn
        const bm::mat t = bm::turn_about({ 0, 0, 1 }, 0.3f);
        const float v[6] = { t[0], t[1], t[3], t[4], t[6], t[7] };
        const bm::mat r = sm::turn_of_columns(v);
        for (int i = 0; i < 9; i++) { assert(close_to(r[i], t[i])); }
    }
    { // a curve of the fifth degree stays as it is, also at its ends; a single peak as scipy makes it
        std::vector<bm::vec> v, peak(21, bm::vec{});
        for (int i = 0; i < 30; i++) { const float x = i / 10.0f; v.push_back({ x * x * x * x * x - x, 1.0f, x * x }); }
        const auto s = sm::along_curves(v);
        for (int i = 0; i < 30; i++) { for (int c = 0; c < 3; c++) { assert(close_to(s[i][c], v[i][c], 1e-2f)); } }
        peak[10][0] = 1.0f;
        assert(close_to(sm::along_curves(peak)[10][0], 143.0f / 429.0f));
        assert(close_to(sm::along_curves(peak)[11][0], 120.0f / 429.0f));
    }
    { // the middle of turns about one axis is a turn about it; what stands still stays
        std::vector<bm::mat> t;
        for (int i = 0; i < 20; i++) { t.push_back(bm::turn_about({ 0, 1, 0 }, 3.0f + 0.05f * i)); } // over half a turn, where the sign of a quaternion jumps
        const auto s = sm::even_turns(t);
        for (int i = 4; i < 16; i++) { for (int k = 0; k < 9; k++) { assert(close_to(s[i][k], t[i][k])); } }
    }
    { // a figure of one pole that falls over
        bm::numbers t;
        t["v_template"]  = { 0, -1, 0, 0.1f, -1, 0, 0, 1, 0 };
        t["faces"]       = { 0, 1, 2 };
        t["skinIndice"]  = std::vector<float>(12, 0);
        t["skinWeights"] = { 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0 };
        t["j_template"]  = std::vector<float>(sm::n_joints * 3, 0);
        t["kintree"]     = std::vector<float>(sm::n_joints, 0);
        t["kintree"][0]  = -1;
        t["j_template"][1] = 0.5f;
        const auto b = sm::figure_of(t);
        std::vector<float> out(20 * sm::n_values, 0), mean(sm::n_values, 0), spread(sm::n_values, 1);
        for (int f = 0; f < 20; f++) {
            float * v = &out[(size_t) f * sm::n_values];
            v[1] = 7;
            for (int j = 0; j < sm::n_moving; j++) { v[3 + j * 6] = v[3 + j * 6 + 3] = 1; }
        }
        auto m = sm::moves_of(out, mean, spread, b);
        assert(m.turns.size() == 20 && close_to(m.at[3][1], 1.5f)); // the hips stand 1.5 above its foot
        spread[1] = 1e-4f; // a value that never changes is its mean
        mean[1] = 3;
        m = sm::moves_of(out, mean, spread, b);
        assert(close_to(m.at[3][1], 1.5f));
        const std::string path = "test-sentence-motion.glb";
        assert(bm::write_glb(path, b, m, std::vector<std::string>(sm::n_joints, "joint")));
        std::ifstream f(path, std::ios::binary);
        uint32_t head[5] = {};
        f.read((char *) head, sizeof(head));
        std::string text(head[3], ' ');
        f.read(text.data(), head[3]);
        f.close();
        std::filesystem::remove(path);
        const auto j = nlohmann::json::parse(text);
        assert(j.at("skins")[0].at("joints").size() == (size_t) sm::n_joints && j.at("scenes")[0].at("nodes")[1] == sm::n_joints);
        bool refused = false;
        t["skinIndice"][5] = 99;
        try { sm::figure_of(t); } catch (const std::exception &) { refused = true; }
        assert(refused);
    }
    { // who sees whom
        const auto h = sm::hidden_of(100, 5);
        const auto at = [&](int q, int k) { return h[(size_t) q * 105 + k]; };
        assert(!at(0, 60) && at(0, 61) && at(99, 38) && !at(99, 39) && !at(0, 104) && at(100, 0) && at(104, 99) && !at(100, 104));
    }
    assert(sm::names().size() == (size_t) sm::n_joints && sm::names()[22] == "L_Index1" && sm::names().back() == "R_Thumb3");
    std::printf("ok\n");
    return 0;
}
