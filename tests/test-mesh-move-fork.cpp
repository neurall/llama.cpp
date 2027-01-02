#include "../tools/mtmd/mesh-move-fork.h"

#undef NDEBUG
#include <cassert>

using namespace mesh_move;

// a figure of a few corners in a file: wide: arms out to the sides or hanging, tall: how large, yaw: where it looks, more: a collar bone and branches that begin where the joint before them is
static std::vector<vec> figure_file(const std::string & path, bool wide, float tall, float yaw, bool more, bool legs = true) {
    const mat r = turn_about({ 0, 1, 0 }, yaw);
    std::vector<vec> at = { { 0, 1, 0 } };
    std::vector<int> parents = { -1 };
    const auto joint = [&](int up, vec v) { at.push_back(v); parents.push_back(up); return (int) at.size() - 1; };
    std::vector<vec> corners;
    std::vector<int> of;
    const auto corner = [&](int j, vec v) { corners.push_back(v); of.push_back(j); };
    for (float x : { 0.1f, -0.1f }) {
        int j = more ? joint(0, { 0, 1, 0 }) : 0;
        j = joint(j, { x, 0.95f, 0 });
        j = joint(j, { x, 0.5f, 0 });
        j = joint(j, { x, legs ? 0.08f : 0.5f, legs ? 0.0f : 0.4f });
        for (float z : { -0.05f, 0.2f }) { for (float y : { 0.0f, 0.05f }) { corner(j, { x, legs || y == 0 ? y : 0.5f, z }); } }
        if (more) { joint(j, { x, 0.01f, 0.12f }); }
    }
    const int chest = joint(joint(0, { 0, 1.2f, 0 }), { 0, 1.45f, 0 }), head = joint(chest, { 0, 1.7f, 0 });
    corner(head, { 0, 1.8f, 0 });
    for (float x : { 1.0f, -1.0f }) {
        int j = more ? joint(chest, { 0.08f * x, 1.5f, 0 }) : chest;
        j = joint(j, { 0.2f * x, 1.5f, 0 });
        j = joint(j, wide ? vec{ 0.5f * x, 1.5f, 0 } : vec{ 0.25f * x, 1.2f, 0 });
        j = joint(j, wide ? vec{ 0.75f * x, 1.5f, 0 } : vec{ 0.27f * x, 0.95f, 0 });
        corner(j, at[j]);
    }
    for (auto & a : at) { a = (r * a) * tall; }
    voxel_mesh mesh;
    for (const auto & c : corners) { const vec v = (r * c) * tall; mesh.vertices.push_back({ v[0], -v[2], v[1] }); }
    for (uint32_t i = 0; i + 2 < corners.size(); i++) { mesh.faces.push_back({ i, i + 1, i + 2 }); }
    const std::string bare = path + ".bare.glb";
    assert(write_glb(bare, mesh, std::vector<float>(6 * corners.size(), 0.5f)));
    std::vector<std::vector<float>> skin(at.size(), std::vector<float>(corners.size()));
    for (size_t v = 0; v < of.size(); v++) { skin[of[v]][v] = 1; }
    std::vector<std::array<float, 3>> joints;
    for (const auto & a : at) { joints.push_back({ a[0], -a[2], a[1] }); }
    assert(glb_file(bare).write(path, joints, parents, skin));
    std::filesystem::remove(bare);
    return at;
}

int main() {
    const std::string a = "test-mesh-move-a.glb", b = "test-mesh-move-b.glb", c = "test-mesh-move-c.glb", d = "test-mesh-move-d.glb";
    figure_file(a, true, 1, 0, false);
    const auto from = skeleton_of(glb_file(a));
    const auto who = figure_of(from);
    assert(who.has_arms && dot(who.ahead, { 0, 0, 1 }) > 0.99f && from.at[who.legs[0].upper][0] > 0 && from.at[who.arms[0].upper][0] > 0 && who.spine.size() == 3);

    // a motion: the left thigh goes to the front, the right arm points up, the whole figure turns a little, goes ahead and jumps
    const int n = 5;
    assert(glb_file(a).write_changed(b, [&](nlohmann::json & about, const glb_file::adder & add) {
        std::vector<float> times;
        std::vector<vec> places;
        std::vector<std::array<float, 4>> leg, arm, hips;
        for (int f = 0; f < n; f++) {
            times.push_back(f / 30.0f);
            places.push_back({ 0, 1 + (f == 2 ? 0.3f : 0.0f), 0.1f * f });
            leg.push_back(body_motion::quaternion(turn_about({ 1, 0, 0 }, -0.2f * f)));
            arm.push_back(body_motion::quaternion(turn_about({ 0, 0, 1 }, -0.35f * f)));
            hips.push_back(body_motion::quaternion(turn_about({ 0, 1, 0 }, 0.1f * f)));
        }
        const size_t t = add(times.data(), n * 4, 5126, "SCALAR", n);
        nlohmann::json samplers = nlohmann::json::array(), channels = samplers;
        const auto move = [&](int j, const char * what, const void * v, size_t size, const char * shape) {
            channels.push_back({ { "sampler", samplers.size() }, { "target", { { "node", from.nodes[j] }, { "path", what } } } });
            samplers.push_back({ { "input", t }, { "output", add(v, size, 5126, shape, n) } });
        };
        move(who.legs[0].upper, "rotation", leg.data(), n * 16, "VEC4");
        move(who.arms[1].upper, "rotation", arm.data(), n * 16, "VEC4");
        move(0, "rotation", hips.data(), n * 16, "VEC4");
        move(0, "translation", places.data(), n * 12, "VEC3");
        about["animations"] = { { { "samplers", samplers }, { "channels", channels } } };
    }));
    const auto moved = moves_of(glb_file(b), from, who.hips);
    assert((int) moved.times.size() == n && std::fabs(moved.hips[2][1] - 1.3f) < 1e-5f);

    for (float yaw : { 0.0f, 1.2f, 3.14159f, -1.5f }) {
        for (bool wide : { true, false }) {
            for (float tall : { 1.0f, 0.4f }) {
                figure_file(c, wide, tall, yaw, true);
                assert(write({ b }, { 0 }, c, d));
                const auto to = skeleton_of(glb_file(d)); // the bones hold it as before
                const auto f = figure_of(to);
                const mat r = turn_about({ 0, 1, 0 }, yaw);
                assert(dot(f.ahead, r * vec{ 0, 0, 1 }) > 0.99f && f.has_arms);
                const auto m = moves_of(glb_file(d), to, f.hips);
                assert(m.times == moved.times);
                float least = 9;
                for (int k = 0; k < n; k++) {
                    std::vector<vec> at;
                    for (size_t j = 0; j < to.at.size(); j++) { at.push_back(to.parents[j] < 0 ? m.hips[k] : at[to.parents[j]] + m.turns[k][to.parents[j]] * (to.at[j] - to.at[to.parents[j]])); }
                    for (size_t v = 0; v < to.corners.size(); v++) { const int j = to.holds[v][0].first; least = std::min(least, (at[j] + m.turns[k][j] * (to.corners[v] - to.at[j]))[1]); }
                    // every limb points where that of the first figure does, seen from where each looks
                    for (const auto & [x, y] : { std::pair<limb, limb> { f.legs[0], who.legs[0] }, { f.legs[1], who.legs[1] }, { f.arms[0], who.arms[0] }, { f.arms[1], who.arms[1] } }) {
                        const vec is = unit(at[x.lower] - at[x.upper]), wants = r * (moved.turns[k][y.upper] * unit(from.at[y.lower] - from.at[y.upper]));
                        assert(dot(is, wants) > 0.9999f && dot(unit(at[x.end] - at[x.lower]), r * (moved.turns[k][y.lower] * unit(from.at[y.end] - from.at[y.lower]))) > 0.9999f);
                    }
                    assert(std::fabs(dot(m.hips[k] - m.hips[0], r * vec{ 0, 0, 1 }) - 0.1f * k * tall) < 1e-3f); // as far as its legs are long
                }
                assert(std::fabs(least) < 2e-3f * tall && std::fabs(m.hips[2][1] - m.hips[1][1] - 0.3f * tall) < 1e-3f);
            }
        }
    }

    { // the bones that a toy robot got: its shins end high above the floor, so that the ankle lies nearer to half of the leg than the knee does
        skeleton s;
        s.parents = { -1, 0, 1, 2, 3, 1, 5, 6, 1, 0, 9, 10, 0, 12, 13 };
        s.at = { { 0.006f, -0.107f, -0.065f }, { 0.006f, 0.029f, -0.065f }, { 0.228f, 0.225f, -0.065f }, { 0.291f, 0.092f, -0.045f }, { 0.326f, 0.025f, 0.060f }, { -0.221f, 0.225f, -0.065f },
            { -0.283f, 0.092f, -0.045f }, { -0.318f, 0.025f, 0.060f }, { 0.006f, 0.287f, -0.065f }, { 0.111f, -0.088f, -0.065f }, { 0.139f, -0.201f, -0.065f }, { 0.139f, -0.377f, -0.065f },
            { -0.103f, -0.088f, -0.065f }, { -0.131f, -0.201f, -0.065f }, { -0.131f, -0.377f, -0.065f } };
        s.corners = { { 0.14f, -0.5f, 0.1f }, { -0.13f, -0.5f, 0.1f }, { 0.0f, 0.5f, 0.0f } };
        const auto f = figure_of(s);
        assert(f.legs[0].upper == 9 && f.legs[0].lower == 10 && f.legs[0].end == 11 && f.legs[1].lower == 13 && f.legs[1].end == 14 && f.has_arms && f.ahead[2] > 0.99f);
    }

    { // a clip of the object itself, read as if it crouched: it stands as it did, and only what changes moves it. One of somebody with the arms up is taken as it is
        figure_file(a, false, 1, 0, false);
        const auto s = skeleton_of(glb_file(a));
        const auto f = figure_of(s);
        const auto bend = [](float t) { return turn_about({ 1, 0, 0 }, t); };
        moves m;
        for (int k = 0; k < 2; k++) {
            m.times.push_back(k / 30.0f);
            m.hips.push_back(s.at[f.hips] + vec{ 0, -0.2f, 0 });
            m.turns.push_back(std::vector<mat>(s.at.size(), body_motion::same));
            for (const auto & l : f.legs) { m.turns[k][l.upper] = bend(-1.0f); m.turns[k][l.lower] = bend(1.0f); }
        }
        m.turns[1][f.arms[0].upper] = m.turns[1][f.arms[0].lower] = bend(-1.5f);
        assert(begins_as(s, m, s));
        const auto own = carried(s, m, s, true), plain = carried(s, m, s);
        for (size_t j = 0; j < s.at.size(); j++) { assert(length(own.turns[0][j] * vec{ 0, 1, 0 } - vec{ 0, 1, 0 }) < 1e-5f); }
        assert(length(own.hips[0] - s.at[f.hips]) < 1e-3f && length(plain.turns[0][f.legs[0].upper] * vec{ 0, 1, 0 } - vec{ 0, 1, 0 }) > 0.5f);
        assert(length(own.turns[1][f.arms[0].upper] * vec{ 0, 1, 0 } - bend(-1.5f) * vec{ 0, 1, 0 }) < 1e-5f);
        { // read as if the whole body tipped over to the front: the soles stay flat and the arm goes on moving. On one foot only, the other leg may be anywhere
            auto tips = m;
            for (int k = 1; k < 40; k++) {
                tips.times.resize(k + 1); tips.hips.resize(k + 1, m.hips[1]); tips.turns.resize(k + 1, m.turns[1]);
                tips.times[k] = k / 30.0f;
                tips.turns[k] = m.turns[1];
                if (k > 20) { tips.turns[k][f.legs[1].end] = bend(-1.2f); }
                for (auto & t : tips.turns[k]) { t = bend(0.6f) * t; }
            }
            const auto still = carried(s, tips, s, true);
            for (int k : { 20, 39 }) {
                assert((still.turns[k][f.legs[0].end] * vec{ 0, 1, 0 })[1] > 0.9999f && (still.turns[k][f.hips] * vec{ 0, 1, 0 })[1] > 0.9999f);
                assert(length(still.turns[k][f.arms[0].upper] * vec{ 0, 1, 0 } - bend(-1.5f) * vec{ 0, 1, 0 }) < 1e-2f);
            }
        }
        const vec arm = s.at[f.arms[1].lower] - s.at[f.arms[1].upper];
        m.turns[0][f.arms[1].upper] = m.turns[0][f.arms[1].lower] = turn_about({ 0, 0, 1 }, arm[0] * arm[1] < 0 ? 1.6f : -1.6f);
        assert(!begins_as(s, m, s));
        m.first = s.at; // the picture shows it as it stands: what was read from it is a guess
        for (auto & p : m.first) { p[2] = 0.95f; }
        assert(begins_as(s, m, s));
        auto knee = m, raised = m;
        knee.first[f.legs[0].lower] = m.first[f.legs[0].upper] + vec{ 0.3f, 0.1f, 0 }; // found beside the leg
        knee.first[f.legs[0].lower][2] = 0.95f;
        assert(!begins_as(s, knee, s));
        knee.first[f.legs[0].lower][2] = 0.5f; // and nobody is sure of it
        assert(begins_as(s, knee, s));
        raised.first[f.arms[1].lower] = m.first[f.arms[1].upper] + vec{ 0, 0.3f, 0 }; // an arm up: somebody else
        raised.first[f.arms[1].lower][2] = 0.95f;
        assert(!begins_as(s, raised, s));
    }

    const auto refused = [&](const std::string & motion, const std::string & figure) { try { write({ motion }, { 0 }, figure, d); return std::string(); } catch (const std::exception & e) { return std::string(e.what()); } };
    figure_file(c, true, 1, 0, false, /*legs=*/ false);
    assert(refused(b, c).find("two legs") != std::string::npos && refused(a, a).find("no motion") != std::string::npos);
    // one after the other
    const auto told = [](const std::string & text) { std::string res; for (const auto & p : parts_of(text)) { res += std::to_string((int) (p.seconds * 10)) + ":" + p.text + "|"; } return res; };
    assert(told("1walk 3stop 1turnheadleft45deg 3wavehandleft") == "10:walk|30:stop|10:turnheadleft45deg|30:wavehandleft|" && told("0.5walk slowly, 2turn the head left 45deg 3 times") == "5:walk slowly|20:turn the head left 45deg 3 times|");
    for (const char * one : { "walk", "walk 3 steps", "walk 2times", "3 people walk", "" }) { assert(told(one) == std::string("0:") + one + "|"); }
    const auto two = joined({ moved, moved, moved }, { 0, 3 / body_motion::fps, 0 }, who.hips, who.ahead);
    assert(two.times.size() == 13 && std::fabs(two.times[12] - 12 / 30.0f) < 1e-6f);
    assert(length(two.hips[5] - two.hips[4]) < 0.05f && dot(two.hips[7] - two.hips[5], moved.turns[4][0] * vec{ 0, 0, 1 }) > 0.19f);       // from there on, where it looks
    for (size_t f = 1; f < two.times.size(); f++) { for (size_t j = 0; j < from.at.size(); j++) { assert(dot(two.turns[f][j] * vec{ 0, 1, 0 }, two.turns[f - 1][j] * vec{ 0, 1, 0 }) > 0.9f); } } // no jump
    assert(write({ b, b }, { 0, 0 }, b, d) && moves_of(glb_file(d), from, who.hips).times.size() == 10);
    { // one motion more, the last one first; the same name again takes its place
        const auto names = [&](const std::string & file) { std::string res; const glb_file f(file); for (const auto & x : f.about.at("animations")) { res += x["name"].get<std::string>() + " "; } return res; };
        assert(write({ b }, { 0 }, a, d, false, "kick") && write({ b }, { 0 }, d, c) && names(d) == "kick " && names(c) == "motion kick ");
        for (const char * name : { "punch with the left", "k" }) { // longer and shorter than the one before
            assert(name_motion(c, name) && names(c).rfind(name, 0) == 0 && moves_of(glb_file(c), from, who.hips).times.size() == moves_of(glb_file(d), from, who.hips).times.size());
        }
        assert(name_motion(c, "motion") && names(c) == "motion kick ");
        assert(write({ b }, { 0 }, c, d, false, "kick") && names(d) == "kick motion " && glb_file(d).told().find(", motions: 'kick' 0.1 s, 'motion' 0.1 s") != std::string::npos && moves_of(glb_file(d), from, who.hips).times.size() == 5);
    }
    for (const auto & f : { a, b, c, d }) { std::filesystem::remove(f); }
    std::printf("ok\n");
    return 0;
}
