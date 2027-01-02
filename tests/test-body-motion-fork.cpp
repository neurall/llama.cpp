// GEM-X: what stands around its networks, without a model
#include "body-motion-fork.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>

using namespace body_motion;

static bool near_to(const mat & a, const mat & b) { for (int i = 0; i < 9; i++) { if (std::abs(a[i] - b[i]) > 1e-4f) { return false; } } return true; }

int main() {
    // turns: as a matrix, six numbers and a quaternion the same one
    const std::vector<vec> axes = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 }, unit({ 1, -2, 0.5f }) };
    for (const vec & axis : axes) {
        for (float angle : { 0.0f, 0.3f, -1.2f, 2.9f, 3.1415f }) {
            const mat m = turn_about(axis, angle);
            assert(near_to(m * turned_back(m), same));
            assert(near_to(turn_of_six(m.data()), m));
            const auto q = quaternion(m);
            assert(near_to(turn_of(q[0], q[1], q[2], q[3]), m));
            const std::vector<vec> from = { { 1, 0, 0 }, { 0, 2, 0 }, { 0, 0, 3 }, { 1, 1, 1 } };
            std::vector<vec> to;
            for (const auto & v : from) { to.push_back(m * v); }
            assert(near_to(best_turn(to, from), m));
        }
    }
    assert(length(best_turn({ { -1, 0, 0 } }, { { 1, 0, 0 } }) * vec{ 1, 0, 0 } - vec{ -1, 0, 0 }) < 1e-4f); // right round
    for (int i = 0; i < n_points; i++) { assert(other_side(i) >= 0 && other_side(i) < n_points && other_side(other_side(i)) == i); }

    // one cell says: a person, 64 x 128 pixels around the middle of cell (10, 20) of 8 pixels, in a picture read at half its size
    std::vector<float> out((size_t) 6 * (80 * 80 + 40 * 40 + 20 * 20), 0.0f);
    for (int plane : { 0, 5 }) { int at = 0; for (int n : { 80, 40, 20 }) { std::fill_n(out.begin() + at + plane * n * n, n * n, -20.0f); at += 6 * n * n; } }
    const int cell = 20 * 80 + 10;
    out[cell] = out[5 * 6400 + cell] = 10.0f;
    out[6400 + cell] = out[2 * 6400 + cell] = 0.5f;
    out[3 * 6400 + cell] = std::log(8.0f);
    out[4 * 6400 + cell] = std::log(16.0f);
    const auto all = people(out, 0.5f);
    assert(all.size() == 1 && std::abs(all[0].x0 - 104) < 0.1f && std::abs(all[0].x1 - 232) < 0.1f && std::abs(all[0].y0 - 200) < 0.1f && std::abs(all[0].y1 - 456) < 0.1f);
    const std::vector<box> two = { { 0, 0, 100, 100, 0.9f }, { 200, 0, 250, 100, 0.8f } };
    assert(the_person(two, {}) == &two[0] && the_person(two, { 205, 0, 255, 100, 1 }) == &two[1] && !the_person({}, {})); // the largest, then the same one again

    // a point in the middle of a picture is found there again, also where the mirrored one shows the other hand
    std::vector<float> heat((size_t) 2 * n_points * heat_w * heat_h, 0.0f), points;
    for (int j = 0; j < n_points; j++) {
        heat[(size_t) (32 * heat_w + 12) * n_points + j] = 1.0f;
        heat[(size_t) n_points * heat_w * heat_h + (size_t) (32 * heat_w + heat_w - 1 - 12) * n_points + other_side(j)] = 1.0f;
    }
    add_points(heat.data(), { 500, 300, 256 }, points);
    assert(points.size() == (size_t) n_points * 3);
    for (int j = 0; j < n_points; j++) { assert(std::abs(points[j * 3] - 452) < 0.01f && std::abs(points[j * 3 + 1] - 300) < 0.01f && points[j * 3 + 2] == 1.0f); }

    assert(legs_seen(points) == 1.0f);
    points[69 * 3 + 2] = 0.3f; // one ankle is out of the picture
    assert(legs_seen(points) == 0.0f && legs_seen({}) == 0.0f);

    // 24 frames a second become 30, over the same time
    std::vector<square> squares;
    points.clear();
    for (int f = 0; f < 49; f++) { squares.push_back({ (float) f, 0, 1 }); points.insert(points.end(), n_points * 3, (float) f); }
    at_its_rate(24.0f, points, squares);
    assert(squares.size() == 61 && points.size() == squares.size() * n_points * 3 && std::abs(squares[30].x - 24) < 1e-3f && std::abs(points.back() - 48) < 1e-3f);
    const auto s = seen_of(points, squares, 0, 61, 832, 480);
    assert(s.xy.size() == (size_t) 61 * n_read * 2 && s.there.size() == (size_t) 61 * n_read && s.pos.back() == 60);

    float ratio = 0;
    const std::vector<unsigned char> white((size_t) 1280 * 720 * 3, 255);
    const auto in = finder_input(white.data(), 1280, 720, ratio);
    assert(ratio == 0.5f && in.size() == (size_t) 12 * 320 * 320 && in[0] == 255.0f && in.back() == 114.0f); // below the picture stands grey
    std::vector<float> patches;
    add_patches(white.data(), 1280, 720, { 640, 360, 200 }, patches);
    assert(patches.size() == (size_t) 2 * n_patches * 3 * patch * patch && std::abs(patches[0] - (1.0f - 0.485f) / 0.229f) < 1e-4f);
    { // who sinks a little with each frame stands on the floor all the time, a jump stays as high as it is, and who looked into the camera looks at who sees the file
        body b = {};
        moves m;
        for (int j = 0; j < n_points; j++) { b.parents[j] = j - 1; b.usual[j] = same; b.ways[j] = { 0, j ? -0.01f : 0, 0 }; }
        for (int i : { 11, 39, 67, 72 }) { b.parents[i] = i == 11 || i == 39 ? 3 : 0; }
        std::array<mat, n_points> still;
        still.fill(same);
        const auto jump = [](int f) { return f > 20 && f < 40 ? 0.5f * std::sin((f - 20) * 3.14159265f / 20) : 0.0f; };
        for (int f = 0; f < 61; f++) { m.turns.push_back(still); m.at.push_back({ 0.02f * f, jump(f) - 0.01f * f, 0 }); }
        m.contacts.assign((size_t) 61 * n_contacts, -100.0f);
        stand(m, b);
        assert(std::abs(m.at[60][1] - m.at[0][1]) < 1e-3f && std::abs(m.at[30][1] - m.at[0][1] - 0.5f) < 1e-3f);
        assert(m.at[60][0] < m.at[0][0] && near_to(m.turns[0][0], turn_about({ 0, 1, 0 }, 3.14159265f)));
    }
    std::printf("ok\n");
}
