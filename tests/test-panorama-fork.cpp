// A panorama becomes Gaussians: the views of it, their distances made one, the sky, and what is laid out.
#include "../tools/mtmd/panorama-fork.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>

// a room of 4 x 6 x 3 m around a point that is not its middle: the distance to its wall, and the wall's normal
static float room(const pano_dir & d, pano_dir & normal) {
    static constexpr float walls[3][2] = { { 1.5f, 2.5f }, { 2.0f, 4.0f }, { 1.4f, 1.6f } }; // below and above 0
    float best = 1e9f;
    for (int c = 0; c < 3; c++) {
        if (std::fabs(d[c]) < 1e-9f) { continue; }
        const float t = (d[c] > 0 ? walls[c][1] : walls[c][0]) / std::fabs(d[c]);
        if (t < best) { best = t; normal = { 0, 0, 0 }; normal[c] = d[c] > 0 ? -1.0f : 1.0f; }
    }
    return best;
}

static void test_places() {
    for (double u : { 0.01, 0.3, 0.5, 0.77 }) {
        for (double v : { 0.02, 0.4, 0.9 }) {
            const auto at = pano_place(pano_direction(u, v));
            assert(std::fabs(at[0] - u) < 1e-5 && std::fabs(at[1] - v) < 1e-5);
        }
    }
    assert(pano_direction(0.5, 0.5)[0] < -0.999f && pano_direction(0.5, 0.0)[2] > 0.999f);
    assert(pano_direction(0.75, 0.5)[1] > 0.999f); // right of the middle, as one looks along -x with z up
}

static void test_views() {
    const auto views = pano_views();
    assert(views.size() == 42);
    for (const auto & v : views) {
        assert(std::fabs(pano_dot(v.right, v.ahead)) < 1e-5f && std::fabs(pano_dot(v.down, v.ahead)) < 1e-5f && std::fabs(pano_dot(v.right, v.down)) < 1e-5f);
        if (std::fabs(v.ahead[2]) < 0.999f) { assert(v.down[2] < 0); }
        float x, y;
        assert(v.find(pano_unit(v.direction(0.2f, 0.7f)), x, y) && std::fabs(x - 0.2f) < 1e-5f && std::fabs(y - 0.7f) < 1e-5f);
    }
    int least = 42;
    for (int i = 0; i < 1000; i++) { // each direction is seen by some of them
        const pano_dir d = pano_direction((i * 37 % 1000 + 0.5) / 1000, (i + 0.5) / 1000);
        int n = 0;
        float x, y;
        for (const auto & v : views) { n += v.find(d, x, y) && std::min({ x, y, 1 - x, 1 - y }) > 0.05f; }
        least = std::min(least, n);
    }
    printf("each direction is seen by %d views or more\n", least);
    assert(least >= 3);
    assert(pano_view_side(4096) == 1024 && pano_view_side(2048) == 512 && pano_view_side(3200) == 800);
}

static void test_shift() {
    std::vector<std::array<float, 2>> at;
    std::vector<std::array<float, 3>> xyz;
    for (int i = 0; i < 400; i++) {
        const float u = (i % 20 - 9.5f) / 10, v = (i / 20 - 9.5f) / 10, z = 2 + std::sin(0.3f * i);
        at.push_back({ u, v });
        xyz.push_back({ u * z, v * z, z - 0.7f });
    }
    assert(std::fabs(pano_shift(at, xyz) - 0.7f) < 1e-3f);
    assert(pano_shift({}, {}) == 0.0f);
}

static void test_fuse() {
    const auto views = pano_views();
    std::vector<pano_seen> seen;
    static constexpr int side = 128, w = 512, h = 256;
    for (size_t i = 0; i < views.size(); i++) {
        pano_seen s;
        s.side = side;
        for (int k = 0; k < side * side; k++) {
            pano_dir n;
            const float d = room(pano_unit(views[i].direction((k % side + 0.5f) / side, (k / side + 0.5f) / side)), n);
            s.logs.push_back(std::log(d) + 0.3f * std::sin((float) i)); // each view has a scale of its own
            s.valid.push_back(1);
            s.normals.push_back(n);
        }
        seen.push_back(s);
    }
    pano_agree(seen, views);
    const auto f = pano_fuse(seen, views, w);
    double mean = 0.0, off = 0.0;
    std::vector<double> d(w * h);
    for (int i = 0; i < w * h; i++) {
        pano_dir n;
        d[i] = f.logs[i] - std::log(room(pano_direction((i % w + 0.5) / w, (i / w + 0.5) / h), n));
        assert(f.valid[i]);
        mean += d[i] / (w * h);
    }
    for (double x : d) { off += std::fabs(x - mean) / (w * h); }
    printf("a room of 42 views with their own scales: %d rounds, off by %.4f of the logarithm\n", f.n_rounds, off);
    assert(off < 0.01); // 1 %, the scale of all is free
}

static void test_sky() {
    static constexpr int w = 200, h = 100;
    std::vector<float> sure(w * h, 0.9f);
    for (int i = 0; i < 30 * w; i++) { sure[i] = 0.02f; }         // the sky
    sure[31 * w + 50] = 0.15f;                                    // beside it
    sure[80 * w + 50] = 0.15f;                                    // a single unsure pixel far from it
    sure[80 * w + 90] = 0.05f;                                    // a single sure one
    const auto sky = pano_sky(sure, w, h);
    assert(sky[0] && sky[29 * w + 199] && !sky[30 * w]);
    assert(!sky[80 * w + 50] && sky[80 * w + 90]);

    std::vector<float> in(w * h); // turned and back
    for (int i = 0; i < w * h; i++) { const auto d = pano_direction((i % w + 0.5) / w, (i / w + 0.5) / h); in[i] = d[0] + 2 * d[1] + 3 * d[2]; }
    const auto there = pano_turned(in, w, h, 1, false), back = pano_turned(there, w, h, 1, true);
    for (int i = 0; i < w * h; i++) { assert(std::fabs(back[i] - in[i]) < 0.02f); }
    const auto up = pano_direction(0.5, 0.5 / h);
    assert(std::fabs(there[0] - (up[0] + 2 * up[2] - 3 * up[1])) < 0.1f);
    assert(pano_turned_part(0, h) == 0.0f && pano_turned_part(h - 1, h) == 1.0f && pano_turned_part(h / 2, h) == 0.0f);
}

static void test_splats() {
    static constexpr int w = 256, h = 128;
    pano_fused f { w, h, 0, std::vector<float>(w * h), std::vector<uint8_t>(w * h, 1) };
    std::vector<float> rgb(3 * w * h);
    std::vector<uint8_t> sky(w * h, 0);
    for (int i = 0; i < w * h; i++) {
        f.logs[i] = std::log(2.0f);
        rgb[3 * i] = 1.0f - (float) (i / w) / h; // red above
        rgb[3 * i + 1] = (i % w + 0.5f) / w;     // green to the right
        if (i / w < 30) { sky[i] = 1; f.valid[i] = 0; }
    }
    f.valid[90 * w + 10] = 0; // a hole
    auto scene = pano_scene_of(rgb, f, sky);
    assert(scene.distance[0] == 0.0f && std::fabs(scene.distance[100 * w] - 2.0f) < 1e-4f && scene.distance[90 * w + 10] == 0.0f);
    auto full = scene;
    assert(pano_complete(full));
    assert(std::fabs(full.distance[90 * w + 10] - 2.0f) < 0.05f && full.distance[0] > 3.0f); // the hole is filled, the sky is behind
    auto s = pano_splats(scene, 24000);
    assert(s.n >= 24000 && s.n <= 6 * 64 * 64 + 96 && s.places.size() == 3 * s.n && s.turns.size() == 4 * s.n && s.sizes.size() == 3 * s.n && s.opacity.size() == s.n);
    const float texel = 2 * 1.02041f / 64;
    size_t n_flat = 0;
    for (size_t i = 0; i < s.n; i++) {
        const float * p = &s.places[3 * i], * t = &s.turns[4 * i], r = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        for (int c = 0; c < 3; c++) { assert(std::isfinite(p[c]) && std::isfinite(s.sizes[3 * i + c])); }
        assert(std::fabs(t[0] * t[0] + t[1] * t[1] + t[2] * t[2] + t[3] * t[3] - 1) < 1e-3f);
        if (p[1] / r < 0.5f) { continue; } // looks down: far from the sky
        assert(std::fabs(r - 2.0f) < 0.05f);
        const pano_dir normal = { 2 * (t[1] * t[3] + t[0] * t[2]), 2 * (t[2] * t[3] - t[0] * t[1]), 1 - 2 * (t[1] * t[1] + t[2] * t[2]) };
        n_flat += pano_dot(normal, { p[0] / r, p[1] / r, p[2] / r }) < -0.99f; // the thin side looks at the middle
        assert(std::exp(s.sizes[3 * i]) < 2 * 5.01f * texel);
    }
    assert(n_flat > 3000);
    size_t n_right = 0;
    for (size_t i = 0; i < s.n; i++) { // the middle of the picture is ahead, green grows to the right
        const float * p = &s.places[3 * i], r = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        if (p[2] / r > 0.7f && std::fabs(p[1] / r) < 0.2f) { const float green = s.colours[3 * i + 1] * 0.28209479f + 0.5f; assert((green > 0.5f) == (p[0] > 0) || std::fabs(green - 0.5f) < 0.02f); n_right++; }
    }
    assert(n_right > 100);
    const float y = s.places[1], z = s.places[2];
    pano_upright(s);
    assert(s.places[1] == -y && s.places[2] == -z);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    test_places();
    test_views();
    test_shift();
    test_fuse();
    test_sky();
    test_splats();
    printf("ok\n");
}
