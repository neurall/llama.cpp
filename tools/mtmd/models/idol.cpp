#include "../mtmd-gen-image.h"
#include "../../../common/splat-file-fork.h"

#include <chrono>
#include <cmath>
#include <numeric>
#include <random>

// Idol: a picture of a thing to Gaussians. Two encoders read the picture (DINOv3 and the one of FLUX.2's pictures), a network makes a latent of 8192 rows of it, a first decoder places points
// where the thing is, by halving a cube again and again, and a second one makes 32 Gaussians at each of them. Ported from the code of its publisher.

using idol = mtmd_graph_idol;

static constexpr int   IDOL_HEAD = 64;
static constexpr float IDOL_EPS = 1e-6f, IDOL_EPS_LAST = 1e-5f; // of the norms, of those with weights in front of the turns and behind the last layer

// sine and cosine of each coordinate at all speeds, one direction behind the other, zeros behind them: [n_width, places]
static std::vector<float> idol_waves(const std::vector<float> & places, const std::vector<float> & speeds, float turn) {
    const size_t n = places.size() / 3, m = speeds.size();
    std::vector<float> res(n * idol::n_width, 0.0f);
    for (size_t i = 0; i < 3 * n; i++) {
        float * to = &res[i / 3 * idol::n_width + i % 3 * 2 * m];
        for (size_t j = 0; j < m; j++) {
            const float angle = places[i] * speeds[j] * turn;
            to[j]     = std::sin(angle);
            to[m + j] = std::cos(angle);
        }
    }
    return res;
}

std::vector<float> mtmd_graph_idol::row_waves(const std::vector<float> & places) {
    std::vector<float> speeds;
    static constexpr int n = n_width / 6, n_whole = 16;
    for (int i = 0; i < n; i++) { speeds.push_back(i < n_whole ? std::ldexp(1.0f, i) : std::pow(2.0f, (float) (i - n_whole) / (n - n_whole) * n_whole)); }
    return idol_waves(places, speeds, 2.0f * (float) M_PI);
}

std::vector<float> mtmd_graph_idol::point_waves(const std::vector<float> & points) {
    std::vector<float> speeds;
    static constexpr int n = n_width / 6;
    for (int i = 0; i < n; i++) { speeds.push_back(std::pow(2.0f, 10.0f * i / (n - 1))); }
    return idol_waves(points, speeds, (float) M_PI);
}

std::vector<float> mtmd_graph_idol::level_waves(int side) {
    static constexpr int n = 128;
    std::vector<float> res(2 * n);
    for (int i = 0; i < n; i++) {
        const float angle = side * std::exp(-std::log(1024.0f) * i / n) * 2.0f * (float) M_PI;
        res[i]     = std::cos(angle);
        res[n + i] = std::sin(angle);
    }
    return res;
}

std::vector<int> mtmd_graph_idol::shares(const float * scores, int n, float at) {
    double top = scores[0], sum = 0.0, up_to = 0.0;
    for (int i = 1; i < 8; i++) { top = std::max<double>(top, scores[i]); }
    double part[8];
    for (int i = 0; i < 8; i++) { part[i] = std::exp(scores[i] - top); sum += part[i]; }
    std::vector<int> res(8, 0);
    int k = 0;
    for (int i = 0; i < n; i++) { // evenly spread marks, all moved by the same share of a step
        while (k < 7 && (i + (double) at) / n >= (up_to + part[k]) / sum) { up_to += part[k++]; }
        res[k]++;
    }
    return res;
}

splats_fork mtmd_graph_idol::splats_of(const std::vector<float> & points, const std::vector<float> & made) {
    splats_fork res;
    res.n = points.size() / 3 * n_each;
    auto soft = [](float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }; // softplus
    static const float size_at = std::log(std::expm1(0.004f)), opacity_at = std::log(0.1f / 0.9f);
    for (size_t i = 0; i < res.n; i++) {
        const float * all = &made[i / n_each * n_each * n_values_each], * point = &points[i / n_each * 3];
        const size_t k = i % n_each;
        const float * place = all + 3 * k, * colour = all + n_each * 3 + 3 * k, * size = all + n_each * 6 + 3 * k, * turn = all + n_each * 9 + 4 * k;
        const float reach = 0.75f * soft(all[n_each * 14 + k]);
        float p[3];
        for (int c = 0; c < 3; c++) { p[c] = point[c] + std::tanh(place[c]) * reach - 0.5f; }
        for (float v : { p[1], p[2], p[0] }) { res.places.push_back(v); } // up is y in a .spz and the front looks along z, here they are z and x
        for (int c = 0; c < 3; c++) { res.colours.push_back(colour[c]); }
        for (int c = 0; c < 3; c++) { const float s = soft(size[c] + size_at); res.sizes.push_back(0.5f * std::log(s * s + 0.0009f * 0.0009f)); }
        res.opacity.push_back(all[n_each * 13 + k] + opacity_at);
        const float w = 0.1f * turn[0] + 1.0f, x = 0.1f * turn[1], y = 0.1f * turn[2], z = 0.1f * turn[3], len = std::max(1e-12f, std::sqrt(w * w + x * x + y * y + z * z));
        for (float v : { w + x + y + z, x - w - z + y, y - w + z - x, z - w - y + x }) { res.turns.push_back(0.5f * v / len); } // the same change of the axes
    }
    return res;
}

ggml_tensor * mtmd_graph_idol::matrix(const std::string & name, ggml_tensor * x) const { return ggml_mul_mat(ctx0, weight(name + ".weight"), x); }

// the i-th of the heads' parts in the rows y, the values of a head in the order 0, 2, 4 .. 1, 3, 5 ..: two that turn together stand half a head apart
ggml_tensor * mtmd_graph_idol::head_pairs(ggml_tensor * y, int i) const {
    const int64_t n_heads = n_width / IDOL_HEAD;
    ggml_tensor * t = ggml_view_4d(ctx0, y, 2, IDOL_HEAD / 2, n_heads, y->ne[1], 2 * y->nb[0], IDOL_HEAD * y->nb[0], y->nb[1], (size_t) i * n_width * y->nb[0]);
    return ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, t, 1, 0, 2, 3)), IDOL_HEAD, n_heads, y->ne[1]);
}

ggml_tensor * mtmd_graph_idol::heads(ggml_tensor * y, int i) const {
    return ggml_view_3d(ctx0, y, IDOL_HEAD, n_width / IDOL_HEAD, y->ne[1], IDOL_HEAD * y->nb[0], y->nb[1], (size_t) i * n_width * y->nb[0]);
}

ggml_tensor * mtmd_graph_idol::of_one(const std::string & name, ggml_tensor * y, bool pairs) const {
    ggml_tensor * scale = weight(name + ".gamma");
    if (pairs) { scale = head_pairs(ggml_reshape_2d(ctx0, scale, n_width, 1), 0); }
    return ggml_mul(ctx0, ggml_rms_norm(ctx0, y, 1e-12f), scale);
}

ggml_tensor * mtmd_graph_idol::mlp(const std::string & name, ggml_tensor * x) const {
    return linear(name + ".2", ggml_gelu(ctx0, linear(name + ".0", x)));
}

// a row says itself how far each of its heads turns, in three directions
ggml_tensor * mtmd_graph_idol::layer(const std::string & turns, const std::string & name, ggml_tensor * x, ggml_tensor * mod) const {
    const int64_t n = x->ne[1], n_heads = n_width / IDOL_HEAD, h_half = IDOL_HEAD / 2;
    ggml_tensor * h = normed(turns + "norm", x, IDOL_EPS_LAST);
    h = matrix(turns + "final_map", ggml_mul(ctx0, ggml_silu(ctx0, matrix(turns + "gate_map", h)), matrix(turns + "content_map", h)));
    h = ggml_mul_mat(ctx0, weight(turns + "speeds"), ggml_reshape_2d(ctx0, h, 3, n_heads * n));
    h = ggml_reshape_3d(ctx0, h, h_half, n_heads, n);
    ggml_tensor * cos = ggml_cos(ctx0, h), * sin = ggml_sin(ctx0, h);
    auto turned = [&](ggml_tensor * y) {
        auto half = [&](int i) { return ggml_view_3d(ctx0, y, h_half, n_heads, n, y->nb[1], y->nb[2], i * h_half * y->nb[0]); };
        ggml_tensor * a = half(0), * b = half(1);
        return ggml_concat(ctx0, ggml_sub(ctx0, ggml_mul(ctx0, a, cos), ggml_mul(ctx0, b, sin)), ggml_add(ctx0, ggml_mul(ctx0, a, sin), ggml_mul(ctx0, b, cos)), 0);
    };
    ggml_tensor * m = mod ? ggml_add(ctx0, mod, weight(name + "shift_table")) : nullptr; // shift, scale and gate of the attention, then of the MLP
    auto part  = [&](int i) { return ggml_view_1d(ctx0, m, n_width, (size_t) i * n_width * m->nb[0]); };
    auto moved = [&](const char * norm, ggml_tensor * y, int i) { return m ? ggml_add(ctx0, ggml_mul(ctx0, normed("", y, IDOL_EPS), ggml_scale_bias(ctx0, part(i + 1), 1.0f, 1.0f)), part(i)) : normed(name + norm, y, IDOL_EPS); };
    auto added = [&](ggml_tensor * x, ggml_tensor * y, int i) { return ggml_add(ctx0, x, m ? ggml_mul(ctx0, y, part(i)) : y); };
    h = linear(name + "attn.qkv", moved("norm1", x, 0));
    h = attention(of_one(name + "attn.q_norm", turned(head_pairs(h, 0)), true), of_one(name + "attn.k_norm", turned(head_pairs(h, 1)), true), heads(h, 2));
    x = added(x, linear(name + "attn.out", h), 2);
    return added(x, mlp(name + "mlp.mlp", moved("norm2", x, 3)), 5);
}

ggml_cgraph * mtmd_graph_idol::build_velocity(int n_passes) {
    make_room(n_passes);
    lane_rows = n_passes;
    ggml_tensor * first = nullptr;
    for (int j = 0; j < n_passes; j++) { on_lane(j, [&](int, int) {
        const std::string top = "flow_idol.", of = j == 0 ? "" : "_1";
        ggml_tensor * x    = input(GGML_TYPE_F32, ("inp_latent" + of).c_str(), n_all_values);
        ggml_tensor * seen = input(GGML_TYPE_F32, ("inp_seen" + of).c_str(), n_seen_values, n_seen), * fine = input(GGML_TYPE_F32, ("inp_fine" + of).c_str(), n_fine_values, n_seen);
        ggml_tensor * time = input(GGML_TYPE_F32, ("inp_time" + of).c_str(), 256);
        time = linear(top + "t_embedder.mlp.2", ggml_silu(ctx0, linear(top + "t_embedder.mlp.0", time)));
        ggml_tensor * mod = linear(top + "adaLN_modulation.1", ggml_silu(ctx0, time));
        ggml_tensor * latent = ggml_view_2d(ctx0, x, n_values, n_rows, n_values * x->nb[0], 0), * camera = ggml_view_2d(ctx0, x, n_camera, 1, n_camera * x->nb[0], (size_t) n_values * n_rows * x->nb[0]);
        latent = ggml_add(ctx0, linear(top + "input_layer", latent), weight(top + "row_waves"));
        seen   = ggml_add(ctx0, linear(top + "cond_embedder", seen), linear(top + "cond_embedder2", fine));
        auto all = [&](const std::string & turns, const std::string & layers, ggml_tensor * x, ggml_tensor * mod, int n_most) {
            for (int il = 0; il < n_most && has(top + layers + std::to_string(il) + ".attn.qkv.weight"); il++) {
                x = layer(top + turns + std::to_string(il) + ".", top + layers + std::to_string(il) + ".", x, mod);
            }
            return x;
        };
        latent = all("noise_repo_layers.", "noise_refiner.", latent, mod, INT_MAX);
        seen   = all("context_repo_layers.", "context_refiner.", seen, nullptr, INT_MAX);
        camera = mlp(top + "cam_refiner.mlp", camera);
        x = all("repo_layers.", "blocks.", ggml_concat(ctx0, ggml_concat(ctx0, latent, seen, 1), camera, 1), mod, n_layers > 0 ? n_layers : INT_MAX);
        auto rows = [&](ggml_tensor * t, int64_t n, int64_t from) { return ggml_view_2d(ctx0, t, t->ne[0], n, t->nb[1], from * t->nb[1]); };
        ggml_tensor * last = ggml_reshape_2d(ctx0, weight(top + "shift_table"), n_width, 2);
        auto end = [&](ggml_tensor * y, const char * name) {
            y = ggml_add(ctx0, ggml_mul(ctx0, normed("", y, IDOL_EPS_LAST), ggml_scale_bias(ctx0, ggml_add(ctx0, rows(last, 1, 1), time), 1.0f, 1.0f)), ggml_add(ctx0, rows(last, 1, 0), time));
            y = linear(top + name, y);
            return ggml_reshape_1d(ctx0, y, ggml_nelements(y));
        };
        x = ggml_concat(ctx0, end(rows(x, n_rows, 0), "out_layer"), end(rows(x, 1, n_rows + n_seen), "cam_out_layer"), 0);
        if (j == 0) { first = x; return; }
        ggml_set_name(x, "out_1");
        ggml_set_output(x);
        ggml_build_forward_expand(gf, x);
    }); }
    return finish(first);
}

ggml_tensor * mtmd_graph_idol::reads(const std::string & name, ggml_tensor * x, ggml_tensor * latent) const {
    ggml_tensor * q = linear(name + "to_q", x), * kv = linear(name + "to_kv", latent);
    return linear(name + "to_out", attention(of_one(name + "q_rms_norm", heads(q, 0), false), of_one(name + "k_rms_norm", heads(kv, 0), false), heads(kv, 1)));
}

ggml_tensor * mtmd_graph_idol::point_rows(const std::string & top, int n) const {
    ggml_tensor * x = linear(top + "in_proj", input(GGML_TYPE_F32, "inp_points", 3, n));
    return linear(top + "input_layer", ggml_add(ctx0, x, input(GGML_TYPE_F32, "inp_waves", n_width, n)));
}

ggml_cgraph * mtmd_graph_idol::build_points(int n) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string top = "idol_points.";
        ggml_tensor * x = point_rows(top, n), * latent = input(GGML_TYPE_F32, "inp_latent", n_values, n_rows), * m = input(GGML_TYPE_F32, "inp_level", 256);
        m = linear(top + "l_embedder.mlp.2", ggml_silu(ctx0, linear(top + "l_embedder.mlp.0", m)));
        m = linear(top + "adaLN_modulation.1", ggml_silu(ctx0, m));
        auto part  = [&](int i) { return ggml_view_1d(ctx0, m, n_width, (size_t) i * n_width * m->nb[0]); };
        auto moved = [&](ggml_tensor * y, int i) { return ggml_add(ctx0, ggml_mul(ctx0, normed("", y, IDOL_EPS), ggml_scale_bias(ctx0, part(i + 1), 1.0f, 1.0f)), part(i)); };
        for (int il = 0; has(top + "blocks." + std::to_string(il) + ".cross_attn.to_q.weight"); il++) {
            const std::string name = top + "blocks." + std::to_string(il) + ".";
            x = ggml_add(ctx0, x, ggml_mul(ctx0, reads(name + "cross_attn.", moved(x, 0), latent), part(2)));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, mlp(name + "mlp.mlp", moved(x, 3)), part(5)));
        }
        out = linear(top + "out_proj", normed("", x, IDOL_EPS_LAST));
    });
    return finish(out);
}

ggml_cgraph * mtmd_graph_idol::build_splats(int n) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string top = "idol_splats.";
        ggml_tensor * x = point_rows(top, n), * latent = input(GGML_TYPE_F32, "inp_latent", n_values, n_rows);
        for (int il = 0; has(top + "blocks." + std::to_string(il) + ".cross_attn.to_q.weight"); il++) {
            const std::string name = top + "blocks." + std::to_string(il) + ".", self = name + "self_attn.";
            ggml_tensor * h = linear(self + "to_qkv", normed("", x, IDOL_EPS));
            h = attention(of_one(self + "q_rms_norm", heads(h, 0), false), of_one(self + "k_rms_norm", heads(h, 1), false), heads(h, 2));
            x = ggml_add(ctx0, x, linear(self + "to_out", h));
            x = ggml_add(ctx0, x, reads(name + "cross_attn.", normed(name + "norm2", x, IDOL_EPS), latent));
            x = ggml_add(ctx0, x, mlp(name + "mlp.mlp", normed("", x, IDOL_EPS)));
        }
        out = linear(top + "out_proj", normed("", x, IDOL_EPS_LAST));
    });
    return finish(out);
}

//
// mtmd_gen_image_runner
//

bool mtmd_gen_image_runner::is_idol() const { return model.cbx_tensors.count("v.gen.flow_idol.input_layer.weight") > 0; }

template <typename T> static std::pair<const void *, size_t> idol_raw(const std::vector<T> & v) { return { v.data(), v.size() * sizeof(T) }; }

bool mtmd_gen_image_runner::make_splats(const std::vector<float> & patches, const std::vector<float> & pixels, uint64_t seed, const std::function<bool(const char *)> & said, splats_fork & splats) {
    static constexpr int n_side = 1024, n_front = idol::n_seen - (n_side / 16) * (n_side / 16), n_points = 8192, n_halvings = 8; // points: 262,144 Gaussians, as published
    std::vector<float> seen, latent_of_picture;
    if (!said("looking at the picture") || !object_see(patches, n_side / 16, n_side / 16, seen) || !run_vae(/* encode */ true, n_side, n_side, { 1 }, pixels, latent_of_picture)) { return false; }
    std::vector<float> fine((size_t) n_front * idol::n_fine_values, 0.0f);
    fine.insert(fine.end(), latent_of_picture.begin(), latent_of_picture.end());
    if (!mtmd_gen_image_numbers("the picture's latent", fine) || fine.size() != (size_t) idol::n_seen * idol::n_fine_values) { return false; }

    const std::vector<float> no_seen(seen.size(), 0.0f), no_fine(fine.size(), 0.0f); // the model learned to do without a picture with zeros in its place
    object_net net;
    net.part   = IDOL_FLOW;
    net.shape  = "all rows";
    net.n_rows = idol::n_rows;
    net.builds = [this](bool with, bool without) {
        return [this, n = (int) with + (int) without]() {
            auto g = std::make_unique<idol>(weights);
            set_lanes(*g);
            ggml_cgraph * gf = g->build_velocity(n);
            graph = std::move(g);
            return gf;
        };
    };
    net.give = [&](const std::string & of, bool with, const std::vector<float> & x, const std::vector<float> & time) {
        return inputs{ { "inp_latent" + of, idol_raw(x) }, { "inp_seen" + of, idol_raw(with ? seen : no_seen) }, { "inp_fine" + of, idol_raw(with ? fine : no_fine) }, { "inp_time" + of, idol_raw(time) } };
    };
    net.show = [this](int step, int n_steps, const std::vector<float> &) { return live(step, n_steps, 0, 0, 0, nullptr); }; // shortcut: the step alone, its look needs the first decoder
    auto x = mtmd_gen_image_philox(seed, idol::n_all_values, 0);
    if (!said("shape and colours") || !object_walk(net, { 50, 3.0f, 4.0f, 0.0f, 0, 0.0f }, x)) { return false; }
    x.resize((size_t) idol::n_rows * idol::n_values); // the rest is the camera of the picture

    if (!said("placing points")) { return false; }
    const auto begun = std::chrono::steady_clock::now();
    std::mt19937_64 random(seed);
    auto share = [&]() { return (float) ((random() >> 40) / 16777216.0); }; // 0 to below 1, the same on each system
    std::vector<std::array<int, 3>> cells = { { 0, 0, 0 } };
    std::vector<int> counts = { n_points };
    for (int level = 1; level <= n_halvings; level++) {
        std::vector<float> middles, scores;
        for (const auto & c : cells) { for (int v : c) { middles.push_back((v + 0.5f) / (1 << (level - 1))); } }
        const auto waves = idol::point_waves(middles), side = idol::level_waves(1 << level);
        const int n = (int) cells.size();
        if (!run_part(IDOL_POINTS, std::to_string(n) + " cells", [&]() {
            auto g = std::make_unique<idol>(weights);
            set_lanes(*g);
            ggml_cgraph * gf = g->build_points(n);
            graph = std::move(g);
            return gf;
        }, { { "inp_points", idol_raw(middles) }, { "inp_waves", idol_raw(waves) }, { "inp_level", idol_raw(side) }, { "inp_latent", idol_raw(x) } }, scores) || !mtmd_gen_image_numbers("scores of the halves", scores)) { return false; }
        std::vector<std::array<int, 3>> next;
        std::vector<int> next_counts;
        for (int i = 0; i < n; i++) {
            const auto part = idol::shares(&scores[8 * i], counts[i], share());
            for (int k = 0; k < 8; k++) {
                if (part[k] == 0) { continue; }
                next.push_back({ 2 * cells[i][0] + (k & 1), 2 * cells[i][1] + (k >> 1 & 1), 2 * cells[i][2] + (k >> 2) });
                next_counts.push_back(part[k]);
            }
        }
        cells  = std::move(next);
        counts = std::move(next_counts);
    }
    std::vector<float> points, made;
    for (size_t i = 0; i < cells.size(); i++) { for (int k = 0; k < counts[i]; k++) { for (int v : cells[i]) { points.push_back((v + share()) / (1 << n_halvings)); } } }
    if (!said("Gaussians")) { return false; }
    const auto waves = idol::point_waves(points);
    if (!run_part(IDOL_SPLATS, "all points", [&]() {
        auto g = std::make_unique<idol>(weights);
        set_lanes(*g);
        ggml_cgraph * gf = g->build_splats(n_points);
        graph = std::move(g);
        return gf;
    }, { { "inp_points", idol_raw(points) }, { "inp_waves", idol_raw(waves) }, { "inp_latent", idol_raw(x) } }, made) || !mtmd_gen_image_numbers("Gaussians", made)) { return false; }
    splats = idol::splats_of(points, made);
    LOG_INF("%s: %zu Gaussians at %d points in %zu cells, decoded in %.0f ms\n", __func__, splats.n, n_points, cells.size(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begun).count());
    return true;
}
