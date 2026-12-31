#include "../mtmd-gen-image.h"
#include "../../../common/splat-file-fork.h"

#include <array>
#include <chrono>
#include <cmath>
#include <map>

// FLiTo: a picture of a thing to Gaussians. DINOv2 and a layer that sees the pixels and their alpha read the picture, a network makes a latent of 8192 rows of it in one step, a first decoder
// says which of 64^3 cells the thing is in (its last part is the one of TRELLIS), a second one makes 64 Gaussians in each of them. Ported from the code of its publisher.

using flito = mtmd_graph_flito;

static constexpr float FLITO_EPS = 1e-6f, FLITO_EPS_READS = 1e-5f, FLITO_EPS_ONE = 1e-8f; // of the norms, of those in front of what reads the latent, of those of queries and keys
static constexpr float FLITO_WINDOW = 0.25f;                                              // a side, the thing lies in -1 to 1
static constexpr int   FLITO_SEES[] = { 4, 11, 17, 23 };                                  // layers of DINOv2 whose rows the network reads

std::vector<float> mtmd_graph_flito::place_waves(const std::vector<float> & places, int n_speeds, float fastest) {
    const size_t n = places.size() / 3, m = n_speeds, width = 3 + 6 * m;
    std::vector<float> res(n * width);
    for (size_t i = 0; i < n; i++) {
        float * to = &res[i * width];
        for (size_t c = 0; c < 3; c++) {
            to[c] = places[3 * i + c];
            for (size_t j = 0; j < m; j++) {
                const float angle = to[c] * std::pow(2.0f, fastest * j / (m - 1));
                to[3 + c * m + j]       = std::sin(angle);
                to[3 + (3 + c) * m + j] = std::cos(angle);
            }
        }
    }
    return res;
}

std::vector<float> mtmd_graph_flito::coarse_waves() {
    std::vector<float> places;
    for (int i = 0; i < n_coarse * n_coarse * n_coarse; i++) {
        for (int v : { i / (n_coarse * n_coarse), i / n_coarse % n_coarse, i % n_coarse }) { places.push_back((v + 0.5f) * 2.0f / n_coarse - 1.0f); }
    }
    return place_waves(places, 128, 5.0f);
}

std::vector<float> mtmd_graph_flito::time_waves(float from, float to) {
    std::vector<float> res;
    static constexpr int n = 128;
    for (float t : { from, to, to - from }) {
        for (bool cos : { true, false }) {
            for (int i = 0; i < n; i++) { const float angle = t * std::pow(10000.0f, -(float) i / n); res.push_back(cos ? std::cos(angle) : std::sin(angle)); }
        }
    }
    return res;
}

flito::windows mtmd_graph_flito::windows_of(const std::vector<float> & places, float moved) {
    const int n = (int) places.size() / 3;
    std::map<std::array<int, 3>, std::vector<int32_t>> cells;
    for (int i = 0; i < n; i++) {
        std::array<int, 3> at;
        for (int c = 0; c < 3; c++) { at[c] = (int) std::floor(places[3 * i + c] / FLITO_WINDOW + moved); }
        cells[at].push_back(i);
    }
    std::vector<std::vector<int32_t>> all;
    for (auto & [at, rows] : cells) { all.push_back(std::move(rows)); }
    std::stable_sort(all.begin(), all.end(), [](const auto & a, const auto & b) { return a.size() > b.size(); });
    windows res;
    res.back.resize(n);
    static constexpr size_t most = size_t(32) << 20; // suspect: scores of a piece for one head, 1 GiB for eight of them. More pieces take less memory
    for (size_t i = 0; i < all.size();) {
        const size_t m = all[i].size();
        size_t end = i + 1;
        while (end < all.size() && 2 * all[end].size() > m && (end - i + 1) * m * m <= most) { end++; }
        res.pieces.push_back({ (int) m, (int) (end - i) });
        for (; i < end; i++) {
            for (size_t k = 0; k < m; k++) {
                const bool there = k < all[i].size();
                if (there) { res.back[all[i][k]] = (int32_t) res.reads.size(); }
                res.reads.push_back(there ? all[i][k] : n);
                res.mask.push_back(there ? 0.0f : -1e30f);
            }
        }
    }
    return res;
}

splats_fork mtmd_graph_flito::splats_of(const std::vector<float> & places, const std::vector<float> & made) {
    static constexpr float reach = 0.05f, size_most = 0.01f, size_least = 0.001f, opacity_at = 0.1f;
    static constexpr float unseen = -6.23f; // an opacity that is 0 in a file with 8 bits for it
    splats_fork res;
    res.n_sh = 15;
    auto part = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    static constexpr size_t width = n_each * (n_shape_values + n_colour_values);
    for (size_t i = 0; i < places.size() / 3 * n_each; i++) {
        const float * row = &made[i / n_each * width], * shape = row + i % n_each * n_shape_values, * look = row + n_each * n_shape_values + i % n_each * n_colour_values;
        if (look[0] + opacity_at < unseen) { continue; }
        for (int c = 0; c < 3; c++) { res.places.push_back(places[i / n_each * 3 + c] + (2.0f * part(shape[c]) - 1.0f) * reach); }
        const float len = std::max(1e-12f, std::sqrt(shape[3] * shape[3] + shape[4] * shape[4] + shape[5] * shape[5] + shape[6] * shape[6]));
        for (int c : { 6, 3, 4, 5 }) { res.turns.push_back(shape[c] / len); } // w is the last one there
        for (int c = 7; c < 10; c++) { const float s = part(shape[c]) * size_most; res.sizes.push_back(0.5f * std::log(s * s + size_least * size_least)); }
        res.opacity.push_back(look[0] + opacity_at);
        res.colours.insert(res.colours.end(), look + 1, look + 4);
        res.sh.insert(res.sh.end(), look + 4, look + n_colour_values);
        res.n++;
    }
    return res;
}

ggml_tensor * mtmd_graph_flito::of_one(const std::string & name, ggml_tensor * x, float eps) const { return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), weight(name + ".scale")); }

ggml_tensor * mtmd_graph_flito::part(ggml_tensor * x, int64_t width, int i) const { return ggml_cont(ctx0, ggml_view_2d(ctx0, x, width, x->ne[1], x->nb[1], i * width * x->nb[0])); }

ggml_tensor * mtmd_graph_flito::heads(ggml_tensor * x, int64_t n_head) const { return ggml_reshape_3d(ctx0, x, x->ne[0] / n_head, n_head, x->ne[1]); }

ggml_tensor * mtmd_graph_flito::mlp(const std::string & name, ggml_tensor * x) const {
    if (!has(name + ".w12.weight")) { return linear(name + ".fc2", ggml_gelu(ctx0, linear(name + ".fc1", x))); }
    x = ggml_mul_mat(ctx0, weight(name + ".w12.weight"), x);
    const int64_t n = x->ne[0] / 2;
    return ggml_mul_mat(ctx0, weight(name + ".w3.weight"), ggml_mul(ctx0, ggml_silu(ctx0, part(x, n, 0)), part(x, n, 1)));
}

ggml_tensor * mtmd_graph_flito::ended(const std::string & name, ggml_tensor * x) const { return linear(name + ".linear", normed(name + ".norm_final", x, FLITO_EPS)); }

ggml_cgraph * mtmd_graph_flito::build_seen() {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        static constexpr int n_head = 16;
        const std::string top = "flito_eye.", eye = top + "embeddings.";
        ggml_tensor * pixels = input(GGML_TYPE_F32, "inp_patches", n_patch_values * n_patch_side * n_patch_side, n_patches);
        ggml_tensor * x = linear(eye + "patch_embeddings.projection", part(pixels, 3 * n_patch_side * n_patch_side, 0)); // without the alpha, which is behind the colours
        const int64_t width = x->ne[0];
        ggml_tensor * pos = ggml_reshape_2d(ctx0, weight(eye + "position_embeddings"), width, 1 + n_patches);
        auto rows = [&](int64_t from, int64_t n) { return ggml_view_2d(ctx0, pos, width, n, pos->nb[1], from * pos->nb[1]); };
        ggml_tensor * first = ggml_add(ctx0, ggml_reshape_2d(ctx0, weight(eye + "cls_token"), width, 1), rows(0, 1));
        first = ggml_concat(ctx0, first, ggml_reshape_2d(ctx0, weight(eye + "register_tokens"), width, n_front - 1), 1);
        x = ggml_concat(ctx0, first, ggml_add(ctx0, x, rows(1, n_patches)), 1);
        ggml_tensor * all = nullptr;
        for (int il = 0; il <= FLITO_SEES[3]; il++) {
            const std::string name = top + "encoder.layer." + std::to_string(il) + ".", self = name + "attention.attention.";
            ggml_tensor * h = normed(name + "norm1", x, FLITO_EPS);
            h = attention(heads(linear(self + "query", h), n_head), heads(linear(self + "key", h), n_head), heads(linear(self + "value", h), n_head));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, linear(name + "attention.output.dense", h), weight(name + "layer_scale1.lambda1")));
            h = linear(name + "mlp.fc2", ggml_gelu_erf(ctx0, linear(name + "mlp.fc1", normed(name + "norm2", x, FLITO_EPS))));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, h, weight(name + "layer_scale2.lambda1")));
            if (std::find(std::begin(FLITO_SEES), std::end(FLITO_SEES), il) != std::end(FLITO_SEES)) { all = all ? ggml_concat(ctx0, all, x, 0) : x; }
        }
        ggml_tensor * plain = ggml_concat(ctx0, weight(top + "learnable_paddings"), linear(top + "learnable_model", pixels), 1);
        out = ggml_concat(ctx0, normed("", all, FLITO_EPS_READS), plain, 0);
    });
    return finish(out);
}

ggml_cgraph * mtmd_graph_flito::build_velocity() {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string top = "flito_flow.";
        ggml_tensor * x = ggml_add(ctx0, linear(top + "z_proj", input(GGML_TYPE_F32, "inp_latent", n_values, n_rows)), weight(top + "pos_mtx"));
        ggml_tensor * seen = linear(top + "cond_embedder.y_proj.fc2", ggml_gelu(ctx0, linear(top + "cond_embedder.y_proj.fc1", input(GGML_TYPE_F32, "inp_seen", n_seen_width, n_seen_rows))));
        ggml_tensor * waves = input(GGML_TYPE_F32, "inp_time", 256, 3), * times = nullptr;
        const int64_t width = x->ne[0];
        static constexpr int n_time = 32, n_head = 24;
        for (int i = 0; i < 3; i++) {
            const std::string name = top + "time_embedder_dict." + (i == 0 ? "time_start" : i == 1 ? "time_end" : "time_delta") + ".mlp.";
            ggml_tensor * t = ggml_view_2d(ctx0, waves, waves->ne[0], 1, waves->nb[1], i * waves->nb[1]);
            t = ggml_repeat_4d(ctx0, linear(name + "2", ggml_silu(ctx0, linear(name + "0", t))), width, n_time, 1, 1);
            times = times ? ggml_concat(ctx0, times, t, 1) : t;
        }
        x = ggml_concat(ctx0, ggml_concat(ctx0, x, seen, 1), ggml_add(ctx0, times, weight(top + "cond_pos_mtx")), 1);
        for (int il = 0; has(top + "shared_blocks." + std::to_string(il) + ".attn_scale"); il++) {
            const std::string name = top + "shared_blocks." + std::to_string(il) + ".";
            ggml_tensor * h = linear(name + "attn.linear_qkv", of_one(name + "norm1", x, FLITO_EPS));
            h = attention(heads(of_one(name + "attn.rmsnorm_q", part(h, width, 0), FLITO_EPS_ONE), n_head), heads(of_one(name + "attn.rmsnorm_k", part(h, width, 1), FLITO_EPS_ONE), n_head), heads(part(h, width, 2), n_head));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, linear(name + "attn.linear_out", h), weight(name + "attn_scale")));
            h = of_one(name + "norm2", x, FLITO_EPS);
            h = ggml_mul(ctx0, ggml_silu(ctx0, ggml_mul_mat(ctx0, weight(name + "mlp.w1.weight"), h)), ggml_mul_mat(ctx0, weight(name + "mlp.w3.weight"), h));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, linear(name + "mlp.w2", h), weight(name + "mlp_scale")));
        }
        x = ggml_view_2d(ctx0, x, width, n_rows, x->nb[1], 0);
        out = linear(top + "modality_final_layers.0.linear", of_one(top + "modality_final_layers.0.norm", x, FLITO_EPS));
    });
    return finish(out);
}

// the rows of a window see each other. shortcut: scores and all, windows of one size at once; an attention that takes a mask for each window would need less memory
ggml_tensor * mtmd_graph_flito::in_windows(const std::string & name, ggml_tensor * qkv, const window_inputs & in) const {
    static constexpr int n_head = 8;
    const int64_t width = qkv->ne[0] / 3, head = width / n_head;
    qkv = ggml_pad(ctx0, qkv, 0, 1, 0, 0); // the row where there is none
    ggml_tensor * res = nullptr;
    int64_t from = 0;
    for (const auto & p : in.w->pieces) {
        const int64_t m = p.n_most, k = p.n_windows, n = m * k;
        ggml_tensor * rows = ggml_get_rows(ctx0, qkv, ggml_view_1d(ctx0, in.reads, n, from * in.reads->nb[0]));
        auto lie = [&](ggml_tensor * t, bool values) { t = ggml_reshape_4d(ctx0, t, head, n_head, m, k); return ggml_cont(ctx0, values ? ggml_permute(ctx0, t, 1, 2, 0, 3) : ggml_permute(ctx0, t, 0, 2, 1, 3)); };
        ggml_tensor * q = lie(of_one(name + "rmsnorm_q", part(rows, width, 0), FLITO_EPS_ONE), false), * keys = lie(of_one(name + "rmsnorm_k", part(rows, width, 1), FLITO_EPS_ONE), false), * v = lie(part(rows, width, 2), true);
        ggml_tensor * mask  = ggml_view_4d(ctx0, in.mask, m, 1, 1, k, m * in.mask->nb[0], m * in.mask->nb[0], m * in.mask->nb[0], from * in.mask->nb[0]);
        ggml_tensor * score = ggml_add(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, keys, q), 1.0f / std::sqrt((float) head)), mask);
        ggml_tensor * out   = ggml_mul_mat(ctx0, v, ggml_soft_max(ctx0, score));
        out = ggml_cont_2d(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3), width, n);
        res = res ? ggml_concat(ctx0, res, out, 1) : out;
        from += n;
    }
    return ggml_get_rows(ctx0, res, in.back);
}

ggml_tensor * mtmd_graph_flito::layer(const std::string & name, ggml_tensor * x, ggml_tensor * latent, const window_inputs * windows) const {
    static constexpr int n_head = 8;
    const std::string reads = name + "ca_layer.";
    if (has(name + "kv_linear.weight")) { latent = ggml_mul_mat(ctx0, weight(name + "kv_linear.weight"), latent); }
    ggml_tensor * q = linear(reads + "linear_q", normed(reads + "layernorm_q", x, FLITO_EPS_READS)), * kv = linear(reads + "linear_kv", normed(reads + "layernorm_kv", latent, FLITO_EPS_READS));
    const int64_t width = q->ne[0];
    q = attention(heads(of_one(reads + "rmsnorm_q", q, FLITO_EPS_ONE), n_head), heads(of_one(reads + "rmsnorm_k", part(kv, width, 0), FLITO_EPS_ONE), n_head), heads(part(kv, width, 1), n_head));
    x = ggml_add(ctx0, x, linear(reads + "linear_out", q));
    x = ggml_add(ctx0, x, mlp(name + "ca_mlp", normed(name + "ca_ln", x, FLITO_EPS)));
    for (int i = 0; i < 2; i++) {
        const std::string of = std::to_string(i), self = name + "sa_layers." + of + ".";
        ggml_tensor * h = linear(self + "linear_qkv", normed(name + "ln1_layers." + of, x, FLITO_EPS));
        if (windows) { h = in_windows(self, h, windows[i]); }
        else { h = attention(heads(of_one(self + "rmsnorm_q", part(h, width, 0), FLITO_EPS_ONE), n_head), heads(of_one(self + "rmsnorm_k", part(h, width, 1), FLITO_EPS_ONE), n_head), heads(part(h, width, 2), n_head)); }
        x = ggml_add(ctx0, x, linear(self + "linear_out", h));
        x = ggml_add(ctx0, x, mlp(name + "mlp_layers." + of, normed(name + "ln2_layers." + of, x, FLITO_EPS)));
    }
    return x;
}

ggml_cgraph * mtmd_graph_flito::build_coarse() {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        static constexpr int n = n_coarse * n_coarse * n_coarse;
        const std::string top = "flito_coarse.";
        ggml_tensor * latent = linear(top + "input_linear", input(GGML_TYPE_F32, "inp_latent", n_values, n_rows));
        ggml_tensor * known = weight(top + "net.init_query");
        ggml_tensor * x = ggml_add(ctx0, linear(top + "net.init_query_linear", input(GGML_TYPE_F32, "inp_waves", 771, n)), ggml_reshape_2d(ctx0, known, known->ne[0], n));
        for (int il = 0; has(top + "net.encoder.blocks." + std::to_string(il) + ".ca_ln.weight"); il++) { x = layer(top + "net.encoder.blocks." + std::to_string(il) + ".", x, latent, nullptr); }
        out = ended(top + "final_layer", x);
    });
    return finish(out);
}

ggml_cgraph * mtmd_graph_flito::build_splats(int n, const windows (& w)[2]) {
    make_room(1, (int) std::max(w[0].pieces.size(), w[1].pieces.size()));
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string top = "flito_splats.";
        ggml_tensor * latent = input(GGML_TYPE_F32, "inp_latent", n_values, n_rows);
        window_inputs in[2];
        for (int i = 0; i < 2; i++) {
            const std::string of = "_" + std::to_string(i);
            in[i] = { &w[i], input(GGML_TYPE_I32, ("inp_reads" + of).c_str(), w[i].reads.size()), input(GGML_TYPE_F32, ("inp_mask" + of).c_str(), w[i].mask.size()), input(GGML_TYPE_I32, ("inp_back" + of).c_str(), n) };
        }
        auto three = [&](const std::string & name, ggml_tensor * x) { return ended(name + ".2", mlp(name + ".1", normed(name + ".0", x, FLITO_EPS))); };
        ggml_tensor * x = three(top + "point_mlp", linear(top + "point_linear", input(GGML_TYPE_F32, "inp_waves", 195, n)));
        for (int il = 0; has(top + "perceiver.blocks." + std::to_string(il) + ".ca_ln.weight"); il++) { x = layer(top + "perceiver.blocks." + std::to_string(il) + ".", x, latent, in); }
        out = ggml_concat(ctx0, three(top + "gs_output_shape_mlp", x), three(top + "gs_output_color_mlp", x), 0);
    });
    return finish(out);
}

//
// mtmd_gen_image_runner
//

bool mtmd_gen_image_runner::is_flito() const { return model.cbx_tensors.count("v.gen.flito_flow.pos_mtx") > 0; }

template <typename T> static std::pair<const void *, size_t> flito_raw(const std::vector<T> & v) { return { v.data(), v.size() * sizeof(T) }; }

bool mtmd_gen_image_runner::make_splats_lit(const std::vector<float> & patches, uint64_t seed, const std::function<bool(const char *)> & said, splats_fork & splats) {
    const auto begun = std::chrono::steady_clock::now();
    auto run = [&](int part, const std::string & shape, const std::function<ggml_cgraph * (flito &)> & build, const inputs & inp, std::vector<float> & out) {
        return run_part(part, shape, [&, build]() {
            auto g = std::make_unique<flito>(weights);
            set_lanes(*g);
            ggml_cgraph * gf = build(*g);
            graph = std::move(g);
            return gf;
        }, inp, out) && mtmd_gen_image_numbers(mtmd_gen_image_parts()[part].name, out);
    };
    std::vector<float> seen, way, coarse, made;
    if (!said("looking at the picture") || !run(FLITO_EYE, "all rows", [](flito & g) { return g.build_seen(); }, { { "inp_patches", flito_raw(patches) } }, seen)) { return false; }

    static constexpr float from = 1e-4f, to = 1.0f; // of the one step: from noise to the latent
    auto x = mtmd_gen_image_philox(seed, flito::n_rows * flito::n_values, 0);
    const auto time = flito::time_waves(from, to);
    if (!said("shape and colours") || !run(FLITO_FLOW, "all rows", [](flito & g) { return g.build_velocity(); }, { { "inp_latent", flito_raw(x) }, { "inp_seen", flito_raw(seen) }, { "inp_time", flito_raw(time) } }, way)) { return false; }
    for (size_t i = 0; i < x.size(); i++) { x[i] = (x[i] + (to - from) * way[i]) * 1.6464f + 0.0661f; } // the network knows the latent with a mean of 0 and a spread of 1

    const auto coarse_places = flito::coarse_waves();
    voxels cells;
    if (!said("finding its place") || !run(FLITO_COARSE, "all rows", [](flito & g) { return g.build_coarse(); }, { { "inp_latent", flito_raw(x) }, { "inp_waves", flito_raw(coarse_places) } }, coarse) ||
            !object_places(coarse, cells, true)) { return false; }
    if (cells.empty()) { LOG_ERR("%s: no part of space holds the thing\n", __func__); return false; }
    std::vector<float> places;
    for (const auto & c : cells) { for (int i = 2; i >= 0; i--) { places.push_back((c[i] + 0.5f) * 2.0f / flito::n_grid - 1.0f); } } // a cell has z first

    if (!said("Gaussians")) { return false; }
    const auto waves = flito::place_waves(places, 32, 12.0f);
    const flito::windows w[2] = { flito::windows_of(places, 0.0f), flito::windows_of(places, 0.5f) };
    std::string shape = std::to_string(cells.size()) + " cells";
    for (const auto & one : w) { for (const auto & p : one.pieces) { shape += " " + std::to_string(p.n_most) + "x" + std::to_string(p.n_windows); } }
    if (!run(FLITO_SPLATS, shape, [&](flito & g) { return g.build_splats((int) cells.size(), w); }, { { "inp_latent", flito_raw(x) }, { "inp_waves", flito_raw(waves) },
            { "inp_reads_0", flito_raw(w[0].reads) }, { "inp_mask_0", flito_raw(w[0].mask) }, { "inp_back_0", flito_raw(w[0].back) },
            { "inp_reads_1", flito_raw(w[1].reads) }, { "inp_mask_1", flito_raw(w[1].mask) }, { "inp_back_1", flito_raw(w[1].back) } }, made)) { return false; }
    splats = flito::splats_of(places, made);
    splats_upright(splats);
    LOG_INF("%s: %zu Gaussians that can be seen of %zu in %zu cells, %.0f ms\n", __func__, splats.n, cells.size() * flito::n_each, cells.size(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begun).count());
    return true;
}
