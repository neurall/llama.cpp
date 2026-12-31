#include "../mtmd-gen-image.h"
#include "../object-picture-fork.h"
#include "../panorama-fork.h"
#include "../scene-points-fork.h"

#include <chrono>

// Grog3D (github.com/facebookresearch/grog3d): a mesh of the scene in a picture. VGGT-Omega says how far each pixel is and how it was taken. The points go into a cube; the networks of TRELLIS.2,
// trained further, read those in each of its cells beside the picture. The decoders are those of TRELLIS.2.

using grog3d = mtmd_graph_grog3d;

static constexpr float GROG_EPS = 1e-5f;
static constexpr int   GROG_HEAD = 64, GROG_EYE_FRONT = 5;
static constexpr int   GROG_KEPT[] = { 4, 11, 17, 23 };          // the layers whose rows become maps
static constexpr int   GROG_FRONT_ONLY[] = { 2, 6, 9, 14, 20 };  // in these the pictures see only the front rows of each other
static constexpr float GROG_NONE = -1e9f;                        // no point: after the exponent nothing is left

int mtmd_graph_grog3d::patches_across(int w, int h) { return std::max(1, (int) std::nearbyint((double) n_high * w / h / n_patch_side)); }

std::vector<float> mtmd_graph_grog3d::map_waves(int w, int h, double aspect, int n_values) {
    const double len = std::sqrt(aspect * aspect + 1.0), across = aspect / len, down = 1.0 / len;
    const int n = n_values / 4;
    std::vector<float> res((size_t) n_values * w * h);
    for (int v = 0; v < n_values; v++) {
        const bool of_y = v >= 2 * n, is_cos = v / n % 2 == 1;
        const double speed = std::pow(100.0, -(double) (v % n) / n);
        for (int i = 0; i < w * h; i++) {
            const double at = of_y ? down * ((2 * (i / w) + 1.0) / h - 1.0) : across * ((2 * (i % w) + 1.0) / w - 1.0);
            res[(size_t) v * w * h + i] = (float) (0.1 * (is_cos ? std::cos(at * speed) : std::sin(at * speed)));
        }
    }
    return res;
}

ggml_tensor * mtmd_graph_grog3d::layer(const std::string & name, ggml_tensor * x, ggml_tensor * cos, ggml_tensor * sin) const {
    const int64_t width = x->ne[0], n = x->ne[1], n_head = cos || has(name + "attn.q_norm.weight") ? GROG_HEAD : width / 16;
    ggml_tensor * bias = ggml_mul(ctx0, weight(name + "attn.qkv.bias"), weight(name + "attn.qkv.bias_mask")); // that of the keys is off
    ggml_tensor * h = ggml_add(ctx0, matrix(name + "attn.qkv", normed(name + "norm1", x, GROG_EPS)), bias);
    auto heads = [&](int i) {
        ggml_tensor * y = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, h, width, n, h->nb[1], i * width * h->nb[0])), n_head, width / n_head, n);
        if (i == 2) { return y; }
        const std::string norm = name + (i == 0 ? "attn.q_norm" : "attn.k_norm");
        if (has(norm + ".weight")) { y = normed(norm, y, GROG_EPS); }
        if (!cos) { return y; }
        auto part = [&](int k) { return ggml_view_3d(ctx0, y, n_head / 2, y->ne[1], n, y->nb[1], y->nb[2], k * n_head / 2 * y->nb[0]); };
        return ggml_add(ctx0, ggml_mul(ctx0, y, cos), ggml_mul(ctx0, ggml_concat(ctx0, ggml_neg(ctx0, part(1)), ggml_cont(ctx0, part(0)), 0), sin));
    };
    x = ggml_add(ctx0, x, ggml_mul(ctx0, linear(name + "attn.proj", attention(heads(0), heads(1), heads(2))), weight(name + "ls1.gamma")));
    h = linear(name + "mlp.fc2", ggml_gelu_erf(ctx0, linear(name + "mlp.fc1", normed(name + "norm2", x, GROG_EPS))));
    return ggml_add(ctx0, x, ggml_mul(ctx0, h, weight(name + "ls2.gamma")));
}

ggml_tensor * mtmd_graph_grog3d::smooth(const std::string & name, ggml_tensor * x) const {
    return ggml_add(ctx0, x, conv(ggml_relu(ctx0, conv(ggml_relu(ctx0, x), name + "conv1")), name + "conv2"));
}

ggml_cgraph * mtmd_graph_grog3d::build_distances(int w, int h, int n_pictures) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string top = "vggt.", all = top + "aggregator.", eye = all + "patch_embed.", dense = top + "dense_head.", head = top + "camera_head.";
        const int64_t n = (int64_t) w * h;
        auto places = [&](const char * name, int64_t n_before) { return input(GGML_TYPE_F32, name, GROG_HEAD, 1, n_before + n); };
        ggml_tensor * eye_cos = places("inp_eye_cos", GROG_EYE_FRONT), * eye_sin = places("inp_eye_sin", GROG_EYE_FRONT), * cos = places("inp_cos", n_front), * sin = places("inp_sin", n_front);
        ggml_tensor * waves[5];
        static constexpr int n_values[] = { 256, 512, 1024, 1024, 256 };
        for (int i = 0; i < 5; i++) { waves[i] = input(GGML_TYPE_F32, ("inp_waves_" + std::to_string(i)).c_str(), i < 4 ? w : n_each * w, i < 4 ? h : n_each * h, n_values[i]); }
        std::vector<ggml_tensor *> x(n_pictures);
        for (int v = 0; v < n_pictures; v++) {
            ggml_tensor * y = linear(eye + "patch_embed.proj", input(GGML_TYPE_F32, ("inp_patches_" + std::to_string(v)).c_str(), 3 * n_patch_side * n_patch_side, n));
            y = ggml_concat(ctx0, ggml_concat(ctx0, ggml_reshape_2d(ctx0, weight(eye + "cls_token"), n_width, 1), ggml_reshape_2d(ctx0, weight(eye + "storage_tokens"), n_width, GROG_EYE_FRONT - 1), 1), y, 1);
            for (int il = 0; has(eye + "blocks." + std::to_string(il) + ".norm1.weight"); il++) { y = layer(eye + "blocks." + std::to_string(il) + ".", y, eye_cos, eye_sin); }
            y = normed(eye + "norm", y, GROG_EPS);
            y = ggml_view_2d(ctx0, y, n_width, n, y->nb[1], GROG_EYE_FRONT * y->nb[1]);
            auto own = [&](const char * name, int64_t m) { ggml_tensor * t = weight(all + name); return ggml_cont(ctx0, ggml_view_2d(ctx0, t, n_width, m, n_width * t->nb[0], (v > 0) * m * n_width * t->nb[0])); }; // the first picture has other ones than the rest
            x[v] = ggml_concat(ctx0, ggml_concat(ctx0, own("camera_token", 1), own("register_token", n_front - 1), 1), y, 1);
        }
        std::vector<std::vector<ggml_tensor *>> kept(n_pictures);
        for (int il = 0; il <= GROG_KEPT[3]; il++) {
            for (auto & y : x) { y = layer(all + "frame_blocks." + std::to_string(il) + ".", y, cos, sin); }
            const auto alone = x;
            const bool front_only = std::find(std::begin(GROG_FRONT_ONLY), std::end(GROG_FRONT_ONLY), il) != std::end(GROG_FRONT_ONLY);
            const int64_t m = front_only ? n_front : n_front + n;
            ggml_tensor * joined = nullptr;
            for (auto * y : x) { ggml_tensor * part = ggml_cont(ctx0, ggml_view_2d(ctx0, y, n_width, m, y->nb[1], 0)); joined = joined ? ggml_concat(ctx0, joined, part, 1) : part; }
            joined = layer(all + "inter_frame_blocks." + std::to_string(il) + ".", joined, nullptr, nullptr);
            for (int v = 0; v < n_pictures; v++) {
                ggml_tensor * part = ggml_cont(ctx0, ggml_view_2d(ctx0, joined, n_width, m, joined->nb[1], v * m * joined->nb[1]));
                x[v] = front_only ? ggml_concat(ctx0, part, ggml_cont(ctx0, ggml_view_2d(ctx0, x[v], n_width, n, x[v]->nb[1], n_front * x[v]->nb[1])), 1) : part;
                if (std::find(std::begin(GROG_KEPT), std::end(GROG_KEPT), il) != std::end(GROG_KEPT)) { kept[v].push_back(ggml_concat(ctx0, alone[v], x[v], 0)); }
            }
        }
        ggml_tensor * front = nullptr;
        for (const auto & k : kept) { ggml_tensor * part = ggml_cont(ctx0, ggml_view_2d(ctx0, k[3], n_camera, n_front, k[3]->nb[1], 0)); front = front ? ggml_concat(ctx0, front, part, 1) : part; }
        front = normed(head + "token_norm", front, GROG_EPS);
        for (int il = 0; has(head + "trunk." + std::to_string(il) + ".norm1.weight"); il++) { front = layer(head + "trunk." + std::to_string(il) + ".", front, nullptr, nullptr); }
        front = normed(head + "trunk_norm", ggml_cont(ctx0, ggml_view_2d(ctx0, front, n_camera, n_pictures, n_front * front->nb[1], 0)), GROG_EPS);
        ggml_tensor * poses = linear(head + "camera_branch.2", ggml_gelu_erf(ctx0, linear(head + "camera_branch.0", front)));

        for (int v = 0; v < n_pictures; v++) {
            ggml_tensor * maps[4];
            for (int i = 0; i < 4; i++) {
                const std::string of = std::to_string(i);
                ggml_tensor * k = kept[v][i], * y = normed(dense + "norm", ggml_view_2d(ctx0, k, n_camera, n, k->nb[1], n_front * k->nb[1]), GROG_EPS);
                y = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, y)), w, h, n_camera);
                y = ggml_add(ctx0, conv(y, dense + "projects." + of, 1, 0), waves[i]);
                const std::string name = dense + "resize_layers." + of;
                if (i == 3) { y = conv(y, name, 2, 1); }
                if (i < 2) { ggml_tensor * b = weight(name + ".bias"); y = ggml_add(ctx0, ggml_conv_transpose_2d_p0(ctx0, weight(name + ".weight"), y, i == 0 ? 4 : 2), ggml_reshape_3d(ctx0, b, 1, 1, b->ne[0])); }
                maps[i] = ggml_scale(ctx0, ggml_conv_2d_direct(ctx0, weight(dense + "scratch.layer" + std::to_string(i + 1) + "_rn.weight"), ggml_scale(ctx0, y, 1.0f / conv_range), 1, 1, 1, 1, 1, 1), conv_range);
            }
            ggml_tensor * y = nullptr;
            for (int i = 3; i >= 0; i--) {
                const std::string name = dense + "scratch.refinenet" + std::to_string(i + 1) + ".";
                y = y ? ggml_add(ctx0, y, smooth(name + "resConfUnit1.", maps[i])) : maps[i];
                y = smooth(name + "resConfUnit2.", y);
                const ggml_tensor * as = maps[std::max(0, i - 1)];
                if (y->ne[0] != as->ne[0] || y->ne[1] != as->ne[1]) { y = ggml_interpolate(ctx0, y, as->ne[0], as->ne[1], y->ne[2], 1, (uint32_t) GGML_SCALE_MODE_BILINEAR | (uint32_t) GGML_SCALE_FLAG_ALIGN_CORNERS); }
                y = conv(y, name + "out_conv", 1, 0);
            }
            y = ggml_add(ctx0, y, waves[4]);
            auto add = [&](ggml_tensor * t) { t = ggml_reshape_1d(ctx0, t, ggml_nelements(t)); out = out ? ggml_concat(ctx0, out, t, 0) : t; };
            add(conv(y, dense + "proj", 1, 0));
            add(conv(y, dense + "proj_conf", 1, 0));
            add(ggml_cont(ctx0, ggml_view_1d(ctx0, kept[v][3], n_camera, 0)));
            add(ggml_cont(ctx0, ggml_view_1d(ctx0, poses, n_pose, v * poses->nb[1])));
        }
    });
    return finish(out);
}

ggml_cgraph * mtmd_graph_grog3d::build_points(const std::string & top, int n_most, int n_cells) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string points = top + "point_conditioning.aggregator.";
        const int64_t n_heads = n_width / GROG_HEAD;
        ggml_tensor * rows = matrix(points + "input_projection", input(GGML_TYPE_F32, "inp_rows", SCENE_POINT_VALUES, (int64_t) n_most * n_cells));
        ggml_tensor * x    = linear(points + "query_embedding.linear", input(GGML_TYPE_F32, "inp_cells", SCENE_CELL_VALUES, n_cells));
        ggml_tensor * mask = input(GGML_TYPE_F32, "inp_mask", n_most, 1, 1, n_cells);
        for (int il = 0; has(points + "cross_blocks." + std::to_string(il) + ".norm_q.weight"); il++) {
            const std::string name = points + "cross_blocks." + std::to_string(il) + ".";
            ggml_tensor * w = weight(name + "attn.in_proj_weight"), * b = weight(name + "attn.in_proj_bias");
            auto part = [&](int i, ggml_tensor * y) { return ggml_add(ctx0, ggml_mul_mat(ctx0, ggml_view_2d(ctx0, w, n_width, n_width, w->nb[1], i * n_width * w->nb[1]), y), ggml_view_1d(ctx0, b, n_width, i * n_width * b->nb[0])); };
            ggml_tensor * reads = normed(name + "norm_kv", rows, GROG_EPS);
            ggml_tensor * q = ggml_reshape_4d(ctx0, part(0, normed(name + "norm_q", x, GROG_EPS)), GROG_HEAD, 1, n_heads, n_cells);
            ggml_tensor * k = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_4d(ctx0, part(1, reads), GROG_HEAD, n_heads, n_most, n_cells), 0, 2, 1, 3));
            ggml_tensor * v = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_4d(ctx0, part(2, reads), GROG_HEAD, n_heads, n_most, n_cells), 1, 2, 0, 3));
            ggml_tensor * score = ggml_add(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, k, q), 1.0f / std::sqrt((float) GROG_HEAD)), mask);
            ggml_tensor * h = ggml_mul_mat(ctx0, v, ggml_soft_max(ctx0, score));
            x = ggml_add(ctx0, x, linear(name + "attn.out_proj", ggml_reshape_2d(ctx0, h, n_width, n_cells)));
            x = ggml_add(ctx0, x, linear(name + "mlp.2", ggml_gelu_erf(ctx0, linear(name + "mlp.0", normed(name + "norm_mlp", x, GROG_EPS)))));
        }
        const std::string adapter = top + "point_conditioning.block_adapters.0.";
        x   = ggml_silu(ctx0, matrix(adapter + "1", normed("", x, 1e-6f)));
        out = matrix(adapter + "5", ggml_silu(ctx0, matrix(adapter + "3", x)));
    });
    return finish(out);
}

ggml_cgraph * mtmd_graph_grog3d::build_cameras(const std::string & top, int n_pictures) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) { out = linear(top + "view_camera.mlp.2", ggml_gelu(ctx0, linear(top + "view_camera.mlp.0", input(GGML_TYPE_F32, "inp_camera", n_camera, n_pictures)))); });
    return finish(out);
}

//
// mtmd_gen_image_runner
//

bool mtmd_gen_image_runner::is_scene() const { return model.cbx_tensors.count("v.gen.vggt.aggregator.camera_token") > 0; }

template <typename T> static std::pair<const void *, size_t> grog_raw(const std::vector<T> & v) { return { v.data(), v.size() * sizeof(T) }; }

// shortcut: one picture. The network of the distances takes several, and so do the rows behind it; the way to give them is missing
bool mtmd_gen_image_runner::make_scene(const std::vector<float> & rgb, int w, int h, uint64_t seed, const std::function<bool(const char *)> & said, voxel_mesh & mesh, std::vector<float> & looks) {
    static constexpr int n_low = grog3d::n_high / grog3d::n_patch_side, n_grid = 512, n_each = 16;
    const int across = grog3d::patches_across(w, h), pw = across * grog3d::n_patch_side, ph = grog3d::n_high;
    auto run = [&](int part, const std::string & shape, const std::function<ggml_cgraph * (grog3d &)> & build, const inputs & in, std::vector<float> & out) {
        return run_part(part, shape, [&, build]() {
            auto g = std::make_unique<grog3d>(weights);
            set_lanes(*g);
            ggml_cgraph * gf = build(*g);
            graph = std::move(g);
            return gf;
        }, in, out);
    };

    if (!said("distances")) { return false; }
    std::vector<float> made, camera;
    scene_points points;
    {
        const auto pixels = pano_shrunk(rgb, w, h, pw, ph), patches = pano_patches(pixels, pw, ph, across, n_low, grog3d::n_patch_side);
        std::vector<float> cos[2], sin[2], waves[5];
        grog3d::eye_places(across, n_low, cos[0], sin[0], GROG_EYE_FRONT, true);
        grog3d::eye_places(across, n_low, cos[1], sin[1], grog3d::n_front, true);
        inputs in = { { "inp_patches_0", grog_raw(patches) }, { "inp_eye_cos", grog_raw(cos[0]) }, { "inp_eye_sin", grog_raw(sin[0]) }, { "inp_cos", grog_raw(cos[1]) }, { "inp_sin", grog_raw(sin[1]) } };
        for (int i = 0; i < 5; i++) {
            static constexpr int n_values[] = { 256, 512, 1024, 1024, 256 };
            const int n = i < 4 ? 1 : grog3d::n_each;
            waves[i] = grog3d::map_waves(n * across, n * n_low, (double) pw / ph, n_values[i]);
            in.push_back({ "inp_waves_" + std::to_string(i), grog_raw(waves[i]) });
        }
        if (!run(SCENE_DISTANCES, std::to_string(across) + " x " + std::to_string(n_low) + " patches", [&](grog3d & g) { return g.build_distances(across, n_low, 1); }, in, made) || !mtmd_gen_image_numbers("distances", made)) { return false; }
        const size_t n = (size_t) pw * ph;
        GGML_ASSERT(made.size() == 2 * n + grog3d::n_camera + grog3d::n_pose);
        std::vector<float> depth(n), sure(n);
        static constexpr int r = grog3d::n_patch_side / grog3d::n_each;
        const int mw = pw / r, mh = ph / r;
        for (size_t i = 0; i < n; i++) { // the 16 values of a point of the map are its pixels
            const int x = (int) (i % pw), y = (int) (i / pw);
            const size_t j = ((size_t) (y % r * r + x % r) * mh + y / r) * mw + x / r;
            depth[i] = std::exp(made[j]);
            sure[i]  = 1.0f + std::exp(made[n + j]);
        }
        camera.assign(made.begin() + 2 * n, made.begin() + 2 * n + grog3d::n_camera);
        scene_camera pose;
        std::copy_n(made.end() - grog3d::n_pose, grog3d::n_pose, pose.begin());
        for (int i : { 7, 8 }) { pose[i] = std::max(0.0f, pose[i]) + 0.01f; }
        scene_add(points, depth, sure, pixels, pw, ph, pose, pose);
        LOG_INF("%s: %zu of %zu pixels are sure, the picture sees %.0f x %.0f degrees\n", __func__, points.at.size(), n, pose[8] * 57.2958f, pose[7] * 57.2958f);
        if (points.at.size() < 64) { LOG_ERR("%s: the model cannot tell how far the things in the picture are\n", __func__); return false; }
    }
    const auto cube = scene_cube_of(points);

    // the rows of the picture, the camera is added for each network. square: as the colours learned it
    std::vector<float> seen[2];
    if (!said("looking at the picture")) { return false; }
    for (int square = 0; square < 2; square++) {
        const int n = square ? n_low : across;
        const auto scaled = object_resize(rgb, w, h, 3, n * grog3d::n_patch_side, ph);
        if (square && !model.cbx_tensors.count("v.gen.flow_looks.input_layer.weight")) { break; }
        if (!object_see(pano_patches(scaled, n * grog3d::n_patch_side, ph, n, n_low, grog3d::n_patch_side), n, n_low, seen[square])) { return false; }
    }
    uint32_t draw = 0;
    auto flow = [&](int part, const std::vector<voxel> & at, int n_side, const std::vector<float> & rows, const std::vector<float> & beside, const object_steps & how, std::vector<float> & x) {
        const std::string top = mtmd_gen_image_parts()[part].prefixes[0].substr(6);
        std::vector<float> by_camera;
        if (!run(part, "the camera", [&](grog3d & g) { return g.build_cameras(top, 1); }, { { "inp_camera", grog_raw(camera) } }, by_camera)) { return false; }
        auto all = rows;
        for (size_t i = 0; i < all.size(); i++) { all[i] += by_camera[i % by_camera.size()]; }

        // the points of each cell, cells with about as many together
        const auto cells = scene_cells(points, cube, n_side);
        std::vector<float> state;
        size_t n_taken = 0;
        for (int least = 0, most = 32; most <= 1024; least = most, most *= 2) {
            std::vector<size_t> of;
            for (size_t i = 0; i < at.size(); i++) {
                const size_t n = cells[((size_t) at[i][0] * n_side + at[i][1]) * n_side + at[i][2]].size();
                if (n > (size_t) least && n <= (size_t) most) { of.push_back(i); }
            }
            n_taken += of.size();
            const size_t n_cells = 65536 / most; // suspect: so many points at once, 256 MiB for each kind of their rows
            for (size_t from = 0; from < of.size(); from += n_cells) {
                std::vector<float> in_rows(n_cells * most * SCENE_POINT_VALUES, 0.0f), in_cells(n_cells * SCENE_CELL_VALUES, 0.0f), mask(n_cells * most, GROG_NONE), out;
                const size_t n = std::min(n_cells, of.size() - from);
                voxel_threads(n, [&](size_t a, size_t b) {
                    for (size_t j = a; j < b; j++) {
                        const auto & v = at[of[from + j]];
                        const auto & mine = cells[((size_t) v[0] * n_side + v[1]) * n_side + v[2]];
                        scene_cell_row(n_side, { v[0], v[1], v[2] }, &in_cells[j * SCENE_CELL_VALUES]);
                        for (size_t i = 0; i < mine.size(); i++) { scene_point_row(points, cube, n_side, mine[i], &in_rows[(j * most + i) * SCENE_POINT_VALUES]); mask[j * most + i] = 0.0f; }
                    }
                });
                if (!run(part, "up to " + std::to_string(most) + " points in a cell", [&](grog3d & g) { return g.build_points(top, most, (int) n_cells); },
                        { { "inp_rows", grog_raw(in_rows) }, { "inp_cells", grog_raw(in_cells) }, { "inp_mask", grog_raw(mask) } }, out)) { return false; }
                const size_t width = out.size() / n_cells;
                state.resize(at.size() * width, 0.0f);
                for (size_t j = 0; j < n; j++) { std::copy_n(&out[j * width], width, &state[of[from + j] * width]); }
            }
        }
        LOG_INF("%s: %zu of %zu cells have points\n", "make_scene", n_taken, at.size());
        if (state.empty()) { state.resize(at.size() * (size_t) model.cbx_tensors.at("v.gen." + top + "input_layer.weight")->ne[1], 0.0f); }
        if (!mtmd_gen_image_numbers("the points", state)) { return false; }
        x = mtmd_gen_image_philox(seed, x.size(), draw++);
        return object_flow(part, at, all, beside, how, x, state);
    };

    static constexpr int n = grog3d::n_coarse;
    std::vector<voxel> at;
    for (int i = 0; i < n * n * n; i++) { at.push_back({ i / (n * n), i / n % n, i % n }); }
    std::vector<float> x(at.size() * grog3d::n_coarse_values), look;
    if (!said("finding its place") || !flow(OBJECT_FLOW_PLACES, at, n, seen[0], {}, { 12, 5.0f, 7.5f, 0.7f, n }, x) || !object_places(x, at)) { return false; }
    LOG_INF("%s: %zu of %d places are taken\n", __func__, at.size(), 8 * n * n * n);
    if (at.empty()) { LOG_ERR("%s: the model saw nothing in the picture\n", __func__); return false; }
    x.resize(at.size() * grog3d::n_latent);
    if (!said("shape") || !flow(OBJECT_FLOW_SHAPE_LOW, at, n_grid / n_each, seen[0], {}, { 12, 3.0f, 7.5f, 0.5f, n_grid / n_each }, x)) { return false; }
    if (!seen[1].empty()) {
        // shortcut: the shape as its network made it; the reference mends the mesh and encodes it again
        look.resize(x.size());
        if (!said("colours") || !flow(OBJECT_FLOW_LOOKS, at, n_grid / n_each, seen[1], x, { 12, 3.0f, 3.0f, 0.0f, n_grid / n_each, 0.6f, 0.9f }, look)) { return false; }
    }
    const auto rows = at;
    std::vector<std::vector<float>> splits;
    if (!said("surface") || !object_decode(OBJECT_SHAPE, at, grog3d::for_decoder(x, false), splits, &made)) { return false; }
    mesh = voxel_surface(at, made, n_grid);
    looks.clear();
    if (look.empty()) {
        for (size_t i = 0; i < mesh.vertices.size(); i++) { for (float v : { 0.75f, 0.75f, 0.75f, 0.0f, 0.7f, 1.0f }) { looks.push_back(v); } }
    } else {
        at = rows;
        if (!object_decode(OBJECT_LOOKS, at, grog3d::for_decoder(look, true), splits, &looks)) { return false; }
        for (float & v : looks) { v = 0.5f * v + 0.5f; }
    }
    for (auto & v : mesh.vertices) { v = { v[0], v[2], -v[1] }; } // here x points right, y down and z ahead; a mesh has its third side up
    LOG_INF("%s: %zu triangles\n", __func__, mesh.faces.size());
    return !mesh.faces.empty();
}
