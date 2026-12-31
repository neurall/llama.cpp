#include "../mtmd-gen-image.h"
#include "../voxel-mesh-fork.h"

#include <chrono>
#include <cmath>

// Direct3D V3: a 3D object from a picture. First VecShape makes a coarse mesh: DINOv2 reads the picture, a network makes 4096 rows, a decoder turns them into a field that says for each point of space
// on which side of the surface it lies. Ported from the code of its publisher.

static constexpr float VEC_EPS = 1e-6f, VEC_EPS_LAST = 1e-5f; // of the norms, of the one behind the field

using vecshape = mtmd_graph_vecshape;

std::vector<float> mtmd_graph_vecshape::time_waves(float t) {
    static constexpr int n = 1536;
    std::vector<float> res(2 * n);
    for (int i = 0; i < n; i++) {
        const float angle = t * std::exp(-std::log(10000.0f) * i / n);
        res[i]     = std::sin(angle);
        res[n + i] = std::cos(angle);
    }
    return res;
}

std::vector<float> mtmd_graph_vecshape::point_waves(const std::array<float, 3> * points, size_t n) {
    static constexpr int n_waves = 8;
    std::vector<float> res(n * n_point_values);
    voxel_threads(n, [&](size_t from, size_t to) {
        for (size_t i = from; i < to; i++) {
            float * out = &res[i * n_point_values];
            for (int c = 0; c < 3; c++) {
                out[c] = points[i][c];
                for (int k = 0; k < n_waves; k++) {
                    const float angle = points[i][c] * (float) (1 << k);
                    out[3 + c * n_waves + k]               = std::sin(angle);
                    out[3 + 3 * n_waves + c * n_waves + k] = std::cos(angle);
                }
            }
        }
    });
    return res;
}

ggml_tensor * mtmd_graph_vecshape::head_first(ggml_context * ctx0, const std::vector<ggml_tensor *> & parts, int n_heads, int i, int n_parts) {
    ggml_tensor * all = parts[0];
    for (size_t j = 1; j < parts.size(); j++) { all = ggml_concat(ctx0, all, parts[j], 0); }
    const int64_t head = all->ne[0] / n_heads / n_parts;
    return ggml_cont(ctx0, ggml_view_3d(ctx0, all, head, n_heads, all->ne[1], n_parts * head * all->nb[0], all->nb[1], i * head * all->nb[0]));
}

ggml_cgraph * mtmd_graph_vecshape::build_seen() {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        static constexpr int n_head = 16;
        const std::string top = "vec_eye.", eye = top + "embeddings.";
        ggml_tensor * x = linear(eye + "patch_embeddings.projection", input(GGML_TYPE_F32, "inp_patches", 3 * n_patch_side * n_patch_side, n_patches));
        const int64_t width = x->ne[0];
        x = ggml_concat(ctx0, ggml_reshape_2d(ctx0, weight(eye + "cls_token"), width, 1), x, 1);
        x = ggml_add(ctx0, x, ggml_reshape_2d(ctx0, weight(eye + "position_embeddings"), width, n_seen));
        auto heads = [&](ggml_tensor * y) { return ggml_reshape_3d(ctx0, y, width / n_head, n_head, n_seen); };
        for (int il = 0; has(top + "encoder.layer." + std::to_string(il) + ".norm1.weight"); il++) {
            const std::string name = top + "encoder.layer." + std::to_string(il) + ".", self = name + "attention.attention.";
            ggml_tensor * h = normed(name + "norm1", x, VEC_EPS);
            h = attention(heads(linear(self + "query", h)), heads(linear(self + "key", h)), heads(linear(self + "value", h)));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, linear(name + "attention.output.dense", h), weight(name + "layer_scale1.lambda1")));
            h = linear(name + "mlp.fc2", ggml_gelu_erf(ctx0, linear(name + "mlp.fc1", normed(name + "norm2", x, VEC_EPS))));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, h, weight(name + "layer_scale2.lambda1")));
        }
        out = normed(top + "layernorm", x, VEC_EPS);
    });
    return finish(out);
}

ggml_cgraph * mtmd_graph_vecshape::build_velocity(const std::vector<int> & n_seen) {
    make_room(n_seen.size());
    lane_rows = (int) n_seen.size();
    ggml_tensor * first = nullptr;
    for (size_t j = 0; j < n_seen.size(); j++) { on_lane(j, [&](int, int) {
        static constexpr int n_head = 24;
        const std::string top = "vec_flow.", of = j == 0 ? "" : "_1";
        ggml_tensor * x    = linear(top + "x_embedder", input(GGML_TYPE_F32, ("inp_latent" + of).c_str(), n_values, n_rows));
        ggml_tensor * seen = input(GGML_TYPE_F32, ("inp_seen" + of).c_str(), n_seen_width, n_seen[j]);
        const int64_t width = x->ne[0];
        ggml_tensor * time = linear(top + "t_embedder.mlp.2", ggml_gelu_erf(ctx0, linear(top + "t_embedder.mlp.0", input(GGML_TYPE_F32, ("inp_time" + of).c_str(), width))));
        x = ggml_concat(ctx0, ggml_reshape_2d(ctx0, time, width, 1), x, 1);
        auto matrix = [&](const std::string & name, ggml_tensor * y) { return ggml_mul_mat(ctx0, weight(name + ".weight"), y); };
        auto of_one = [&](const std::string & name, ggml_tensor * y) { return ggml_mul(ctx0, ggml_rms_norm(ctx0, y, VEC_EPS), weight(name + ".weight")); };
        std::vector<ggml_tensor *> kept; // of the first half, each is read again by a layer of the second one, the last first
        int n_all = 0;
        while (has(top + "layers." + std::to_string(n_all) + ".norm0.weight")) { n_all++; }
        for (int il = 0; il < n_all; il++) {
            const std::string name = top + "layers." + std::to_string(il) + ".", self = name + "self_attn.", cross = name + "cross_attn.";
            if (has(name + "skip_linear.weight")) {
                x = normed(name + "skip_norm", linear(name + "skip_linear", ggml_concat(ctx0, kept.back(), x, 0)), VEC_EPS);
                kept.pop_back();
            }
            ggml_tensor * h = normed(name + "norm0", x, VEC_EPS);
            const std::vector<ggml_tensor *> qkv = { ggml_concat(ctx0, ggml_concat(ctx0, matrix(self + "query", h), matrix(self + "key", h), 0), matrix(self + "value", h), 0) };
            h = attention(of_one(self + "query_norm", head_first(ctx0, qkv, n_head, 0, 3)), of_one(self + "key_norm", head_first(ctx0, qkv, n_head, 1, 3)), head_first(ctx0, qkv, n_head, 2, 3));
            x = ggml_add(ctx0, x, linear(self + "output", h));

            h = normed(name + "norm1", x, VEC_EPS);
            const std::vector<ggml_tensor *> kv = { ggml_concat(ctx0, matrix(cross + "key", seen), matrix(cross + "value", seen), 0) };
            h = attention(of_one(cross + "query_norm", ggml_reshape_3d(ctx0, matrix(cross + "query", h), width / n_head, n_head, h->ne[1])), of_one(cross + "key_norm", head_first(ctx0, kv, n_head, 0, 2)), head_first(ctx0, kv, n_head, 1, 2));
            x = ggml_add(ctx0, x, linear(cross + "output", h));

            x = ggml_add(ctx0, x, linear(name + "ff.2", ggml_gelu_erf(ctx0, linear(name + "ff.0", normed(name + "norm2", x, VEC_EPS)))));
            if (il < n_all / 2) { kept.push_back(x); }
        }
        x = normed(top + "output_norm", ggml_view_2d(ctx0, x, width, n_rows, x->nb[1], x->nb[1]), VEC_EPS);
        x = ggml_neg(ctx0, linear(top + "out_proj", x));
        if (j == 0) { first = x; return; }
        ggml_set_name(x, "out_1");
        ggml_set_output(x);
        ggml_build_forward_expand(gf, x);
    }); }
    return finish(first);
}

ggml_cgraph * mtmd_graph_vecshape::build_rows() {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        static constexpr int n_head = 24;
        const std::string top = "vec_decoder.";
        ggml_tensor * x = linear(top + "x_embedder", input(GGML_TYPE_F32, "inp_latent", n_values, n_rows));
        for (int il = 0; has(top + "transformer." + std::to_string(il) + ".packed.weight"); il++) {
            const std::string name = top + "transformer." + std::to_string(il) + ".";
            const std::vector<ggml_tensor *> qkv = { ggml_mul_mat(ctx0, weight(name + "packed.weight"), normed(name + "attention_norm", x, VEC_EPS)) };
            ggml_tensor * h = attention(normed(name + "query_norm", head_first(ctx0, qkv, n_head, 0, 3), VEC_EPS), normed(name + "key_norm", head_first(ctx0, qkv, n_head, 1, 3), VEC_EPS), head_first(ctx0, qkv, n_head, 2, 3));
            x = ggml_add(ctx0, x, linear(name + "output", h));
            x = ggml_add(ctx0, x, linear(name + "ff.2", ggml_gelu_erf(ctx0, linear(name + "ff.0", normed(name + "ff_norm", x, VEC_EPS)))));
        }
        out = x;
    });
    return finish(out);
}

// each point reads all rows. The publisher lets the points of a region read a third of them, those with the largest scores, to save time
ggml_cgraph * mtmd_graph_vecshape::build_field(int n, int n_tiles) {
    make_room(n_tiles);
    lane_rows = n_tiles;
    ggml_tensor * first = nullptr;
    for (int j = 0; j < n_tiles; j++) { on_lane(j, [&](int, int) {
        static constexpr int n_head = 24;
        const std::string top = "vec_decoder.field.", of = j == 0 ? "" : "_1";
        ggml_tensor * rows = input(GGML_TYPE_F32, ("inp_rows" + of).c_str(), n_field_width, n_rows);
        ggml_tensor * x = linear(top + "coordinate_input", input(GGML_TYPE_F32, ("inp_waves" + of).c_str(), n_point_values, n));
        ggml_tensor * q = ggml_mul_mat(ctx0, weight(top + "query.weight"), normed(top + "coordinate_norm", x, VEC_EPS));
        const std::vector<ggml_tensor *> kv = { ggml_mul_mat(ctx0, weight(top + "key_value.weight"), normed(top + "norm0", rows, VEC_EPS)) };
        ggml_tensor * h = attention(normed(top + "query_norm", ggml_reshape_3d(ctx0, q, n_field_width / n_head, n_head, n), VEC_EPS), normed(top + "key_norm", head_first(ctx0, kv, n_head, 0, 2), VEC_EPS), head_first(ctx0, kv, n_head, 1, 2));
        x = ggml_add(ctx0, x, linear(top + "output", h));
        x = ggml_add(ctx0, x, linear(top + "ff.2", ggml_gelu_erf(ctx0, linear(top + "ff.0", normed(top + "norm1", x, VEC_EPS)))));
        x = ggml_reshape_1d(ctx0, ggml_tanh(ctx0, linear(top + "outlayer.1", normed(top + "outlayer.0", x, VEC_EPS_LAST))), n);
        if (j == 0) { first = x; return; }
        ggml_set_name(x, "out_1");
        ggml_set_output(x);
        ggml_build_forward_expand(gf, x);
    }); }
    return finish(first);
}

//
// mtmd_gen_image_runner
//

bool mtmd_gen_image_runner::is_vecshape() const { return model.cbx_tensors.count("v.gen.vec_flow.x_embedder.weight") > 0; }

template <typename T> static std::pair<const void *, size_t> vec_raw(const std::vector<T> & v) { return { v.data(), v.size() * sizeof(T) }; }

bool mtmd_gen_image_runner::make_shape(const std::vector<float> & patches, uint64_t seed, const std::function<bool(const char *)> & said, voxel_mesh & mesh) {
    const auto begun = std::chrono::steady_clock::now();
    auto made_by = [&](const std::function<ggml_cgraph * (vecshape &)> & build) {
        return [this, build]() {
            auto g = std::make_unique<vecshape>(weights);
            set_lanes(*g);
            ggml_cgraph * gf = build(*g);
            graph = std::move(g);
            return gf;
        };
    };
    std::vector<float> seen, rows;
    if (!said("looking at the picture") || !run_part(VEC_EYE, "all rows", made_by([](vecshape & g) { return g.build_seen(); }), { { "inp_patches", vec_raw(patches) } }, seen) ||
            !mtmd_gen_image_numbers("the encoded picture", seen)) { return false; }

    auto x = mtmd_gen_image_philox(seed, vecshape::n_rows * vecshape::n_values, 0);
    const std::vector<float> nothing(vecshape::n_seen_width, 0.0f); // without a picture its rows are zeros: all alike, so one will do
    object_net net;
    net.part   = VEC_FLOW;
    net.n_rows = vecshape::n_rows;
    net.shape  = "coarse shape";
    net.builds = [&](bool with, bool without) {
        std::vector<int> passes;
        if (with) { passes.push_back(vecshape::n_seen); }
        if (without) { passes.push_back(1); }
        return made_by([passes](vecshape & g) { return g.build_velocity(passes); });
    };
    net.give = [&](const std::string & of, bool with, const std::vector<float> & now, const std::vector<float> & time) {
        return inputs{ { "inp_latent" + of, vec_raw(now) }, { "inp_seen" + of, vec_raw(with ? seen : nothing) }, { "inp_time" + of, vec_raw(time) } };
    };
    net.waves = [](float level) { return vecshape::time_waves(1.0f - level); };
    net.show  = [&](int step, int n_steps, const std::vector<float> &) { return live(step, n_steps, 0, 0, 0, nullptr); };
    if (!said("coarse shape") || !object_walk(net, { 49, 1.0f, 5.0f, 0.0f, 0, 0.0f }, x)) { return false; }

    for (float & v : x) { v /= 0.76f; } // the network knows the latent with a spread of 1
    if (!said("surface") || !run_part(VEC_DECODER, "all rows", made_by([](vecshape & g) { return g.build_rows(); }), { { "inp_latent", vec_raw(x) } }, rows) || !mtmd_gen_image_numbers("rows of the field", rows)) { return false; }

    static constexpr size_t n_tile = 65536; // suspect: points at once. More of them take memory for their rows, fewer more passes
    size_t n_asked = 0;
    const auto ask = [&](const std::vector<std::array<float, 3>> & points, std::vector<float> & values) {
        const size_t n = std::min(points.size(), n_tile), n_tiles = (points.size() + n - 1) / n;
        n_asked += points.size();
        values.resize(points.size());
        std::vector<float> waves[2];
        auto from = [&](size_t i) { return std::min(i * n, points.size() - n); }; // the last tile begins earlier, so all are of one size
        return run_tiles("field at " + std::to_string(n) + " points", [&](int n_at_once) { return made_by([n, n_at_once](vecshape & g) { return g.build_field((int) n, n_at_once); }); }, n_tiles, [&](size_t i, int slot) {
            waves[slot] = vecshape::point_waves(&points[from(i)], n);
            return inputs{ { "inp_rows", vec_raw(rows) }, { "inp_waves", vec_raw(waves[slot]) } };
        }, [&](size_t i, const std::vector<float> & made) { std::copy(made.begin(), made.end(), values.begin() + from(i)); }, true, VEC_DECODER) && said("surface");
    };
    if (!surface_of_field(ask, 64, 3, 1.01f, 0.95f, mesh)) { return false; }
    LOG_INF("%s: %zu triangles of the coarse shape, the field asked at %zu points, %.0f ms\n", __func__, mesh.faces.size(), n_asked, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begun).count());
    if (mesh.faces.empty()) { LOG_ERR("%s: the model saw no object in the picture\n", __func__); }
    return !mesh.faces.empty();
}
