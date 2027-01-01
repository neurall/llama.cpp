#include "../mtmd-gen-image.h"
#include "../voxel-mesh-fork.h"
#include "llama-fork.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>

// Direct3D V3: a 3D object from a picture. First VecShape makes a coarse mesh: DINOv2 reads the picture, a network makes 4096 rows, a decoder turns them into a field that says for each point of space
// on which side of the surface it lies. Ported from the code of its publisher.
// Hunyuan3D 2.1 is a network of the same kind, wider and with experts in its last layers: it makes a mesh by itself. Written from its paper and its weights.

static constexpr float VEC_EPS = 1e-6f, VEC_EPS_LAST = 1e-5f; // of the norms, of the one behind the field

using vecshape = mtmd_graph_vecshape;

std::vector<float> mtmd_graph_vecshape::time_waves(float t, int width) {
    const int n = width / 2;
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

// a row is read by the two experts that its gate likes most, each counts as much as the gate says, and by one that reads all rows
ggml_tensor * mtmd_graph_vecshape::experts(const std::string & name, ggml_tensor * x, std::vector<ggml_tensor *> & stops) const {
    static constexpr int n_used = 2;
    const int64_t width = x->ne[0], n = x->ne[1];
    ggml_tensor * part   = ggml_soft_max(ctx0, ggml_mul_mat(ctx0, weight(name + "gate.weight"), x)); // [experts, rows]
    ggml_tensor * chosen = ggml_argsort_top_k(ctx0, part, n_used);
    part = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, part, 1, part->ne[0], n), chosen), 1, n_used, n);
    auto read = [&](const std::string & layer, ggml_tensor * y) { return ggml_add_id(ctx0, ggml_mul_mat_id(ctx0, weight(name + "experts." + layer + ".weight"), y, chosen), weight(name + "experts." + layer + ".bias"), chosen); };
    stops.push_back(chosen);
    stops.push_back(ggml_gelu_erf(ctx0, read("0", ggml_reshape_3d(ctx0, x, width, 1, n))));
    stops.push_back(read("2", stops.back()));
    ggml_tensor * y = ggml_mul(ctx0, stops.back(), part);
    ggml_tensor * out = linear(name + "ff.2", ggml_gelu_erf(ctx0, linear(name + "ff.0", x)));
    for (int i = 0; i < n_used; i++) { out = ggml_add(ctx0, out, ggml_view_2d(ctx0, y, width, n, y->nb[2], i * y->nb[1])); }
    return out;
}

ggml_cgraph * mtmd_graph_vecshape::build_velocity(const std::vector<int> & n_seen) {
    make_room(n_seen.size());
    lane_rows = (int) n_seen.size();
    ggml_tensor * first = nullptr;
    std::vector<std::vector<ggml_tensor *>> stops(n_seen.size());
    std::vector<ggml_tensor *> ends;
    for (size_t j = 0; j < n_seen.size(); j++) { on_lane(j, [&](int, int) {
        const std::string top = "vec_flow.", of = j == 0 ? "" : "_1";
        ggml_tensor * x    = linear(top + "x_embedder", input(GGML_TYPE_F32, ("inp_latent" + of).c_str(), n_values, n_rows));
        ggml_tensor * seen = input(GGML_TYPE_F32, ("inp_seen" + of).c_str(), n_seen_width, n_seen[j]);
        const int64_t width = x->ne[0];
        const int n_head = (int) (width / 128);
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

            h = normed(name + "norm2", x, VEC_EPS);
            x = ggml_add(ctx0, x, has(name + "gate.weight") ? experts(name, h, stops[j]) : linear(name + "ff.2", ggml_gelu_erf(ctx0, linear(name + "ff.0", h))));
            if (il < n_all / 2) { kept.push_back(x); }
        }
        x = normed(top + "output_norm", ggml_view_2d(ctx0, x, width, n_rows, x->nb[1], x->nb[1]), VEC_EPS);
        x = ggml_neg(ctx0, linear(top + "out_proj", x));
        if (j == 0) { first = x; return; }
        ggml_set_name(x, "out_1");
        ggml_set_output(x);
        ends.push_back(x);
    }); }
    // the passes stop in turn: while the host waits for one GPU the other one has its work
    for (size_t i = 0; i < stops[0].size(); i++) {
        for (const auto & of_pass : stops) { ggml_build_forward_expand(gf, of_pass[i]); }
    }
    for (ggml_tensor * x : ends) { ggml_build_forward_expand(gf, x); }
    return finish(first);
}

ggml_cgraph * mtmd_graph_vecshape::build_rows() {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string top = "vec_decoder.";
        ggml_tensor * x = linear(top + "x_embedder", input(GGML_TYPE_F32, "inp_latent", n_values, n_rows));
        const int n_head = (int) (x->ne[0] / 64);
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
        const std::string top = "vec_decoder.field.", of = j == 0 ? "" : "_1";
        const int64_t width = weight(top + "query.weight")->ne[0];
        const int n_head = (int) (width / 64);
        ggml_tensor * rows = input(GGML_TYPE_F32, ("inp_rows" + of).c_str(), width, n_rows);
        ggml_tensor * x = linear(top + "coordinate_input", input(GGML_TYPE_F32, ("inp_waves" + of).c_str(), n_point_values, n));
        ggml_tensor * q = ggml_mul_mat(ctx0, weight(top + "query.weight"), normed(top + "coordinate_norm", x, VEC_EPS));
        const std::vector<ggml_tensor *> kv = { ggml_mul_mat(ctx0, weight(top + "key_value.weight"), normed(top + "norm0", rows, VEC_EPS)) };
        ggml_tensor * h = attention(normed(top + "query_norm", ggml_reshape_3d(ctx0, q, width / n_head, n_head, n), VEC_EPS), normed(top + "key_norm", head_first(ctx0, kv, n_head, 0, 2), VEC_EPS), head_first(ctx0, kv, n_head, 1, 2));
        x = ggml_add(ctx0, x, linear(top + "output", h));
        x = ggml_add(ctx0, x, linear(top + "ff.2", ggml_gelu_erf(ctx0, linear(top + "ff.0", normed(top + "norm1", x, VEC_EPS)))));
        x = normed(top + "outlayer.0", x, VEC_EPS_LAST);
        x = ggml_reshape_1d(ctx0, has(top + "distance.weight") ? linear(top + "distance", x) : ggml_tanh(ctx0, linear(top + "outlayer.1", x)), n); // Hunyuan3D gives the distance as it is
        if (j == 0) { first = x; return; }
        ggml_set_name(x, "out_1");
        ggml_set_output(x);
        ggml_build_forward_expand(gf, x);
    }); }
    return finish(first);
}

//
// Direct3D
//

using direct3d = mtmd_graph_direct3d;

direct3d::windows mtmd_graph_direct3d::windows_of(const std::vector<voxel> & blocks, int side, int moved) {
    windows res;
    std::map<voxel, std::vector<int32_t>> all;
    for (size_t i = 0; i < blocks.size(); i++) { all[{ (blocks[i][0] + moved) / side, (blocks[i][1] + moved) / side, (blocks[i][2] + moved) / side }].push_back((int32_t) i); }
    res.back.resize(blocks.size());
    for (const auto & [at, rows] : all) {
        res.sizes.push_back((int) rows.size());
        for (int32_t row : rows) { res.back[row] = (int32_t) res.order.size(); res.order.push_back(row); }
    }
    return res;
}

std::vector<float> mtmd_graph_direct3d::time_waves(float t) {
    static constexpr int n = n_width / 2;
    std::vector<float> res(n_width);
    for (int i = 0; i < n; i++) {
        const float angle = 1000.0f * t * std::exp(-std::log(10000.0f) * i / n);
        res[i]     = std::sin(angle);
        res[n + i] = std::cos(angle);
    }
    return res;
}

ggml_cgraph * mtmd_graph_direct3d::build_clean(const std::string & top, int n, const std::vector<int> (& sizes)[2], const std::vector<int> & n_seen) {
    make_room(n_seen.size(), 4);
    lane_rows = (int) n_seen.size();
    ggml_tensor * first = nullptr;
    for (size_t j = 0; j < n_seen.size(); j++) { on_lane(j, [&](int, int) {
        static constexpr int n_head = 16, head = n_width / n_head, half = n_width / 2;
        const std::string of = j == 0 ? "" : "_1";
        const int dims[3] = { head / 3, head / 3, head / 3 };
        ggml_tensor * given = input(GGML_TYPE_F32, ("inp_latent" + of).c_str(), weight(top + "x_embedder.weight")->ne[0], n);
        ggml_tensor * seen  = input(GGML_TYPE_F32, ("inp_seen" + of).c_str(), n_seen_width, n_seen[j]);
        ggml_tensor * time  = input(GGML_TYPE_F32, ("inp_time" + of).c_str(), n_width);
        ggml_tensor * pos[3], * order[2], * back[2];
        for (int i = 0; i < 3; i++) { pos[i] = input(GGML_TYPE_I32, ("inp_pos_" + std::to_string(i) + of).c_str(), n); }
        for (int i = 0; i < 2; i++) {
            order[i] = input(GGML_TYPE_I32, ("inp_order_" + std::to_string(i) + of).c_str(), n);
            back[i]  = input(GGML_TYPE_I32, ("inp_back_" + std::to_string(i) + of).c_str(), n);
        }
        auto matrix = [&](const std::string & name, ggml_tensor * y) { return ggml_mul_mat(ctx0, weight(name + ".weight"), y); };
        auto of_one = [&](const std::string & name, ggml_tensor * y) { return ggml_mul(ctx0, ggml_rms_norm(ctx0, y, VEC_EPS), weight(name + ".weight")); };
        auto heads  = [&](ggml_tensor * y) { return ggml_reshape_3d(ctx0, y, head, n_head, y->ne[1]); };
        auto join   = [&](std::vector<ggml_tensor *> parts) { // two and two, so no row is copied often
            while (parts.size() > 1) {
                std::vector<ggml_tensor *> next;
                for (size_t i = 0; i < parts.size(); i += 2) { next.push_back(i + 1 < parts.size() ? ggml_concat(ctx0, parts[i], parts[i + 1], 1) : parts[i]); }
                parts = std::move(next);
            }
            return parts[0];
        };
        auto rows_of   = [&](ggml_tensor * y, int from, int to) { return ggml_view_2d(ctx0, y, y->ne[0], to - from, y->nb[1], from * y->nb[1]); };
        auto in_pieces = [&](int n_piece, const std::function<ggml_tensor * (int from, int to)> & make) { // rows that know nothing of each other: less memory for what lies between
            std::vector<ggml_tensor *> parts;
            for (int from = 0; from < n; from += n_piece) { parts.push_back(make(from, std::min(n, from + n_piece))); }
            return join(parts);
        };
        auto windowed = [&](const std::string & name, ggml_tensor * y) { // half of the heads look into windows, the others into windows that stand between those
            ggml_tensor * qkv[3] = { of_one(name + "q_norm", rope(heads(matrix(name + "to_q", y)), pos, dims)), of_one(name + "k_norm", rope(heads(matrix(name + "to_k", y)), pos, dims)), heads(matrix(name + "to_v", y)) };
            ggml_tensor * out = nullptr;
            for (int i = 0; i < 2; i++) {
                ggml_tensor * sorted[3];
                for (int k = 0; k < 3; k++) { sorted[k] = ggml_get_rows(ctx0, ggml_view_2d(ctx0, qkv[k], half, n, qkv[k]->nb[2], i * half * qkv[k]->nb[0]), order[i]); }
                std::vector<ggml_tensor *> parts;
                int from = 0;
                for (int m : sizes[i]) {
                    auto part = [&](ggml_tensor * t) { return ggml_view_3d(ctx0, t, head, n_head / 2, m, head * t->nb[0], t->nb[1], from * t->nb[1]); };
                    parts.push_back(attention(part(sorted[0]), part(sorted[1]), part(sorted[2])));
                    from += m;
                }
                ggml_tensor * h = ggml_get_rows(ctx0, join(parts), back[i]);
                out = out ? ggml_concat(ctx0, out, h, 0) : h;
            }
            return linear(name + "out_proj", out);
        };

        ggml_tensor * x = linear(top + "x_embedder", given);
        time = ggml_silu(ctx0, linear(top + "t_embedder.mlp.2", ggml_gelu_erf(ctx0, linear(top + "t_embedder.mlp.0", time))));
        std::vector<ggml_tensor *> kept; // of the first half, each is read again by a layer of the second one, the last first
        int n_all = 0;
        while (has(top + "blocks." + std::to_string(n_all) + ".norm1.weight")) { n_all++; }
        for (int il = 0; il < n_all; il++) {
            const std::string name = top + "blocks." + std::to_string(il) + ".", cross = name + "attn2.";
            if (has(name + "skip_linear.weight")) {
                x = normed(name + "skip_norm", linear(name + "skip_linear", ggml_concat(ctx0, kept.back(), x, 0)), VEC_EPS);
                kept.pop_back();
            }
            ggml_tensor * mod = linear(name + "adaLN_modulation.1", time); // shift, scale and gate of the attention, then of the MLP
            auto part  = [&](int i) { return ggml_view_1d(ctx0, mod, n_width, i * n_width * mod->nb[0]); };
            auto moved = [&](ggml_tensor * y, int i) { return ggml_add(ctx0, ggml_mul(ctx0, y, ggml_scale_bias(ctx0, part(i + 1), 1.0f, 1.0f)), part(i)); };
            x = ggml_add(ctx0, x, ggml_mul(ctx0, windowed(name + "attn1.", moved(normed(name + "norm1", x, VEC_EPS), 0)), part(2)));

            ggml_tensor * h = normed(name + "norm2", x, VEC_EPS);
            h = attention(of_one(cross + "q_norm", heads(matrix(cross + "to_q", h))), of_one(cross + "k_norm", heads(matrix(cross + "to_k", seen))), heads(matrix(cross + "to_v", seen)));
            x = ggml_add(ctx0, x, linear(cross + "out_proj", h));

            x = in_pieces(16384, [&](int from, int to) {
                ggml_tensor * y = rows_of(x, from, to);
                ggml_tensor * f = linear(name + "mlp.fc2", ggml_gelu_erf(ctx0, linear(name + "mlp.fc1", moved(normed(name + "norm3", y, VEC_EPS), 3))));
                return ggml_add(ctx0, y, ggml_mul(ctx0, f, part(5)));
            });
            if (il < n_all / 2) { kept.push_back(x); }
        }

        // a few values for each voxel. The row of a block says how each of its voxels is moved and scaled
        const std::string decoder = top + "decoder.";
        const int64_t n_colours = given->ne[0] / n_cells, n_deep = weight(decoder + "input_proj.weight")->ne[1];
        static constexpr int n_piece = 4096; // suspect: blocks at once, as many as the publisher's times 4. More of them take more memory
        ggml_tensor * y = ggml_reshape_2d(ctx0, linear(decoder + "input_proj", ggml_reshape_2d(ctx0, given, n_colours, (int64_t) n_cells * n)), n_deep * n_cells, n);
        for (int il = 0; has(decoder + "res_blocks." + std::to_string(il) + ".norm1.weight"); il++) {
            const std::string name = decoder + "res_blocks." + std::to_string(il) + ".";
            auto voxels_of = [&](ggml_tensor * t) { return ggml_reshape_3d(ctx0, t, n_deep, n_cells, t->ne[1]); };
            auto blocks_of = [&](ggml_tensor * t) { return ggml_reshape_2d(ctx0, t, n_deep * n_cells, t->ne[2]); };
            auto mods = [&](int from, int to) { return ggml_reshape_4d(ctx0, linear(name + "adaLN_modulation.1", ggml_silu(ctx0, rows_of(x, from, to))), n_deep, 6, n_cells, to - from); };
            auto part = [&](ggml_tensor * mod, int i) { return ggml_view_3d(ctx0, mod, n_deep, n_cells, mod->ne[3], mod->nb[2], mod->nb[3], i * mod->nb[1]); };
            auto moved = [&](ggml_tensor * t, ggml_tensor * mod, int i) { return ggml_add(ctx0, ggml_add(ctx0, t, ggml_mul(ctx0, t, part(mod, i + 1))), part(mod, i)); };
            ggml_tensor * h = windowed(name + "attn1.", in_pieces(n_piece, [&](int from, int to) {
                return linear(name + "compact_proj", blocks_of(moved(normed(name + "norm1", voxels_of(rows_of(y, from, to)), VEC_EPS), mods(from, to), 0)));
            }));
            y = in_pieces(n_piece, [&](int from, int to) {
                ggml_tensor * mod = mods(from, to);
                ggml_tensor * t = ggml_add(ctx0, voxels_of(rows_of(y, from, to)), ggml_mul(ctx0, voxels_of(linear(name + "compact_unproj", rows_of(h, from, to))), part(mod, 2)));
                ggml_tensor * f = linear(name + "mlp.fc2", ggml_gelu_erf(ctx0, linear(name + "mlp.fc1", moved(normed(name + "norm2", t, VEC_EPS), mod, 3))));
                return blocks_of(ggml_add(ctx0, t, ggml_mul(ctx0, f, part(mod, 5))));
            });
        }
        y = linear(decoder + "final_layer.linear", normed("", ggml_reshape_2d(ctx0, y, n_deep, (int64_t) n_cells * n), VEC_EPS));
        y = ggml_clamp(ctx0, ggml_reshape_2d(ctx0, y, n_colours * n_cells, n), -1.0f, 1.0f);
        if (j == 0) { first = y; return; }
        ggml_set_name(y, "out_1");
        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);
    }); }
    return finish(first);
}

//
// mtmd_gen_image_runner
//

bool mtmd_gen_image_runner::is_vecshape() const { return model.cbx_tensors.count("v.gen.vec_flow.x_embedder.weight") > 0; }

template <typename T> static std::pair<const void *, size_t> vec_raw(const std::vector<T> & v) { return { v.data(), v.size() * sizeof(T) }; }

bool mtmd_gen_image_runner::is_hunyuan3d() const { return is_vecshape() && model.cbx_tensors.count("v.gen.vec_decoder.field.distance.weight") > 0; }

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
    const char * o = is_hunyuan3d() ? llama_moe_get_opt("object-steps") : nullptr; // Direct3D means its finer networks with it
    const int width = (int) model.cbx_tensors.at("v.gen.vec_flow.x_embedder.weight")->ne[1];
    net.waves = [width](float level) { return vecshape::time_waves(1.0f - level, width); };
    net.show  = [&](int step, int n_steps, const std::vector<float> &) { return live(step, n_steps, 0, 0, 0, nullptr); };
    if (!said("coarse shape") || !object_walk(net, { o ? std::clamp(std::atoi(o), 1, 200) : 49, 1.0f, 5.0f, 0.0f, 0, 0.0f }, x)) { return false; }

    const float spread = is_hunyuan3d() ? 1.0039506f : 0.76f;
    for (float & v : x) { v /= spread; } // the network knows the latent with a spread of 1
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

bool mtmd_gen_image_runner::is_direct3d_coloured() const { return is_direct3d() && model.cbx_tensors.count("v.gen.fine_looks.x_embedder.weight") > 0; }
bool mtmd_gen_image_runner::is_direct3d() const { return is_vecshape() && model.cbx_tensors.count("v.gen.fine_512.x_embedder.weight") > 0; }

// of the finer shapes and of the colours. Fewer are faster and less exact
static int fine_steps() {
    const char * o = llama_moe_get_opt("object-steps");
    return o ? std::clamp(std::atoi(o), 1, 100) : 15;
}

// n_grid: voxels a side
bool mtmd_gen_image_runner::object_fine(int part, const std::vector<voxel> & blocks, int n_grid, const std::vector<float> & seen, const object_steps & how, uint64_t seed, std::vector<float> & x, const std::vector<uint8_t> & taken) {
    const std::string top = mtmd_gen_image_parts()[part].prefixes[0].substr(6); // behind v.gen.
    const int n = (int) blocks.size(), side = n_grid / 16; // of a window: half of the space
    const direct3d::windows w[2] = { direct3d::windows_of(blocks, side, 0), direct3d::windows_of(blocks, side, side / 2) };
    const std::vector<int> sizes[2] = { w[0].sizes, w[1].sizes };
    std::vector<int32_t> pos[3];
    for (int i = 0; i < 3; i++) { for (const auto & b : blocks) { pos[i].push_back(b[i]); } }
    const std::vector<float> nothing(direct3d::n_seen_width, 0.0f); // without a picture its rows are zeros: all alike, so one will do
    const int n_seen = (int) (seen.size() / direct3d::n_seen_width);
    const size_t n_values = model.cbx_tensors.at("v.gen." + top + "x_embedder.weight")->ne[0] / direct3d::n_cells; // of a voxel
    const auto there_alone = [&](std::vector<float> & x) { for (size_t i = 0; i < taken.size(); i++) { if (!taken[i]) { std::fill_n(&x[i * n_values], n_values, 0.0f); } } };
    x = mtmd_gen_image_philox(seed, (size_t) n * direct3d::n_cells * n_values, 0);
    there_alone(x);
    object_net net;
    net.part   = part;
    net.n_rows = n;
    net.shape  = std::to_string(n) + " blocks of " + std::to_string(n_grid) + " voxels a side";
    std::string cut; // two things with as many blocks can stand in other windows
    for (const auto & s : sizes) { for (int m : s) { cut += " " + std::to_string(m); } }
    net.shape += ", windows " + std::to_string(std::hash<std::string>()(cut) % 1000000);
    net.builds = [&](bool with, bool without) {
        std::vector<int> passes;
        if (with) { passes.push_back(n_seen); }
        if (without) { passes.push_back(1); }
        return [this, passes, top, n, &sizes]() {
            auto g = std::make_unique<direct3d>(weights);
            set_lanes(*g);
            ggml_cgraph * gf = g->build_clean(top, n, sizes, passes);
            graph = std::move(g);
            return gf;
        };
    };
    net.give = [&](const std::string & of, bool with, const std::vector<float> & now, const std::vector<float> & time) {
        inputs res = { { "inp_latent" + of, vec_raw(now) }, { "inp_seen" + of, vec_raw(with ? seen : nothing) }, { "inp_time" + of, vec_raw(time) } };
        for (int i = 0; i < 3; i++) { res.push_back({ "inp_pos_" + std::to_string(i) + of, vec_raw(pos[i]) }); }
        for (int i = 0; i < 2; i++) { res.push_back({ "inp_order_" + std::to_string(i) + of, vec_raw(w[i].order) }); res.push_back({ "inp_back_" + std::to_string(i) + of, vec_raw(w[i].back) }); }
        return res;
    };
    net.waves  = [](float level) { return direct3d::time_waves(1.0f - level); };
    net.show   = [&](int step, int n_steps, const std::vector<float> &) { return live(step, n_steps, 0, 0, 0, nullptr); };
    net.renews = [&](int step, float next, std::vector<float> & made, std::vector<float> & x) { // noise again, less of it
        const auto noise = next > 0.0f ? mtmd_gen_image_philox(seed, made.size(), step + 1) : std::vector<float>(made.size(), 0.0f);
        for (size_t i = 0; i < x.size(); i++) { x[i] = (1.0f - next) * std::clamp(made[i], -1.0f, 1.0f) + next * noise[i]; }
        there_alone(x);
    };
    return object_walk(net, how, x);
}

bool mtmd_gen_image_runner::make_finer(const std::vector<float> (& patches)[2], uint64_t seed, const std::function<bool(const char *)> & said, voxel_mesh & mesh) {
    static constexpr struct { int part, n_grid; float level; } stages[] = { { FINE_512, 512, 0.1f }, { FINE_1024, 1024, 0.0f } };
    for (int i = 0; i < 2; i++) {
        const auto begun = std::chrono::steady_clock::now();
        const auto & s = stages[i];
        std::vector<voxel> blocks;
        for (float size = 0.95f; blocks.empty() || blocks.size() > direct3d::n_most; size *= 0.99f) {
            mesh_fit(mesh, size);
            blocks = mesh_blocks(mesh, s.n_grid, direct3d::n_block);
            if (blocks.empty()) { LOG_ERR("%s: the coarse shape touches no voxel\n", __func__); return false; }
        }
        std::vector<float> seen, x;
        if (!said("looking at the picture") || !object_see(patches[i], s.n_grid / 16, s.n_grid / 16, seen, { 4, 8, 16, 32 })) { return false; }
        if (!said(i == 0 ? "finer shape" : "finest shape") || !object_fine(s.part, blocks, s.n_grid, seen, { fine_steps(), 1.0f, 4.0f, 0.0f, 0, 0.1f, 0.9f }, seed + i + 1, x)) { return false; }
        mesh = surface_of_blocks(blocks, x, s.n_grid, direct3d::n_block, s.level); // shortcut: holes stay, close them when a thing is seen with some
        LOG_INF("%s: %zu triangles from %zu blocks of a grid of %d, %.0f ms\n", __func__, mesh.faces.size(), blocks.size(), s.n_grid, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begun).count());
        if (mesh.faces.empty()) { LOG_ERR("%s: no surface came out\n", __func__); return false; }
    }
    return true;
}

bool mtmd_gen_image_runner::make_coloured(const std::vector<float> & patches, uint64_t seed, const std::function<bool(const char *)> & said, const voxel_mesh & mesh, std::vector<float> & looks) {
    static constexpr int n_grid = 1024, n_block = direct3d::n_block;
    voxel_mesh fit = mesh;
    mesh_fit(fit, 0.99999f);
    for (auto & v : fit.vertices) { for (float & x : v) { x += 0.5f; } }
    const auto at = mesh_voxels(fit, n_grid);
    std::vector<voxel> blocks;
    for (const auto & v : at) { blocks.push_back({ v[0] / n_block, v[1] / n_block, v[2] / n_block }); }
    std::sort(blocks.begin(), blocks.end());
    blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
    std::vector<uint8_t> taken(blocks.size() * direct3d::n_cells, 0);
    std::vector<size_t> slots(at.size());
    const voxel_index index(blocks);
    for (size_t i = 0; i < at.size(); i++) {
        const auto & v = at[i];
        slots[i] = (size_t) index.find({ v[0] / n_block, v[1] / n_block, v[2] / n_block }) * direct3d::n_cells + (v[0] % n_block * n_block + v[1] % n_block) * n_block + v[2] % n_block;
        taken[slots[i]] = 1;
    }
    LOG_INF("%s: %zu voxels on the surface, in %zu blocks\n", __func__, at.size(), blocks.size());
    std::vector<float> seen, x;
    if (!said("looking at the picture") || !object_see(patches, n_grid / 16, n_grid / 16, seen, { 4, 8, 16, 32 })) { return false; }
    if (!said("colours") || !object_fine(FINE_LOOKS, blocks, n_grid, seen, { fine_steps(), 2.0f, 2.0f, 0.0f, 0, 0.1f, 0.9f }, seed, x, taken)) { return false; }
    std::vector<float> values(3 * at.size());
    for (size_t i = 0; i < at.size(); i++) { for (int c = 0; c < 3; c++) { values[3 * i + c] = 0.5f * x[3 * slots[i] + c] + 0.5f; } }
    const voxel_index surface(at);
    looks.resize(3 * mesh.vertices.size());
    // shortcut: the two sides of a very thin part share their colours, look at the normals when one is seen
    voxel_threads(mesh.vertices.size(), [&](size_t from, size_t to) {
        for (size_t i = from; i < to; i++) { const auto & v = fit.vertices[i]; voxel_look(surface, values, 3, { v[0] * n_grid, v[1] * n_grid, v[2] * n_grid }, &looks[3 * i]); }
    });
    return true;
}
