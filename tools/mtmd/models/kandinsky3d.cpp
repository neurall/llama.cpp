#include "../mtmd-gen-image.h"
#include "../voxel-lattice-fork.h"
#include "llama-fork.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <random>

// Kandinsky3D: a mesh from a picture in two rounds. In each DINOv3 reads the picture, a network makes rows that stand at places in space and a decoder turns them into voxels near the surface, halves these three times
// and says for the corners of the smallest ones on which side of the surface they lie. In the first round the places are a lattice through all of space, in the second one they lie on the first mesh.
// Ported from the code of its publisher.

using kan = mtmd_graph_kandinsky3d;

static constexpr float KAN_EPS = 1e-6f;
static constexpr int   KAN_HEADS = 12, KAN_HEAD = 48, KAN_DIMS[] = { 768, 384, 192, 96 }; // of the network; values of a head in the decoder, and of a voxel in each of its levels

// the inputs of a graph are read where they lie
template <typename T> static std::pair<const void *, size_t> kan_raw(const std::vector<T> & v) { return { v.data(), v.size() * sizeof(T) }; }
template <typename T> static std::pair<const void *, size_t> kan_raw(std::vector<T> && v) = delete;
struct kan_hold { // those that are made on the way, as long as this is there
    std::vector<std::shared_ptr<void>> all;
    template <typename T> std::pair<const void *, size_t> operator()(std::vector<T> v) {
        auto p = std::make_shared<std::vector<T>>(std::move(v));
        all.push_back(p);
        return kan_raw(*p);
    }
};

static double kan_ms(std::chrono::steady_clock::time_point since) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since).count(); }

std::vector<float> mtmd_graph_kandinsky3d::time_waves(float t) {
    static constexpr int n = 512;
    std::vector<float> res(n);
    for (int i = 0; i < n / 2; i++) {
        const double angle = t * 10000.0 * std::exp(-std::log(10000.0) * 2 * i / n);
        res[i]         = (float) (std::sqrt(2.0) * std::cos(angle));
        res[n / 2 + i] = (float) (std::sqrt(2.0) * std::sin(angle));
    }
    return res;
}

std::vector<float> mtmd_graph_kandinsky3d::place_waves(const std::vector<std::array<float, 3>> & places, int n_waves, float fastest) {
    const size_t width = 3 + 6 * n_waves;
    std::vector<float> res(places.size() * width);
    voxel_threads(places.size(), [&](size_t from, size_t to) {
        for (size_t i = from; i < to; i++) {
            float * out = &res[i * width];
            for (int c = 0; c < 3; c++) {
                out[c] = places[i][c];
                for (int k = 0; k < n_waves; k++) {
                    const float angle = places[i][c] * std::pow(fastest, (float) k / n_waves);
                    out[3 + 2 * c * n_waves + k]           = std::sin(angle);
                    out[3 + (2 * c + 1) * n_waves + k]     = std::cos(angle);
                }
            }
        }
    });
    return res;
}

std::vector<voxel> mtmd_graph_kandinsky3d::lattice() {
    std::vector<voxel> res;
    for (int from : { -14, -15 }) { // the corners between the cells of a grid of 16, then their middles
        for (int x = from; x <= -from; x += 2) { for (int y = from; y <= -from; y += 2) { for (int z = from; z <= -from; z += 2) { res.push_back({ x, y, z }); } } }
    }
    return res;
}

std::vector<float> mtmd_graph_kandinsky3d::offset_table() {
    std::vector<float> res; // the reference eases ways longer than 4.6 halves of a voxel along an axis: from a corner none is
    for (const auto & at : corner_reach()) {
        float p[3], squares = 0.0f;
        std::vector<float> row;
        for (int c = 0; c < 3; c++) {
            p[c] = at[c] / std::sqrt(3.0f);
            squares += p[c] * p[c];
            row.push_back(p[c]);
        }
        for (float v : p) { for (int i = 0; i < 5; i++) { row.push_back(std::sin(v * (1 << i))); row.push_back(std::cos(v * (1 << i))); } }
        row.push_back(std::sqrt(squares));
        row.push_back(squares);
        row.resize(n_offset_values, 0.0f);
        res.insert(res.end(), row.begin(), row.end());
    }
    return res;
}

// n_out values from the row `from` on of what the layer gives
ggml_tensor * mtmd_graph_kandinsky3d::part(const std::string & name, ggml_tensor * x, int64_t from, int64_t n_out) const {
    ggml_tensor * w = weight(name + ".weight");
    x = ggml_mul_mat(ctx0, ggml_view_2d(ctx0, w, w->ne[0], n_out, w->nb[1], from * w->nb[1]), x);
    if (!has(name + ".bias")) { return x; }
    ggml_tensor * b = weight(name + ".bias");
    return ggml_add(ctx0, x, ggml_view_1d(ctx0, b, n_out, from * b->nb[0]));
}

ggml_tensor * mtmd_graph_kandinsky3d::all(const std::string & name, ggml_tensor * x) const { return part(name, x, 0, weight(name + ".weight")->ne[1]); }

ggml_tensor * mtmd_graph_kandinsky3d::one_plus(ggml_tensor * x) const { return ggml_scale_bias(ctx0, x, 1.0f, 1.0f); }

ggml_tensor * mtmd_graph_kandinsky3d::scaled(const std::string & name, ggml_tensor * x) const { return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, KAN_EPS), one_plus(weight(name + ".scale"))); }

ggml_tensor * mtmd_graph_kandinsky3d::added(const std::string & name, ggml_tensor * x, ggml_tensor * y) const { return ggml_add(ctx0, x, ggml_mul(ctx0, ggml_rms_norm(ctx0, y, KAN_EPS), weight(name + ".scale"))); }

ggml_tensor * mtmd_graph_kandinsky3d::shifted(const std::string & name, ggml_tensor * x) const { return ggml_add(ctx0, ggml_mul(ctx0, ggml_norm(ctx0, x, KAN_EPS), one_plus(weight(name + ".scale"))), weight(name + ".shift")); }

// y: [heads * head, rows]. strength: of a head without what was learned
ggml_tensor * mtmd_graph_kandinsky3d::heads(ggml_tensor * y, const std::string & scale, float strength) const {
    ggml_tensor * s = weight(scale);
    y = ggml_reshape_3d(ctx0, y, s->ne[0], s->ne[1], y->ne[1]);
    return ggml_mul(ctx0, ggml_rms_norm(ctx0, y, KAN_EPS), ggml_scale_bias(ctx0, s, 1.0f, std::sqrt(strength / std::sqrt((float) s->ne[0]))));
}

// attention of heads of any size. The kernels of the GPUs know these sizes only: zeros behind the values change nothing but the scale
ggml_tensor * mtmd_graph_kandinsky3d::padded(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v) const {
    const int64_t head = q->ne[0], n_heads = q->ne[1], n = q->ne[2];
    int wide = 0;
    for (int size : {64, 72, 80, 96, 112, 128, 160}) { if (wide == 0 && size >= head) { wide = size; } }
    GGML_ASSERT(wide > 0);
    if (wide == head) { return attention(q, k, v); }
    auto pad = [&](ggml_tensor * x) { return ggml_pad(ctx0, x, (int) (wide - head), 0, 0, 0); };
    ggml_tensor * out = attention(pad(ggml_scale(ctx0, q, std::sqrt((float) wide / head))), pad(k), pad(v));
    out = ggml_view_3d(ctx0, out, head, n_heads, n, wide * out->nb[0], out->nb[1], 0);
    return ggml_cont_2d(ctx0, out, head * n_heads, n);
}

// each of the axes turns as many values of a head, those of a pair lie half of them apart
ggml_tensor * mtmd_graph_kandinsky3d::turned(ggml_tensor * x, const std::vector<ggml_tensor *> & pos, float base, float scale) const {
    const int n = (int) (x->ne[0] / pos.size());
    for (size_t i = 0; i < pos.size(); i++) {
        x = ggml_rope_ext(ctx0, x, pos[i], nullptr, n, GGML_ROPE_TYPE_NEOX, 0, base, scale, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_rope_set_offset(x, (int) i * n);
    }
    return x;
}

ggml_tensor * mtmd_graph_kandinsky3d::mlp(const std::string & in, const std::string & out, ggml_tensor * x) const {
    const int64_t n = weight(in + ".weight")->ne[1] / 2;
    return all(out, ggml_swiglu_split(ctx0, part(in, x, n, n), part(in, x, 0, n)));
}

ggml_tensor * mtmd_graph_kandinsky3d::reads(const std::string & name, ggml_tensor * x, ggml_tensor * rows) const {
    ggml_tensor * from = scaled(name + "kvnorm", rows), * q = all(name + "qmap", scaled(name + "qnorm", x));
    const int64_t width = q->ne[0];
    ggml_tensor * k = heads(part(name + "kvmap", from, 0, width), name + "qk_norm.kscale", 20.0f), * v = ggml_reshape_3d(ctx0, part(name + "kvmap", from, width, width), KAN_HEAD, width / KAN_HEAD, rows->ne[1]);
    x = added(name + "resnorm", x, all(name + "out", padded(heads(q, name + "qk_norm.qscale", 20.0f), k, v)));
    return added(name + "ffn_resnorm", x, mlp(name + "ffn.ffn0", name + "ffn.ffn1", scaled(name + "ffn.norm", x)));
}

// one block of the network. seen: the rows of the picture, they change too in the first half of the blocks
void mtmd_graph_kandinsky3d::block(const std::string & name, ggml_tensor *& x, ggml_tensor *& seen, ggml_tensor * time, const std::vector<ggml_tensor *> & pos, const std::vector<ggml_tensor *> & pos_seen, float base, float scale_seen) const {
    const bool pair = has(name + "cond_out.weight");
    const int64_t width = x->ne[0], head = width / KAN_HEADS, width_seen = pair ? KAN_HEADS * weight(name + "qscale_cond")->ne[0] : 0;
    auto changed = [&](const std::string & mod, ggml_tensor * y) { return ggml_add(ctx0, ggml_mul(ctx0, ggml_rms_norm(ctx0, y, KAN_EPS), one_plus(part(mod, time, width, width))), part(mod, time, 0, width)); };
    auto ended   = [&](const std::string & mod, ggml_tensor * y, ggml_tensor * more) { return ggml_add(ctx0, y, ggml_mul(ctx0, ggml_rms_norm(ctx0, more, KAN_EPS), ggml_tanh(ctx0, part(mod, time, 2 * width, width)))); };
    ggml_tensor * h = changed(name + "obj_mod", x), * s = changed(name + "cond_mod", seen);
    int64_t at = 0, at_seen = 0;
    auto of_x    = [&](int64_t n) { at += n;      return part(name + "obj_in",  h, at - n,      n); };
    auto of_seen = [&](int64_t n) { at_seen += n; return part(name + "cond_in", s, at_seen - n, n); };
    auto as_heads = [&](ggml_tensor * y, int64_t head) { return ggml_reshape_3d(ctx0, y, head, KAN_HEADS, y->ne[1]); };

    ggml_tensor * q = turned(heads(of_x(width), name + "qscale", 25.0f), pos, base), * k = turned(heads(of_x(width), name + "kscale", 25.0f), pos, base);
    ggml_tensor * self = padded(q, k, as_heads(of_x(width), head));
    ggml_tensor * q_cross = heads(of_x(width), name + "cross_qscale", 25.0f), * k_back = nullptr, * v_back = nullptr, * self_seen = nullptr, * q_back = nullptr;
    if (pair) {
        k_back = heads(of_x(width_seen), name + "cond_cross_kscale", 25.0f);
        v_back = as_heads(of_x(width_seen), width_seen / KAN_HEADS);
        ggml_tensor * q = turned(heads(of_seen(width_seen), name + "qscale_cond", 25.0f), pos_seen, base, scale_seen), * k = turned(heads(of_seen(width_seen), name + "kscale_cond", 25.0f), pos_seen, base, scale_seen);
        self_seen = padded(q, k, as_heads(of_seen(width_seen), width_seen / KAN_HEADS));
        q_back    = heads(of_seen(width_seen), name + "cond_cross_qscale", 25.0f);
    }
    ggml_tensor * k_cross = heads(of_seen(width), name + "cross_kscale", 25.0f);
    ggml_tensor * cross = padded(q_cross, k_cross, as_heads(of_seen(width), head));
    ggml_tensor * gate = of_x(4 * width), * value = of_x(4 * width);
    x = ended(name + "obj_mod", x, all(name + "out", ggml_concat(ctx0, ggml_concat(ctx0, self, cross, 0), ggml_swiglu_split(ctx0, gate, value), 0)));
    if (pair) {
        ggml_tensor * gate = of_seen(6 * width_seen), * value = of_seen(6 * width_seen);
        seen = ended(name + "cond_mod", seen, all(name + "cond_out", ggml_concat(ctx0, ggml_concat(ctx0, self_seen, padded(q_back, k_back, v_back), 0), ggml_swiglu_split(ctx0, gate, value), 0)));
    }
}

ggml_cgraph * mtmd_graph_kandinsky3d::build_velocity(const std::string & top, int n_rows, const std::vector<int> & n_seen, int n_side) {
    make_room(n_seen.size());
    lane_rows = (int) n_seen.size();
    ggml_tensor * first = nullptr;
    for (size_t j = 0; j < n_seen.size(); j++) { on_lane(j, [&](int, int) {
        const std::string of = j == 0 ? "" : "_1";
        const int64_t n_values = weight(top + "patchify.weight")->ne[0];
        const bool fine = n_values == n_values_fine;
        const float base = fine ? 256.0f : 64.0f; // the finer the places the faster they turn
        auto places = [&](const std::string & name, int n_axes, int64_t n) {
            std::vector<ggml_tensor *> res;
            for (int i = 0; i < n_axes; i++) { res.push_back(input(GGML_TYPE_I32, (name + std::to_string(i) + of).c_str(), n)); }
            return res;
        };
        ggml_tensor * x    = all(top + "patchify", input(GGML_TYPE_F32, ("inp_latent" + of).c_str(), n_values, n_rows));
        ggml_tensor * seen = all(top + "image_map", ggml_norm(ctx0, input(GGML_TYPE_F32, ("inp_seen" + of).c_str(), n_seen_width, n_seen[j]), KAN_EPS));
        ggml_tensor * time = all(top + "time_embed0", input(GGML_TYPE_F32, ("inp_time" + of).c_str(), 512));
        time = ggml_silu(ctx0, all(top + "time_embed1", ggml_silu(ctx0, time)));
        const auto pos = places("inp_pos_", 3, n_rows), pos_seen = places("inp_at_", 2, n_seen[j]);
        for (int il = 0; has(top + "blocks." + std::to_string(il) + ".out.weight"); il++) {
            block(top + "blocks." + std::to_string(il) + ".", x, seen, time, pos, pos_seen, base, base / 4.0f / n_side);
        }
        x = ggml_add(ctx0, ggml_mul(ctx0, ggml_norm(ctx0, x, KAN_EPS), one_plus(all(top + "out_scale", time))), all(top + "out_shift", time));
        x = all(top + "unpatchify", x);
        if (j == 0) { first = x; return; }
        ggml_set_name(x, "out_1");
        ggml_set_output(x);
        ggml_build_forward_expand(gf, x);
    }); }
    return finish(first);
}

ggml_cgraph * mtmd_graph_kandinsky3d::build_rows(const std::string & top, int n_rows) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string net = top + "decoder.";
        ggml_tensor * x = input(GGML_TYPE_F32, "inp_latent", weight(net + "input_map.weight")->ne[0], n_rows);
        x = ggml_add(ctx0, ggml_mul(ctx0, x, weight(top + "latstd")), weight(top + "latmean"));
        x = ggml_add(ctx0, all(net + "input_map", x), all(net + "input_pos", input(GGML_TYPE_F32, "inp_waves", n_place_values, n_rows)));
        const int64_t width = x->ne[0];
        for (int il = 0; has(net + "blocks." + std::to_string(il) + ".to_out.weight"); il++) {
            const std::string name = net + "blocks." + std::to_string(il) + ".";
            ggml_tensor * h = scaled(name + "attn_norm", x);
            auto of = [&](int i) { return part(name + "to_qkv", h, i * width, width); };
            h = padded(heads(of(0), name + "qk_norm.qscale", 20.0f), heads(of(1), name + "qk_norm.kscale", 20.0f), ggml_reshape_3d(ctx0, of(2), KAN_HEAD, width / KAN_HEAD, n_rows));
            x = added(name + "attn_resnorm", x, all(name + "to_out", h));
            x = added(name + "ffn_resnorm", x, mlp(name + "ffn0", name + "ffn1", scaled(name + "ffn_norm", x)));
        }
        out = x;
    });
    return finish(out);
}

ggml_cgraph * mtmd_graph_kandinsky3d::build_taken(const std::string & top, int n_rows, int n, int n_tiles) {
    make_room(n_tiles);
    lane_rows = n_tiles;
    ggml_tensor * first = nullptr;
    for (int j = 0; j < n_tiles; j++) { on_lane(j, [&](int, int) {
        const std::string of = j == 0 ? "" : "_1", net = top + "occ_decoder.";
        ggml_tensor * rows = input(GGML_TYPE_F32, ("inp_rows" + of).c_str(), weight(net + "decoder.kvmap.weight")->ne[0], n_rows);
        ggml_tensor * x = reads(net + "decoder.", all(net + "coarse_pos", input(GGML_TYPE_F32, ("inp_waves" + of).c_str(), n_place_values, n)), rows);
        x = all(net + "occ_out", shifted(net + "occ_nrm", x));
        if (j == 0) { first = x; return; }
        ggml_set_name(x, "out_1");
        ggml_set_output(x);
        ggml_build_forward_expand(gf, x);
    }); }
    return finish(first);
}

// 8 values that say which halves of a voxel exist, above 0, before its own ones
ggml_tensor * mtmd_graph_kandinsky3d::with_halves(const std::string & top, int level, ggml_tensor * x) const {
    const std::string name = top + "upsampler.prunes." + std::to_string(level) + ".";
    ggml_tensor * h = added(name + "resffn", x, mlp(name + "ffn.ffn0", name + "ffn.ffn1", scaled(name + "ffn.norm", x)));
    return ggml_concat(ctx0, all(name + "out_map", shifted(name + "out_norm", h)), x, 0);
}

ggml_cgraph * mtmd_graph_kandinsky3d::build_voxels(const std::string & top, int n_rows, int n, int n_side) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string net = top + "upsampler.";
        ggml_tensor * rows = input(GGML_TYPE_F32, "inp_rows", weight(net + "sparse_decoders.0.kvmap.weight")->ne[0], n_rows);
        ggml_tensor * x = all(net + "sparse_pos", input(GGML_TYPE_F32, "inp_waves", n_place_values, n));
        const int64_t width = x->ne[0], heads_all = width / KAN_HEAD;
        std::vector<ggml_tensor *> pos, order, back;
        for (int i = 0; i < 3; i++) { pos.push_back(input(GGML_TYPE_I32, ("inp_pos_" + std::to_string(i)).c_str(), n)); }
        for (int i = 0; i < n_orders; i++) {
            order.push_back(input(GGML_TYPE_I32, ("inp_order_" + std::to_string(i)).c_str(), n));
            back.push_back(input(GGML_TYPE_I32, ("inp_back_" + std::to_string(i)).c_str(), n));
        }
        // each row reads this many before and behind it on a curve through the voxels. A piece of rows shares what it reads, so most see up to a piece more: without a mask that is faster
        const int64_t far_off = rows_seen(n_side), n_piece = far_off / 4;
        for (int il = 0; has(net + "sparse_blocks." + std::to_string(il) + ".attn.to_out.weight"); il++) {
            if (il % 4 == 0) { x = reads(net + "sparse_decoders." + std::to_string(il / 4) + ".", x, rows); }
            const std::string name = net + "sparse_blocks." + std::to_string(il) + ".", self = name + "attn.";
            ggml_tensor * h = scaled(self + "norm", x);
            auto of     = [&](int i) { return part(self + "to_qkv", h, i * width, width); };
            auto sorted = [&](ggml_tensor * y) { return ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, y, width, n), order[il % n_orders]); };
            ggml_tensor * q = sorted(turned(heads(of(0), self + "qk_norm.qscale", 20.0f), pos, 2.0f * n_side)), * k = sorted(turned(heads(of(1), self + "qk_norm.kscale", 20.0f), pos, 2.0f * n_side)), * v = sorted(of(2));
            ggml_tensor * made = nullptr;
            for (int64_t from = 0; from < n; from += n_piece) {
                const int64_t m = std::min<int64_t>(n_piece, n - from), low = std::max<int64_t>(0, from - far_off), high = std::min<int64_t>(n, from + m + far_off);
                auto cut = [&](ggml_tensor * y, int64_t a, int64_t b) { return ggml_view_3d(ctx0, y, KAN_HEAD, heads_all, b - a, KAN_HEAD * y->nb[0], y->nb[1], a * y->nb[1]); };
                ggml_tensor * piece = padded(cut(q, from, from + m), cut(k, low, high), cut(v, low, high));
                made = made ? ggml_concat(ctx0, made, piece, 1) : piece;
            }
            x = added(name + "attn_resnorm", x, all(self + "to_out", ggml_get_rows(ctx0, made, back[il % n_orders])));
            x = added(name + "ffn_resnorm", x, mlp(name + "ffn.ffn0", name + "ffn.ffn1", scaled(name + "ffn.norm", x)));
        }
        out = with_halves(top, 0, all(net + "ups.0", x));
    });
    return finish(out);
}

ggml_cgraph * mtmd_graph_kandinsky3d::build_halves(const std::string & top, int level, int n_before, int n, int n_tiles) {
    make_room(n_tiles);
    lane_rows = n_tiles;
    ggml_tensor * first = nullptr;
    for (int j = 0; j < n_tiles; j++) { on_lane(j, [&](int, int) {
        const std::string of = j == 0 ? "" : "_1", name = top + "upsampler.ups." + std::to_string(level);
        ggml_tensor * x = input(GGML_TYPE_F32, ("inp_rows" + of).c_str(), KAN_DIMS[level - 1], n_before);
        const int64_t width = KAN_DIMS[level];
        ggml_tensor * h = ggml_add(ctx0, ggml_reshape_3d(ctx0, all(name, x), width, 8, n_before), ggml_reshape_3d(ctx0, all(name + ".skip", x), width, 1, n_before));
        h = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, h, width, 8 * (int64_t) n_before), input(GGML_TYPE_I32, ("inp_which" + of).c_str(), n));
        if (j == 0) { first = h; return; }
        ggml_set_name(h, "out_1");
        ggml_set_output(h);
        ggml_build_forward_expand(gf, h);
    }); }
    return finish(first);
}

ggml_cgraph * mtmd_graph_kandinsky3d::build_level(const std::string & top, int level, int64_t n) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        ggml_tensor * x = input(GGML_TYPE_F32, "inp_latent", KAN_DIMS[level], n), * near_by = input(GGML_TYPE_I32, "inp_near", 27 * n);
        for (int il = 0; il < n_blocks(level); il++) {
            const std::string name = top + "upsampler.up_blocks." + std::to_string(level) + "." + std::to_string(il) + ".";
            ggml_tensor * h = around(name + "conv1", ggml_silu(ctx0, scaled(name + "norm", x)), near_by);
            x = added(name + "resnorm", x, around(name + "conv2", ggml_silu(ctx0, h), near_by));
        }
        out = level + 1 < n_levels ? with_halves(top, level, x) : x;
    });
    return finish(out);
}

ggml_cgraph * mtmd_graph_kandinsky3d::build_field(const std::string & top, int n_voxels, int n, int n_tiles) {
    make_room(n_tiles);
    lane_rows = n_tiles;
    ggml_tensor * first = nullptr;
    for (int j = 0; j < n_tiles; j++) { on_lane(j, [&](int, int) {
        static constexpr int head = 24, n_heads = 4, width = head * n_heads;
        const std::string of = j == 0 ? "" : "_1", net = top + "field.";
        const int n_offsets = (int) corner_reach().size();
        ggml_tensor * rows  = scaled(net + "feat_norm", input(GGML_TYPE_F32, ("inp_rows" + of).c_str(), width, n_voxels));
        ggml_tensor * near_by = input(GGML_TYPE_I32, ("inp_near" + of).c_str(), (int64_t) n_near * n), * which = input(GGML_TYPE_I32, ("inp_which" + of).c_str(), (int64_t) n_near * n);
        ggml_tensor * there = input(GGML_TYPE_F32, ("inp_there" + of).c_str(), n_near, 1, n);
        ggml_tensor * table = input(GGML_TYPE_F32, ("inp_table" + of).c_str(), n_offset_values, n_offsets);
        ggml_tensor * x     = all(net + "qpos", input(GGML_TYPE_F32, ("inp_waves" + of).c_str(), n_corner_values, n));
        ggml_tensor * turns = ggml_cont(ctx0, ggml_permute(ctx0, weight(net + "field_attn_weights"), 1, 0, 2, 3)); // [n_offset_values, head, 3, n_heads]
        auto by_offset = [&](int i) { // what the offset of a voxel adds to q, k or v of each head
            ggml_tensor * res = nullptr;
            for (int h = 0; h < n_heads; h++) {
                ggml_tensor * y = ggml_mul_mat(ctx0, ggml_view_2d(ctx0, turns, n_offset_values, head, turns->nb[1], h * turns->nb[3] + i * turns->nb[2]), table);
                res = res ? ggml_concat(ctx0, res, y, 0) : y;
            }
            return ggml_get_rows(ctx0, res, which);
        };
        ggml_tensor * q = ggml_add(ctx0, ggml_reshape_3d(ctx0, by_offset(0), width, n_near, n), ggml_reshape_3d(ctx0, x, width, 1, n));
        ggml_tensor * k = ggml_add(ctx0, ggml_get_rows(ctx0, part(net + "kv_map", rows, 0, width), near_by), by_offset(1));
        ggml_tensor * v = ggml_add(ctx0, ggml_get_rows(ctx0, part(net + "kv_map", rows, width, width), near_by), by_offset(2));
        ggml_tensor * score = ggml_sum_rows(ctx0, ggml_reshape_2d(ctx0, ggml_mul(ctx0, q, ggml_reshape_3d(ctx0, k, width, n_near, n)), head, (int64_t) n_heads * n_near * n));
        score = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, score, n_heads, n_near, n), 1, 0, 2, 3)); // [n_near, n_heads, n]
        score = ggml_soft_max(ctx0, ggml_add(ctx0, ggml_scale(ctx0, score, 1.0f / std::sqrt((float) head)), there));
        score = ggml_cont(ctx0, ggml_permute(ctx0, score, 1, 0, 2, 3));
        ggml_tensor * sum = ggml_mul(ctx0, ggml_reshape_4d(ctx0, v, head, n_heads, n_near, n), ggml_reshape_4d(ctx0, score, 1, n_heads, n_near, n));
        sum = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, sum, width, n_near, n), 1, 0, 2, 3));
        x = ggml_add(ctx0, x, all(net + "to_out", ggml_reshape_2d(ctx0, ggml_sum_rows(ctx0, sum), width, n)));
        x = ggml_add(ctx0, x, mlp(net + "ffn.ffn0", net + "ffn.ffn1", scaled(net + "ffn.norm", x)));
        x = all(net + "out_map", shifted(net + "out_norm", x));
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

bool mtmd_gen_image_runner::is_kandinsky3d() const { return model.cbx_tensors.count("v.gen.kan_flow_low.patchify.weight") > 0; }

// the surface that the rows of the network stand for, between -1 and 1. places: of the rows. n_side: voxels a side that the decoder begins with
bool mtmd_gen_image_runner::lattice_mesh(int part, const std::vector<std::array<float, 3>> & places, const std::vector<float> & x, int n_side, float level, voxel_mesh & mesh) {
    const std::string top = mtmd_gen_image_parts()[part].prefixes[0].substr(6);
    const int n_rows = (int) places.size();
    auto made_by = [this](const std::function<ggml_cgraph * (kan &)> & build) {
        return [this, build]() { auto g = std::make_unique<kan>(weights); set_lanes(*g); ggml_cgraph * gf = build(*g); graph = std::move(g); return gf; };
    };
    auto middles = [](const std::vector<voxel> & at, int n_grid) {
        std::vector<std::array<float, 3>> res(at.size());
        for (size_t i = 0; i < at.size(); i++) { for (int c = 0; c < 3; c++) { res[i][c] = (at[i][c] + 0.5f) * 2.0f / n_grid - 1.0f; } }
        return res;
    };
    kan_hold hold, of_tile[2]; // one for each tile that runs at once
    auto begun = std::chrono::steady_clock::now();
    std::vector<float> rows;
    if (!run_part(part, std::to_string(n_rows) + " rows", made_by([&](kan & g) { return g.build_rows(top, n_rows); }), { { "inp_latent", kan_raw(x) }, { "inp_waves", hold(kan::place_waves(places, 9, 512.0f)) } }, rows) ||
        !mtmd_gen_image_numbers("rows of the decoder", rows)) { return false; }

    std::vector<voxel> at;
    {
        static constexpr int n = 65536; // suspect: voxels asked at once
        const int n_all = n_side * n_side * n_side;
        std::vector<voxel> all(n_all);
        for (int i = 0; i < n_all; i++) { all[i] = { i / (n_side * n_side), i / n_side % n_side, i % n_side }; }
        std::vector<float> taken(n_all);
        if (!run_tiles("which of " + std::to_string(n_all) + " voxels are taken", [&](int n_tiles) { return made_by([&, n_tiles](kan & g) { return g.build_taken(top, n_rows, n, n_tiles); }); }, n_all / n, [&](size_t i, int slot) {
            of_tile[slot] = {};
            return inputs{ { "inp_rows", kan_raw(rows) }, { "inp_waves", of_tile[slot](kan::place_waves(middles({ all.begin() + i * n, all.begin() + (i + 1) * n }, n_side), 9, 512.0f)) } };
        }, [&](size_t i, const std::vector<float> & made) { std::copy(made.begin(), made.end(), taken.begin() + i * n); }, true, part) || !mtmd_gen_image_numbers("taken voxels", taken)) { return false; }
        for (int i = 0; i < n_all; i++) { if (taken[i] > 0.0f) { at.push_back(all[i]); } }
    }
    LOG_INF("%s: %zu of %d^3 voxels are taken, %.0f ms\n", __func__, at.size(), n_side, kan_ms(begun));
    if (at.size() < 4) { LOG_ERR("%s: the model saw no object in the picture\n", __func__); return false; }

    begun = std::chrono::steady_clock::now();
    std::vector<float> made;
    {
        inputs inp = { { "inp_rows", kan_raw(rows) }, { "inp_waves", hold(kan::place_waves(middles(at, n_side), 9, 512.0f)) } };
        for (int c = 0; c < 3; c++) {
            std::vector<int32_t> pos;
            for (const auto & v : at) { pos.push_back(v[c]); }
            inp.push_back({ "inp_pos_" + std::to_string(c), hold(std::move(pos)) });
        }
        static constexpr struct { bool swapped; int moved; } curves[kan::n_orders] = { { false, 0 }, { true, 1 }, { false, 1 }, { true, 0 } };
        for (int i = 0; i < kan::n_orders; i++) {
            const auto order = hilbert_order(at, curves[i].swapped, curves[i].moved);
            std::vector<int32_t> back(order.size());
            for (size_t k = 0; k < order.size(); k++) { back[order[k]] = (int32_t) k; }
            inp.push_back({ "inp_order_" + std::to_string(i), hold(order) });
            inp.push_back({ "inp_back_" + std::to_string(i), hold(std::move(back)) });
        }
        const int n = (int) at.size();
        if (!run_part(part, std::to_string(n) + " voxels", made_by([&, n](kan & g) { return g.build_voxels(top, n_rows, n, n_side); }), inp, made) || !mtmd_gen_image_numbers("voxels", made)) { return false; }
    }
    LOG_INF("%s: rows of %zu voxels, %.0f ms\n", __func__, at.size(), kan_ms(begun));

    int n_grid = n_side;
    for (int l = 1; l < kan::n_levels; l++) {
        begun = std::chrono::steady_clock::now();
        const size_t n_each = KAN_DIMS[l - 1], n_out = KAN_DIMS[l];
        n_grid *= 2;
        // the halves that exist, by the row they come from
        std::vector<voxel> halves;
        std::vector<int32_t> from;
        for (size_t i = 0; i < at.size(); i++) {
            for (int c = 0; c < 8; c++) {
                if (made[i * (8 + n_each) + c] <= 0.0f) { continue; }
                halves.push_back({ 2 * at[i][0] + (c >> 2), 2 * at[i][1] + (c >> 1 & 1), 2 * at[i][2] + (c & 1) });
                from.push_back((int32_t) (8 * i + c));
            }
        }
        if (halves.empty()) { LOG_ERR("%s: no voxel is left\n", __func__); return false; }
        const auto grown = voxels_grown(halves, n_grid, 1, 1);
        const voxel_index index(grown);
        std::vector<float> rows_now(grown.size() * n_out, 0.0f); // those around them begin with zeros
        static constexpr size_t n_most = 65536; // suspect: rows that are halved at once
        const size_t n_before = std::min(n_most, at.size()), n_tiles = (at.size() + n_before - 1) / n_before;
        auto first_row = [&](size_t i) { return std::min(i * n_before, at.size() - n_before); }; // the last tile begins earlier, so all are of one size
        std::vector<std::pair<size_t, size_t>> ranges;
        size_t n_which = 1;
        for (size_t i = 0; i < n_tiles; i++) {
            const size_t a = std::lower_bound(from.begin(), from.end(), (int32_t) (8 * first_row(i))) - from.begin(), b = std::lower_bound(from.begin(), from.end(), (int32_t) (8 * (first_row(i) + n_before))) - from.begin();
            ranges.push_back({ a, b });
            n_which = std::max(n_which, b - a);
        }
        if (!run_tiles("level " + std::to_string(l) + ", halves of " + std::to_string(n_before) + " voxels, " + std::to_string(n_which), [&](int n_at_once) { return made_by([&, n_at_once](kan & g) { return g.build_halves(top, l, (int) n_before, (int) n_which, n_at_once); }); }, n_tiles, [&](size_t i, int slot) {
            of_tile[slot] = {};
            std::vector<float> in(n_before * n_each);
            voxel_threads(n_before, [&](size_t a, size_t b) { for (size_t k = a; k < b; k++) { std::copy_n(&made[(first_row(i) + k) * (8 + n_each) + 8], n_each, &in[k * n_each]); } });
            std::vector<int32_t> which(n_which, 0);
            for (size_t k = ranges[i].first; k < ranges[i].second; k++) { which[k - ranges[i].first] = from[k] - (int32_t) (8 * first_row(i)); }
            return inputs{ { "inp_rows", of_tile[slot](std::move(in)) }, { "inp_which", of_tile[slot](std::move(which)) } };
        }, [&](size_t i, const std::vector<float> & out) {
            voxel_threads(ranges[i].second - ranges[i].first, [&](size_t a, size_t b) { for (size_t k = a; k < b; k++) { std::copy_n(&out[k * n_out], n_out, &rows_now[index.find(halves[ranges[i].first + k]) * n_out]); } });
        }, true, part)) { return false; }

        int n_slices = 0;
        size_t n_largest = 0;
        const auto run = [&](const std::vector<voxel> & at, const std::vector<float> & x, std::vector<float> & made, bool may_cpu) {
            const int64_t n = (int64_t) at.size();
            const auto near_by = voxel_neighbours(at);
            return run_part(part, "level " + std::to_string(l) + ", " + std::to_string(n) + " voxels", made_by([&, n](kan & g) { return g.build_level(top, l, n); }), { { "inp_near", kan_raw(near_by) }, { "inp_latent", kan_raw(x) } }, made, may_cpu);
        };
        if (!object_sliced(grown, rows_now, 2 * kan::n_blocks(l), run, made, n_slices, n_largest) || !mtmd_gen_image_numbers("voxels", made)) { return false; }
        LOG_INF("%s: level %d: %zu voxels become %zu and %zu with those around them, %d slices, %.0f ms\n", __func__, l, at.size(), halves.size(), grown.size(), n_slices, kan_ms(begun));
        at = grown;
    }

    // shortcut: one cell a voxel. The finer mesh was made with two a side by its publisher: 8 times as many points to ask, for the thinnest parts
    begun = std::chrono::steady_clock::now();
    const auto corners = voxels_grown(at, n_grid + 1, 0, 1);
    const voxel_index index(at);
    const size_t n = std::min<size_t>(32768, corners.size()), n_tiles = (corners.size() + n - 1) / n; // suspect: corners asked at once
    auto first_corner = [&](size_t i) { return std::min(i * n, corners.size() - n); };
    struct tile { std::vector<int32_t> rows, near_by; std::vector<int8_t> which; }; // the voxels that it reads, and for each corner which of these
    std::vector<tile> tiles(n_tiles);
    size_t n_read = 1;
    for (size_t i = 0; i < n_tiles; i++) {
        auto & t = tiles[i];
        corner_voxels(index, { corners.begin() + first_corner(i), corners.begin() + first_corner(i) + n }, kan::n_near, t.near_by, t.which);
        t.rows = t.near_by;
        std::sort(t.rows.begin(), t.rows.end());
        t.rows.erase(std::unique(t.rows.begin(), t.rows.end()), t.rows.end());
        if (!t.rows.empty() && t.rows[0] < 0) { t.rows.erase(t.rows.begin()); }
        voxel_threads(t.near_by.size(), [&](size_t a, size_t b) { for (size_t k = a; k < b; k++) { if (t.near_by[k] >= 0) { t.near_by[k] = (int32_t) (std::lower_bound(t.rows.begin(), t.rows.end(), t.near_by[k]) - t.rows.begin()); } } });
        n_read = std::max(n_read, t.rows.size());
    }
    static constexpr size_t width = KAN_DIMS[kan::n_levels - 1];
    const auto table = kan::offset_table();
    std::vector<float> values(corners.size());
    if (!run_tiles("field at " + std::to_string(n) + " corners of " + std::to_string(n_read) + " voxels", [&](int n_at_once) { return made_by([&, n_at_once](kan & g) { return g.build_field(top, (int) n_read, (int) n, n_at_once); }); }, n_tiles, [&](size_t i, int slot) {
        auto & own = of_tile[slot] = {};
        const auto & t = tiles[i];
        std::vector<float> in(n_read * width, 0.0f), there(t.near_by.size());
        voxel_threads(t.rows.size(), [&](size_t a, size_t b) { for (size_t k = a; k < b; k++) { std::copy_n(&made[t.rows[k] * width], width, &in[k * width]); } });
        std::vector<int32_t> near_by(there.size()), which(there.size());
        for (size_t k = 0; k < there.size(); k++) { near_by[k] = std::max(0, t.near_by[k]); which[k] = std::max<int32_t>(0, t.which[k]); there[k] = t.near_by[k] < 0 ? -1e9f : 0.0f; }
        std::vector<std::array<float, 3>> points(n);
        for (size_t k = 0; k < n; k++) { for (int c = 0; c < 3; c++) { points[k][c] = corners[first_corner(i) + k][c] * 2.0f / n_grid - 1.0f; } }
        return inputs{ { "inp_rows", own(std::move(in)) }, { "inp_near", own(std::move(near_by)) }, { "inp_which", own(std::move(which)) }, { "inp_there", own(std::move(there)) }, { "inp_table", kan_raw(table) }, { "inp_waves", own(kan::place_waves(points, 11, 2048.0f)) } };
    }, [&](size_t i, const std::vector<float> & out) { std::copy(out.begin(), out.end(), values.begin() + first_corner(i)); }, true, part) || !mtmd_gen_image_numbers("field", values)) { return false; }

    const voxel_index corner_index(corners);
    std::vector<std::array<float, 8>> around_cell(at.size());
    std::vector<uint8_t> crossed(at.size());
    voxel_threads(at.size(), [&](size_t a, size_t b) {
        for (size_t i = a; i < b; i++) {
            int below = 0;
            for (int c = 0; c < 8; c++) {
                const float v = values[corner_index.find({ at[i][0] + (c >> 2), at[i][1] + (c >> 1 & 1), at[i][2] + (c & 1) })] - level;
                around_cell[i][c] = v;
                below += v < 0.0f;
            }
            crossed[i] = below > 0 && below < 8;
        }
    });
    std::vector<voxel> cells;
    size_t n_cells = 0;
    for (size_t i = 0; i < at.size(); i++) { if (crossed[i]) { cells.push_back(at[i]); around_cell[n_cells++] = around_cell[i]; } }
    around_cell.resize(n_cells);
    mesh = surface_of_values(cells, around_cell);
    for (auto & v : mesh.vertices) { for (float & p : v) { p = p * 2.0f / n_grid - 1.0f; } }
    LOG_INF("%s: %zu triangles of the surface, the field asked at %zu corners, %.0f ms\n", __func__, mesh.faces.size(), corners.size(), kan_ms(begun));
    if (mesh.faces.empty()) { LOG_ERR("%s: no surface came out\n", __func__); }
    return !mesh.faces.empty();
}

// the middle of the surface to the middle of space, and as large as space allows
static void kan_fit(voxel_mesh & mesh, int n_grid) {
    double middle[3] = {}, all = 0.0;
    for (const auto & f : mesh.faces) {
        const auto & a = mesh.vertices[f[0]], & b = mesh.vertices[f[1]], & c = mesh.vertices[f[2]];
        const double u[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] }, v[3] = { c[0] - a[0], c[1] - a[1], c[2] - a[2] };
        const double x = u[1] * v[2] - u[2] * v[1], y = u[2] * v[0] - u[0] * v[2], z = u[0] * v[1] - u[1] * v[0], area = std::sqrt(x * x + y * y + z * z);
        for (int i = 0; i < 3; i++) { middle[i] += area * (a[i] + b[i] + c[i]) / 3.0; }
        all += area;
    }
    double most = 1e-9;
    for (const auto & v : mesh.vertices) { for (int i = 0; i < 3; i++) { most = std::max(most, std::fabs(v[i] - middle[i] / std::max(all, 1e-30))); } }
    const double scale = (1.0 - std::sqrt(3.0) / n_grid) * (1.0 - 1e-6) / most;
    for (auto & v : mesh.vertices) { for (int i = 0; i < 3; i++) { v[i] = (float) ((v[i] - middle[i] / std::max(all, 1e-30)) * scale); } }
}

bool mtmd_gen_image_runner::make_lattice(const std::vector<float> (& patches)[2], const std::vector<uint8_t> & thing, uint64_t seed, const std::function<bool(const char *)> & said, voxel_mesh & mesh) {
    static constexpr struct { int part, decoder, n_side, n_patches, n_steps, n_values; float level; } stages[] = {
        { KAN_FLOW_LOW, KAN_MESH_LOW, 64, 48, 50, kan::n_values_low, 0.0f }, { KAN_FLOW, KAN_MESH, 128, 64, 30, kan::n_values_fine, 0.2f },
    };
    const char * o = llama_moe_get_opt("object-steps"); // fewer are faster and less exact
    const char * r = llama_moe_get_opt("object-rounds"); // 2: the finer network too, which takes half an hour where the first takes minutes
    for (int i = 0; i < (r && std::atoi(r) == 2 ? 2 : 1); i++) {
        const auto & s = stages[i];
        std::vector<float> seen;
        if (!said("looking at the picture") || !object_see(patches[i], s.n_patches, s.n_patches, seen)) { return false; }
        static constexpr int n_front = 5;
        std::vector<int32_t> pos[3], at_seen[2] = { std::vector<int32_t>(n_front, s.n_patches), std::vector<int32_t>(n_front, s.n_patches) }; // the rows before the patches stand in the middle
        size_t n_kept = n_front;
        for (int p = 0; p < s.n_patches * s.n_patches; p++) { // the finer network reads the patches that show the thing
            if (i == 1 && !thing[p]) { continue; }
            std::copy_n(&seen[(n_front + p) * (size_t) kan::n_seen_width], kan::n_seen_width, &seen[n_kept++ * kan::n_seen_width]);
            at_seen[0].push_back(2 * (p / s.n_patches) + 1);
            at_seen[1].push_back(2 * (p % s.n_patches) + 1);
        }
        seen.resize(n_kept * kan::n_seen_width);

        std::vector<std::array<float, 3>> places;
        if (i == 0) {
            for (const auto & v : kan::lattice()) {
                places.push_back({ v[0] / 16.0f, v[1] / 16.0f, v[2] / 16.0f });
                for (int c = 0; c < 3; c++) { pos[c].push_back(v[c] + 15); }
            }
        } else {
            kan_fit(mesh, s.n_side);
            for (auto & v : mesh.vertices) { for (float & p : v) { p = p / 2.0f + 0.5f; } }
            const auto t0 = std::chrono::steady_clock::now();
            auto touched = mesh_voxels(mesh, s.n_side);
            const size_t n_touched = touched.size();
            std::mt19937_64 draw(seed);
            const auto at = voxels_apart(std::move(touched), kan::n_rows_fine, s.n_side, [&]() { return (uint64_t) draw(); });
            if (at.size() != kan::n_rows_fine) { LOG_ERR("%s: the coarse shape touches no voxel\n", __func__); return false; }
            LOG_INF("%s: %zu voxels on the coarse shape, %zu of them taken, %.0f ms\n", __func__, n_touched, at.size(), kan_ms(t0));
            for (const auto & v : at) {
                places.push_back({ (v[0] + 0.5f) * 2.0f / s.n_side - 1.0f, (v[1] + 0.5f) * 2.0f / s.n_side - 1.0f, (v[2] + 0.5f) * 2.0f / s.n_side - 1.0f });
                for (int c = 0; c < 3; c++) { pos[c].push_back(v[c]); }
            }
        }

        const int n_rows = (int) places.size(), n_patches = s.n_patches;
        const std::string top = mtmd_gen_image_parts()[s.part].prefixes[0].substr(6);
        const std::vector<float> nothing(n_front * kan::n_seen_width, 0.0f);
        const std::vector<int32_t> middle(n_front, n_patches);
        auto x = mtmd_gen_image_philox(seed + i, (size_t) n_rows * s.n_values, 0);
        object_net net;
        net.part   = s.part;
        net.n_rows = n_rows;
        net.shape  = std::to_string(n_rows) + " places, " + std::to_string(n_kept) + " rows of the picture";
        net.builds = [&](bool with, bool without) {
            std::vector<int> passes;
            if (with) { passes.push_back((int) n_kept); }
            if (without) { passes.push_back(n_front); }
            return [this, top, n_rows, passes, n_patches]() { auto g = std::make_unique<kan>(weights); set_lanes(*g); ggml_cgraph * gf = g->build_velocity(top, n_rows, passes, n_patches); graph = std::move(g); return gf; };
        };
        net.give = [&](const std::string & of, bool with, const std::vector<float> & now, const std::vector<float> & time) {
            inputs res = { { "inp_latent" + of, kan_raw(now) }, { "inp_seen" + of, kan_raw(with ? seen : nothing) }, { "inp_time" + of, kan_raw(time) } };
            for (int c = 0; c < 3; c++) { res.push_back({ "inp_pos_" + std::to_string(c) + of, kan_raw(pos[c]) }); }
            for (int c = 0; c < 2; c++) { res.push_back({ "inp_at_" + std::to_string(c) + of, kan_raw(with ? at_seen[c] : middle) }); }
            return res;
        };
        net.waves = [](float level) { return kan::time_waves(level); };
        net.show  = [&](int step, int n_steps, const std::vector<float> &) { return live(step, n_steps, 0, 0, 0, nullptr); };
        const int n_steps = o ? std::clamp(std::atoi(o), 1, 100) : s.n_steps;
        if (!said(i == 0 ? "coarse shape" : "finer shape") || !object_walk(net, { n_steps, 3.0f, 4.0f, 0.0f, 0, 0.5f, 1.0f }, x)) { return false; } // what the picture adds is taken 4 times
        if (!said("surface") || !lattice_mesh(s.decoder, places, x, s.n_side, s.level, mesh)) { return false; }
    }
    return true;
}
