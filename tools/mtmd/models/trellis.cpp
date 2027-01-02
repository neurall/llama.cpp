#include "../mtmd-gen-image.h"
#include "../voxel-mesh-fork.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

// TRELLIS.2: a 3D object from a picture. An encoder (DINOv3) reads the picture. A first network makes a coarse grid that says where the object is, two more its shape on the voxels
// near the surface, first at 512 voxels a side and then at 1024, a fourth one its colours. Decoders that work on such voxels make the mesh. Ported from the code of its publisher.

static constexpr int   T3_HEAD = 128, T3_AXIS = 42; // values of a head, and those that turn with each axis
static constexpr int   T3_EYE_HEAD = 64, T3_EYE_FRONT = 5; // of the encoder, and its rows in front of the picture
static constexpr float T3_EPS = 1e-6f, T3_EPS_LAST = 1e-5f; // of the norms, of the one behind the last layer
static constexpr int   T3_LEVELS[] = { 1024, 512, 256, 128, 64 }; // values of a voxel in the decoders

using t3 = mtmd_graph_trellis;

// what the networks of shape and colour learned to make is spread evenly: these bring it to the values of the decoders
static constexpr float T3_SHAPE_MEAN[] = { 0.781296f, 0.018091f, -0.495192f, -0.558457f, 1.06053f, 0.093252f, 1.518149f, -0.933218f, -0.732996f, 2.604095f, -0.118341f, -2.143904f, 0.495076f,
    -2.179512f, -2.130751f, -0.996944f, 0.261421f, -2.217463f, 1.260067f, -0.150213f, 3.790713f, 1.481266f, -1.046058f, -1.523667f, -0.059621f, 2.22078f, 1.621212f, 0.87723f, 0.567247f,
    -3.175944f, -3.186688f, 1.578665f };
static constexpr float T3_SHAPE_STD[] = { 5.972266f, 4.706852f, 5.44501f, 5.209927f, 5.32022f, 4.547237f, 5.020802f, 5.444004f, 5.226681f, 5.683095f, 4.831436f, 5.286469f, 5.652043f,
    5.367606f, 5.525084f, 4.730578f, 4.805265f, 5.124013f, 5.530808f, 5.619001f, 5.10393f, 5.41767f, 5.269677f, 5.547194f, 5.634698f, 5.235274f, 6.110351f, 5.511298f, 6.237273f, 4.879207f,
    5.347008f, 5.405691f };
static constexpr float T3_LOOK_MEAN[] = { 3.501659f, 2.212398f, 2.226094f, 0.251093f, -0.026248f, -0.687364f, 0.439898f, -0.928075f, 0.029398f, -0.339596f, -0.869527f, 1.038479f, -0.972385f,
    0.126042f, -1.129303f, 0.455149f, -1.209521f, 2.069067f, 0.544735f, 2.569128f, -0.323407f, 2.293f, -1.925608f, -1.217717f, 1.213905f, 0.971588f, -0.023631f, 0.10675f, 2.021786f,
    0.250524f, -0.662387f, -0.768862f };
static constexpr float T3_LOOK_STD[] = { 2.665652f, 2.743913f, 2.765121f, 2.595319f, 3.037293f, 2.291316f, 2.144656f, 2.911822f, 2.969419f, 2.501689f, 2.154811f, 3.163343f, 2.621215f,
    2.381943f, 3.186697f, 3.021588f, 2.295916f, 3.234985f, 3.233086f, 2.26014f, 2.874801f, 2.810596f, 3.29272f, 2.674999f, 2.680878f, 2.372054f, 2.451546f, 2.353556f, 2.995195f, 2.379849f,
    2.786195f, 2.77519f };

std::vector<float> mtmd_graph_trellis::levels(int n_steps, float shift) {
    std::vector<float> res;
    for (int i = 0; i <= n_steps; i++) {
        const float t = 1.0f - (float) i / n_steps;
        res.push_back(shift * t / (1.0f + (shift - 1.0f) * t));
    }
    return res;
}

std::vector<float> mtmd_graph_trellis::for_decoder(std::vector<float> x, bool looks) {
    for (size_t i = 0; i < x.size(); i++) { x[i] = x[i] * (looks ? T3_LOOK_STD : T3_SHAPE_STD)[i % n_latent] + (looks ? T3_LOOK_MEAN : T3_SHAPE_MEAN)[i % n_latent]; }
    return x;
}

std::vector<float> mtmd_graph_trellis::waves(float level) {
    static constexpr int n = 128;
    std::vector<float> res(2 * n);
    for (int i = 0; i < n; i++) {
        const float angle = 1000.0f * level * std::exp(-std::log(10000.0f) * i / n);
        res[i]     = std::cos(angle);
        res[n + i] = std::sin(angle);
    }
    return res;
}

void mtmd_graph_trellis::eye_places(int w, int h, std::vector<float> & cos, std::vector<float> & sin, int n_front, bool by_longer) {
    static constexpr int n = T3_EYE_HEAD / 4;
    cos.assign((size_t) T3_EYE_HEAD * (n_front + w * h), 1.0f);
    sin.assign(cos.size(), 0.0f);
    for (int i = 0; i < w * h; i++) {
        for (int axis = 0; axis < 2; axis++) { // the row turns the first quarter, the column the second; the other half of a head has the partners
            const float at = 2.0f * ((axis == 0 ? i / w : i % w) + 0.5f) / (by_longer ? std::max(w, h) : axis == 0 ? h : w) - 1.0f;
            for (int j = 0; j < n; j++) {
                const float angle = 2.0f * (float) M_PI * at * std::pow(100.0f, -(float) j / n);
                for (int half : { 0, T3_EYE_HEAD / 2 }) {
                    const size_t k = (size_t) (n_front + i) * T3_EYE_HEAD + half + axis * n + j;
                    cos[k] = std::cos(angle);
                    sin[k] = std::sin(angle);
                }
            }
        }
    }
}

std::vector<float> mtmd_graph_trellis::guided(const std::vector<float> & x, float t, const std::vector<float> & with, const std::vector<float> & without, float guidance, float rescale) {
    const size_t n = x.size();
    std::vector<float> v(n);
    for (size_t i = 0; i < n; i++) { v[i] = guidance * with[i] + (1.0f - guidance) * without[i]; }
    if (rescale <= 0.0f) { return v; }
    auto spread = [&](const std::vector<float> & v) { // of the object that this velocity leads to
        double sum = 0.0, squares = 0.0;
        for (size_t i = 0; i < n; i++) { const double y = x[i] - t * v[i]; sum += y; squares += y * y; }
        return std::sqrt(std::max(0.0, squares / n - sum / n * (sum / n)));
    };
    const double now = spread(v);
    const float k = now > 0.0 ? (float) (rescale * spread(with) / now + 1.0 - rescale) : 1.0f;
    for (size_t i = 0; i < n; i++) { v[i] = (x[i] - k * (x[i] - t * v[i])) / t; }
    return v;
}

ggml_tensor * mtmd_graph_trellis::linear(const std::string & name, ggml_tensor * x) const {
    return ggml_add(ctx0, ggml_mul_mat(ctx0, weight(name + ".weight"), x), weight(name + ".bias")); // not in half precision: sums of these networks were never seen in it
}

ggml_tensor * mtmd_graph_trellis::normed(const std::string & name, ggml_tensor * x, float eps) const {
    x = ggml_norm(ctx0, x, eps);
    return name.empty() ? x : ggml_add(ctx0, ggml_mul(ctx0, x, weight(name + ".weight")), weight(name + ".bias"));
}

static constexpr float T3_SMALL_V = 1.0f / 256.0f; // nothing norms the values: in the fine shape some are above 65504, the largest half precision number. What comes out grows with them, so it is scaled back
// k and v: as they are, or ready in half precision, v times T3_SMALL_V
ggml_tensor * mtmd_graph_trellis::attention_of(ggml_context * ctx0, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v) {
    auto half = [&](ggml_tensor * x) { return ggml_permute(ctx0, x->type == GGML_TYPE_F16 ? x : ggml_cast(ctx0, x, GGML_TYPE_F16), 0, 2, 1, 3); };
    ggml_tensor * out = ggml_flash_attn_ext(ctx0, ggml_permute(ctx0, q, 0, 2, 1, 3), half(k), half(v->type == GGML_TYPE_F16 ? v : ggml_scale(ctx0, v, T3_SMALL_V)), nullptr, 1.0f / std::sqrt((float) q->ne[0]), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return ggml_scale(ctx0, ggml_reshape_2d(ctx0, out, out->ne[0] * out->ne[1], q->ne[2]), 1.0f / T3_SMALL_V);
}

// what each voxel reads of those around it, 27 for a kernel of 3, is put behind each other, then it is a matrix
ggml_tensor * mtmd_graph_trellis::around(const std::string & name, ggml_tensor * x, ggml_tensor * cells) const {
    const int64_t n_in = x->ne[0], n = x->ne[1], n_reads = cells->ne[0] / n;
    const int64_t n_piece = std::max<int64_t>(1, (int64_t(512) << 20) / (n_reads * n_in * (int64_t) sizeof(float))); // suspect: a piece of 512 MiB, more of them take less memory and more copies
    x = ggml_pad(ctx0, x, 0, 1, 0, 0); // the row of zeros
    ggml_tensor * res = nullptr;
    for (int64_t from = 0; from < n; from += n_piece) {
        const int64_t m = std::min(n_piece, n - from);
        ggml_tensor * read = ggml_get_rows(ctx0, x, ggml_view_1d(ctx0, cells, n_reads * m, from * n_reads * cells->nb[0]));
        read = ggml_reshape_2d(ctx0, read, n_reads * n_in, m);
        read = has(name + ".bias") ? linear(name, read) : ggml_mul_mat(ctx0, weight(name + ".weight"), read);
        res = res ? ggml_concat(ctx0, res, read, 1) : read;
    }
    return res;
}

ggml_cgraph * mtmd_graph_trellis::build_eye(int w, int h, const std::vector<int> & after) {
    make_room(1);
    ggml_tensor * out = nullptr;
    lane_rows = 1;
    on_lane(0, [&](int, int) {
        const std::string top = "eye.";
        const int64_t n_all = T3_EYE_FRONT + (int64_t) w * h;
        ggml_tensor * x   = input(GGML_TYPE_F32, "inp_patches", weight(top + "embeddings.patch_embeddings.weight")->ne[0], (int64_t) w * h);
        ggml_tensor * cos = input(GGML_TYPE_F32, "inp_cos", T3_EYE_HEAD, 1, n_all);
        ggml_tensor * sin = input(GGML_TYPE_F32, "inp_sin", T3_EYE_HEAD, 1, n_all);
        x = linear(top + "embeddings.patch_embeddings", x);
        const int64_t n_embd = x->ne[0];
        auto front = [&](const char * name, int64_t n) { return ggml_reshape_2d(ctx0, weight(top + "embeddings." + name), n_embd, n); };
        x = ggml_concat(ctx0, ggml_concat(ctx0, front("cls_token", 1), front("register_tokens", T3_EYE_FRONT - 1), 1), x, 1);
        auto heads = [&](ggml_tensor * y) { return ggml_reshape_3d(ctx0, y, T3_EYE_HEAD, n_embd / T3_EYE_HEAD, n_all); };
        auto turned = [&](ggml_tensor * y) {
            const int64_t h = T3_EYE_HEAD / 2;
            auto part = [&](int i) { return ggml_view_3d(ctx0, y, h, y->ne[1], y->ne[2], y->nb[1], y->nb[2], i * h * y->nb[0]); };
            ggml_tensor * partner = ggml_concat(ctx0, ggml_neg(ctx0, part(1)), ggml_cont(ctx0, part(0)), 0);
            return ggml_add(ctx0, ggml_mul(ctx0, y, cos), ggml_mul(ctx0, partner, sin));
        };
        for (int il = 0; has(top + "layer." + std::to_string(il) + ".norm1.weight"); il++) {
            const std::string name = top + "layer." + std::to_string(il) + ".";
            ggml_tensor * h = normed(name + "norm1", x, 1e-5f);
            ggml_tensor * k = ggml_mul_mat(ctx0, weight(name + "attention.k_proj.weight"), h); // the only one without a bias
            h = attention(turned(heads(linear(name + "attention.q_proj", h))), turned(heads(k)), heads(linear(name + "attention.v_proj", h)));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, linear(name + "attention.o_proj", h), weight(name + "layer_scale1.lambda1")));
            h = normed(name + "norm2", x, 1e-5f);
            ggml_tensor * up = linear(name + "mlp.up_proj", h);
            h = linear(name + "mlp.down_proj", has(name + "mlp.gate_proj.weight") ? ggml_mul(ctx0, ggml_silu(ctx0, linear(name + "mlp.gate_proj", h)), up) : ggml_gelu_erf(ctx0, up)); // the large one has a gate
            x = ggml_add(ctx0, x, ggml_mul(ctx0, h, weight(name + "layer_scale2.lambda1")));
            if (std::find(after.begin(), after.end(), il + 1) != after.end()) {
                h   = normed(top + "norm", x, 1e-5f);
                out = out ? ggml_concat(ctx0, out, h, 0) : h;
            }
        }
        if (out) { return; }
        if (has(top + "norm.weight")) { x = normed(top + "norm", x, 1e-5f); } // TRELLIS leaves it out
        out = normed("", x, 1e-5f);
    });
    return finish(out);
}

// shortcut: one GPU and all rows at once; lanes when it is worth dividing
ggml_cgraph * mtmd_graph_trellis::build_velocity(const std::string & top, int n_rows, const std::vector<int> & n_seen, bool points) {
    // a lane: one of the passes, or, where one pass has several lanes, some of its rows. Those read the keys and values of all
    const bool by_rows = n_seen.size() == 1;
    const size_t n_lanes = by_rows ? std::max<size_t>(1, lanes.size()) : n_seen.size();
    struct lane_t { ggml_tensor * x, * seen, * mod, * pos[3], * m, * q, * k, * v; };
    std::vector<lane_t> ls(n_lanes);
    make_room(n_lanes);
    lane_rows = n_rows;
    const int dims[3] = { T3_AXIS, T3_AXIS, T3_AXIS };
    struct given_t { ggml_tensor * x, * seen, * time, * points, * pos[3]; };
    auto given = [&](size_t i_pass) {
        const std::string of = i_pass == 0 ? "" : "_1";
        given_t g;
        g.x    = input(GGML_TYPE_F32, ("inp_latent" + of).c_str(), weight(top + "input_layer.weight")->ne[0], n_rows);
        g.seen = input(GGML_TYPE_F32, ("inp_seen" + of).c_str(), weight(top + "blocks.0.cross_attn.to_kv.weight")->ne[0], n_seen[i_pass]);
        g.time = input(GGML_TYPE_F32, ("inp_time" + of).c_str(), weight(top + "t_embedder.mlp.0.weight")->ne[0]);
        g.points = points ? input(GGML_TYPE_F32, ("inp_points" + of).c_str(), weight(top + "input_layer.weight")->ne[1], n_rows) : nullptr;
        for (int i = 0; i < 3; i++) { g.pos[i] = input(GGML_TYPE_I32, ("inp_pos_" + std::to_string(i) + of).c_str(), n_rows); }
        return g;
    };
    given_t shared;
    if (by_rows) { shared = given(0); }
    for (size_t j = 0; j < n_lanes; j++) { on_lane(j, [&](int from, int to) {
        given_t g = by_rows ? shared : given(j);
        if (by_rows && n_lanes > 1) {
            g.x = ggml_cont(ctx0, ggml_view_2d(ctx0, g.x, g.x->ne[0], to - from, g.x->nb[1], from * g.x->nb[1]));
            if (points) { g.points = ggml_cont(ctx0, ggml_view_2d(ctx0, g.points, g.points->ne[0], to - from, g.points->nb[1], from * g.points->nb[1])); }
            for (auto & p : g.pos) { p = ggml_view_1d(ctx0, p, to - from, from * p->nb[0]); }
        }
        lane_t & l = ls[j];
        l.seen = g.seen;
        std::copy_n(g.pos, 3, l.pos);
        l.x = linear(top + "input_layer", g.x);
        ggml_set_name(l.x->src[0], (top + "begin").c_str()); // tells the graphs apart in a trace
        if (points) { l.x = ggml_add(ctx0, l.x, g.points); }
        l.mod = linear(top + "t_embedder.mlp.2", ggml_silu(ctx0, linear(top + "t_embedder.mlp.0", g.time)));
        l.mod = linear(top + "adaLN_modulation.1", ggml_silu(ctx0, l.mod));
    }); }
    const int64_t n_embd = ls[0].x->ne[0];
    auto heads  = [&](ggml_tensor * y, int i) { return ggml_view_3d(ctx0, y, T3_HEAD, n_embd / T3_HEAD, y->ne[1], T3_HEAD * y->nb[0], y->nb[1], i * n_embd * y->nb[0]); };
    auto of_one = [&](const std::string & norm, ggml_tensor * y) { return ggml_mul(ctx0, ggml_rms_norm(ctx0, y, 1e-12f), weight(norm + ".gamma")); };
    auto part   = [&](const lane_t & l, int i) { return ggml_view_1d(ctx0, l.m, n_embd, i * n_embd * l.m->nb[0]); };
    auto moved  = [&](const lane_t & l, ggml_tensor * y, int i) { return ggml_add(ctx0, ggml_mul(ctx0, y, ggml_scale_bias(ctx0, part(l, i + 1), 1.0f, 1.0f)), part(l, i)); };
    for (int il = 0; has(top + "blocks." + std::to_string(il) + ".modulation"); il++) {
        if (n_layers > 0 && il >= n_layers) { break; }
        const std::string name = top + "blocks." + std::to_string(il) + ".", self = name + "self_attn.", cross = name + "cross_attn.";
        for (size_t j = 0; j < n_lanes; j++) { on_lane(j, [&](int, int) { // all cards compute this part before one reads what the others made
            lane_t & l = ls[j];
            l.m = ggml_add(ctx0, l.mod, weight(name + "modulation")); // shift, scale and gate of the attention, then of the MLP
            ggml_tensor * h = linear(self + "to_qkv", moved(l, normed("", l.x, T3_EPS), 0));
            l.q = rope(of_one(self + "q_rms_norm", heads(h, 0)), l.pos, dims);
            l.k = ggml_cast(ctx0, rope(of_one(self + "k_rms_norm", heads(h, 1)), l.pos, dims), GGML_TYPE_F16);
            l.v = ggml_cast(ctx0, ggml_scale(ctx0, heads(h, 2), T3_SMALL_V), GGML_TYPE_F16);
            for (auto * t : { l.q, l.k, l.v }) { ggml_build_forward_expand(gf, t); }
        }); }
        for (size_t j = 0; j < n_lanes; j++) { on_lane(j, [&](int, int) {
            lane_t & l = ls[j];
            ggml_tensor * k = l.k, * v = l.v;
            if (by_rows) {
                k = ls[0].k;
                v = ls[0].v;
                for (size_t i = 1; i < n_lanes; i++) { k = ggml_concat(ctx0, k, ls[i].k, 2); v = ggml_concat(ctx0, v, ls[i].v, 2); }
            }
            ggml_tensor * h = attention(l.q, k, v);
            l.x = ggml_add(ctx0, l.x, ggml_mul(ctx0, linear(self + "to_out", h), part(l, 2)));

            ggml_tensor * asks = linear(cross + "to_q", normed(name + "norm2", l.x, T3_EPS)), * reads = linear(cross + "to_kv", l.seen);
            h = attention(of_one(cross + "q_rms_norm", heads(asks, 0)), of_one(cross + "k_rms_norm", heads(reads, 0)), heads(reads, 1));
            l.x = ggml_add(ctx0, l.x, linear(cross + "to_out", h));

            h = linear(name + "mlp.mlp.2", ggml_gelu(ctx0, linear(name + "mlp.mlp.0", moved(l, normed("", l.x, T3_EPS), 3))));
            l.x = ggml_add(ctx0, l.x, ggml_mul(ctx0, h, part(l, 5)));
            ggml_build_forward_expand(gf, l.x);
        }); }
    }
    for (size_t j = 0; j < n_lanes; j++) { on_lane(j, [&](int, int) { ls[j].x = linear(top + "out_layer", normed("", ls[j].x, T3_EPS_LAST)); }); }
    if (!by_rows) {
        ggml_set_name(ls[1].x, "out_1");
        ggml_set_output(ls[1].x);
        ggml_build_forward_expand(gf, ls[1].x);
        return finish(ls[0].x);
    }
    ggml_tensor * out = ls[0].x;
    on_lane(0, [&](int, int) { for (size_t i = 1; i < n_lanes; i++) { out = ggml_concat(ctx0, out, ls[i].x, 1); } });
    return finish(out);
}

ggml_cgraph * mtmd_graph_trellis::build_structure() {
    make_room(1);
    ggml_tensor * out = nullptr;
    lane_rows = 1;
    on_lane(0, [&](int, int) {
        const std::string top = "voxels_structure.";
        int64_t n = (int64_t) n_coarse * n_coarse * n_coarse;
        ggml_tensor * x = input(GGML_TYPE_F32, "inp_latent", n_coarse_values, n);
        ggml_tensor * cells[3];
        for (int i = 0; i < 3; i++) { cells[i] = input(GGML_TYPE_I32, ("inp_near_" + std::to_string(i)).c_str(), 27 * (n << 3 * i)); }
        auto conv = [&](const std::string & norm, const std::string & name, ggml_tensor * y, int level) { return around(top + name, ggml_silu(ctx0, normed(top + norm, y, 1e-5f)), cells[level]); };
        auto block = [&](const std::string & name, int level) { x = ggml_add(ctx0, x, conv(name + "norm2", name + "conv2", conv(name + "norm1", name + "conv1", x, level), level)); };
        x = around(top + "input_layer", x, cells[0]);
        for (int i = 0; i < 2; i++) { block("middle_block." + std::to_string(i) + ".", 0); }
        for (int level = 0; level < 3; level++) {
            for (int i = 0; i < 2; i++) { block("blocks." + std::to_string(3 * level + i) + ".", level); }
            if (level < 2) { // the values of the 8 halves of a voxel become their rows
                x = around(top + "blocks." + std::to_string(3 * level + 2) + ".conv", x, cells[level]);
                x = ggml_reshape_3d(ctx0, x, 8, x->ne[0] / 8, x->ne[1]);
                x = ggml_cont_2d(ctx0, ggml_permute(ctx0, x, 1, 0, 2, 3), x->ne[1], 8 * x->ne[2]);
            }
        }
        out = conv("out_layer.0", "out_layer.2", x, 2);
    });
    return finish(out);
}

int mtmd_graph_trellis::level_values(int level) { return T3_LEVELS[level]; }

ggml_cgraph * mtmd_graph_trellis::build_level(const std::string & top, int level, int64_t n_voxels, bool places_only) {
    make_room(1);
    ggml_tensor * out = nullptr;
    lane_rows = 1;
    on_lane(0, [&](int, int) {
        const int64_t c = T3_LEVELS[level];
        auto name_of = [&](int level, int i) { return top + "blocks." + std::to_string(level) + "." + std::to_string(i) + "."; };
        auto last_of = [&](int level) { int i = 0; while (has(name_of(level, i) + "norm.weight")) { i++; } return i; };
        ggml_tensor * cells = input(GGML_TYPE_I32, "inp_near", 27 * n_voxels);
        ggml_tensor * x;
        if (level == 0) {
            x = linear(top + "from_latent", input(GGML_TYPE_F32, "inp_latent", n_latent, n_voxels));
        } else { // the second half of the block that divides the voxels
            const int64_t c_skip = T3_LEVELS[level - 1] / 8;
            ggml_tensor * both = input(GGML_TYPE_F32, "inp_latent", c + c_skip, n_voxels);
            ggml_tensor * h    = ggml_cont(ctx0, ggml_view_2d(ctx0, both, c, n_voxels, both->nb[1], 0));
            ggml_tensor * skip = ggml_cont_3d(ctx0, ggml_view_2d(ctx0, both, c_skip, n_voxels, both->nb[1], c * both->nb[0]), 1, c_skip, n_voxels);
            h = around(name_of(level - 1, last_of(level - 1)) + "conv2", ggml_silu(ctx0, normed("", h, T3_EPS)), cells);
            x = ggml_add(ctx0, h, ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, skip, c / c_skip, c_skip, n_voxels, 1), c, n_voxels));
        }
        const int n_blocks = last_of(level);
        for (int i = 0; i < n_blocks; i++) {
            const std::string name = name_of(level, i);
            ggml_tensor * h = normed(name + "norm", around(name + "conv", x, cells), T3_EPS);
            x = ggml_add(ctx0, x, linear(name + "mlp.2", ggml_silu(ctx0, linear(name + "mlp.0", h))));
        }
        if (level + 1 == n_levels) {
            out = linear(top + "output_layer", normed("", x, T3_EPS_LAST));
            return;
        }
        const std::string name = name_of(level, n_blocks);
        out = has(name + "to_subdiv.weight") ? linear(name + "to_subdiv", x) : nullptr;
        if (!places_only) {
            ggml_tensor * h = around(name + "conv1", ggml_silu(ctx0, normed(name + "norm1", x, T3_EPS)), cells);
            out = ggml_concat(ctx0, out ? ggml_concat(ctx0, out, h, 0) : h, x, 0); // x last: it is the largest and stands twice only here
        }
    });
    return finish(out);
}

//
// the way from the picture to the object
//

static double ms_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }

// the numbers of a stage in the log. false: some are no numbers
bool mtmd_gen_image_numbers(const char * what, const std::vector<float> & x) {
    double sum = 0.0, squares = 0.0;
    size_t n_bad = 0;
    for (float v : x) {
        if (std::isfinite(v)) { sum += v; squares += (double) v * v; } else { n_bad++; }
    }
    const double n = std::max<size_t>(1, x.size() - n_bad);
    LOG_INF("%s: %s: %zu values, mean %.4f, spread %.4f\n", __func__, what, x.size(), sum / n, std::sqrt(std::max(0.0, squares / n - sum / n * (sum / n))));
    if (n_bad > 0) { LOG_ERR("%s: %s: %zu of %zu values are no numbers\n", __func__, what, n_bad, x.size()); }
    return n_bad == 0;
}

template <typename T>
static std::pair<const void *, size_t> raw_of(const std::vector<T> & v) { return { v.data(), v.size() * sizeof(T) }; }

bool mtmd_gen_image_runner::object_see(const std::vector<float> & patches, int w, int h, std::vector<float> & seen, const std::vector<int> & after) {
    std::vector<float> cos, sin;
    t3::eye_places(w, h, cos, sin);
    const bool ok = run_part(OBJECT_EYE, std::to_string(w) + " x " + std::to_string(h) + " patches" + (after.empty() ? "" : ", rows of " + std::to_string(after.size()) + " layers"), [&]() {
        auto g = std::make_unique<t3>(weights);
        set_lanes(*g);
        ggml_cgraph * gf = g->build_eye(w, h, after);
        graph = std::move(g);
        return gf;
    }, { { "inp_patches", raw_of(patches) }, { "inp_cos", raw_of(cos) }, { "inp_sin", raw_of(sin) } }, seen);
    return ok && mtmd_gen_image_numbers("the encoded picture", seen);
}

bool mtmd_gen_image_runner::object_walk(const object_net & net, const object_steps & how, std::vector<float> & x) {
    const auto levels = how.levels.empty() ? t3::levels(how.n_steps, how.shift) : how.levels;
    const auto both_graph = net.builds(true, true);
    const bool two_passes = how.guidance != 1.0f;
    int i = 0; // the step: another way goes on where the last one had no room
    for (bool cpu : { false, true }) {
        running next;
        next.part      = net.part;
        next.shape     = net.shape;
        next.choices   = { { true, false }, { false, false } };
        if (cpu) { next.choices = { { false, false, 1, true } }; }
        next.graphs    = { net.builds(true, false) };
        next.pair      = cpu ? std::function<ggml_cgraph * ()>() : two_passes ? both_graph : next.graphs[0];
        next.pair_rows = net.n_rows;
        next.pair_apart = two_passes;
        for (bool there = enter(std::move(next)); there; there = enter_smaller()) {
            bool no_room = false;
            for (; i < how.n_steps; i++) {
                const float t = levels[i];
                const auto begun = std::chrono::steady_clock::now();
                const auto time = net.waves ? net.waves(t) : t3::waves(t);
                const auto rows = net.reads ? net.reads(x) : x;
                const bool guided = two_passes && t >= how.guided_from && t <= how.guided_to, pair = lanes && two_passes; // both cards run on when the guidance has ended: the first one takes as long alone
                std::vector<float> v, without;
                bool ok = true;
                if (pair) {
                    auto inp = net.give("", true, rows, time), more = net.give("_1", false, rows, time);
                    inp.insert(inp.end(), more.begin(), more.end());
                    std::vector<std::pair<std::string, std::vector<float>>> second = { { "out_1", std::vector<float>(x.size()) } };
                    ok = compute(both_graph, inp, v, no_room, "both passes", &second);
                    without = std::move(second[0].second);
                } else {
                    ok = compute(net.builds(true, false), net.give("", true, rows, time), v, no_room) && (!guided || compute(net.builds(false, true), net.give("", false, rows, time), without, no_room));
                }
                if (no_room) { break; }
                if (!ok) { leave(); return false; }
                if (guided && net.mixes) { net.mixes(v, without); }
                else if (guided) { v = t3::guided(x, t, v, without, how.guidance, how.rescale); }
                if (!mtmd_gen_image_numbers("velocity", v)) { leave(); return false; }
                if (live && i + 1 < how.n_steps) {
                    auto end = x; // where all noise is gone if it goes on straight from here
                    for (size_t j = 0; j < x.size(); j++) { end[j] = net.renews ? v[j] : end[j] - t * v[j]; }
                    if (!net.show(i + 1, how.n_steps, end)) { x = std::move(end); leave(); return true; }
                }
                if (net.renews) { net.renews(i, levels[i + 1], v, x); }
                else { for (size_t j = 0; j < x.size(); j++) { x[j] -= (t - levels[i + 1]) * v[j]; } }
                LOG_INF("%s: step %d of %d, %s, %s, %.0f ms\n", __func__, i + 1, how.n_steps, net.shape.c_str(), pair ? "a pass on each GPU" : lanes ? "one pass, half of it on each GPU" : guided ? "two passes" : "one pass", ms_since(begun));
            }
            if (!no_room) {
                leave();
                return true;
            }
        }
    }
    return false;
}

// beside: of each voxel, values that the network reads behind the noisy ones, or empty
bool mtmd_gen_image_runner::object_flow(int part, const std::vector<voxel> & at, const std::vector<float> & seen, const std::vector<float> & beside, const object_steps & how, std::vector<float> & x, const std::vector<float> & points) {
    const std::string top = mtmd_gen_image_parts()[part].prefixes[0].substr(6); // behind v.gen.
    const size_t n = at.size();
    std::vector<int32_t> pos[3];
    for (int i = 0; i < 3; i++) { for (const auto & v : at) { pos[i].push_back(v[i]); } }
    const std::vector<float> nothing(t3::n_seen_values, 0.0f); // the model learned to do without a picture with zeros in its place: all of its rows are alike, so one will do
    const int n_seen = (int) (seen.size() / t3::n_seen_values);
    object_net net;
    net.part   = part;
    net.n_rows = (int) n;
    net.shape  = std::to_string(n) + " voxels";
    const bool pointed = !points.empty();
    net.builds = [this, top, n, n_seen, pointed](bool with, bool without) {
        std::vector<int> passes;
        if (with) { passes.push_back(n_seen); }
        if (without) { passes.push_back(1); }
        return [this, top, n, passes, pointed]() {
            auto g = std::make_unique<t3>(weights);
            set_lanes(*g);
            ggml_cgraph * gf = g->build_velocity(top, (int) n, passes, pointed);
            graph = std::move(g);
            return gf;
        };
    };
    net.give = [&](const std::string & of, bool with, const std::vector<float> & rows, const std::vector<float> & time) {
        inputs res = { { "inp_latent" + of, raw_of(rows) }, { "inp_seen" + of, raw_of(with ? seen : nothing) }, { "inp_time" + of, raw_of(time) }, { "inp_pos_0" + of, raw_of(pos[0]) }, { "inp_pos_1" + of, raw_of(pos[1]) }, { "inp_pos_2" + of, raw_of(pos[2]) } };
        if (pointed) { res.push_back({ "inp_points" + of, raw_of(points) }); }
        return res;
    };
    if (!beside.empty()) { net.reads = [&](const std::vector<float> & x) { return mtmd_gen_image_join(x, (int) (x.size() / n), beside, (int) (beside.size() / n)); }; }
    net.show = [&](int step, int n_steps, const std::vector<float> & end) { return show_object(step, n_steps, part, at, end, beside, how.side); };
    return object_walk(net, how, x);
}

bool mtmd_gen_image_runner::show_object(int step, int n_steps, int part, const std::vector<voxel> & at, const std::vector<float> & x, const std::vector<float> & shape, int side) {
    const bool places = part == OBJECT_FLOW_PLACES, colours = part == OBJECT_FLOW_LOOKS;
    const latent_look * solid = look_of(places ? "trellis-places" : "trellis-shape"), * paint = colours ? look_of("trellis-colours") : nullptr;
    const auto & form = colours ? shape : x;
    if (!solid || form.size() != at.size() * solid->n_values || (paint && x.size() != at.size() * paint->n_values)) { return live(step, n_steps, side, 0, 0, nullptr); }
    struct point { float p[3], rgb[3]; };
    std::vector<point> seen;
    static constexpr size_t most = 100000; // the page draws a skin around them: a place left out is a hole in it
    const size_t every = 1 + (at.size() - 1) / most;
    for (size_t i = 0; i < at.size(); i += every) {
        float s[6] = { 0.5f, 0.5f, 0.5f, 0.0f, 0.0f, 0.0f };
        point q = { {}, { 0.8f, 0.8f, 0.8f } };
        if (places) {
            float taken;
            solid->apply(&form[i * solid->n_values], &taken);
            if (taken < 0.1f) { continue; }
        } else {
            solid->apply(&form[i * solid->n_values], s);
            if (paint) { paint->apply(&x[i * paint->n_values], q.rgb); }
        }
        for (int c = 0; c < 3; c++) { q.p[c] = (at[i][c] + std::clamp(s[c], 0.0f, 1.0f)) / side; }
        seen.push_back(q);
    }
    // shortcut: as if the picture showed it from straight ahead, its back like its front. Seen from elsewhere, colours lie beside their place until the last steps
    float least[3] = { 1.0f, 1.0f, 1.0f }, last[3] = { 0.0f, 0.0f, 0.0f };
    for (const auto & q : seen) { for (int c = 0; c < 3; c++) { least[c] = std::min(least[c], q.p[c]); last[c] = std::max(last[c], q.p[c]); } }
    std::vector<uint8_t> out;
    for (auto & q : seen) {
        if (!paint && !front.empty()) {
            auto place = [&](int c) { return std::clamp((int) (n_front * (q.p[c] - least[c]) / std::max(last[c] - least[c], 1e-6f)), 0, n_front - 1); };
            std::copy_n(&front[3 * ((size_t) (n_front - 1 - place(2)) * n_front + place(0))], 3, q.rgb);
        }
        for (float v : { q.p[0], q.p[2], 1.0f - q.p[1], q.rgb[0], q.rgb[1], q.rgb[2] }) { out.push_back((uint8_t) std::lround(255.0f * std::clamp(v, 0.0f, 1.0f))); }
    }
    return live(step, n_steps, side, 0, (int) (out.size() / 6), out.data());
}

bool mtmd_gen_image_runner::object_places(const std::vector<float> & latent, std::vector<voxel> & at, bool fine) {
    std::vector<voxel> grid[3];
    std::vector<int32_t> cells[3];
    static constexpr int n = t3::n_coarse;
    for (int i = 0; i < n * n * n; i++) { grid[0].push_back({ i / (n * n), i / n % n, i % n }); }
    for (int level = 0; level < 3; level++) {
        cells[level] = voxel_neighbours(grid[level]);
        for (size_t i = 0; level < 2 && i < 8 * grid[level].size(); i++) { // here the halves along z come first
            const auto & v = grid[level][i / 8];
            grid[level + 1].push_back({ 2 * v[0] + (int) (i >> 2 & 1), 2 * v[1] + (int) (i >> 1 & 1), 2 * v[2] + (int) (i & 1) });
        }
    }
    std::vector<float> full;
    if (!run_part(OBJECT_PLACES, "all", [&]() {
        auto g = std::make_unique<t3>(weights);
        set_lanes(*g);
        ggml_cgraph * gf = g->build_structure();
        graph = std::move(g);
        return gf;
    }, { { "inp_latent", raw_of(latent) }, { "inp_near_0", raw_of(cells[0]) }, { "inp_near_1", raw_of(cells[1]) }, { "inp_near_2", raw_of(cells[2]) } }, full)) {
        return false;
    }
    if (!mtmd_gen_image_numbers("places", full)) { return false; }
    std::vector<float> taken((size_t) n * n * n, 0.0f); // of the 64 places in each cell
    for (size_t i = 0; i < full.size(); i++) { if (full[i] > 0.0f) { const auto & v = grid[2][i]; taken[((size_t) (v[0] / 4) * n + v[1] / 4) * n + v[2] / 4] += 1.0f / 64; } }
    learn("trellis-places", latent, t3::n_coarse_values, taken, 1);
    at.clear();
    for (size_t i = 0; i < full.size(); i++) { if (full[i] > 0.0f) { at.push_back(grid[2][i]); } }
    if (!fine) { at = voxel_coarse(std::move(at), 4 * n, 2 * n); }
    return true;
}

// where the whole has no room on the card, slices of it, each with the voxels around it that it reads: the same numbers
bool mtmd_gen_image_runner::object_sliced(const std::vector<voxel> & at, const std::vector<float> & x, int reach,
        const std::function<bool(const std::vector<voxel> & at, const std::vector<float> & x, std::vector<float> & made, bool may_cpu)> & run, std::vector<float> & made, int & n_slices, size_t & n_most) {
    const size_t n = at.size(), n_in = x.size() / n;
    bool ok = false;
    for (int want = 1; !ok; want *= 2) {
        const auto slices = voxel_slices(at, want, reach);
        if (want > 1 && slices[0].rows.size() * 4 > n_most * 3) { break; } // more slices are hardly smaller
        n_most   = slices[0].rows.size();
        n_slices = (int) slices.size();
        if (n_slices == 1) {
            ok = run(at, x, made, false);
            continue;
        }
        for (const auto & s : slices) {
            std::vector<voxel> at_s(s.rows.size());
            std::vector<float> x_s(s.rows.size() * n_in), made_s;
            voxel_threads(s.rows.size(), [&](size_t from, size_t to) {
                for (size_t i = from; i < to; i++) {
                    at_s[i] = at[s.rows[i]];
                    std::copy_n(x.data() + s.rows[i] * n_in, n_in, x_s.data() + i * n_in);
                }
            });
            ok = run(at_s, x_s, made_s, false);
            if (!ok) { break; }
            const size_t n_out = made_s.size() / s.rows.size();
            made.resize(n * n_out);
            voxel_threads(s.n_own, [&](size_t from, size_t to) {
                for (size_t i = from; i < to; i++) { std::copy_n(made_s.data() + i * n_out, n_out, made.data() + s.rows[i] * n_out); }
            });
        }
    }
    if (!ok) {
        n_slices = 1;
        if (!run(at, x, made, true)) { return false; }
    }
    return true;
}

// at: the voxels of the latent, then those of the result. splits: filled when the decoder says how the voxels divide, else read. out empty: only the voxels are asked for
bool mtmd_gen_image_runner::object_decode(int part, std::vector<voxel> & at, std::vector<float> x, std::vector<std::vector<float>> & splits, std::vector<float> * out) {
    const std::string top = mtmd_gen_image_parts()[part].prefixes[0].substr(6);
    const bool says = part == OBJECT_SHAPE;
    if (says) { splits.clear(); }
    for (int level = 0; level < t3::n_levels; level++) {
        const bool last = level + 1 == t3::n_levels, places_only = !out && level + 2 == t3::n_levels;
        const auto t0 = std::chrono::steady_clock::now();
        const size_t n = at.size(), n_in = x.size() / n;
        int reach = 2; // a voxel reads its neighbours: once a block, once before and once behind them
        while (model.cbx_tensors.count(mtmd_gen_image_parts()[part].prefixes[0] + "blocks." + std::to_string(level) + "." + std::to_string(reach - 2) + ".norm.weight")) { reach++; }
        std::vector<float> made;
        double ms_cells = 0.0;
        int n_slices = 0;
        auto run = [&](const std::vector<voxel> & at, const std::vector<float> & x, std::vector<float> & made, bool may_cpu) {
            const auto t = std::chrono::steady_clock::now();
            const auto cells = voxel_neighbours(at);
            ms_cells += ms_since(t);
            return run_part(part, "level " + std::to_string(level) + ", " + std::to_string(at.size()) + " voxels" + (places_only ? ", their halves alone" : ""), [&]() {
                auto g = std::make_unique<t3>(weights);
                set_lanes(*g);
                ggml_cgraph * gf = g->build_level(top, level, (int64_t) at.size(), places_only);
                graph = std::move(g);
                return gf;
            }, { { "inp_near", raw_of(cells) }, { "inp_latent", raw_of(x) } }, made, may_cpu);
        };
        size_t n_most = 0;
        if (!object_sliced(at, x, reach, run, made, n_slices, n_most)) { return false; }
        if (n_slices > 1) { LOG_INF("%s: %s level %d: %d slices, the largest of %zu voxels\n", __func__, top.c_str(), level, n_slices, n_most); }
        const double ms_run = ms_since(t0) - ms_cells;
        if (!mtmd_gen_image_numbers(top.c_str(), made)) { return false; }
        if (last) {
            LOG_INF("%s: %s level %d: neighbours %.0f ms, graph %.0f ms, all %.0f ms\n", __func__, top.c_str(), level, ms_cells, ms_run, ms_since(t0));
            *out = std::move(made);
            return true;
        }
        const size_t n_flags = says ? 8 : 0, n_each = made.size() / n;
        if (says) {
            splits.emplace_back(8 * n);
            for (size_t i = 0; i < n; i++) { std::copy_n(made.begin() + i * n_each, 8, splits.back().begin() + 8 * i); }
        }
        const auto split = voxel_halves(at, splits[level]);
        LOG_INF("%s: %s level %d: %zu voxels become %zu\n", __func__, top.c_str(), level, n, split.at.size());
        if (split.at.empty()) { LOG_ERR("%s: no voxel is left\n", __func__); return false; }
        at = split.at;
        if (places_only) { return true; }
        // shortcut: the rows of the halves are picked in RAM; on the card when these copies count
        const size_t n_h = t3::level_values(level + 1), n_skip = t3::level_values(level) / 8;
        x.resize(at.size() * (n_h + n_skip));
        voxel_threads(at.size(), [&](size_t from, size_t to) {
            for (size_t i = from; i < to; i++) {
                const float * row = made.data() + (split.from[i] / 8) * n_each + n_flags;
                const size_t half = split.from[i] % 8;
                std::copy_n(row + half * n_h, n_h, x.data() + i * (n_h + n_skip));
                std::copy_n(row + 8 * n_h + half * n_skip, n_skip, x.data() + i * (n_h + n_skip) + n_h);
            }
        });
        LOG_INF("%s: %s level %d: neighbours %.0f ms, graph %.0f ms, all %.0f ms\n", __func__, top.c_str(), level, ms_cells, ms_run, ms_since(t0));
    }
    return false;
}

bool mtmd_gen_image_runner::make_object(const std::vector<float> patches[2], uint64_t seed, const std::function<bool(const char *)> & said, voxel_mesh & mesh, std::vector<float> & looks) {
    static constexpr int n_low = 512, n_high = 1024, n_each = 16; // voxels a side of the first shape and of the last one, and those of them that one of the latent stands for
    std::vector<float> seen[2];
    if (!said("looking at the picture") || !object_see(patches[0], n_low / 16, n_low / 16, seen[0]) || !object_see(patches[1], n_high / 16, n_high / 16, seen[1])) { return false; }
    uint32_t draw = 0;
    auto noise = [&](size_t n) { return mtmd_gen_image_philox(seed, n, draw++); };

    std::vector<voxel> at;
    static constexpr int n = t3::n_coarse;
    for (int i = 0; i < n * n * n; i++) { at.push_back({ i / (n * n), i / n % n, i % n }); }
    auto x = noise(at.size() * t3::n_coarse_values);
    if (!said("finding its place") || !object_flow(OBJECT_FLOW_PLACES, at, seen[0], {}, { 12, 5.0f, 7.5f, 0.7f, n }, x) || !object_places(x, at)) { return false; }
    LOG_INF("%s: %zu of %d places are taken\n", __func__, at.size(), 8 * n * n * n);
    if (at.empty()) { LOG_ERR("%s: the model saw no object in the picture\n", __func__); return false; }

    const object_steps of_shape = { 12, 3.0f, 7.5f, 0.5f, n_low / n_each };
    std::vector<std::vector<float>> splits;
    x = noise(at.size() * t3::n_latent);
    if (!said("rough shape") || !object_flow(OBJECT_FLOW_SHAPE_LOW, at, seen[0], {}, of_shape, x) || !object_decode(OBJECT_SHAPE, at, t3::for_decoder(x, false), splits, nullptr)) { return false; }
    // the finest grid whose rows the network can take
    int n_grid = n_high;
    std::vector<voxel> fine = voxel_coarse(at, n_low, n_grid / n_each);
    LOG_INF("%s: %zu voxels of the rough shape, %zu rows for the fine one\n", __func__, at.size(), fine.size());
    at = fine;
    x = noise(at.size() * t3::n_latent);
    if (!said("fine shape") || !object_flow(OBJECT_FLOW_SHAPE, at, seen[1], {}, { of_shape.n_steps, of_shape.shift, of_shape.guidance, of_shape.rescale, n_grid / n_each }, x)) { return false; }
    const auto rows = at;
    auto look = noise(at.size() * t3::n_latent);
    if (!said("colours") || !object_flow(OBJECT_FLOW_LOOKS, at, seen[1], x, { 12, 3.0f, 1.0f, 0.0f, n_grid / n_each }, look)) { return false; }

    std::vector<float> made;
    const auto begun = std::chrono::steady_clock::now();
    if (!said("surface") || !object_decode(OBJECT_SHAPE, at, t3::for_decoder(x, false), splits, &made)) { return false; }
    mesh = voxel_surface(at, made, n_grid);
    at = rows;
    if (!object_decode(OBJECT_LOOKS, at, t3::for_decoder(look, true), splits, &looks)) { return false; }
    for (float & v : looks) { v = 0.5f * v + 0.5f; }
    { // what each place of the latent became: where its surface lies and looks to, and its colour
        const voxel_index index(rows);
        const auto normals = mesh_normals(mesh);
        const size_t n_rows = rows.size(), n_looks = looks.size() / at.size();
        std::vector<float> n_in(n_rows, 0.0f), shape(6 * n_rows, 0.0f), colour(3 * n_rows, 0.0f);
        for (size_t i = 0; i < at.size(); i++) {
            const int32_t r = index.find({ at[i][0] / n_each, at[i][1] / n_each, at[i][2] / n_each });
            if (r < 0) { continue; }
            n_in[r] += 1.0f;
            for (int c = 0; c < 3; c++) {
                shape[6 * r + c]     += (mesh.vertices[i][c] + 0.5f) * n_grid / n_each - rows[r][c];
                shape[6 * r + 3 + c] += normals[i][c];
                colour[3 * r + c]    += looks[n_looks * i + c];
            }
        }
        std::vector<float> of_shape_x, of_look_x, shape_made, colour_made;
        for (size_t r = 0; r < n_rows; r++) {
            if (n_in[r] == 0.0f) { continue; }
            of_shape_x.insert(of_shape_x.end(), &x[r * t3::n_latent], &x[r * t3::n_latent] + t3::n_latent);
            of_look_x.insert(of_look_x.end(), &look[r * t3::n_latent], &look[r * t3::n_latent] + t3::n_latent);
            for (int c = 0; c < 6; c++) { shape_made.push_back(shape[6 * r + c] / n_in[r]); }
            for (int c = 0; c < 3; c++) { colour_made.push_back(colour[3 * r + c] / n_in[r]); }
        }
        learn("trellis-shape", of_shape_x, t3::n_latent, shape_made, 6);
        learn("trellis-colours", of_look_x, t3::n_latent, colour_made, 3);
    }
    LOG_INF("%s: %zu voxels, %zu triangles, decoded in %.0f ms\n", __func__, at.size(), mesh.faces.size(), ms_since(begun));
    return !mesh.faces.empty();
}
