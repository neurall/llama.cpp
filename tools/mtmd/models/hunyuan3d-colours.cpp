#include "../mtmd-gen-image.h"
#include "../mesh-views-fork.h"
#include "../object-picture-fork.h"

#include <algorithm>
#include <cmath>
#include <memory>

// The colours of Hunyuan3D 2.1: a Stable Diffusion 2.1 network paints six views of a mesh at once, each as colours and as metal and roughness. The twelve pictures read each other, the picture of the thing through a second
// network of the same kind, and its rows of DINOv2. Then each corner of the mesh takes its values from the views that show it.
// Ported from the code of its publisher and from diffusers. x: [width, height, channels, pictures], the six views of the colours first

using hy_colours = mtmd_graph_hunyuan3d_colours;

static constexpr float HYC_EYE_EPS = 1e-6f;

template <typename T> static std::pair<const void *, size_t> hyc_raw(const std::vector<T> & v) { return { v.data(), v.size() * sizeof(T) }; }
template <typename T> static std::pair<const void *, size_t> hyc_raw(std::vector<T> && v) = delete;

//
// what stands beside the networks
//

// the squares of the noise of Stable Diffusion, moved so that nothing of the picture is left at the last level
std::vector<double> mtmd_graph_hunyuan3d_colours::noises(int n_steps) {
    std::vector<double> kept;
    const double lo = std::sqrt(0.00085), hi = std::sqrt(0.012);
    double all = 1.0;
    for (int i = 0; i < 1000; i++) {
        const double beta = lo + (hi - lo) * i / 999.0;
        all *= 1.0 - beta * beta;
        kept.push_back(std::sqrt(all));
    }
    const double first = kept.front(), last = kept.back();
    std::vector<double> res;
    for (int i = 0; i < n_steps; i++) {
        const int at = (int) time_of(i, n_steps);
        const double k = (kept[at] - last) * first / (first - last), square = at == 999 ? std::pow(2.0, -24) : k * k;
        res.push_back(std::sqrt((1.0 - square) / square));
    }
    res.push_back(0.0);
    return res;
}

float mtmd_graph_hunyuan3d_colours::time_of(int step, int n_steps) { return (float) std::clamp(std::nearbyint(1000.0 - step * 1000.0 / n_steps) - 1.0, 0.0, 999.0); }

// UniPC of second order: the picture that the network sees now corrects the last step, then it and the one before tell the next
void mtmd_graph_hunyuan3d_colours::steps::go(int i, const std::vector<float> & made, std::vector<float> & x) {
    const double s = noises[i], next = noises[i + 1], kept = 1.0 / std::sqrt(s * s + 1.0);
    std::vector<float> m(x.size());
    for (size_t j = 0; j < x.size(); j++) { m[j] = (float) (kept * x[j] - s * kept * made[j]); }
    auto moved = [&](double from, double to, double h, const std::vector<float> & middle, double older, double newer) { // older, newer: how much of the change to these pictures
        const double a = 1.0 / std::sqrt(to * to + 1.0), by = to * a * std::sqrt(from * from + 1.0) / from, b = -a * std::expm1(-h);
        for (size_t j = 0; j < x.size(); j++) {
            x[j] = (float) (by * start[j] + b * (middle[j] + (older != 0.0 ? older * (before[j] - middle[j]) : 0.0) + newer * (m[j] - middle[j])));
        }
    };
    if (i > 0) {
        const double prev = noises[i - 1], h = std::log(prev / s);
        double older = 0.0, newer = 0.5;
        if (i > 1) {
            const double at = -std::log(noises[i - 2] / prev) / h, e = std::expm1(-h), phi = e / -h - 1.0, b1 = phi / e, b2 = 2.0 * (phi / -h - 0.5) / e; // at: of the older picture, in steps
            older = (b1 - b2) / (1.0 - at);
            newer = b1 - older;
            older /= at;
        }
        moved(prev, s, h, seen, older, newer);
    }
    start = x;
    before.swap(seen);
    seen = m;
    if (next == 0.0) { x = seen; return; }
    const double h = std::log(s / next), older = i > 0 ? -0.5 * h / std::log(noises[i - 1] / s) : 0.0;
    moved(s, next, h, seen, older, 0.0);
}

// cubic, as torch makes a picture smaller without reading all of it
std::vector<float> mtmd_graph_hunyuan3d_colours::eye_places(const std::vector<float> & table, int n_side) {
    static constexpr int width = n_eye_width;
    const int n = (int) std::lround(std::sqrt((double) (table.size() / width - 1)));
    std::vector<float> res(table.begin(), table.begin() + width); // of the first row, which is no place
    res.resize((size_t) (1 + n_side * n_side) * width, 0.0f);
    auto shares = [&](int i, int & from) {
        const double at = (i + 0.5) * n / n_side - 0.5, t = at - std::floor(at), a = -0.75;
        from = (int) std::floor(at) - 1;
        auto near_ = [&](double d) { return ((a + 2.0) * d - (a + 3.0)) * d * d + 1.0; };
        auto far_  = [&](double d) { return ((a * d - 5.0 * a) * d + 8.0 * a) * d - 4.0 * a; };
        return std::array<double, 4>{ far_(t + 1.0), near_(t), near_(1.0 - t), far_(2.0 - t) };
    };
    for (int y = 0; y < n_side; y++) { for (int x = 0; x < n_side; x++) {
        int top, left;
        const auto down = shares(y, top), across = shares(x, left);
        float * to = &res[(size_t) (1 + y * n_side + x) * width];
        for (int i = 0; i < 16; i++) {
            const int row = std::clamp(top + i / 4, 0, n - 1), column = std::clamp(left + i % 4, 0, n - 1);
            const float * from = &table[(size_t) (1 + row * n + column) * width];
            const float share = (float) (down[i / 4] * across[i % 4]);
            for (int k = 0; k < width; k++) { to[k] += share * from[k]; }
        }
    } }
    return res;
}

// places: [6][n_view][n_view][3], 1: nothing there. The cells of each level of the network, view for view: which voxel of 8 for each cell a side they show
std::vector<int32_t> mtmd_graph_hunyuan3d_colours::voxels_of(const std::vector<float> & places, int axis) {
    std::vector<int32_t> res;
    for (int n = n_cells; n >= n_cells / 8; n /= 2) {
        const int wide = n_view / n;
        for (int i = 0; i < n_views * n * n; i++) {
            const size_t first = ((size_t) i / (n * n) * n_view + (size_t) (i / n % n) * wide) * n_view + (size_t) (i % n) * wide;
            double sum = 0.0;
            int n_there = 0;
            for (int k = 0; k < wide * wide; k++) {
                const float * p = &places[3 * (first + (size_t) (k / wide) * n_view + k % wide)];
                if (std::max({ p[0], p[1], p[2] }) > 254.5f / 255.0f) { continue; }
                sum += p[axis];
                n_there++;
            }
            res.push_back(n_there < wide * wide / 16 ? 0 : (int32_t) std::nearbyint(std::clamp(sum / std::max(n_there, 1), 0.0, 1.0) * (8 * n - 1)));
        }
    }
    return res;
}

//
// the networks
//

ggml_tensor * mtmd_graph_hunyuan3d_colours::projected(const std::string & name, ggml_tensor * x) const {
    x = product(weight(name + ".weight"), x);
    return has(name + ".bias") ? ggml_add(ctx0, x, weight(name + ".bias")) : x;
}

ggml_tensor * mtmd_graph_hunyuan3d_colours::group_normed(const std::string & name, ggml_tensor * x, float eps) const {
    ggml_tensor * w = weight(name + ".weight"), * b = weight(name + ".bias");
    return ggml_add(ctx0, ggml_mul(ctx0, ggml_group_norm(ctx0, x, 32, eps), ggml_reshape_3d(ctx0, w, 1, 1, w->ne[0])), ggml_reshape_3d(ctx0, b, 1, 1, b->ne[0]));
}

ggml_tensor * mtmd_graph_hunyuan3d_colours::resnet(const std::string & name, ggml_tensor * x, ggml_tensor * time) const {
    ggml_tensor * h = conv(ggml_silu(ctx0, group_normed(name + ".norm1", x, 1e-5f)), name + ".conv1");
    ggml_tensor * t = projected(name + ".time_emb_proj", time);
    h = ggml_add(ctx0, h, ggml_reshape_3d(ctx0, t, 1, 1, t->ne[0]));
    h = conv(ggml_silu(ctx0, group_normed(name + ".norm2", h, 1e-5f)), name + ".conv2");
    return ggml_add(ctx0, h, has(name + ".conv_shortcut.weight") ? conv(x, name + ".conv_shortcut", 1, 0) : x);
}

ggml_tensor * mtmd_graph_hunyuan3d_colours::heads(ggml_tensor * x) const { return ggml_reshape_4d(ctx0, x, n_head, x->ne[0] / n_head, x->ne[1], x->ne[2]); }

// q, k, v: [head, heads, rows, groups that do not see each other] to [width, rows, groups]
ggml_tensor * mtmd_graph_hunyuan3d_colours::asked(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v) const {
    auto half = [&](ggml_tensor * x) { return ggml_cast(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3), GGML_TYPE_F16); };
    ggml_tensor * out = ggml_flash_attn_ext(ctx0, ggml_permute(ctx0, q, 0, 2, 1, 3), half(k), half(v), nullptr, 1.0f / std::sqrt((float) n_head), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return ggml_reshape_3d(ctx0, out, q->ne[0] * q->ne[1], q->ne[2], q->ne[3]);
}

ggml_tensor * mtmd_graph_hunyuan3d_colours::block(const std::string & name, ggml_tensor * x, state & s) const {
    const int64_t width = x->ne[0], n = x->ne[1], n_pictures = x->ne[2], n_looks = n_pictures / n_views; // rows of a picture
    const std::string own = name + "transformer.";
    auto part = [&](ggml_tensor * y, int64_t look, int64_t n_rows, int64_t n_groups) { return ggml_view_3d(ctx0, y, width, n_rows, n_groups, y->nb[1], n_rows * y->nb[1], look * n_views * n * y->nb[1]); };
    auto all  = [&](ggml_tensor * y) { return ggml_reshape_3d(ctx0, y, width, n, n_pictures); };
    ggml_tensor * h = normed(own + "norm1", x, 1e-5f);
    if (n_looks == 0) { // the picture of the thing: what its rows are before they read each other is what the views read
        s.kept.push_back(ggml_reshape_1d(ctx0, h, width * n));
        x = ggml_add(ctx0, x, projected(own + "attn1.to_out.0", asked(heads(projected(own + "attn1.to_q", h)), heads(projected(own + "attn1.to_k", h)), heads(projected(own + "attn1.to_v", h)))));
    } else {
        ggml_tensor * of_look[2];
        for (int i = 0; i < 2; i++) { // each picture reads itself
            const std::string at = own + "attn1." + (i == 0 ? "" : "processor."), end = i == 0 ? "" : "_mr";
            ggml_tensor * y = part(h, i, n, n_views);
            of_look[i] = projected(at + "to_out" + end + ".0", asked(heads(projected(at + "to_q" + end, y)), heads(projected(at + "to_k" + end, y)), heads(projected(at + "to_v" + end, y))));
        }
        x = ggml_add(ctx0, x, ggml_concat(ctx0, of_look[0], of_look[1], 2));
        if (s.inp_kept) { // the views of the colours ask the picture of the thing, for both
            const std::string at = name + "attn_refview.";
            ggml_tensor * kept = ggml_view_2d(ctx0, s.inp_kept, width, n, width * s.inp_kept->nb[0], s.at_kept * s.inp_kept->nb[0]);
            s.at_kept += width * n;
            ggml_tensor * q = heads(projected(at + "to_q", part(h, 0, n_views * n, 1))), * k = heads(projected(at + "to_k", kept));
            for (int i = 0; i < 2; i++) {
                const std::string own_v = i == 0 ? at + "to_v" : at + "processor.to_v_mr", own_out = i == 0 ? at + "to_out.0" : at + "processor.to_out_mr.0";
                of_look[i] = projected(own_out, asked(q, k, heads(projected(own_v, kept))));
            }
            x = ggml_add(ctx0, x, all(ggml_concat(ctx0, of_look[0], of_look[1], 2)));
        }
        { // the six views read each other, and know which places they show
            const std::string at = name + "attn_multiview.";
            static constexpr int dims[3] = { 24, 24, 16 };
            ggml_tensor * y = ggml_reshape_3d(ctx0, h, width, n_views * n, n_looks), * pos[3];
            size_t from = 0;
            for (int64_t m = n_cells * n_cells; m > n; m /= 4) { from += n_views * m; }
            for (int i = 0; i < 3; i++) { pos[i] = ggml_view_1d(ctx0, s.inp_pos[i], n_views * n, from * sizeof(int32_t)); }
            ggml_tensor * q = rope(heads(projected(at + "to_q", y)), pos, dims), * k = rope(heads(projected(at + "to_k", y)), pos, dims);
            x = ggml_add(ctx0, x, all(projected(at + "to_out.0", asked(q, k, heads(projected(at + "to_v", y))))));
        }
    }
    auto reads = [&](const std::string & at, ggml_tensor * y, ggml_tensor * from) { return projected(at + "to_out.0", asked(heads(projected(at + "to_q", y)), heads(projected(at + "to_k", from)), heads(projected(at + "to_v", from)))); };
    h = normed(own + "norm2", x, 1e-5f);
    ggml_tensor * read = all(reads(own + "attn2.", ggml_reshape_3d(ctx0, h, width, n * n_pictures / s.text->ne[2], s.text->ne[2]), s.text));
    if (s.rows) { read = ggml_add(ctx0, read, all(reads(name + "attn_dino.", ggml_reshape_3d(ctx0, h, width, n * n_pictures, 1), s.rows))); }
    x = ggml_add(ctx0, x, read);
    h = projected(own + "ff.net.0.proj", normed(own + "norm3", x, 1e-5f));
    return ggml_add(ctx0, x, projected(own + "ff.net.2", ggml_geglu_erf_swapped(ctx0, h)));
}

ggml_tensor * mtmd_graph_hunyuan3d_colours::transformer(const std::string & name, ggml_tensor * x, state & s) const {
    const int64_t w = x->ne[0], h = x->ne[1], c = x->ne[2], n = x->ne[3];
    ggml_tensor * y = group_normed(name + ".norm", x, 1e-6f);
    y = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, y, w * h, c, n), 1, 0, 2, 3));
    y = projected(name + ".proj_out", block(name + ".transformer_blocks.0.", projected(name + ".proj_in", y), s));
    return ggml_add(ctx0, ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, y, 1, 0, 2, 3)), w, h, c, n), x);
}

// nullptr: the last block that the views read has kept its rows, nothing behind it counts
ggml_tensor * mtmd_graph_hunyuan3d_colours::network(const std::string & top, ggml_tensor * x, ggml_tensor * time, state & s) const {
    time = ggml_timestep_embedding(ctx0, time, (int) weight(top + "time_embedding.linear_1.weight")->ne[0], 10000);
    time = ggml_silu(ctx0, projected(top + "time_embedding.linear_2", ggml_silu(ctx0, projected(top + "time_embedding.linear_1", time))));
    auto both = [&](const std::string & part, int j) {
        x = resnet(part + "resnets." + std::to_string(j), x, time);
        const std::string reads = part + "attentions." + std::to_string(j);
        if (has(reads + ".norm.weight")) { x = transformer(reads, x, s); }
    };
    x = conv(x, top + "conv_in");
    std::vector<ggml_tensor *> ways = { x };
    for (int i = 0; has(top + "down_blocks." + std::to_string(i) + ".resnets.0.norm1.weight"); i++) {
        const std::string part = top + "down_blocks." + std::to_string(i) + ".";
        for (int j = 0; has(part + "resnets." + std::to_string(j) + ".norm1.weight"); j++) { both(part, j); ways.push_back(x); }
        if (has(part + "downsamplers.0.conv.weight")) { x = conv(x, part + "downsamplers.0.conv", 2); ways.push_back(x); }
    }
    both(top + "mid_block.", 0);
    x = resnet(top + "mid_block.resnets.1", x, time);
    for (int i = 0; has(top + "up_blocks." + std::to_string(i) + ".resnets.0.norm1.weight"); i++) {
        const std::string part = top + "up_blocks." + std::to_string(i) + ".";
        for (int j = 0; has(part + "resnets." + std::to_string(j) + ".norm1.weight"); j++) {
            x = ggml_concat(ctx0, x, ways.back(), 2);
            ways.pop_back();
            both(part, j);
        }
        if (has(part + "upsamplers.0.conv.weight")) { x = conv(ggml_upscale(ctx0, x, 2, GGML_SCALE_MODE_NEAREST), part + "upsamplers.0.conv"); }
    }
    return conv(ggml_silu(ctx0, group_normed(top + "conv_norm_out", x, 1e-5f)), top + "conv_out");
}

ggml_cgraph * mtmd_graph_hunyuan3d_colours::build_eye() {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string top = "hy_eye.", eye = top + "embeddings.";
        ggml_tensor * x = linear(eye + "patch_embeddings.projection", input(GGML_TYPE_F32, "inp_patches", 3 * n_eye_patch * n_eye_patch, n_seen - 1));
        x = ggml_concat(ctx0, ggml_reshape_2d(ctx0, weight(eye + "cls_token"), n_eye_width, 1), x, 1);
        x = ggml_add(ctx0, x, weight(eye + "position_embeddings"));
        auto split = [&](ggml_tensor * y) { return ggml_reshape_3d(ctx0, y, n_head, n_eye_width / n_head, n_seen); };
        for (int il = 0; has(top + "encoder.layer." + std::to_string(il) + ".norm1.weight"); il++) {
            const std::string name = top + "encoder.layer." + std::to_string(il) + ".", self = name + "attention.attention.";
            ggml_tensor * h = normed(name + "norm1", x, HYC_EYE_EPS);
            h = linear(name + "attention.output.dense", attention(split(linear(self + "query", h)), split(linear(self + "key", h)), split(linear(self + "value", h))));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, h, weight(name + "layer_scale1.lambda1")));
            h = linear(name + "mlp.weights_out", ggml_swiglu(ctx0, linear(name + "mlp.weights_in", normed(name + "norm2", x, HYC_EYE_EPS))));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, h, weight(name + "layer_scale2.lambda1")));
        }
        out = normed(top + "layernorm", x, HYC_EYE_EPS);
    });
    return finish(out);
}

static ggml_tensor * hyc_planes(ggml_context * ctx0, ggml_tensor * x, int side) { // of rows of values, one for each cell
    return ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_4d(ctx0, x, x->ne[0], side, side, x->ne[1] / side / side), 2, 0, 1, 3));
}

ggml_cgraph * mtmd_graph_hunyuan3d_colours::build_kept() {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string top = "hy_paint.unet_dual.";
        state s;
        ggml_tensor * text = weight(top + "learned_text_clip_ref");
        s.text = ggml_reshape_3d(ctx0, text, text->ne[0], text->ne[1], 1);
        network(top, hyc_planes(ctx0, input(GGML_TYPE_F32, "inp_latent", n_values, n_cells * n_cells), n_cells), input(GGML_TYPE_F32, "inp_time", 1), s);
        out = s.kept[0];
        for (size_t i = 1; i < s.kept.size(); i++) { out = ggml_concat(ctx0, out, s.kept[i], 0); }
    });
    return finish(out);
}

ggml_cgraph * mtmd_graph_hunyuan3d_colours::build_velocity(const std::vector<bool> & passes) {
    make_room(passes.size());
    lane_rows = (int) passes.size();
    ggml_tensor * first = nullptr;
    for (size_t j = 0; j < passes.size(); j++) { on_lane(j, [&](int, int) {
        const std::string of = j == 0 ? "" : "_1", top = "hy_paint.unet.", eye = top + "image_proj_model_dino.";
        state s;
        ggml_tensor * x = input(GGML_TYPE_F32, ("inp_latent" + of).c_str(), 3 * n_values, n_rows), * time = input(GGML_TYPE_F32, ("inp_time" + of).c_str(), 1);
        for (int i = 0; i < 3; i++) { s.inp_pos[i] = input(GGML_TYPE_I32, ("inp_pos_" + std::to_string(i) + of).c_str(), n_places); }
        ggml_tensor * rows; // four for each of the picture encoder
        if (passes[j]) {
            s.inp_kept = input(GGML_TYPE_F32, ("inp_kept" + of).c_str(), n_kept);
            rows = projected(eye + "proj", input(GGML_TYPE_F32, ("inp_seen" + of).c_str(), n_eye_width, n_seen));
        } else {
            rows = weight(eye + "proj.bias"); // without a picture its rows are zeros: all alike, so one will do
        }
        s.rows = normed(eye + "norm", ggml_reshape_2d(ctx0, rows, n_text_width, ggml_nelements(rows) / n_text_width), 1e-5f);
        auto text = [&](const char * look) { ggml_tensor * t = weight(top + "learned_text_clip_" + look); return ggml_reshape_3d(ctx0, t, t->ne[0], t->ne[1], 1); };
        s.text = ggml_concat(ctx0, text("albedo"), text("mr"), 2);
        x = network(top, hyc_planes(ctx0, x, n_cells), time, s);
        GGML_ASSERT(!s.inp_kept || s.at_kept == n_kept);
        x = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 2, 0, 3)), n_values, n_rows);
        if (j == 0) { first = x; return; }
        ggml_set_name(x, "out_1");
        ggml_set_output(x);
        ggml_build_forward_expand(gf, x);
    }); }
    return finish(first);
}

//
// from a mesh without colours to one with them
//

bool mtmd_gen_image_runner::is_hunyuan3d_coloured() const { return is_hunyuan3d() && model.cbx_tensors.count("v.gen.hy_paint.unet.conv_in.weight") > 0; }

bool mtmd_gen_image_runner::make_painted(const object_square & picture, uint64_t seed, const std::function<bool(const char *)> & said, const voxel_mesh & mesh, std::vector<float> & looks) {
    static constexpr int side = hy_colours::n_view, n_views = hy_colours::n_views, n_values = hy_colours::n_values, finer = 4; // finer: rays a side of a pixel
    static constexpr size_t n_pixels = (size_t) side * side, n_cells = hy_colours::n_cells * hy_colours::n_cells;
    if (!said("views of the mesh")) { return false; }
    voxel_mesh before = mesh_before_cameras(mesh);
    float reach = 0.0f;
    for (const auto & v : before.vertices) { reach = std::max(reach, mesh_dot(v.data(), v.data())); }
    for (auto & v : before.vertices) { for (float & c : v) { c *= 0.5f * hy_colours::n_ball / hy_colours::n_frame / std::max(std::sqrt(reach), 1e-20f); } } // its farthest corner lies on a ball that fits the picture
    const auto normals = mesh_normals(before);
    std::vector<mesh_view> views;
    std::vector<float> places(3 * n_pixels * n_views), turned(places.size()); // [view][row][column][3]
    for (int v = 0; v < n_views; v++) {
        views.push_back(mesh_seen(before, normals, mesh_cameras_low[v], side));
        const auto fine = mesh_seen(before, normals, mesh_cameras_low[v], finer * side);
        voxel_threads(n_pixels, [&](size_t from, size_t to) {
            for (size_t p = from; p < to; p++) {
                float sums[6] = {};
                for (int k = 0; k < finer * finer; k++) {
                    const size_t i = (p / side * finer + k / finer) * finer * side + p % side * finer + k % finer;
                    float at[6] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f }; // white: nothing there
                    if (fine.depth[i] > 0.0f) { hy_colours::shown(&fine.place[3 * i], at); for (int c = 0; c < 3; c++) { at[3 + c] = fine.flat[3 * i + c]; } hy_colours::shown_turn(&at[3]); }
                    for (int c = 0; c < 6; c++) { sums[c] += at[c] / (finer * finer); }
                }
                std::copy_n(sums, 3, &places[3 * (v * n_pixels + p)]);
                std::copy_n(sums + 3, 3, &turned[3 * (v * n_pixels + p)]);
            }
        });
    }
    std::vector<int32_t> pos[3];
    for (int i = 0; i < 3; i++) { pos[i] = hy_colours::voxels_of(places, i); }

    if (!said("looking at the picture")) { return false; }
    const auto lesser = object_resize(picture.rgb, picture.side, picture.side, 3, hy_colours::n_eye_whole, hy_colours::n_eye_whole);
    object_square middle; // its border is cut off
    middle.side = hy_colours::n_eye_side;
    for (int i = 0; i < middle.side * middle.side; i++) {
        static constexpr int off = (hy_colours::n_eye_whole - hy_colours::n_eye_side) / 2;
        for (int c = 0; c < 3; c++) { middle.rgb.push_back(lesser[3 * ((size_t) (i / middle.side + off) * hy_colours::n_eye_whole + i % middle.side + off) + c]); }
    }
    auto made_by = [&](const std::function<ggml_cgraph * (hy_colours &)> & build) {
        return [this, build]() { auto g = std::make_unique<hy_colours>(weights); set_lanes(*g); ggml_cgraph * gf = build(*g); graph = std::move(g); return gf; };
    };
    std::vector<float> seen, kept;
    const auto patches = object_patches(middle, middle.side, hy_colours::n_eye_patch);
    if (!run_part(HY_EYE, "all rows", made_by([](hy_colours & g) { return g.build_eye(); }), { { "inp_patches", hyc_raw(patches) } }, seen) || !mtmd_gen_image_numbers("the encoded picture", seen)) { return false; }

    if (!said("looking at the views")) { return false; }
    auto encoded = [&](const float * rgb, std::vector<float> & to) { // rgb: [row][column][3]
        std::vector<float> planes(3 * n_pixels), latent;
        for (size_t i = 0; i < planes.size(); i++) { planes[i] = 2.0f * rgb[3 * (i % n_pixels) + i / n_pixels] - 1.0f; }
        if (!run_vae(true, side, side, { 1 }, planes, latent)) { return false; }
        to.insert(to.end(), latent.begin(), latent.end());
        return true;
    };
    std::vector<float> of_places, of_turned, of_picture;
    const auto shown = object_resize(picture.rgb, picture.side, picture.side, 3, side, side);
    bool ok = encoded(shown.data(), of_picture);
    for (int v = 0; ok && v < n_views; v++) { ok = encoded(&turned[3 * v * n_pixels], of_turned) && encoded(&places[3 * v * n_pixels], of_places); }
    for (const auto & [name, v] : { std::make_pair("latent of the places", &of_places), std::make_pair("latent of the turns", &of_turned), std::make_pair("latent of the picture", &of_picture) }) {
        if (!ok || !mtmd_gen_image_numbers(name, *v)) { return false; }
    }
    const std::vector<float> at_once = { 0.0f };
    if (!run_part(HY_SEEN, "all rows", made_by([](hy_colours & g) { return g.build_kept(); }), { { "inp_latent", hyc_raw(of_picture) }, { "inp_time", hyc_raw(at_once) } }, kept) || !mtmd_gen_image_numbers("rows that the views read", kept)) { return false; }

    static constexpr int n_steps = hy_colours::n_steps;
    hy_colours::steps way = { hy_colours::noises(n_steps) };
    auto x = mtmd_gen_image_philox(seed, n_values * (size_t) hy_colours::n_rows, 0);
    object_net net;
    net.part   = HY_PAINT;
    net.n_rows = hy_colours::n_rows;
    net.shape  = "six views of the mesh, twice";
    net.builds = [&](bool with, bool without) {
        std::vector<bool> passes;
        if (with) { passes.push_back(true); }
        if (without) { passes.push_back(false); }
        return made_by([passes](hy_colours & g) { return g.build_velocity(passes); });
    };
    net.reads = [&](const std::vector<float> & x) {
        std::vector<float> res;
        res.reserve(3 * x.size());
        for (size_t i = 0; i < hy_colours::n_rows; i++) {
            const size_t cell = i % (n_views * n_cells);
            for (const float * from : { &std::as_const(x)[i * n_values], (const float *) &of_turned[cell * n_values], (const float *) &of_places[cell * n_values] }) { res.insert(res.end(), from, from + n_values); }
        }
        return res;
    };
    net.give = [&](const std::string & of, bool with, const std::vector<float> & now, const std::vector<float> & time) {
        inputs res = { { "inp_latent" + of, hyc_raw(now) }, { "inp_time" + of, hyc_raw(time) }, { "inp_pos_0" + of, hyc_raw(pos[0]) }, { "inp_pos_1" + of, hyc_raw(pos[1]) }, { "inp_pos_2" + of, hyc_raw(pos[2]) } };
        if (with) { res.push_back({ "inp_kept" + of, hyc_raw(kept) }); res.push_back({ "inp_seen" + of, hyc_raw(seen) }); }
        return res;
    };
    object_steps how = { n_steps, 1.0f, 3.0f, 0.0f, 0, 0.0f, 1.0f };
    for (int i = 0; i <= n_steps; i++) { how.levels.push_back(1.0f - (float) i / n_steps); } // they only count the steps
    net.waves  = [&](float level) { return std::vector<float>{ hy_colours::time_of((int) std::lround((1.0f - level) * n_steps), n_steps) }; };
    net.show   = [&](int step, int n_steps, const std::vector<float> &) { return live(step, n_steps, 0, 0, 0, nullptr); };
    net.renews = [&](int step, float, std::vector<float> & made, std::vector<float> & x) { way.go(step, made, x); };
    if (!said("colours") || !object_walk(net, how, x)) { return false; }

    std::vector<std::vector<float>> pictures;
    for (int v = 0; v < n_views; v++) {
        std::vector<float> all(5 * n_pixels);
        for (int look = 0; look < 2; look++) {
            const auto from = x.begin() + (ptrdiff_t) ((look * n_views + v) * n_cells * n_values);
            std::vector<float> planes;
            if (!said("painting the mesh") || !run_vae(false, side, side, { 1 }, std::vector<float>(from, from + n_cells * n_values), planes) || !mtmd_gen_image_numbers(look == 0 ? "view of the colours" : "view of metal and roughness", planes)) { return false; }
            for (size_t i = 0; i < n_pixels; i++) { for (int c = 0; c < (look == 0 ? 3 : 2); c++) { all[5 * i + 3 * look + c] = std::clamp(0.5f * planes[c * n_pixels + i] + 0.5f, 0.0f, 1.0f); } } // red, green, blue, metal, rough
        }
        pictures.push_back(std::move(all));
    }
    const size_t n_painted = mesh_paint(before, views, pictures, looks, mesh_cameras_low);
    LOG_INF("%s: %zu of %zu corners are seen in the six views\n", __func__, n_painted, mesh.vertices.size());
    return n_painted > 0;
}
