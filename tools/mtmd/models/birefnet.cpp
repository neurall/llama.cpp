#include "../mtmd-gen-image.h"
#include "../mtmd-parts.h"

#include <cmath>

// BiRefNet-V2: which part of a picture is the thing and which the background. DINOv3 sees the picture, a decoder that goes from coarse to fine makes the mask,
// and at each level it reads the picture itself again, as far as what it knows so far lets it through. Ported from the code of its publisher.
// Everything lies as rows, one for each cell with all of its values, as the norms and the small matrices read it.

static constexpr int   CUT_WINDOW = 16;         // a side of a window of the attention
static constexpr int   CUT_HEAD   = 16;         // values of a head there
static constexpr int   CUT_SIDES[] = { 32, 64, 128, 256 }; // of the levels
static constexpr int   CUT_SEEN[]  = { 23, 17, 11, 5 };    // the layer of the encoder that each level reads
static constexpr float CUT_EPS = 1e-6f, CUT_EPS_LINEAR = 1e-5f;

using cutter = mtmd_graph_birefnet;

// each cell of side x side reads its part of the picture and a fifth more on each side; beyond the edge the picture is mirrored
std::vector<float> cutter::patches_of(const std::vector<float> & image, int side) {
    const int k = n_side / side, beyond = k / 5, n = k + 2 * beyond;
    std::vector<float> res;
    res.reserve((size_t) 3 * n * n * side * side);
    auto mirrored = [](int i) { return i < 0 ? -i : i >= n_side ? 2 * (n_side - 1) - i : i; };
    for (int cell = 0; cell < side * side; cell++) {
        for (int i = 0; i < 3 * n * n; i++) {
            const int y = mirrored(cell / side * k + i / n % n - beyond), x = mirrored(cell % side * k + i % n - beyond);
            res.push_back(image[((size_t) (i / (n * n)) * n_side + y) * n_side + x]);
        }
    }
    return res;
}

cutter::inputs_t cutter::inputs_of(const std::vector<float> & image) {
    inputs_t res;
    auto & patches = res.values["inp_patches"]; // of the encoder: 16 x 16 pixels, colour by colour
    const int n = n_side / n_patches;
    for (int cell = 0; cell < n_patches * n_patches; cell++) {
        for (int i = 0; i < 3 * n * n; i++) { patches.push_back(image[((size_t) (i / (n * n)) * n_side + cell / n_patches * n + i / n % n) * n_side + cell % n_patches * n + i % n]); }
    }
    mtmd_graph_trellis::eye_places(n_patches, n_patches, res.values["inp_cos"], res.values["inp_sin"]);
    for (int side : { 32, 64, 128, 256, n_side }) { res.values["inp_picture_" + std::to_string(side)] = patches_of(image, side); }
    for (int side : CUT_SIDES) {
        auto & cells = res.places["inp_reads_" + std::to_string(side)]; // window by window
        auto & back  = res.places["inp_back_" + std::to_string(side)];
        back.resize((size_t) side * side);
        const int n_across = side / CUT_WINDOW, n_cells = CUT_WINDOW * CUT_WINDOW;
        for (int i = 0; i < side * side; i++) {
            const int w = i / n_cells, y = w / n_across * CUT_WINDOW + i % n_cells / CUT_WINDOW, x = w % n_across * CUT_WINDOW + i % CUT_WINDOW;
            cells.push_back(y * side + x);
            back[(size_t) y * side + x] = i;
        }
    }
    return res;
}

ggml_tensor * cutter::linear(const std::string & name, ggml_tensor * x) const {
    x = ggml_mul_mat(ctx0, weight(name + ".weight"), x);
    ggml_prec_set_acc(x, GGML_PREC_F32); // what the encoder saw goes up to some thousands: sums of it leave the range of half precision
    return has(name + ".bias") ? ggml_add(ctx0, x, weight(name + ".bias")) : x;
}

ggml_tensor * cutter::normed(const std::string & name, ggml_tensor * x, float eps) const {
    return ggml_add(ctx0, ggml_mul(ctx0, ggml_norm(ctx0, x, eps), weight(name + ".weight")), weight(name + ".bias"));
}

ggml_tensor * cutter::sized(ggml_tensor * x, int from, int to) const {
    if (from == to) { return x; }
    x = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, x)), from, from, x->ne[0]);
    x = ggml_interpolate(ctx0, x, to, to, x->ne[2], 1, GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS);
    return ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, x, (int64_t) to * to, x->ne[2])));
}

ggml_tensor * cutter::folded(const std::string & name, ggml_tensor * x, int side, int apart, float scale) const {
    ggml_tensor * w = weight(name + ".weight");
    const int pad = (int) w->ne[0] / 2 * apart;
    if (scale != 1.0f) { x = ggml_scale(ctx0, x, scale); }
    x = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, x)), side, side, x->ne[0]);
    x = w->ne[2] == 1 ? ggml_conv_2d_dw_direct(ctx0, w, x, 1, 1, pad, pad, apart, apart) : ggml_conv_2d_direct(ctx0, w, x, 1, 1, pad, pad, apart, apart);
    x = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, x, (int64_t) side * side, x->ne[2])));
    if (scale != 1.0f) { x = ggml_scale(ctx0, x, 1.0f / scale); }
    return has(name + ".bias") ? ggml_add(ctx0, x, weight(name + ".bias")) : x;
}

void cutter::see(ggml_tensor * seen[4]) {
    const std::string top = "cutter.bb.model.";
    ggml_tensor * x = linear(top + "patch_embed.proj", input(GGML_TYPE_F32, "inp_patches", weight(top + "patch_embed.proj.weight")->ne[0], n_patches * n_patches));
    const int64_t n_embd = x->ne[0], n_front = 1 + weight(top + "reg_token")->ne[1], n_all = n_front + x->ne[1], head = 64;
    ggml_tensor * cos = input(GGML_TYPE_F32, "inp_cos", head, 1, n_all), * sin = input(GGML_TYPE_F32, "inp_sin", head, 1, n_all);
    x = ggml_concat(ctx0, ggml_concat(ctx0, ggml_reshape_2d(ctx0, weight(top + "cls_token"), n_embd, 1), ggml_reshape_2d(ctx0, weight(top + "reg_token"), n_embd, n_front - 1), 1), x, 1);
    auto turned = [&](ggml_tensor * y) {
        auto part = [&](int i) { return ggml_view_3d(ctx0, y, head / 2, y->ne[1], y->ne[2], y->nb[1], y->nb[2], i * head / 2 * y->nb[0]); };
        ggml_tensor * partner = ggml_concat(ctx0, ggml_neg(ctx0, part(1)), ggml_cont(ctx0, part(0)), 0);
        return ggml_add(ctx0, ggml_mul(ctx0, y, cos), ggml_mul(ctx0, partner, sin));
    };
    for (int il = 0; il <= CUT_SEEN[0]; il++) {
        const std::string name = top + "blocks." + std::to_string(il) + ".";
        ggml_tensor * h = linear(name + "attn.qkv", normed(name + "norm1", x, CUT_EPS_LINEAR));
        auto part = [&](int i) { return ggml_cont(ctx0, ggml_view_3d(ctx0, h, head, n_embd / head, n_all, head * h->nb[0], h->nb[1], i * n_embd * h->nb[0])); };
        h = linear(name + "attn.proj", mtmd_graph_trellis::attention_of(ctx0, turned(part(0)), turned(part(1)), part(2)));
        x = ggml_add(ctx0, x, ggml_mul(ctx0, h, weight(name + "gamma_1")));
        h = linear(name + "mlp.fc2", ggml_gelu_erf(ctx0, linear(name + "mlp.fc1", normed(name + "norm2", x, CUT_EPS_LINEAR))));
        x = ggml_add(ctx0, x, ggml_mul(ctx0, h, weight(name + "gamma_2")));
        for (int i = 0; i < 4; i++) {
            if (CUT_SEEN[i] == il) { seen[i] = ggml_cont(ctx0, ggml_view_2d(ctx0, x, n_embd, n_all - n_front, x->nb[1], n_front * x->nb[1])); }
        }
    }
}

ggml_tensor * cutter::squeezed(ggml_tensor * x) const {
    const std::string top = "cutter.squeeze_module.0.", aspp = top + "aspp.";
    auto lively = [&](const std::string & norm, ggml_tensor * y) { return ggml_gelu_erf(ctx0, normed(norm, y, CUT_EPS)); };
    // nothing norms what the encoder gives: some of its values are too large for the half precision that a convolution may compute in
    ggml_tensor * h = lively(top + "norm_in.1", folded(top + "conv_in", x, n_patches, 1, 1.0f / 256.0f));
    ggml_tensor * all = lively(aspp + "aspp1.norm.1", linear(aspp + "aspp1.atrous_conv", h));
    for (int i = 1; i <= 3; i++) {
        const std::string name = aspp + "aspp" + std::to_string(i + 1) + ".";
        all = ggml_concat(ctx0, all, lively(name + "norm.1", folded(name + "atrous_conv", h, n_patches, 6 * i)), 0);
    }
    ggml_tensor * mean = ggml_transpose(ctx0, ggml_mean(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, h))));
    mean = lively(aspp + "global_avg_pool.2.1", linear(aspp + "global_avg_pool.1", ggml_cont(ctx0, mean)));
    all = ggml_concat(ctx0, all, ggml_repeat_4d(ctx0, mean, mean->ne[0], h->ne[1], 1, 1), 0);
    h = lively(aspp + "norm1.1", linear(aspp + "conv1", all));
    return ggml_add(ctx0, x, normed(top + "norm_out.1", folded(top + "conv_out", h, n_patches), CUT_EPS));
}

ggml_tensor * cutter::picture(int level, int side) const {
    const std::string top = "cutter.decoder.inward_refs." + std::to_string(level) + ".ipt_blk.";
    const int k = n_side / side, n = k + 2 * (k / 5);
    ggml_tensor * x = input(GGML_TYPE_F32, ("inp_picture_" + std::to_string(side)).c_str(), 3 * n * n, (int64_t) side * side);
    auto lively = [&](const std::string & norm, ggml_tensor * y) { return ggml_gelu_erf(ctx0, normed(norm, y, CUT_EPS)); };
    if (has(top + "compress.proj.weight")) { x = lively(top + "compress.norm.1", linear(top + "compress.proj", x)); }
    x = lively(top + "blocks.1.1", folded(top + "blocks.0", x, side));
    return lively(top + "blocks.4.1", folded(top + "blocks.3", x, side));
}

// what of the picture goes through: each cell asks the cells of its window what they know so far
ggml_tensor * cutter::let_through(int level, int side, ggml_tensor * known, ggml_tensor * x) const {
    const std::string top = "cutter.decoder.inward_refs." + std::to_string(level) + ".gate.", of = std::to_string(side);
    const int64_t n = (int64_t) side * side, n_cells = CUT_WINDOW * CUT_WINDOW, n_windows = n / n_cells;
    ggml_tensor * cells = input(GGML_TYPE_I32, ("inp_reads_" + of).c_str(), n), * back = input(GGML_TYPE_I32, ("inp_back_" + of).c_str(), n);
    ggml_tensor * q  = ggml_get_rows(ctx0, normed(top + "q_proj.1.1", linear(top + "q_proj.0", x), CUT_EPS), cells);
    ggml_tensor * kv = ggml_get_rows(ctx0, normed(top + "kv_proj.1.1", linear(top + "kv_proj.0", known), CUT_EPS), cells);
    const int64_t n_embd = q->ne[0], n_head = n_embd / CUT_HEAD;
    auto heads = [&](ggml_tensor * y, int i) { return ggml_view_4d(ctx0, y, CUT_HEAD, n_head, n_cells, n_windows, CUT_HEAD * y->nb[0], y->nb[1], n_cells * y->nb[1], i * n_embd * y->nb[0]); };
    q = ggml_cont(ctx0, ggml_permute(ctx0, heads(q, 0), 0, 2, 1, 3));
    ggml_tensor * k = ggml_cont(ctx0, ggml_permute(ctx0, heads(kv, 0), 0, 2, 1, 3));
    ggml_tensor * v = ggml_cont(ctx0, ggml_permute(ctx0, heads(kv, 1), 1, 2, 0, 3));
    ggml_tensor * h = ggml_mul_mat(ctx0, v, ggml_soft_max(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, k, q), 1.0f / std::sqrt((float) CUT_HEAD))));
    h = ggml_get_rows(ctx0, ggml_cont_2d(ctx0, ggml_permute(ctx0, h, 0, 2, 1, 3), n_embd, n), back);
    return ggml_mul(ctx0, x, ggml_sigmoid(ctx0, linear(top + "gate_proj", linear(top + "out_proj", h))));
}

ggml_tensor * cutter::block(int level, int side, ggml_tensor * x) const {
    const std::string top = "cutter.decoder.decoder_blocks." + std::to_string(level) + ".", two = top + "dual_branch.", edge = two + "boundary_branch.", wide = two + "context_branch.";
    ggml_tensor * straight = normed(top + "shortcut.1.1", linear(top + "shortcut.0", x), CUT_EPS);
    x = ggml_gelu_erf(ctx0, normed(top + "norm_in.1", linear(top + "conv_in", x), CUT_EPS));
    ggml_tensor * a = ggml_gelu_erf(ctx0, normed(edge + "1.1", folded(edge + "0", x, side), CUT_EPS));
    a = normed(edge + "4.1", folded(edge + "3", a, side), CUT_EPS);
    ggml_tensor * b = ggml_gelu_erf(ctx0, linear(wide + "proj_in", normed(wide + "norm1.1", x, CUT_EPS)));
    b = ggml_mul(ctx0, b, linear(wide + "lka.pw", folded(wide + "lka.dw_dilated", folded(wide + "lka.dw", b, side), side, 3)));
    b = ggml_add(ctx0, x, linear(wide + "proj_out", b));
    b = ggml_add(ctx0, b, linear(wide + "ffn.fc2", ggml_gelu_erf(ctx0, linear(wide + "ffn.fc1", normed(wide + "norm2", b, CUT_EPS_LINEAR)))));
    ggml_tensor * both = ggml_concat(ctx0, a, b, 0), * share = ggml_sigmoid(ctx0, linear(two + "fusion_gate.0", both));
    x = ggml_add(ctx0, ggml_add(ctx0, b, ggml_mul(ctx0, share, ggml_sub(ctx0, a, b))), ggml_scale(ctx0, linear(two + "fusion_proj", both), 0.1f));
    return ggml_add(ctx0, straight, normed(top + "norm_out.1", folded(top + "conv_out", x, side), CUT_EPS));
}

ggml_cgraph * cutter::build() {
    make_room(1);
    ggml_tensor * out = nullptr;
    lane_rows = 1;
    on_lane(0, [&](int, int) {
        const std::string top = "cutter.decoder.";
        ggml_tensor * seen[4];
        see(seen);
        seen[0] = squeezed(seen[0]);
        ggml_tensor * x = nullptr;
        for (int level = 0; level < 4; level++) { // from coarse to fine
            const int side = CUT_SIDES[level];
            const std::string of = std::to_string(level);
            ggml_tensor * here = sized(linear(top + "pyramid_necks." + of + ".conv", seen[level]), n_patches, side); // before the resize, as that does not mix values
            if (x) { here = ggml_add(ctx0, here, sized(x, side / 2, side)); }
            x = block(level, side, ggml_concat(ctx0, here, let_through(level, side, here, picture(level, side)), 0));
            if (level < 3) { // edges get stronger
                const std::string stage = top + "or_module.stages." + of + ".";
                ggml_tensor * h = ggml_gelu_erf(ctx0, normed(stage + "feat.1.1", folded(stage + "feat.0", x, side), CUT_EPS));
                h = ggml_gelu_erf(ctx0, normed(stage + "feat.4.1", linear(stage + "feat.3", h), CUT_EPS));
                x = ggml_add(ctx0, x, ggml_mul(ctx0, x, ggml_sigmoid(ctx0, linear(stage + "gdt_convs_attn.0", h))));
            }
        }
        // all pixels. What comes from the coarser level goes through its matrices before it grows: the same result with 24 and 1 values a pixel instead of 96
        const std::string gate = top + "inward_refs.4.gate.";
        ggml_tensor * fine = picture(4, n_side);
        ggml_tensor * both = ggml_concat(ctx0, sized(linear(gate + "conv_sem_align", x), CUT_SIDES[3], n_side), linear(gate + "conv_det_align", fine), 0);
        ggml_tensor * h = ggml_add(ctx0, linear(gate + "branch_1x1", both), linear(gate + "branch_3x3.1", folded(gate + "branch_3x3.0", both, n_side)));
        fine = ggml_mul(ctx0, fine, ggml_sigmoid(ctx0, linear(gate + "conv_out", ggml_gelu_erf(ctx0, normed(gate + "norm.1", h, CUT_EPS)))));
        ggml_tensor * w = weight(top + "conv_out1.0.weight");
        const int64_t n_x = x->ne[0];
        auto summed = [&](ggml_tensor * t, int64_t from) { return ggml_mul_mat(ctx0, ggml_view_2d(ctx0, w, t->ne[0], 1, w->nb[1], from * w->nb[0]), t); };
        out = ggml_add(ctx0, sized(summed(x, 0), CUT_SIDES[3], n_side), summed(fine, n_x));
        out = ggml_sigmoid(ctx0, ggml_add(ctx0, out, weight(top + "conv_out1.0.bias")));
    });
    return finish(out);
}

static bool has_part(const std::map<std::string, ggml_tensor *> & tensors, const std::string & begin) {
    const auto it = tensors.lower_bound(begin);
    return it != tensors.end() && it->first.compare(0, begin.size(), begin) == 0;
}

bool mtmd_gen_image_runner::has_cutter() const { return has_part(model.cbx_tensors, "v.gen.cutter"); }

bool mtmd_gen_image_runner::cutter_alone(const std::map<std::string, ggml_tensor *> & tensors) {
    static const std::string all = "v.gen.", cutter = "v.gen.cutter";
    for (auto it = tensors.lower_bound(all); it != tensors.end() && it->first.compare(0, all.size(), all) == 0; ++it) {
        if (it->first.compare(0, cutter.size(), cutter) != 0) { return false; }
    }
    return has_part(tensors, cutter);
}

bool mtmd_gen_image_runner::cuts_only() const { return cutter_alone(model.cbx_tensors); }

bool mtmd_gen_image_runner::object_mask(const std::vector<float> & image, std::vector<float> & mask) {
    const auto by = [&](auto * which) {
        using net = std::remove_pointer_t<decltype(which)>;
        const auto given = net::inputs_of(image);
        inputs inp;
        for (const auto & [name, v] : given.values) { inp.push_back({ name, { v.data(), v.size() * sizeof(float) } }); }
        for (const auto & [name, v] : given.places) { inp.push_back({ name, { v.data(), v.size() * sizeof(int32_t) } }); }
        return run_part(OBJECT_CUTTER, "all", [&]() {
            auto g = std::make_unique<net>(weights);
            set_lanes(*g);
            ggml_cgraph * gf = g->build();
            graph = std::move(g);
            return gf;
        }, inp, mask);
    };
    return has_part(model.cbx_tensors, "v.gen.cutter_1.") ? by((mtmd_graph_birefnet_1 *) nullptr) : by((mtmd_graph_birefnet *) nullptr);
}
