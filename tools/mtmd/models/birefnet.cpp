#include "../mtmd-gen-image.h"
#include "../mtmd-parts.h"

#include <cmath>

// BiRefNet: which part of a picture is the thing and which the background. A Swin network sees the picture in two sizes, a decoder that goes from coarse to fine makes the mask,
// at each level it reads the picture again. Ported from the code of its publisher and checked against trellis.cpp.

static constexpr int   CUT_WINDOW = 12, CUT_CELLS = CUT_WINDOW * CUT_WINDOW; // a side of a window of the network, and its cells
static constexpr int   CUT_HEADS[] = { 6, 12, 24, 48 }, CUT_LAYERS[] = { 2, 2, 18, 2 };
static constexpr float CUT_EPS = 1e-5f;

using cutter = mtmd_graph_birefnet;

static int turned(int a, int n) { return (a % n + n) % n; }

cutter::inputs_t cutter::inputs_of(const std::vector<float> & image) {
    inputs_t res;
    res.values["inp_image"] = image;
    auto side_of = [](const char * what, int side) { return "inp_" + std::string(what) + "_" + std::to_string(side); };
    for (int side : { 256, 128, 64, 32 }) { // the picture as small as that: what a cell covers lies behind each other as its values
        const int k = n_side / side;
        auto & x = res.values[side_of("picture", side)];
        x.resize(image.size());
        for (int c = 0; c < 3; c++) {
            for (int i = 0; i < k * k; i++) {
                for (int y = 0; y < side; y++) {
                    for (int col = 0; col < side; col++) { x[(((size_t) c * k * k + i) * side + y) * side + col] = image[((size_t) c * n_side + (size_t) (i / k) * side + y) * n_side + (size_t) (i % k) * side + col]; }
                }
            }
        }
        for (int size : { 1, 3, 7 }) { // where the values of a kernel lie before they move: row, column
            auto & at = res.values[side_of("at", side) + "_" + std::to_string(size)];
            for (int i = 0; i < side * side; i++) {
                for (int j = 0; j < size * size; j++) { at.push_back((float) (i / side - size / 2 + j / size)); at.push_back((float) (i % side - size / 2 + j % size)); }
            }
        }
    }
    auto & near_cells = res.places["inp_beside"]; // of two cells of a window, the row of the table that says how much they belong together
    for (int q = 0; q < CUT_CELLS; q++) {
        for (int k = 0; k < CUT_CELLS; k++) {
            near_cells.push_back((q / CUT_WINDOW - k / CUT_WINDOW + CUT_WINDOW - 1) * (2 * CUT_WINDOW - 1) + q % CUT_WINDOW - k % CUT_WINDOW + CUT_WINDOW - 1);
        }
    }
    for (int side : { 256, 128, 64, 32, 16 }) {
        const int n_windows = (side + CUT_WINDOW - 1) / CUT_WINDOW, wide = n_windows * CUT_WINDOW;
        for (int shift : { 0, CUT_WINDOW / 2 }) {
            auto & reads = res.places[side_of(shift ? "reads_moved" : "reads", side)];
            auto & back  = res.places[side_of(shift ? "back_moved" : "back", side)];
            back.resize((size_t) side * side);
            std::vector<int> zone; // cells that came together from both ends of the picture do not see each other
            auto zone_of = [&](int i) { return i < wide - CUT_WINDOW ? 0 : i < wide - shift ? 1 : 2; };
            for (int w = 0; w < n_windows * n_windows; w++) {
                for (int i = 0; i < CUT_CELLS; i++) {
                    const int y = w / n_windows * CUT_WINDOW + i / CUT_WINDOW, x = w % n_windows * CUT_WINDOW + i % CUT_WINDOW;
                    const int row = turned(y + shift, wide), col = turned(x + shift, wide);
                    const bool there = row < side && col < side;
                    if (there) { back[(size_t) row * side + col] = (int32_t) reads.size(); }
                    reads.push_back(there ? row * side + col : side * side); // the row of zeros
                    zone.push_back(3 * zone_of(y) + zone_of(x));
                }
            }
            if (shift) {
                auto & mask = res.values[side_of("mask", side)];
                for (int w = 0; w < n_windows * n_windows; w++) {
                    for (int q = 0; q < CUT_CELLS; q++) {
                        for (int k = 0; k < CUT_CELLS; k++) { mask.push_back(zone[w * CUT_CELLS + q] == zone[w * CUT_CELLS + k] ? 0.0f : -100.0f); }
                    }
                }
            }
        }
        if (side == 16) { continue; } // nothing comes behind the last cells
        auto & four = res.places[side_of("four", side)];
        for (int i = 0; i < side * side / 4; i++) {
            const int y = i / (side / 2) * 2, x = i % (side / 2) * 2;
            for (int j = 0; j < 4; j++) { four.push_back((y + j % 2) * side + x + j / 2); }
        }
    }
    return res;
}

ggml_tensor * cutter::given(ggml_type type, const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    ggml_tensor *& t = read[name];
    if (!t) { t = input(type, name.c_str(), ne0, ne1, ne2, ne3); }
    return t;
}

ggml_tensor * cutter::linear(const std::string & name, ggml_tensor * x) const {
    x = ggml_mul_mat(ctx0, weight(name + ".weight"), x);
    return has(name + ".bias") ? ggml_add(ctx0, x, weight(name + ".bias")) : x;
}

ggml_tensor * cutter::normed(const std::string & name, ggml_tensor * x) const {
    return ggml_add(ctx0, ggml_mul(ctx0, ggml_norm(ctx0, x, CUT_EPS), weight(name + ".weight")), weight(name + ".bias"));
}

ggml_tensor * cutter::folded(const std::string & name, ggml_tensor * x) const { // a convolution that keeps the size
    ggml_tensor * w = weight(name + ".weight");
    const int pad = (int) w->ne[0] / 2;
    x = ggml_conv_2d(ctx0, w, x, 1, 1, pad, pad, 1, 1);
    return has(name + ".bias") ? ggml_add(ctx0, x, ggml_reshape_3d(ctx0, weight(name + ".bias"), 1, 1, x->ne[2])) : x;
}

ggml_tensor * cutter::evened(const std::string & name, ggml_tensor * x) const { // by the mean and the spread that each value had in training
    auto of = [&](const char * what) { ggml_tensor * t = weight(name + what); return ggml_reshape_3d(ctx0, t, 1, 1, t->ne[0]); };
    ggml_tensor * scale = ggml_div(ctx0, of(".weight"), ggml_sqrt(ctx0, ggml_scale_bias(ctx0, of(".running_var"), 1.0f, CUT_EPS)));
    return ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, x, of(".running_mean")), scale), of(".bias"));
}

ggml_tensor * cutter::sized(ggml_tensor * x, int64_t side) const {
    return x->ne[0] == side ? x : ggml_interpolate(ctx0, x, side, side, x->ne[2], x->ne[3], GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS);
}

ggml_tensor * cutter::layer(const std::string & name, ggml_tensor * x, int side, int n_head, bool moved) {
    const int64_t n_embd = x->ne[0], head = n_embd / n_head, n_across = (side + CUT_WINDOW - 1) / CUT_WINDOW, n_windows = n_across * n_across;
    const std::string of = std::to_string(side), way = moved ? "_moved_" : "_";
    ggml_tensor * h = ggml_pad(ctx0, normed(name + "norm1", x), 0, 1, 0, 0);
    h = linear(name + "attn.qkv", ggml_get_rows(ctx0, h, given(GGML_TYPE_I32, "inp_reads" + way + of, n_windows * CUT_CELLS)));
    h = ggml_reshape_4d(ctx0, h, head, 3 * n_head, CUT_CELLS, n_windows);
    auto part = [&](int i) { return ggml_view_4d(ctx0, h, head, n_head, CUT_CELLS, n_windows, h->nb[1], h->nb[2], h->nb[3], i * n_head * h->nb[1]); };
    ggml_tensor * q = ggml_cont(ctx0, ggml_permute(ctx0, part(0), 0, 2, 1, 3));
    ggml_tensor * k = ggml_cont(ctx0, ggml_permute(ctx0, part(1), 0, 2, 1, 3));
    ggml_tensor * v = ggml_cont(ctx0, ggml_permute(ctx0, part(2), 1, 2, 0, 3));
    ggml_tensor * table = ggml_get_rows(ctx0, weight(name + "attn.relative_position_bias_table"), given(GGML_TYPE_I32, "inp_beside", CUT_CELLS * CUT_CELLS));
    table = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, table, n_head, CUT_CELLS, CUT_CELLS), 2, 0, 1, 3));
    ggml_tensor * score = ggml_add(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, k, q), 1.0f / std::sqrt((float) head)), table);
    if (moved) { score = ggml_add(ctx0, score, given(GGML_TYPE_F32, "inp_mask_" + of, CUT_CELLS, CUT_CELLS, 1, n_windows)); }
    h = ggml_mul_mat(ctx0, v, ggml_soft_max(ctx0, score));
    h = ggml_cont_2d(ctx0, ggml_permute(ctx0, h, 0, 2, 1, 3), n_embd, n_windows * CUT_CELLS);
    h = ggml_get_rows(ctx0, linear(name + "attn.proj", h), given(GGML_TYPE_I32, "inp_back" + way + of, (int64_t) side * side));
    x = ggml_add(ctx0, x, h);
    return ggml_add(ctx0, x, linear(name + "mlp.fc2", ggml_gelu_erf(ctx0, linear(name + "mlp.fc1", normed(name + "norm2", x)))));
}

void cutter::see(ggml_tensor * image, ggml_tensor * seen[4]) {
    const std::string top = "cutter.bb.";
    int side = (int) image->ne[0] / 4;
    ggml_tensor * x = ggml_conv_2d(ctx0, weight(top + "patch_embed.proj.weight"), image, 4, 4, 0, 0, 1, 1);
    x = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, x, (int64_t) side * side, x->ne[2])));
    x = normed(top + "patch_embed.norm", ggml_add(ctx0, x, weight(top + "patch_embed.proj.bias")));
    for (int s = 0; s < 4; s++) {
        const std::string name = top + "layers." + std::to_string(s) + ".";
        for (int i = 0; i < CUT_LAYERS[s]; i++) { x = layer(name + "blocks." + std::to_string(i) + ".", x, side, CUT_HEADS[s], i % 2 == 1); }
        seen[s] = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, normed(top + "norm" + std::to_string(s), x))), side, side, x->ne[0]);
        if (s < 3) {
            const int64_t n = (int64_t) side * side;
            x = ggml_get_rows(ctx0, x, given(GGML_TYPE_I32, "inp_four_" + std::to_string(side), n));
            x = linear(name + "downsample.reduction", normed(name + "downsample.norm", ggml_reshape_2d(ctx0, x, 4 * x->ne[0], n / 4)));
            side /= 2;
        }
    }
}

// a convolution whose kernel is bent anew at each pixel: each of its values reads where the picture says, between four pixels, and counts as much as the picture says. Outside are zeros
ggml_tensor * cutter::bent(const std::string & name, ggml_tensor * x) {
    ggml_tensor * w = weight(name + ".regular_conv.weight"); // [values of a pixel * points, values out]
    const int64_t side = x->ne[0], n = side * side, n_in = x->ne[2], n_points = w->ne[0] / n_in, wide = side + 2;
    const int size = (int) std::lround(std::sqrt((double) n_points));
    auto by_pixel = [&](ggml_tensor * t) { return ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, t, t->ne[0] * t->ne[1], t->ne[2]))); };

    ggml_tensor * at = given(GGML_TYPE_F32, "inp_at_" + std::to_string(side) + "_" + std::to_string(size), 2, n_points * n);
    at = ggml_add(ctx0, ggml_reshape_2d(ctx0, by_pixel(folded(name + ".offset_conv", x)), 2, n_points * n), at);
    ggml_tensor * counts = ggml_reshape_2d(ctx0, ggml_scale(ctx0, ggml_sigmoid(ctx0, by_pixel(folded(name + ".modulator_conv", x))), 2.0f), 1, n_points * n);
    ggml_tensor * low[2], * part[2]; // of the row and the column. With a border of zeros around the picture no point is outside
    for (int i = 0; i < 2; i++) {
        ggml_tensor * p = ggml_clamp(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, at, 1, n_points * n, at->nb[1], i * at->nb[0])), -1.0f, (float) side);
        low[i]  = ggml_clamp(ctx0, ggml_floor(ctx0, p), -1.0f, (float) (side - 1));
        part[i] = ggml_sub(ctx0, p, low[i]);
    }
    ggml_tensor * first = ggml_add(ctx0, ggml_scale(ctx0, low[0], (float) wide), low[1]);
    ggml_tensor * rows  = by_pixel(ggml_pad_ext(ctx0, x, 1, 1, 1, 1, 0, 0, 0, 0));
    ggml_tensor * cells[4], * shares[4];
    for (int i = 0; i < 4; i++) {
        cells[i] = ggml_reshape_1d(ctx0, ggml_cast(ctx0, ggml_scale_bias(ctx0, first, 1.0f, (float) (wide + 1 + (i / 2) * wide + i % 2)), GGML_TYPE_I32), n_points * n);
        shares[i] = counts;
        for (int axis = 0; axis < 2; axis++) {
            const bool high = axis == 0 ? i / 2 : i % 2;
            shares[i] = ggml_mul(ctx0, shares[i], high ? part[axis] : ggml_scale_bias(ctx0, part[axis], -1.0f, 1.0f));
        }
    }
    const int64_t n_piece = std::max<int64_t>(1, (int64_t(256) << 20) / (n_points * n_in * (int64_t) sizeof(float))); // suspect: a piece of 256 MiB, as in the decoders of the 3D objects
    ggml_tensor * res = nullptr;
    for (int64_t from = 0; from < n; from += n_piece) {
        const int64_t m = std::min(n_piece, n - from);
        ggml_tensor * sum = nullptr;
        for (int i = 0; i < 4; i++) {
            ggml_tensor * t = ggml_get_rows(ctx0, rows, ggml_view_1d(ctx0, cells[i], n_points * m, from * n_points * cells[i]->nb[0]));
            t = ggml_mul(ctx0, t, ggml_view_2d(ctx0, shares[i], 1, n_points * m, shares[i]->nb[1], from * n_points * shares[i]->nb[1]));
            sum = sum ? ggml_add(ctx0, sum, t) : t;
        }
        sum = ggml_mul_mat(ctx0, w, ggml_reshape_2d(ctx0, sum, n_points * n_in, m));
        res = res ? ggml_concat(ctx0, res, sum, 1) : sum;
    }
    return ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, res)), side, side, w->ne[1]);
}

ggml_tensor * cutter::block(const std::string & name, ggml_tensor * x) {
    const int64_t side = x->ne[0];
    x = ggml_relu(ctx0, evened(name + ".bn_in", folded(name + ".conv_in", x)));
    const std::string att = name + ".dec_att.";
    ggml_tensor * all = nullptr;
    for (const char * one : { "aspp1", "aspp_deforms.0", "aspp_deforms.1", "aspp_deforms.2" }) {
        ggml_tensor * t = ggml_relu(ctx0, evened(att + one + ".bn", bent(att + one + ".atrous_conv", x)));
        all = all ? ggml_concat(ctx0, all, t, 2) : t;
    }
    ggml_tensor * mean = ggml_reshape_3d(ctx0, ggml_mean(ctx0, ggml_reshape_2d(ctx0, x, side * side, x->ne[2])), 1, 1, x->ne[2]);
    mean = ggml_relu(ctx0, evened(att + "global_avg_pool.2", folded(att + "global_avg_pool.1", mean)));
    all = ggml_concat(ctx0, all, ggml_repeat_4d(ctx0, mean, side, side, mean->ne[2], 1), 2);
    x = ggml_relu(ctx0, evened(att + "bn1", folded(att + "conv1", all)));
    return evened(name + ".bn_out", folded(name + ".conv_out", x));
}

ggml_cgraph * cutter::build() {
    make_room(1);
    read.clear();
    ggml_tensor * out = nullptr;
    lane_rows = 1;
    on_lane(0, [&](int, int) {
        const std::string top = "cutter.decoder.";
        ggml_tensor * image = given(GGML_TYPE_F32, "inp_image", n_side, n_side, 3);
        ggml_tensor * x[4], * small[4];
        see(image, x);
        see(sized(image, n_side / 2), small);
        for (int i = 0; i < 4; i++) { x[i] = ggml_concat(ctx0, x[i], sized(small[i], x[i]->ne[0]), 2); }
        ggml_tensor * p = nullptr;
        for (int i = 0; i < 4; i++) { ggml_tensor * t = sized(x[i], x[3]->ne[0]); p = p ? ggml_concat(ctx0, p, t, 2) : t; }
        p = block("cutter.squeeze_module.0", p);
        auto again = [&](int level, ggml_tensor * picture) { // what the picture itself says at this level
            const std::string name = top + "ipt_blk" + std::to_string(level) + ".";
            return folded(name + "conv_out", folded(name + "conv1", picture));
        };
        for (int level = 4; level >= 1; level--) { // from coarse to fine
            const int64_t side = x[level - 1]->ne[0], k = n_side / side;
            const std::string of = std::to_string(level);
            if (level < 4) { p = ggml_add(ctx0, sized(p, side), folded(top + "lateral_block" + std::to_string(level + 1) + ".conv", x[level - 1])); }
            p = ggml_concat(ctx0, p, again(level + 1, given(GGML_TYPE_F32, "inp_picture_" + std::to_string(side), side, side, 3 * k * k)), 2);
            p = block(top + "decoder_block" + of, p);
            if (level > 1) {
                ggml_tensor * t = ggml_relu(ctx0, evened(top + "gdt_convs_" + of + ".1", folded(top + "gdt_convs_" + of + ".0", p)));
                p = ggml_mul(ctx0, p, ggml_sigmoid(ctx0, folded(top + "gdt_convs_attn_" + of + ".0", t)));
            }
        }
        // the last kernel is one value for each value of a pixel: what comes from the coarser level is summed up before it grows, which is the same and takes 1 value a pixel instead of 192
        ggml_tensor * w = weight(top + "conv_out1.0.weight");
        const int64_t n_p = p->ne[2], n_rest = w->ne[2] - n_p;
        auto summed = [&](ggml_tensor * t, int64_t n, int64_t from) { return ggml_conv_2d(ctx0, ggml_view_4d(ctx0, w, 1, 1, n, 1, w->nb[1], w->nb[2], w->nb[3], from * w->nb[2]), t, 1, 1, 0, 0, 1, 1); };
        out = ggml_add(ctx0, sized(summed(p, n_p, 0), n_side), summed(again(1, image), n_rest, n_p));
        out = ggml_sigmoid(ctx0, ggml_add(ctx0, out, weight(top + "conv_out1.0.bias")));
    });
    return finish(out);
}

bool mtmd_gen_image_runner::has_cutter() const { return model.cbx_tensors.count(mtmd_tensor_name("v.gen.cutter.decoder.conv_out1.0.bias")) > 0; }

bool mtmd_gen_image_runner::object_mask(const std::vector<float> & image, std::vector<float> & mask) {
    const auto given = cutter::inputs_of(image);
    inputs inp;
    for (const auto & [name, v] : given.values) { inp.push_back({ name, { v.data(), v.size() * sizeof(float) } }); }
    for (const auto & [name, v] : given.places) { inp.push_back({ name, { v.data(), v.size() * sizeof(int32_t) } }); }
    return run_part(OBJECT_CUTTER, "all", [&]() {
        auto g = std::make_unique<cutter>(weights);
        set_lanes(*g);
        ggml_cgraph * gf = g->build();
        graph = std::move(g);
        return gf;
    }, inp, mask);
}
