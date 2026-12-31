#include "../mtmd-gen-image.h"

#include <cmath>

// HAT makes a picture 2 or 4 times larger in one run, without noise: attention within windows of 16 x 16 pixels, each second time moved by half of one, beside it convolutions that weigh
// their values by the mean of the whole tile, and after six such layers one whose windows read beyond their edges. Ported from the code of its authors.

static constexpr int   HAT_CELLS = mtmd_graph_hat::window * mtmd_graph_hat::window, HAT_WIDE = mtmd_graph_hat::window * 3 / 2, HAT_READS = HAT_WIDE * HAT_WIDE; // of a window, a side of what it reads beyond its edges
static constexpr float HAT_EPS = 1e-5f, HAT_CONV = 0.01f; // of the norms, the share of the convolutions

mtmd_graph_hat::places_t mtmd_graph_hat::places_of(int w, int h) {
    places_t res;
    const int side = window, n = w * h, half = side / 2, beyond = (HAT_WIDE - side) / 2;
    for (int q = 0; q < HAT_CELLS; q++) { // of two cells, the row of the table that says how much they belong together
        for (int k = 0; k < HAT_CELLS; k++) { res.beside.push_back((q / side - k / side + side - 1) * (2 * side - 1) + q % side - k % side + side - 1); }
    }
    const int across = side + HAT_WIDE - 1;
    for (int q = 0; q < HAT_CELLS; q++) {
        for (int k = 0; k < HAT_READS; k++) { // the model was trained with places below 0, which count from the end
            const int at = (k / HAT_WIDE - q / side + side - HAT_WIDE + 1) * across + k % HAT_WIDE - q % side + side - HAT_WIDE + 1;
            res.beside_wide.push_back(at < 0 ? at + across * across : at);
        }
    }
    for (int moved = 0; moved < 2; moved++) {
        res.back[moved].resize(n);
        std::vector<int> zone; // cells that came together from both ends of the picture do not see each other
        auto zone_of = [&](int i, int length) { return i < length - side ? 0 : i < length - half ? 1 : 2; };
        for (int win = 0; win < n / HAT_CELLS; win++) {
            for (int i = 0; i < HAT_CELLS; i++) {
                const int y = win / (w / side) * side + i / side, x = win % (w / side) * side + i % side, at = (y + moved * half) % h * w + (x + moved * half) % w;
                res.back[moved][at] = (int32_t) res.reads[moved].size();
                res.reads[moved].push_back(at);
                zone.push_back(3 * zone_of(y, h) + zone_of(x, w));
            }
            for (int i = 0; !moved && i < HAT_READS; i++) {
                const int y = win / (w / side) * side + i / HAT_WIDE - beyond, x = win % (w / side) * side + i % HAT_WIDE - beyond;
                res.reads_wide.push_back(y < 0 || y >= h || x < 0 || x >= w ? n : y * w + x); // behind the last row: zeros
            }
        }
        for (int win = 0; moved && win < n / HAT_CELLS; win++) {
            for (int q = 0; q < HAT_CELLS; q++) {
                for (int k = 0; k < HAT_CELLS; k++) { res.mask.push_back(zone[win * HAT_CELLS + q] == zone[win * HAT_CELLS + k] ? 0.0f : -100.0f); }
            }
        }
    }
    return res;
}

ggml_tensor * mtmd_graph_hat::linear(const std::string & name, ggml_tensor * x) const { return ggml_add(ctx0, ggml_mul_mat(ctx0, weight(name + ".weight"), x), weight(name + ".bias")); }

ggml_tensor * mtmd_graph_hat::normed(const std::string & name, ggml_tensor * x) const { return ggml_add(ctx0, ggml_mul(ctx0, ggml_norm(ctx0, x, HAT_EPS), weight(name + ".weight")), weight(name + ".bias")); }

ggml_tensor * mtmd_graph_hat::folded(const std::string & name, ggml_tensor * x) const { // [w, h, values], a convolution that keeps the size
    ggml_tensor * k = weight(name + ".weight");
    const int pad = (int) k->ne[0] / 2;
    // the values grow from group to group, beyond the range of half precision in which a convolution reads them
    x = ggml_scale(ctx0, ggml_conv_2d_direct(ctx0, k, ggml_scale(ctx0, x, 1.0f / conv_range), 1, 1, pad, pad, 1, 1), conv_range);
    return ggml_add(ctx0, x, ggml_reshape_3d(ctx0, weight(name + ".bias"), 1, 1, x->ne[2]));
}

// score [reads, asks, heads, windows] and v [reads, values, heads, windows] to [values * heads, rows]
static ggml_tensor * hat_gather(ggml_context * ctx0, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * table, ggml_tensor * mask) {
    ggml_tensor * score = ggml_add(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, k, q), 1.0f / std::sqrt((float) q->ne[0])), table);
    if (mask) { score = ggml_add(ctx0, score, mask); }
    ggml_tensor * h = ggml_mul_mat(ctx0, v, ggml_soft_max(ctx0, score));
    return ggml_cont_2d(ctx0, ggml_permute(ctx0, h, 0, 2, 1, 3), h->ne[0] * h->ne[2], h->ne[1] * h->ne[3]);
}

ggml_cgraph * mtmd_graph_hat::build(int w, int h, int n_tiles) {
    ggml_tensor * outs[2] = {};
    make_room(n_tiles);
    lane_rows = 1;
    const int64_t n = (int64_t) w * h, n_windows = n / HAT_CELLS;
    for (int i_tile = 0; i_tile < n_tiles; i_tile++) { on_lane(i_tile, [&](int, int) {
        const std::string of = i_tile == 0 ? "" : "_1", top = "dit.";
        auto in = [&](ggml_type type, const std::string & name, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, int64_t ne3 = 1) { return input(type, (name + of).c_str(), ne0, ne1, ne2, ne3); };
        ggml_tensor * image = in(GGML_TYPE_F32, "inp_image", w, h, 3);
        ggml_tensor * reads[2], * back[2];
        for (int i = 0; i < 2; i++) {
            reads[i] = in(GGML_TYPE_I32, "inp_reads_" + std::to_string(i), n);
            back[i]  = in(GGML_TYPE_I32, "inp_back_" + std::to_string(i), n);
        }
        ggml_tensor * reads_wide  = in(GGML_TYPE_I32, "inp_reads_wide", n_windows * HAT_READS);
        ggml_tensor * beside      = in(GGML_TYPE_I32, "inp_beside", HAT_CELLS * HAT_CELLS);
        ggml_tensor * beside_wide = in(GGML_TYPE_I32, "inp_beside_wide", HAT_CELLS * HAT_READS);
        ggml_tensor * mask        = in(GGML_TYPE_F32, "inp_mask", HAT_CELLS, HAT_CELLS, 1, n_windows);

        auto as_rows  = [&](ggml_tensor * x) { return ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, x, n, x->ne[2]))); };
        auto as_image = [&](ggml_tensor * x) { return ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, x)), w, h, x->ne[0]); };
        ggml_tensor * mean  = ggml_reshape_3d(ctx0, weight(top + "mean"), 1, 1, 3);
        ggml_tensor * first = folded(top + "conv_first", ggml_sub(ctx0, image, mean));
        ggml_tensor * x = normed(top + "patch_embed.norm", as_rows(first));
        const int64_t n_embd = x->ne[0];

        auto table_of = [&](const std::string & name, ggml_tensor * at, int64_t n_reads) { // [reads, asks, heads]
            ggml_tensor * t = ggml_get_rows(ctx0, weight(name + ".relative_position_bias_table"), at);
            return ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, t, t->ne[0], n_reads, HAT_CELLS), 2, 0, 1, 3));
        };
        auto mlp = [&](const std::string & name, ggml_tensor * x) {
            return ggml_add(ctx0, x, linear(name + ".mlp.fc2", ggml_gelu_erf(ctx0, linear(name + ".mlp.fc1", normed(name + ".norm2", x)))));
        };
        // rows of the picture as [values of a head, cells, heads, windows], turned: [cells, values of a head, heads, windows]
        auto heads = [&](ggml_tensor * rows, ggml_tensor * at, int64_t n_cells, int64_t n_head, bool turned) {
            ggml_tensor * t = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, rows, at), n_embd / n_head, n_head, n_cells, n_windows);
            return ggml_cont(ctx0, turned ? ggml_permute(ctx0, t, 1, 2, 0, 3) : ggml_permute(ctx0, t, 0, 2, 1, 3));
        };
        auto third = [&](ggml_tensor * qkv, int i) { return ggml_cont(ctx0, ggml_view_2d(ctx0, qkv, n_embd, qkv->ne[1], qkv->nb[1], i * n_embd * qkv->nb[0])); };

        for (int ig = 0; has(top + "layers." + std::to_string(ig) + ".conv.weight"); ig++) {
            const std::string group = top + "layers." + std::to_string(ig) + ".", wide = group + "residual_group.overlap_attn";
            ggml_tensor * before = x;
            for (int il = 0; has(group + "residual_group.blocks." + std::to_string(il) + ".attn.qkv.weight"); il++) {
                const std::string name = group + "residual_group.blocks." + std::to_string(il), cab = name + ".conv_block.cab.";
                const int moved = il % 2;
                ggml_tensor * y = normed(name + ".norm1", x);
                ggml_tensor * c = folded(cab + "2", ggml_gelu_erf(ctx0, folded(cab + "0", as_image(y))));
                ggml_tensor * m = ggml_mean(ctx0, ggml_reshape_2d(ctx0, c, n, c->ne[2])); // [1, values]
                m = ggml_reshape_3d(ctx0, m, 1, 1, m->ne[1]);
                m = ggml_sigmoid(ctx0, folded(cab + "3.attention.3", ggml_relu(ctx0, folded(cab + "3.attention.1", m))));
                c = as_rows(ggml_mul(ctx0, c, m));

                ggml_tensor * qkv = linear(name + ".attn.qkv", y), * table = table_of(name + ".attn", beside, HAT_CELLS);
                const int64_t n_head = table->ne[2];
                ggml_tensor * a = hat_gather(ctx0, heads(third(qkv, 0), reads[moved], HAT_CELLS, n_head, false), heads(third(qkv, 1), reads[moved], HAT_CELLS, n_head, false),
                    heads(third(qkv, 2), reads[moved], HAT_CELLS, n_head, true), table, moved ? mask : nullptr);
                a = ggml_get_rows(ctx0, linear(name + ".attn.proj", a), back[moved]);
                x = mlp(name, ggml_add(ctx0, ggml_add(ctx0, x, a), ggml_scale(ctx0, c, HAT_CONV)));
            }
            ggml_tensor * qkv = linear(wide + ".qkv", normed(wide + ".norm1", x)), * table = table_of(wide, beside_wide, HAT_READS);
            const int64_t n_head = table->ne[2];
            auto padded = [&](int i) { return ggml_pad(ctx0, third(qkv, i), 0, 1, 0, 0); };
            ggml_tensor * a = hat_gather(ctx0, heads(third(qkv, 0), reads[0], HAT_CELLS, n_head, false), heads(padded(1), reads_wide, HAT_READS, n_head, false),
                heads(padded(2), reads_wide, HAT_READS, n_head, true), table, nullptr);
            x = mlp(wide, ggml_add(ctx0, x, linear(wide + ".proj", ggml_get_rows(ctx0, a, back[0]))));
            x = ggml_add(ctx0, before, as_rows(folded(group + "conv", as_image(x))));
        }
        x = ggml_add(ctx0, first, folded(top + "conv_after_body", as_image(normed(top + "norm", x))));
        x = ggml_leaky_relu(ctx0, folded(top + "conv_before_upsample.0", x), 0.01f, false);
        for (int i = 0; has(top + "upsample." + std::to_string(i) + ".weight"); i += 2) { // four values become four pixels: column first, then row
            x = folded(top + "upsample." + std::to_string(i), x);
            const int64_t W = x->ne[0], H = x->ne[1], n_values = x->ne[2] / 4;
            x = ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_4d(ctx0, x, W, H, 2, 2 * n_values), 1, 2, 0, 3)), 2 * W, H, 2, n_values);
            x = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3)), 2 * W, 2 * H, n_values);
        }
        outs[i_tile] = ggml_add(ctx0, folded(top + "conv_last", x), mean);
    }); }
    if (outs[1]) {
        ggml_set_name(outs[1], "out_1");
        ggml_set_output(outs[1]);
        ggml_build_forward_expand(gf, outs[1]);
    }
    return finish(outs[0]);
}
