#include "../mtmd-gen-image.h"

#include <algorithm>
#include <array>
#include <cmath>

// Krea 2: a transformer over the prompt and the picture that shares all its matrices between both. The prompt comes as the inputs of 12 layers of the text model, which a small
// transformer joins to one row for each token. The VAE behind it is the one of Wan 2.1. Ported from stable-diffusion.cpp.

ggml_cgraph * mtmd_graph_krea::build_velocity(int n_text, int n_image, int n_passes) {
    const int64_t n_embd = model.hparams.n_embd;
    const int64_t d_head = n_embd / model.hparams.n_head;
    const float   eps    = model.hparams.eps;
    static constexpr int rope_dims[3] = { 48, 48, 0 }; // of the row and the column
    GGML_ASSERT(d_head == 32 + 48 + 48);

    rows_begin(n_text, n_image, n_passes);

    auto linear = [&](const std::string & name, ggml_tensor * x) {
        ggml_tensor * y = product(weight("dit." + name + ".weight"), x);
        return has("dit." + name + ".bias") ? ggml_add(ctx0, y, weight("dit." + name + ".bias")) : y;
    };
    auto plus_one = [&](ggml_tensor * x) {
        x = ggml_scale_bias(ctx0, x, 1.0f, 1.0f);
        ggml_build_forward_expand(gf, x); // not between a norm and its scale, which run as one kernel
        return x;
    };
    auto norm_scale = [&](const std::string & name) { return plus_one(weight("dit." + name + ".scale")); }; // stored around zero
    auto normed = [&](ggml_tensor * x, ggml_tensor * scale) { return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), scale); };
    auto mlp = [&](const std::string & name, ggml_tensor * x) {
        return linear(name + ".mlp.down", ggml_swiglu_split(ctx0, linear(name + ".mlp.gate", x), linear(name + ".mlp.up", x)));
    };
    // a layer of the small transformer, each of the last dimension's entries attends to itself alone. x: [width, rows, entries]
    auto text_layer = [&](const std::string & name, ggml_tensor * x) {
        ggml_tensor * h = normed(x, norm_scale(name + ".prenorm"));
        ggml_tensor * scale_q = norm_scale(name + ".attn.qknorm.qnorm"), * scale_k = norm_scale(name + ".attn.qknorm.knorm");
        auto heads = [&](const char * proj) {
            ggml_tensor * y = linear(name + proj, h);
            return ggml_reshape_4d(ctx0, y, scale_q->ne[0], y->ne[0] / scale_q->ne[0], y->ne[1], y->ne[2]);
        };
        ggml_tensor * q = ggml_permute(ctx0, normed(heads(".attn.wq"), scale_q), 0, 2, 1, 3);
        ggml_tensor * k = ggml_permute(ctx0, ggml_cast(ctx0, normed(heads(".attn.wk"), scale_k), GGML_TYPE_F16), 0, 2, 1, 3);
        ggml_tensor * v = ggml_permute(ctx0, ggml_cast(ctx0, heads(".attn.wv"), GGML_TYPE_F16), 0, 2, 1, 3);
        ggml_tensor * out = ggml_flash_attn_ext(ctx0, q, k, v, nullptr, 1.0f / std::sqrt((float) scale_q->ne[0]), 0.0f, 0.0f);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        out = ggml_mul(ctx0, ggml_reshape_3d(ctx0, out, x->ne[0], x->ne[1], x->ne[2]), ggml_sigmoid(ctx0, linear(name + ".attn.gate", h)));
        x = ggml_add(ctx0, x, linear(name + ".attn.wo", out));
        return ggml_add(ctx0, x, mlp(name, normed(x, norm_scale(name + ".postnorm"))));
    };

    const int64_t n_layers_text = weight("dit.txtfusion.projector.weight")->ne[0], n_embd_text = model.hparams.projection_dim / n_layers_text;
    ggml_tensor * inp_x    = input(GGML_TYPE_F32, "inp_latent", weight("dit.first.weight")->ne[0], n_passes * n_image);
    ggml_tensor * inp_text = input(GGML_TYPE_F32, "inp_text", model.hparams.projection_dim, n_passes * n_text);
    ggml_tensor * inp_time = input(GGML_TYPE_F32, "inp_time", 2); // the second one is of models that see their prompt as free of noise
    ggml_tensor * inp_pos[3] = { input(GGML_TYPE_I32, "inp_pos_0", lane_rows), input(GGML_TYPE_I32, "inp_pos_1", lane_rows), nullptr };

    struct mods_t {
        ggml_tensor * time, * all;
        std::array<ggml_tensor *, 6> m; // of the layer that is built: scale + 1 with the one of the norm, shift and gate of the attention, then of the MLP
    };
    std::vector<mods_t> ms(ls.size());

    for (size_t j = 0; j < ls.size(); j++) {
        on_lane(j, [&](int from, int to) {
            lane_t & l = ls[j];
            mods_t & m = ms[j];
            m.time = ggml_timestep_embedding(ctx0, ggml_view_1d(ctx0, inp_time, 1, 0), (int) weight("dit.tmlp.0.weight")->ne[0], 10000);
            m.time = linear("tmlp.2", ggml_gelu(ctx0, linear("tmlp.0", m.time)));
            m.all  = linear("tproj.1", ggml_gelu(ctx0, m.time));
            lane_begins(l, from, to, inp_pos);
            ggml_tensor * text = nullptr; // of all passes
            for (auto & c : l.pieces) {
                const int at = row_of(l, c), n = c.to - c.from;
                if (c.image) { // a value of all four cells, then the next one
                    ggml_tensor * x = ggml_reshape_3d(ctx0, rows(inp_x, at, at + n), inp_x->ne[0] / 4, 4, n);
                    x   = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 0, 2, 3));
                    c.x = linear("first", ggml_reshape_2d(ctx0, x, inp_x->ne[0], n));
                    continue;
                }
                if (!text) {
                    // shortcut: the text does not depend on the noise level and is computed in every step; keep its rows when a prompt gets long
                    text = ggml_reshape_3d(ctx0, inp_text, n_embd_text, n_layers_text, n_passes * n_text);
                    for (int i = 0; has("dit.txtfusion.layerwise_blocks." + std::to_string(i) + ".attn.wq.weight"); i++) {
                        text = text_layer("txtfusion.layerwise_blocks." + std::to_string(i), text);
                    }
                    text = ggml_cont(ctx0, ggml_permute(ctx0, text, 1, 0, 2, 3)); // [layers, width, tokens]
                    text = ggml_reshape_3d(ctx0, linear("txtfusion.projector", text), n_embd_text, n_text, n_passes);
                    for (int i = 0; has("dit.txtfusion.refiner_blocks." + std::to_string(i) + ".attn.wq.weight"); i++) {
                        text = text_layer("txtfusion.refiner_blocks." + std::to_string(i), text);
                    }
                    text = normed(ggml_reshape_2d(ctx0, text, n_embd_text, n_passes * n_text), norm_scale("txtmlp.0"));
                    text = linear("txtmlp.3", ggml_gelu(ctx0, linear("txtmlp.1", text)));
                }
                c.x = rows(text, at, at + n);
            }
        });
    }

    const int last = layers_of(model.hparams.n_layer) - 1;
    bool apart = true; // the pieces hold either text or picture
    for (int il = 0; il <= last; il++) {
        if (mid && mid->take && il > 0 && il < last) {
            continue;
        }
        const bool alone = il == last; // behind the last layer nobody reads the text, which gives its keys and values there and no more
        const std::string name = "blocks." + std::to_string(il);
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) { // all cards compute this part before one reads what the others made
                lane_t & l = ls[j];
                auto & m = ms[j].m;
                ggml_tensor * mod = ggml_add(ctx0, ms[j].all, weight("dit." + name + ".mod.lin"));
                for (int i = 0; i < 6; i++) {
                    m[i] = ggml_view_1d(ctx0, mod, n_embd, i * n_embd * sizeof(float));
                }
                if (apart != alone) {
                    in_new_pieces(l, alone);
                }
                const bool any_read = !alone || std::any_of(l.pieces.begin(), l.pieces.end(), [](const piece_t & c) { return c.image; });
                for (int i : { 0, 3 }) {
                    if (i == 0 || any_read) {
                        m[i] = ggml_mul(ctx0, plus_one(m[i]), norm_scale(name + (i == 0 ? ".prenorm" : ".postnorm")));
                        ggml_build_forward_expand(gf, m[i]);
                    }
                }
                ggml_tensor * scale_q = any_read ? norm_scale(name + ".attn.qknorm.qnorm") : nullptr, * scale_k = norm_scale(name + ".attn.qknorm.knorm");
                l.k = l.v = nullptr;
                for (auto & c : l.pieces) {
                    ggml_tensor * h = ggml_add(ctx0, normed(c.x, m[0]), m[1]);
                    auto heads = [&](const char * proj) {
                        ggml_tensor * y = linear(name + proj, h);
                        return ggml_reshape_3d(ctx0, y, d_head, y->ne[0] / d_head, y->ne[1]); // the keys and values have fewer heads than the queries
                    };
                    const bool is_read = !alone || c.image;
                    ggml_tensor * q = is_read ? turned(l, c, normed(heads(".attn.wq"), scale_q), rope_dims, 1000.0f) : nullptr;
                    keep(l, c, q, turned(l, c, normed(heads(".attn.wk"), scale_k), rope_dims, 1000.0f), heads(".attn.wv"));
                    if (is_read) {
                        c.mlp = ggml_sigmoid(ctx0, linear(name + ".attn.gate", h)); // for what the attention gives
                        ggml_build_forward_expand(gf, c.mlp);
                    }
                }
            });
        }
        apart = alone;
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) {
                const auto & m = ms[j].m;
                attend(ls[j], [&](piece_t & c, ggml_tensor * out) {
                    add(c, ggml_mul(ctx0, linear(name + ".attn.wo", ggml_mul(ctx0, out, c.mlp)), m[2]));
                    add(c, ggml_mul(ctx0, mlp(name, ggml_add(ctx0, normed(c.x, m[3]), m[4])), m[5]));
                });
                middle(j, il, last);
            });
        }
    }

    ggml_tensor * scale = nullptr, * shift = nullptr;
    size_t of_lane = SIZE_MAX;
    return finish_lanes([&](size_t j, ggml_tensor * x) {
        if (of_lane != j) {
            ggml_tensor * m = weight("dit.last.modulation.lin"); // [width, 2]: the scale, then the shift
            auto part = [&](int i) { return ggml_add(ctx0, ms[j].time, ggml_view_2d(ctx0, m, n_embd, 1, m->nb[1], i * m->nb[1])); };
            scale = ggml_mul(ctx0, plus_one(part(0)), norm_scale("last.norm"));
            ggml_build_forward_expand(gf, scale);
            shift = part(1);
            of_lane = j;
        }
        x = linear("last.linear", ggml_add(ctx0, normed(x, scale), shift));
        x = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, x, 4, x->ne[0] / 4, x->ne[1]), 1, 0, 2, 3)); // cell by cell again
        return ggml_reshape_2d(ctx0, x, x->ne[0] * x->ne[1], x->ne[2]);
    });
}
