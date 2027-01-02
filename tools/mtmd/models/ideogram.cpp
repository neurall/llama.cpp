#include "../mtmd-gen-image.h"

#include <algorithm>
#include <array>
#include <cmath>

// Ideogram 4.6: a transformer over the prompt and the picture that shares all its matrices between both. The prompt comes as the states of 13 layers of the text model.
// The VAE behind it is the one of FLUX.2. Ported from stable-diffusion.cpp.

ggml_cgraph * mtmd_graph_ideogram::build_velocity(int n_text, int n_image, int n_passes) {
    const int64_t n_embd = model.hparams.n_embd;
    const int64_t n_head = model.hparams.n_head;
    const int64_t d_head = n_embd / n_head;
    const float   eps    = model.hparams.eps;

    rows_begin(n_text, n_image, n_passes);

    auto linear = [&](const std::string & name, ggml_tensor * x) {
        ggml_tensor * y = product(weight("dit." + name + ".weight"), x);
        return has("dit." + name + ".bias") ? ggml_add(ctx0, y, weight("dit." + name + ".bias")) : y;
    };
    auto normed = [&](ggml_tensor * x, const std::string & name, float eps) { return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), weight("dit." + name + ".weight")); };

    const int64_t n_values = weight("dit.input_proj.weight")->ne[0], n_states = model.hparams.projection_dim;
    ggml_tensor * inp_x    = input(GGML_TYPE_F32, "inp_latent", n_values, (int64_t) n_passes * (n_image + 3 * n_given)); // four rows are one token of a given picture
    ggml_tensor * inp_text = input(GGML_TYPE_F32, "inp_text", n_states, text_before(n_passes));
    ggml_tensor * inp_time = input(GGML_TYPE_F32, "inp_time", 2); // the second one is of models that see their prompt as free of noise
    ggml_tensor * inp_pos[3];
    for (int i = 0; i < 3; i++) {
        inp_pos[i] = input(GGML_TYPE_I32, ("inp_pos_" + std::to_string(i)).c_str(), lane_rows);
    }

    // of every three frequencies the first one turns by the place of the token, the others by its row and its column; the lowest ones all by the place
    int sections[4] = { 24, 20, 20, (int) d_head / 2 - 64 };
    auto turned = [&](const lane_t & l, const piece_t & c, ggml_tensor * x) {
        ggml_tensor * pos = nullptr;
        for (int i : { 0, 1, 2, 0 }) {
            ggml_tensor * p = c.to - c.from == l.to - l.from ? l.pos[i] : ggml_view_1d(ctx0, l.pos[i], c.to - c.from, c.from * sizeof(int32_t));
            pos = pos ? ggml_concat(ctx0, pos, p, 0) : p;
        }
        return ggml_rope_multi(ctx0, x, pos, nullptr, (int) d_head, sections, GGML_ROPE_TYPE_IMROPE, 0, 5000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    };

    auto of_row = [&](const char * name, int row) { ggml_tensor * t = weight(std::string("dit.") + name + ".weight"); return ggml_view_1d(ctx0, t, n_embd, row * t->nb[1]); };

    struct mods_t {
        ggml_tensor * time;
        std::array<ggml_tensor *, 4> m; // of the layer that is built: scale + 1 and gate of the attention, then of the MLP
    };
    std::vector<mods_t> ms(ls.size());

    for (size_t j = 0; j < ls.size(); j++) {
        on_lane(j, [&](int from, int to) {
            lane_t & l = ls[j];
            // the model counts the time up from noise to picture
            const int64_t half = weight("dit.t_embedding.mlp_in.weight")->ne[0] / 2;
            ggml_tensor * freq  = ggml_exp(ctx0, ggml_scale(ctx0, ggml_arange(ctx0, 0.0f, (float) half, 1.0f), -std::log(10000.0f) / (half - 1)));
            ggml_tensor * angle = ggml_mul(ctx0, freq, ggml_scale_bias(ctx0, ggml_view_1d(ctx0, inp_time, 1, 0), -10.0f, 10000.0f));
            ggml_tensor * t = ggml_concat(ctx0, ggml_sin(ctx0, angle), ggml_cos(ctx0, angle), 0);
            t = linear("t_embedding.mlp_out", ggml_silu(ctx0, linear("t_embedding.mlp_in", t)));
            ms[j].time = ggml_silu(ctx0, linear("adaln_proj", t));
            lane_begins(l, from, to, inp_pos);
            for (auto & c : l.pieces) {
                const int at = row_of(l, c), n = c.to - c.from;
                ggml_tensor * x;
                if (c.image) { // a value of all four cells, then the next one
                    const int first = at - c.pass * n_image, n_ref = std::max(0, std::min(n, n_given - first)), start = c.pass * (n_image + 3 * n_given);
                    x = nullptr;
                    if (n_ref > 0) {
                        x = ggml_reshape_2d(ctx0, rows(inp_x, start + 4 * first, start + 4 * (first + n_ref)), 4 * n_values, n_ref);
                        x = ggml_add(ctx0, linear("ref_latent_proj", x), of_row("reference_latent_indicator", 1));
                        x = ggml_add(ctx0, x, of_row("embed_image_indicator", 0));
                    }
                    if (n > n_ref) {
                        const int a = start + 3 * n_given + first + n_ref;
                        ggml_tensor * y = ggml_reshape_3d(ctx0, rows(inp_x, a, a + n - n_ref), 4, n_values / 4, n - n_ref);
                        y = ggml_cont(ctx0, ggml_permute(ctx0, y, 1, 0, 2, 3));
                        y = linear("input_proj", ggml_reshape_2d(ctx0, y, n_values, n - n_ref));
                        y = ggml_add(ctx0, ggml_add(ctx0, y, of_row("embed_image_indicator", 1)), of_row("reference_latent_indicator", 0));
                        x = x ? ggml_concat(ctx0, x, y, 1) : y;
                    }
                } else { // a value of all layers, then the next one
                    // shortcut: the text does not depend on the noise level and is computed in every step; keep its rows when a prompt gets long
                    x = ggml_reshape_3d(ctx0, rows(inp_text, at, at + n), n_states / n_layers_text, n_layers_text, n);
                    x = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 0, 2, 3));
                    x = linear("llm_cond_proj", normed(ggml_reshape_2d(ctx0, x, n_states, n), "llm_cond_norm", 1e-6f));
                    x = ggml_add(ctx0, ggml_add(ctx0, x, of_row("embed_image_indicator", 0)), of_row("reference_latent_indicator", 0));
                }
                c.x = x;
            }
            in_new_pieces(l, false);
        });
    }

    const int last = layers_of(model.hparams.n_layer) - 1;
    for (int il = 0; il <= last; il++) {
        if (mid && mid->take && il > 0 && il < last) {
            continue;
        }
        const bool alone = il == last; // behind the last layer nobody reads the text, which gives its keys and values there and no more
        const std::string name = "layers." + std::to_string(il);
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) { // all cards compute this part before one reads what the others made
                lane_t & l = ls[j];
                auto & m = ms[j].m;
                if (alone) {
                    in_new_pieces(l, true);
                }
                const bool any_read = !alone || std::any_of(l.pieces.begin(), l.pieces.end(), [](const piece_t & c) { return c.image; });
                ggml_tensor * mod = linear(name + ".adaln_modulation", ms[j].time);
                for (int i = 0; i < (any_read ? 4 : 1); i++) {
                    m[i] = ggml_view_1d(ctx0, mod, n_embd, i * n_embd * sizeof(float));
                    m[i] = i % 2 ? ggml_tanh(ctx0, m[i]) : ggml_scale_bias(ctx0, m[i], 1.0f, 1.0f);
                    ggml_build_forward_expand(gf, m[i]);
                }
                l.k = l.v = nullptr;
                for (auto & c : l.pieces) {
                    ggml_tensor * qkv = linear(name + ".attention.qkv", ggml_mul(ctx0, normed(c.x, name + ".attention_norm1", eps), m[0]));
                    auto heads = [&](int i) { return ggml_view_3d(ctx0, qkv, d_head, n_head, qkv->ne[1], d_head * sizeof(float), qkv->nb[1], i * n_embd * sizeof(float)); };
                    ggml_tensor * q = !alone || c.image ? turned(l, c, normed(heads(0), name + ".attention.norm_q", eps)) : nullptr;
                    keep(l, c, q, turned(l, c, normed(heads(1), name + ".attention.norm_k", eps)), heads(2));
                }
            });
        }
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) {
                const auto & m = ms[j].m;
                attend(ls[j], [&](piece_t & c, ggml_tensor * out) {
                    add(c, ggml_mul(ctx0, normed(linear(name + ".attention.o", out), name + ".attention_norm2", eps), m[1]));
                    ggml_tensor * h = ggml_mul(ctx0, normed(c.x, name + ".ffn_norm1", eps), m[2]);
                    h = linear(name + ".feed_forward.w2", ggml_swiglu_split(ctx0, linear(name + ".feed_forward.w1", h), linear(name + ".feed_forward.w3", h)));
                    add(c, ggml_mul(ctx0, normed(h, name + ".ffn_norm2", eps), m[3]));
                });
                middle(j, il, last);
            });
        }
    }

    ggml_tensor * scale = nullptr;
    size_t of_lane = SIZE_MAX;
    return finish_lanes([&](size_t j, ggml_tensor * x) {
        if (of_lane != j) {
            scale = ggml_scale_bias(ctx0, linear("final_layer.adaln_modulation", ggml_silu(ctx0, ms[j].time)), 1.0f, 1.0f);
            of_lane = j;
        }
        x = linear("final_layer.linear", ggml_mul(ctx0, ggml_norm(ctx0, x, 1e-6f), scale));
        x = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, x, x->ne[0] / 4, 4, x->ne[1]), 1, 0, 2, 3)); // cell by cell again
        return ggml_scale(ctx0, ggml_reshape_2d(ctx0, x, x->ne[0] * x->ne[1], x->ne[2]), -1.0f); // it gives the way from noise to picture
    });
}
