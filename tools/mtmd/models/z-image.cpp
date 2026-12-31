#include "../mtmd-gen-image.h"

#include <algorithm>
#include <array>
#include <cmath>

// Z-Image: a transformer over the prompt and the picture that shares all its matrices between both, behind two layers that each of them has for itself. The prompt comes as the input of
// the last layer but one of the text model. The VAE behind it is the one of FLUX.1. Ported from stable-diffusion.cpp.

ggml_cgraph * mtmd_graph_z_image::build_velocity(int n_text, int n_image, int n_passes) {
    const int64_t n_embd = model.hparams.n_embd;
    const int64_t n_head = model.hparams.n_head;
    const int64_t d_head = n_embd / n_head;
    const float   eps    = model.hparams.eps;
    static constexpr int rope_dims[3] = { 32, 48, 48 }; // of the place in the text, the row and the column
    GGML_ASSERT(d_head == 32 + 48 + 48);

    const bool ming = !has("dit.cap_pad_token"); // Ming-Image: no padding, and rows of text that are ready
    large_values = true; // hundreds, and all rows of padding are alike
    rows_begin(n_text, n_image, n_passes);

    auto linear = [&](const std::string & name, ggml_tensor * x) {
        ggml_tensor * y = product(weight("dit." + name + ".weight"), x);
        return has("dit." + name + ".bias") ? ggml_add(ctx0, y, weight("dit." + name + ".bias")) : y;
    };
    auto normed = [&](ggml_tensor * x, const std::string & name, float eps) { return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), weight("dit." + name + ".weight")); };

    ggml_tensor * inp_x    = input(GGML_TYPE_F32, "inp_latent", weight("dit.x_embedder.weight")->ne[0], n_passes * n_image);
    ggml_tensor * inp_text = input(GGML_TYPE_F32, "inp_text", model.hparams.projection_dim, text_before(n_passes));
    ggml_tensor * inp_time = input(GGML_TYPE_F32, "inp_time", 2); // the second one is of models that see their prompt as free of noise
    ggml_tensor * inp_pos[3];
    for (int i = 0; i < 3; i++) {
        inp_pos[i] = input(GGML_TYPE_I32, ("inp_pos_" + std::to_string(i)).c_str(), lane_rows);
    }

    using mods = std::array<ggml_tensor *, 4>; // scale + 1 and gate of the attention, then of the MLP
    struct of_lane_t {
        ggml_tensor * time;
        mods m; // of the layer that is built
    };
    std::vector<of_lane_t> ms(ls.size());

    for (size_t j = 0; j < ls.size(); j++) {
        on_lane(j, [&](int from, int to) {
            lane_t & l = ls[j];
            // the model counts the time up from noise to picture
            ggml_tensor * t = ggml_scale_bias(ctx0, ggml_view_1d(ctx0, inp_time, 1, 0), -1.0f, 1000.0f);
            t = ggml_timestep_embedding(ctx0, t, (int) weight("dit.t_embedder.mlp.0.weight")->ne[0], 10000);
            ms[j].time = linear("t_embedder.mlp.2", ggml_silu(ctx0, linear("t_embedder.mlp.0", t)));
            lane_begins(l, from, to, inp_pos);
            for (auto & c : l.pieces) {
                const int at = row_of(l, c), n = c.to - c.from;
                ggml_tensor * given = rows(c.image ? inp_x : inp_text, at, at + n);
                auto of_text = [&](ggml_tensor * x) { return linear("cap_embedder.1", normed(x, "cap_embedder.0", eps)); };
                if (ming && !c.image) {
                    const int in_pass = at - text_before(c.pass), n_first = std::clamp(n_asked - in_pass, 0, n); // of the piece, the rows that asked
                    c.x = nullptr;
                    if (n_first > 0) {
                        c.x = of_text(ggml_cont(ctx0, ggml_view_2d(ctx0, given, weight("dit.cap_embedder.0.weight")->ne[0], n_first, given->nb[1], 0)));
                    }
                    if (n_first < n) {
                        ggml_tensor * ready = rows(given, n_first, n);
                        c.x = c.x ? ggml_concat(ctx0, c.x, ready, 1) : ready;
                    }
                    continue;
                }
                ggml_tensor * x = c.image ? linear("x_embedder", given) : of_text(given);
                if (ming) {
                    c.x = x;
                    continue;
                }
                ggml_tensor * is_given = ggml_step(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, given))); // rows of zeros are padding
                ggml_tensor * padding  = ggml_reshape_2d(ctx0, weight(c.image ? "dit.x_pad_token" : "dit.cap_pad_token"), n_embd, 1);
                x   = ggml_mul(ctx0, x, is_given);
                c.x = ggml_add(ctx0, x, ggml_mul(ctx0, ggml_repeat(ctx0, padding, x), ggml_scale_bias(ctx0, is_given, -1.0f, 1.0f)));
            }
            in_new_pieces(l, true);
        });
    }

    // a layer: names of its matrices and whether the noise level changes the rows, for each piece. alone: nobody reads the text behind it
    auto layer = [&](const std::function<std::string(const piece_t & c)> & name, const std::function<bool(const piece_t & c)> & with_time, bool apart, bool alone, const std::function<void(size_t j)> & then) {
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) { // all cards compute this part before one reads what the others made
                lane_t & l = ls[j];
                auto & m = ms[j].m;
                m = {};
                const bool any_read = !alone || std::any_of(l.pieces.begin(), l.pieces.end(), [](const piece_t & c) { return c.image; });
                l.k = l.v = nullptr;
                for (auto & c : l.pieces) {
                    if (with_time(c) && !m[0]) {
                        ggml_tensor * mod = linear(name(c) + ".adaLN_modulation.0", ms[j].time);
                        for (int i = 0; i < (any_read ? 4 : 1); i++) {
                            m[i] = ggml_view_1d(ctx0, mod, n_embd, i * n_embd * sizeof(float));
                            m[i] = i % 2 ? ggml_tanh(ctx0, m[i]) : ggml_scale_bias(ctx0, m[i], 1.0f, 1.0f);
                            ggml_build_forward_expand(gf, m[i]);
                        }
                    }
                    ggml_tensor * h = normed(c.x, name(c) + ".attention_norm1", eps);
                    ggml_tensor * qkv = linear(name(c) + ".attention.qkv", with_time(c) ? ggml_mul(ctx0, h, m[0]) : h);
                    auto heads = [&](int i) { return ggml_view_3d(ctx0, qkv, d_head, n_head, qkv->ne[1], d_head * sizeof(float), qkv->nb[1], i * n_embd * sizeof(float)); };
                    auto asked = [&](int i, const char * norm) { return turned(l, c, normed(heads(i), name(c) + norm, ming ? 1e-5f : 1e-6f), rope_dims, 256.0f); };
                    ggml_tensor * q = !alone || c.image ? asked(0, ".attention.q_norm") : nullptr;
                    keep(l, c, q, asked(1, ".attention.k_norm"), heads(2));
                }
            });
        }
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) {
                const auto & m = ms[j].m;
                attend(ls[j], [&](piece_t & c, ggml_tensor * out) {
                    auto gated = [&](ggml_tensor * x, int i) { return with_time(c) ? ggml_mul(ctx0, x, m[i]) : x; };
                    add(c, gated(normed(linear(name(c) + ".attention.out", out), name(c) + ".attention_norm2", eps), 1));
                    ggml_tensor * h = gated(normed(c.x, name(c) + ".ffn_norm1", eps), 2);
                    h = linear(name(c) + ".feed_forward.w2", ggml_swiglu_split(ctx0, linear(name(c) + ".feed_forward.w1", h), linear(name(c) + ".feed_forward.w3", h)));
                    add(c, gated(normed(h, name(c) + ".ffn_norm2", eps), 3));
                }, apart);
                then(j);
            });
        }
    };
    auto of_image = [](const piece_t & c) { return c.image; };

    // shortcut: the layers of the text do not depend on the noise level and are computed in every step; keep their rows when a prompt gets long
    for (int i = 0; has("dit.noise_refiner." + std::to_string(i) + ".attention.qkv.weight"); i++) {
        layer([&](const piece_t & c) { return (c.image ? "noise_refiner." : "context_refiner.") + std::to_string(i); }, of_image, true, false, [](size_t) {});
    }
    const int last = layers_of(model.hparams.n_layer) - 1;
    for (int il = 0; il <= last; il++) {
        if (mid && mid->take && il > 0 && il < last) {
            continue;
        }
        const bool alone = il == last; // behind the last layer nobody reads the text, which gives its keys and values there and no more
        if (il == 0 || alone) {
            for (size_t j = 0; j < ls.size(); j++) {
                on_lane(j, [&](int, int) { in_new_pieces(ls[j], alone); });
            }
        }
        layer([&](const piece_t &) { return "layers." + std::to_string(il); }, [](const piece_t &) { return true; }, false, alone, [&](size_t j) { middle(j, il, last); });
    }

    ggml_tensor * scale = nullptr;
    size_t of_lane = SIZE_MAX;
    return finish_lanes([&](size_t j, ggml_tensor * x) {
        if (of_lane != j) {
            scale = ggml_scale_bias(ctx0, linear("final_layer.adaLN_modulation.1", ggml_silu(ctx0, ms[j].time)), 1.0f, 1.0f);
            of_lane = j;
        }
        return ggml_scale(ctx0, linear("final_layer.linear", ggml_mul(ctx0, ggml_norm(ctx0, x, 1e-6f), scale)), -1.0f); // it gives the way from noise to picture
    });
}
