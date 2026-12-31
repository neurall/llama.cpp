#include "../mtmd-gen-image.h"

#include <algorithm>
#include <array>
#include <cmath>

// MOSS-Image: one row of layers with shared matrices over the prompt and the picture, behind two layers of the prompt alone. All layers take the same scales from the noise level. The
// prompt comes as what the text model gives out behind its last norm, the VAE is the one of FLUX.2. Ported from stable-diffusion.cpp.

ggml_tensor * mtmd_graph_moss_image::turned_by(ggml_context * ctx, ggml_tensor * x, ggml_tensor * const pos[3]) {
    const int n = (int) x->ne[0] / 8; // pairs that one place turns
    int sections[4] = { n, n, n, n };
    // The rope takes one row of falling frequencies for all places, here each place starts anew: base 1 makes them all alike and the divisors do the rest. Those of the first place, the index of
    // a picture to edit, are so large that nothing turns
    ggml_tensor * of_place = ggml_exp(ctx, ggml_scale(ctx, ggml_arange(ctx, 0.0f, (float) n, 1.0f), std::log(10000.0f) / n));
    ggml_tensor * divisors = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n), 1e30f);
    for (int i = 0; i < 3; i++) { divisors = ggml_concat(ctx, divisors, of_place, 0); }
    ggml_tensor * places = pos[0];
    for (int i = 0; i < 3; i++) { places = ggml_concat(ctx, places, pos[i], 0); }
    return ggml_rope_multi(ctx, x, places, divisors, 8 * n, sections, GGML_ROPE_TYPE_MROPE, 0, 1.0f, 0.5f, 0.0f, 1.0f, 0.0f, 0.0f);
}

ggml_cgraph * mtmd_graph_moss_image::build_velocity(int n_text, int n_image, int n_passes) {
    const int64_t n_embd = model.hparams.n_embd;
    const int64_t n_head = model.hparams.n_head;
    const int64_t d_head = n_embd / n_head;
    const float   eps    = 1e-6f;

    large_values = true;
    rows_begin(n_text, n_image, n_passes);

    auto linear = [&](const std::string & name, ggml_tensor * x) {
        ggml_tensor * y = product(weight("dit." + name + ".weight"), x);
        return has("dit." + name + ".bias") ? ggml_add(ctx0, y, weight("dit." + name + ".bias")) : y;
    };
    auto normed = [&](ggml_tensor * x, const std::string & name) { return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), weight("dit." + name + ".weight")); };
    auto modulated = [&](ggml_tensor * x, ggml_tensor * shift, ggml_tensor * scale) { return ggml_add(ctx0, ggml_mul(ctx0, x, scale), shift); };
    auto gated = [&](ggml_tensor * x, ggml_tensor * gate) { // both flatten out: at 25 and at 4
        auto flat = [&](ggml_tensor * t, float most) { return ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, t, 1.0f / most)), most); };
        return ggml_mul(ctx0, flat(x, 25.0f), ggml_mul(ctx0, flat(gate, 4.0f), ggml_sigmoid(ctx0, gate)));
    };

    ggml_tensor * inp_x    = input(GGML_TYPE_F32, "inp_latent", weight("dit.video_embedder.weight")->ne[0], n_passes * n_image);
    ggml_tensor * inp_text = input(GGML_TYPE_F32, "inp_text", model.hparams.projection_dim, text_before(n_passes));
    ggml_tensor * inp_time = input(GGML_TYPE_F32, "inp_time", 2); // the second one is of models that see their prompt as free of noise
    ggml_tensor * inp_pos[3];
    for (int i = 0; i < 3; i++) {
        inp_pos[i] = input(GGML_TYPE_I32, ("inp_pos_" + std::to_string(i)).c_str(), lane_rows);
    }

    struct of_lane_t {
        ggml_tensor * time;
        std::array<ggml_tensor *, 6> m; // shift, scale + 1 and gate of the attention, then of the MLP
    };
    std::vector<of_lane_t> ms(ls.size());
    auto parts_of = [&](ggml_tensor * mod, int i) {
        ggml_tensor * m = ggml_view_1d(ctx0, mod, n_embd, i * n_embd * sizeof(float));
        return i % 3 == 1 ? ggml_scale_bias(ctx0, m, 1.0f, 1.0f) : m;
    };

    for (size_t j = 0; j < ls.size(); j++) {
        on_lane(j, [&](int from, int to) {
            lane_t & l = ls[j];
            ggml_tensor * t = ggml_timestep_embedding(ctx0, ggml_view_1d(ctx0, inp_time, 1, 0), (int) weight("dit.time_embedding.0.weight")->ne[0], 10000);
            ms[j].time = linear("time_embedding.2", ggml_silu(ctx0, linear("time_embedding.0", t)));
            ggml_tensor * mod = linear("shared_block_modulation", ms[j].time);
            for (int i = 0; i < 6; i++) {
                ms[j].m[i] = parts_of(mod, i);
                ggml_build_forward_expand(gf, ms[j].m[i]);
            }
            lane_begins(l, from, to, inp_pos);
            for (auto & c : l.pieces) {
                const int at = row_of(l, c), n = c.to - c.from;
                c.x = linear(c.image ? "video_embedder" : "text_embedder.proj", rows(c.image ? inp_x : inp_text, at, at + n));
            }
            in_new_pieces(l, true);
        });
    }

    auto heads = [&](ggml_tensor * qkv, int i) { return ggml_view_3d(ctx0, qkv, d_head, n_head, qkv->ne[1], d_head * sizeof(float), qkv->nb[1], i * n_embd * sizeof(float)); };
    auto keep_of = [&](lane_t & l, piece_t & c, const std::string & name, ggml_tensor * qkv, bool asks) {
        ggml_tensor * pos[3];
        for (int i = 0; i < 3; i++) {
            pos[i] = c.to - c.from == l.to - l.from ? l.pos[i] : ggml_view_1d(ctx0, l.pos[i], c.to - c.from, c.from * sizeof(int32_t));
        }
        auto asked = [&](int i, const char * norm) { return turned_by(ctx0, normed(heads(qkv, i), name + norm), pos); };
        keep(l, c, asks ? asked(0, ".q_norm") : nullptr, asked(1, ".k_norm"), heads(qkv, 2));
    };

    // shortcut: these layers do not depend on the noise level and are computed in every step; keep their rows when a prompt gets long
    for (int i = 0; has("dit.text_embedder.blocks." + std::to_string(i) + ".qkv.weight"); i++) {
        const std::string name = "text_embedder.blocks." + std::to_string(i);
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) { // all cards compute this part before one reads what the others made
                lane_t & l = ls[j];
                l.k = l.v = nullptr;
                for (auto & c : l.pieces) {
                    if (c.image) { // nobody reads it, but the rows of the prompts are found by their number
                        ggml_tensor * none = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, d_head, n_head, c.to - c.from), 0.0f);
                        keep(l, c, nullptr, none, none);
                    } else {
                        keep_of(l, c, name, linear(name + ".qkv", normed(c.x, name + ".norm1")), true);
                    }
                }
            });
        }
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) {
                attend(ls[j], [&](piece_t & c, ggml_tensor * out) {
                    add(c, linear(name + ".proj", out));
                    ggml_tensor * h = normed(c.x, name + ".norm2");
                    add(c, linear(name + ".ffn_down", gated(linear(name + ".ffn_up", h), linear(name + ".ffn_gate", h))));
                }, true);
            });
        }
    }

    const int last = layers_of(model.hparams.n_layer) - 1;
    for (int il = 0; il <= last; il++) {
        if (mid && mid->take && il > 0 && il < last) {
            continue;
        }
        const std::string name = "layers." + std::to_string(il);
        const bool alone = il == last; // behind the last layer nobody reads the text, which gives its keys and values there and no more
        auto left_out = [&](const piece_t & c) { return il == layer_left_out && first_pass + c.pass == 1; };
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) {
                lane_t & l = ls[j];
                const auto & m = ms[j].m;
                if (il == 0 || alone) {
                    in_new_pieces(l, alone);
                }
                l.k = l.v = nullptr;
                for (auto & c : l.pieces) {
                    c.q = nullptr;
                    if (!left_out(c)) { // the pass that is left out is the last one, no row behind it moves
                        keep_of(l, c, name, linear(name + ".proj.qkv", modulated(normed(c.x, name + ".norm1"), m[0], m[1])), !alone || c.image);
                    }
                }
            });
        }
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) {
                const auto & m = ms[j].m;
                attend(ls[j], [&](piece_t & c, ggml_tensor * out) {
                    add(c, ggml_mul(ctx0, linear(name + ".proj.o", out), m[2]));
                    ggml_tensor * h = linear(name + ".proj.ffn_up_gate", modulated(normed(c.x, name + ".norm2"), m[3], m[4]));
                    const int64_t n_ff = h->ne[0] / 2;
                    auto half = [&](int i) { return ggml_view_2d(ctx0, h, n_ff, h->ne[1], h->nb[1], i * n_ff * sizeof(float)); };
                    add(c, ggml_mul(ctx0, linear(name + ".proj.ffn_down", gated(half(0), half(1))), m[5]));
                });
                middle(j, il, last);
            });
        }
    }

    ggml_tensor * shift = nullptr, * scale = nullptr;
    size_t of_lane = SIZE_MAX;
    return finish_lanes([&](size_t j, ggml_tensor * x) {
        if (of_lane != j) {
            ggml_tensor * mod = linear("video_head_modulation", ms[j].time);
            shift = parts_of(mod, 0);
            scale = parts_of(mod, 1);
            of_lane = j;
        }
        return linear("final_linear_video", modulated(normed(x, "final_norm_video"), shift, scale));
    });
}
