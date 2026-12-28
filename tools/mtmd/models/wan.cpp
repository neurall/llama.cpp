#include "../mtmd-gen-image.h"

#include <cmath>

// The video model of Wan: one transformer over the tokens of all frames, which reads the prompt through cross attention.
// Ported from stable-diffusion.cpp.

ggml_cgraph * mtmd_graph_wan::build_velocity(int n_tokens, int n_given) {
    const int64_t n_embd = model.hparams.n_embd;
    const int64_t n_head = model.hparams.n_head;
    const int64_t d_head = n_embd / n_head;
    const float   eps    = model.hparams.eps;

    auto linear = [&](const std::string & name, ggml_tensor * x) {
        return ggml_add(ctx0, ggml_mul_mat(ctx0, weight(net + "." + name + ".weight"), x), weight(net + "." + name + ".bias"));
    };

    lane_rows = n_tokens;
    struct lane_t {
        int from, to;
        ggml_tensor * x, * text, * time, * mod;
        ggml_tensor * pos[3];
        ggml_tensor * m, * h, * q, * k, * v; // of the layer that is built
    };
    std::vector<lane_t> ls(lanes_of(n_tokens).size());

    // the first row belongs to the clip, the second to a given first frame
    const int n_times = n_given > 0 ? 2 : 1;
    ggml_tensor * inp_x      = input(GGML_TYPE_F32, "inp_latent", weight(net + ".patch_embedding.weight")->ne[0], n_tokens);
    ggml_tensor * inp_text   = input(GGML_TYPE_F32, "inp_text", model.hparams.projection_dim, n_text);
    ggml_tensor * inp_time   = input(GGML_TYPE_F32, "inp_time", n_times);
    ggml_tensor * inp_pos[3];
    for (int i = 0; i < 3; i++) {
        inp_pos[i] = input(GGML_TYPE_I32, ("inp_pos_" + std::to_string(i)).c_str(), n_tokens);
    }
    for (size_t j = 0; j < ls.size(); j++) {
        on_lane(j, [&](int from, int to) {
            lane_t & l = ls[j];
            const bool all = from == 0 && to == n_tokens;
            l.from = from;
            l.to   = to;
            l.x    = all ? inp_x : ggml_view_2d(ctx0, inp_x, inp_x->ne[0], to - from, inp_x->nb[1], from * inp_x->nb[1]);
            l.x    = linear("patch_embedding", l.x);
            l.text = linear("text_embedding.0", inp_text);
            l.text = linear("text_embedding.2", ggml_gelu(ctx0, l.text));
            l.time = ggml_timestep_embedding(ctx0, inp_time, (int) weight(net + ".time_embedding.0.weight")->ne[0], 10000);
            l.time = linear("time_embedding.2", ggml_silu(ctx0, linear("time_embedding.0", l.time)));
            l.mod  = ggml_reshape_3d(ctx0, linear("time_projection.1", ggml_silu(ctx0, l.time)), n_embd, 6, n_times);
            for (int i = 0; i < 3; i++) {
                l.pos[i] = all ? inp_pos[i] : ggml_view_1d(ctx0, inp_pos[i], to - from, from * sizeof(int32_t));
            }
        });
    }

    // m: [n_embd, parts, n_times]; x = x * (1 + part i_scale) + part i_shift, an index of -1 leaves its half out
    auto modulate = [&](const lane_t & l, ggml_tensor * x, ggml_tensor * m, int i_scale, int i_shift) {
        auto run = [&](int64_t from, int64_t to, int row) {
            auto part = [&](int i) {
                return ggml_view_1d(ctx0, m, n_embd, row * m->nb[2] + i * m->nb[1]);
            };
            ggml_tensor * y = to - from == x->ne[1] ? x : ggml_view_2d(ctx0, x, n_embd, to - from, x->nb[1], from * x->nb[1]);
            if (i_shift < 0) {
                return ggml_mul(ctx0, y, part(i_scale));
            }
            ggml_tensor * scale = ggml_scale_bias(ctx0, part(i_scale), 1.0f, 1.0f), * shift = part(i_shift);
            ggml_build_forward_expand(gf, scale); // before the norm of x: norm, scale and shift follow each other then, and CUDA has one kernel for them
            ggml_build_forward_expand(gf, shift);
            return ggml_add(ctx0, ggml_mul(ctx0, y, scale), shift);
        };
        const int n = l.to - l.from, given = std::min(n, std::max(0, n_given - l.from)); // of its rows
        ggml_tensor * clip = given < n ? run(given, n, 0) : nullptr;
        ggml_tensor * first = given > 0 ? run(0, given, 1) : nullptr;
        return first && clip ? ggml_concat(ctx0, first, clip, 1) : first ? first : clip;
    };

    const int rope_dims[3] = { (int) (d_head - 4 * (d_head / 6)), (int) (2 * (d_head / 6)), (int) (2 * (d_head / 6)) }; // of the time, the row and the column

    auto norm_heads = [&](ggml_tensor * t) {
        if (!split) {
            return ggml_rms_norm(ctx0, t, eps);
        }
        ggml_tensor * row  = ggml_reshape_3d(ctx0, t, n_embd, 1, t->ne[1]);
        ggml_tensor * size = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, row, row), 1, t->ne[1]);
        return ggml_div(ctx0, t, ggml_sqrt(ctx0, ggml_scale_bias(ctx0, size, 1.0f / n_embd, eps)));
    };

    // q of x, k and v of y: [head size, heads, tokens]
    auto project = [&](lane_t & l, const std::string & name, ggml_tensor * x, ggml_tensor * y, bool with_pos) {
        auto heads = [&](ggml_tensor * t) {
            return ggml_reshape_3d(ctx0, t, d_head, n_head, t->ne[1]);
        };
        auto normed = [&](const char * proj, const char * norm, ggml_tensor * t) {
            t = heads(ggml_mul(ctx0, norm_heads(linear(name + proj, t)), weight(net + "." + name + norm)));
            return with_pos ? rope(t, l.pos, rope_dims) : t;
        };
        l.q = ggml_permute(ctx0, normed(".q", ".norm_q.weight", x), 0, 2, 1, 3);
        l.k = ggml_cast(ctx0, normed(".k", ".norm_k.weight", y), GGML_TYPE_F16);
        l.v = ggml_cast(ctx0, heads(linear(name + ".v", y)), GGML_TYPE_F16);
    };
    auto attend = [&](const lane_t & l, const std::string & name, ggml_tensor * k, ggml_tensor * v) {
        const int n = l.to - l.from;
        k = ggml_permute(ctx0, k, 0, 2, 1, 3);
        v = ggml_permute(ctx0, v, 0, 2, 1, 3);
        ggml_tensor * q = l.q;
        return in_chunks(n, [&](int64_t from, int64_t to) {
            ggml_tensor * part = to - from == n ? q : ggml_view_3d(ctx0, q, d_head, to - from, n_head, q->nb[1], q->nb[2], from * q->nb[1]);
            ggml_tensor * out = ggml_flash_attn_ext(ctx0, part, k, v, nullptr, 1.0f / std::sqrt((float) d_head), 0.0f, 0.0f);
            ggml_prec_set_acc(out, GGML_PREC_F32);
            return linear(name + ".o", ggml_reshape_2d(ctx0, out, n_embd, to - from));
        });
    };

    const int last = layers_of(model.hparams.n_layer) - 1;
    for (int il = 0; il <= last; il++) {
        if (mid && mid->take && il > 0 && il < last) {
            continue;
        }
        const std::string name = "blocks." + std::to_string(il);
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) {
                lane_t & l = ls[j];
                l.m = ggml_add(ctx0, l.mod, weight(net + "." + name + ".modulation")); // shift, scale and gate of the attention, then of the MLP
                l.h = modulate(l, ggml_norm(ctx0, l.x, eps), l.m, 1, 0);
                project(l, name + ".self_attn", l.h, l.h, true);
                if (ls.size() > 1) { // all cards compute this part before one reads what the others made
                    for (ggml_tensor * t : { l.q, l.k, l.v }) {
                        ggml_build_forward_expand(gf, t);
                    }
                }
            });
        }
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) {
                lane_t & l = ls[j];
                ggml_tensor * k = nullptr, * v = nullptr; // of all tokens
                for (const auto & o : ls) {
                    k = k ? ggml_concat(ctx0, k, o.k, 2) : o.k;
                    v = v ? ggml_concat(ctx0, v, o.v, 2) : o.v;
                }
                l.x = ggml_add(ctx0, l.x, modulate(l, attend(l, name + ".self_attn", k, v), l.m, 2, -1));
            });
        }
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int from, int to) {
                lane_t & l = ls[j];
                const int n = to - from;
                ggml_tensor * x = l.x;
                ggml_tensor * h = ggml_mul(ctx0, ggml_norm(ctx0, x, eps), weight(net + "." + name + ".norm3.weight"));
                h = ggml_add(ctx0, h, weight(net + "." + name + ".norm3.bias"));
                lane_t cross = l;
                project(cross, name + ".cross_attn", h, l.text, false);
                x = ggml_add(ctx0, x, attend(cross, name + ".cross_attn", cross.k, cross.v));

                h = modulate(l, ggml_norm(ctx0, x, eps), l.m, 4, 3);
                h = in_chunks(n, [&](int64_t a, int64_t b) {
                    ggml_tensor * part = b - a == n ? h : ggml_view_2d(ctx0, h, n_embd, b - a, h->nb[1], a * h->nb[1]);
                    return linear(name + ".ffn.2", ggml_gelu(ctx0, linear(name + ".ffn.0", part)));
                });
                l.x = ggml_add(ctx0, x, modulate(l, h, l.m, 5, -1));
                if (ls.size() > 1) {
                    ggml_build_forward_expand(gf, l.x);
                }
                if (mid && il == 0) {
                    l.x = middle_begins(j, l.x);
                } else if (mid && il == last - 1) {
                    l.x = middle_ends(j, l.x);
                }
            });
        }
    }

    for (size_t j = 0; j < ls.size(); j++) {
        on_lane(j, [&](int, int) {
            lane_t & l = ls[j];
            // both rows of the head take the same time row
            ggml_tensor * m = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, l.time, n_embd, 1, n_times), n_embd, 2, n_times, 1);
            m = ggml_add(ctx0, m, weight(net + ".head.modulation"));
            l.x = linear("head.head", modulate(l, ggml_norm(ctx0, l.x, eps), m, 1, 0));
            if (ls.size() > 1) {
                ggml_build_forward_expand(gf, l.x);
            }
        });
    }
    ggml_tensor * out = ls[0].x;
    on_lane(0, [&](int, int) {
        for (size_t j = 1; j < ls.size(); j++) {
            out = ggml_concat(ctx0, out, ls[j].x, 1);
        }
    });
    return finish(out);
}
