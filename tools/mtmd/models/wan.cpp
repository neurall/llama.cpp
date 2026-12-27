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
        return ggml_add(ctx0, ggml_mul_mat(ctx0, weight("dit." + name + ".weight"), x), weight("dit." + name + ".bias"));
    };

    ggml_tensor * x = linear("patch_embedding", input(GGML_TYPE_F32, "inp_latent", weight("dit.patch_embedding.weight")->ne[0], n_tokens));

    ggml_tensor * text = linear("text_embedding.0", input(GGML_TYPE_F32, "inp_text", model.hparams.projection_dim, n_text));
    text = linear("text_embedding.2", ggml_gelu(ctx0, text));

    // the first row belongs to the clip, the second to a given first frame
    const int n_times = n_given > 0 ? 2 : 1;
    ggml_tensor * time = ggml_timestep_embedding(ctx0, input(GGML_TYPE_F32, "inp_time", n_times), (int) weight("dit.time_embedding.0.weight")->ne[0], 10000);
    time = linear("time_embedding.2", ggml_silu(ctx0, linear("time_embedding.0", time)));
    ggml_tensor * mod = ggml_reshape_3d(ctx0, linear("time_projection.1", ggml_silu(ctx0, time)), n_embd, 6, n_times);

    // m: [n_embd, parts, n_times]; x = x * (1 + part i_scale) + part i_shift, an index of -1 leaves its half out
    auto modulate = [&](ggml_tensor * x, ggml_tensor * m, int i_scale, int i_shift) {
        auto run = [&](int64_t from, int64_t to, int row) {
            auto part = [&](int i) {
                return ggml_view_1d(ctx0, m, n_embd, row * m->nb[2] + i * m->nb[1]);
            };
            ggml_tensor * y = ggml_view_2d(ctx0, x, n_embd, to - from, x->nb[1], from * x->nb[1]);
            if (i_shift < 0) {
                return ggml_mul(ctx0, y, part(i_scale));
            }
            y = ggml_mul(ctx0, y, ggml_scale_bias(ctx0, part(i_scale), 1.0f, 1.0f));
            return ggml_add(ctx0, y, part(i_shift));
        };
        ggml_tensor * clip = run(n_given, n_tokens, 0);
        return n_given > 0 ? ggml_concat(ctx0, run(0, n_given, 1), clip, 1) : clip;
    };

    const int rope_dims[3] = { (int) (d_head - 4 * (d_head / 6)), (int) (2 * (d_head / 6)), (int) (2 * (d_head / 6)) }; // of the time, the row and the column
    ggml_tensor * pos[3];
    for (int i = 0; i < 3; i++) {
        pos[i] = input(GGML_TYPE_I32, ("inp_pos_" + std::to_string(i)).c_str(), n_tokens);
    }

    auto norm_heads = [&](ggml_tensor * t) {
        if (!split) {
            return ggml_rms_norm(ctx0, t, eps);
        }
        ggml_tensor * row  = ggml_reshape_3d(ctx0, t, n_embd, 1, t->ne[1]);
        ggml_tensor * size = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, row, row), 1, t->ne[1]);
        return ggml_div(ctx0, t, ggml_sqrt(ctx0, ggml_scale_bias(ctx0, size, 1.0f / n_embd, eps)));
    };

    // q of x, k and v of y
    auto attention = [&](const std::string & name, ggml_tensor * x, ggml_tensor * y, bool with_pos) {
        auto heads = [&](ggml_tensor * t) {
            return ggml_reshape_3d(ctx0, t, d_head, n_head, t->ne[1]);
        };
        auto normed = [&](const char * proj, const char * norm, ggml_tensor * t) {
            t = heads(ggml_mul(ctx0, norm_heads(linear(name + proj, t)), weight("dit." + name + norm)));
            return with_pos ? rope(t, pos, rope_dims) : t;
        };
        ggml_tensor * q = ggml_permute(ctx0, normed(".q", ".norm_q.weight", x), 0, 2, 1, 3);
        ggml_tensor * k = ggml_permute(ctx0, ggml_cast(ctx0, normed(".k", ".norm_k.weight", y), GGML_TYPE_F16), 0, 2, 1, 3);
        ggml_tensor * v = ggml_permute(ctx0, ggml_cast(ctx0, heads(linear(name + ".v", y)), GGML_TYPE_F16), 0, 2, 1, 3);
        return in_chunks(n_tokens, [&](int64_t from, int64_t to) {
            ggml_tensor * part = to - from == n_tokens ? q : ggml_view_3d(ctx0, q, d_head, to - from, n_head, q->nb[1], q->nb[2], from * q->nb[1]);
            ggml_tensor * out = ggml_flash_attn_ext(ctx0, part, k, v, nullptr, 1.0f / std::sqrt((float) d_head), 0.0f, 0.0f);
            ggml_prec_set_acc(out, GGML_PREC_F32);
            return linear(name + ".o", ggml_reshape_2d(ctx0, out, n_embd, to - from));
        });
    };

    for (int il = 0; il < model.hparams.n_layer; il++) {
        const std::string name = "blocks." + std::to_string(il);
        ggml_tensor * m = ggml_add(ctx0, mod, weight("dit." + name + ".modulation")); // shift, scale and gate of the attention, then of the MLP

        ggml_tensor * h = modulate(ggml_norm(ctx0, x, eps), m, 1, 0);
        x = ggml_add(ctx0, x, modulate(attention(name + ".self_attn", h, h, true), m, 2, -1));

        h = ggml_mul(ctx0, ggml_norm(ctx0, x, eps), weight("dit." + name + ".norm3.weight"));
        h = ggml_add(ctx0, h, weight("dit." + name + ".norm3.bias"));
        x = ggml_add(ctx0, x, attention(name + ".cross_attn", h, text, false));

        h = modulate(ggml_norm(ctx0, x, eps), m, 4, 3);
        h = in_chunks(n_tokens, [&](int64_t from, int64_t to) {
            ggml_tensor * part = to - from == n_tokens ? h : ggml_view_2d(ctx0, h, n_embd, to - from, h->nb[1], from * h->nb[1]);
            return linear(name + ".ffn.2", ggml_gelu(ctx0, linear(name + ".ffn.0", part)));
        });
        x = ggml_add(ctx0, x, modulate(h, m, 5, -1));
    }

    // both rows of the head take the same time row
    ggml_tensor * m = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, time, n_embd, 1, n_times), n_embd, 2, n_times, 1);
    m = ggml_add(ctx0, m, weight("dit.head.modulation"));
    return finish(linear("head.head", modulate(ggml_norm(ctx0, x, eps), m, 1, 0)));
}
