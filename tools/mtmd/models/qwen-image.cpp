#include "../mtmd-gen-image.h"

#include <cmath>

// Qwen-Image-2.1: one transformer over the prompt, the input pictures and the picture to make. Ported from stable-diffusion.cpp.

ggml_cgraph * mtmd_graph_qwen_image::build_velocity(const std::vector<mtmd_gen_image_pass> & passes) {
    const int64_t n_embd = model.hparams.n_embd;
    const int64_t n_head = model.hparams.n_head;
    const int64_t d_head = n_embd / n_head;
    const float   eps    = model.hparams.eps;
    const bool    reuse  = passes[0].prefix && passes[0].prefix->filled;

    struct range_t {
        int base;  // its first row among the rows of all passes
        int first; // first token it runs
        int n_run;
        int n_pre; // tokens it runs before the picture to make
        std::vector<mtmd_gen_image_segment> segments; // the runs of tokens it runs
        std::vector<ggml_tensor *> masks;
    };
    std::vector<range_t> ranges;
    int n_run = 0, n_text = 0;
    for (const auto & p : passes) {
        GGML_ASSERT((p.prefix && p.prefix->filled) == reuse);
        const int first = reuse ? p.layout->n_prefix : 0;
        ranges.push_back({ n_run, first, p.layout->n_tokens() - first, p.layout->n_prefix - first, {}, {} });
        n_run  += ranges.back().n_run;
        n_text += p.n_text;
    }

    auto linear = [&](const std::string & name, ggml_tensor * x) {
        return ggml_mul_mat(ctx0, weight("dit." + name + ".weight"), x);
    };
    auto rows = [&](ggml_tensor * x, int64_t first, int64_t last) {
        return ggml_view_2d(ctx0, x, x->ne[0], last - first, x->nb[1], first * x->nb[1]);
    };

    // the first row belongs to the picture to make, the second to everything before it
    ggml_tensor * time = ggml_timestep_embedding(ctx0, input(GGML_TYPE_F32, "inp_time", 2), 256, 10000);
    time = ggml_silu(ctx0, linear("time_text_embed.timestep_embedder.linear_1", time));
    time = ggml_silu(ctx0, linear("time_text_embed.timestep_embedder.linear_2", time));

    // scale before attention, gate after it, scale before the MLP, gate after it
    ggml_tensor * mod = linear("modulation.1", time);
    ggml_tensor * mod_target[4];
    ggml_tensor * mod_prefix[4];
    for (int i = 0; i < 4; i++) {
        auto part = [&](int row) {
            ggml_tensor * m = ggml_view_1d(ctx0, mod, n_embd, row * mod->nb[1] + i * n_embd * sizeof(float));
            m = i % 2 ? ggml_tanh(ctx0, ggml_cont(ctx0, m)) : ggml_scale_bias(ctx0, m, 1.0f, 1.0f);
            ggml_build_forward_expand(gf, m);
            return m;
        };
        mod_target[i] = part(0);
        mod_prefix[i] = part(1);
    }
    auto modulate = [&](ggml_tensor * x, int i) {
        ggml_tensor * res = nullptr;
        for (const auto & r : ranges) {
            ggml_tensor * part = ggml_mul(ctx0, rows(x, r.base + r.n_pre, r.base + r.n_run), mod_target[i]);
            if (r.n_pre > 0) {
                part = ggml_concat(ctx0, ggml_mul(ctx0, rows(x, r.base, r.base + r.n_pre), mod_prefix[i]), part, 1);
            }
            res = res ? ggml_concat(ctx0, res, part, 1) : part;
        }
        return res;
    };

    ggml_tensor * text = nullptr;
    if (!reuse) {
        // the weight of the text norm is stored around zero
        text = ggml_rms_norm(ctx0, input(GGML_TYPE_F32, "inp_text", model.hparams.projection_dim, n_text), eps);
        text = ggml_mul(ctx0, text, ggml_scale_bias(ctx0, ggml_cast(ctx0, weight("dit.txt_in.text_norm.weight"), GGML_TYPE_F32), 1.0f, 1.0f));
        text = linear("txt_in.out_layer", ggml_gelu(ctx0, linear("txt_in.in_layer", text)));
    }

    int n_latent = 0;
    for (size_t p = 0; p < passes.size(); p++) {
        for (const auto & s : passes[p].layout->segments) {
            if (s.start >= ranges[p].first) {
                ranges[p].segments.push_back(s);
                n_latent += s.image >= 0 ? s.end - s.start : 0;
            }
        }
    }
    ggml_tensor * image = linear("img_in", input(GGML_TYPE_F32, "inp_latent", weight("dit.img_in.weight")->ne[0], n_latent));

    ggml_tensor * x = nullptr;
    int i_latent = 0, i_text = 0;
    for (size_t p = 0; p < passes.size(); p++) {
        for (const auto & s : ranges[p].segments) {
            const int n = s.end - s.start;
            ggml_tensor * part;
            if (s.image >= 0) {
                part = rows(image, i_latent, i_latent + n);
                i_latent += n;
                ranges[p].masks.push_back(nullptr);
            } else {
                part = rows(text, i_text + s.text_start, i_text + s.text_start + n);
                ranges[p].masks.push_back(input(GGML_TYPE_F16, ("inp_mask_" + std::to_string(ranges[p].base + s.start)).c_str(), s.end, n));
            }
            x = x ? ggml_concat(ctx0, x, part, 1) : part;
        }
        i_text += passes[p].n_text;
    }

    static constexpr int rope_dims[3] = { 16, 56, 56 }; // of the time, the row and the column
    GGML_ASSERT(d_head == rope_dims[0] + rope_dims[1] + rope_dims[2]);
    ggml_tensor * pos[3];
    for (int i = 0; i < 3; i++) {
        pos[i] = input(GGML_TYPE_I32, ("inp_pos_" + std::to_string(i)).c_str(), n_run);
    }

    for (int il = 0; il < model.hparams.n_layer; il++) {
        const std::string name = "transformer_blocks." + std::to_string(il);
        ggml_tensor * h = modulate(ggml_norm(ctx0, x, eps), 0);
        {
            auto heads = [&](const char * proj) {
                return ggml_reshape_3d(ctx0, linear(name + proj, h), d_head, n_head, n_run);
            };
            auto normed = [&](const char * proj, const char * norm) {
                return rope(ggml_mul(ctx0, ggml_rms_norm(ctx0, heads(proj), eps), weight("dit." + name + norm)), pos, rope_dims);
            };
            ggml_tensor * q = ggml_permute(ctx0, normed(".attn.to_q", ".attn.norm_q.weight"), 0, 2, 1, 3);
            ggml_tensor * k = ggml_cast(ctx0, normed(".attn.to_k", ".attn.norm_k.weight"), GGML_TYPE_F16); // [head size, heads, tokens]
            ggml_tensor * v = ggml_cast(ctx0, heads(".attn.to_v"), GGML_TYPE_F16);
            h = nullptr;
            for (size_t p = 0; p < passes.size(); p++) {
                const auto & r      = ranges[p];
                const auto * prefix = passes[p].prefix;
                auto tokens = [&](ggml_tensor * t, int from, int to) { // of [head size, heads, tokens]
                    return ggml_view_3d(ctx0, t, d_head, n_head, to - from, t->nb[1], t->nb[2], from * t->nb[2]);
                };
                ggml_tensor * k_p = passes.size() == 1 ? k : tokens(k, r.base, r.base + r.n_run);
                ggml_tensor * v_p = passes.size() == 1 ? v : tokens(v, r.base, r.base + r.n_run);
                if (reuse) {
                    k_p = ggml_concat(ctx0, prefix->k[il], k_p, 2);
                    v_p = ggml_concat(ctx0, prefix->v[il], v_p, 2);
                } else if (prefix) {
                    ggml_build_forward_expand(gf, ggml_cpy(ctx0, tokens(k_p, 0, r.n_pre), prefix->k[il]));
                    ggml_build_forward_expand(gf, ggml_cpy(ctx0, tokens(v_p, 0, r.n_pre), prefix->v[il]));
                }
                k_p = ggml_permute(ctx0, k_p, 0, 2, 1, 3);
                v_p = ggml_permute(ctx0, v_p, 0, 2, 1, 3);
                auto range = [&](ggml_tensor * t, int from, int to) {
                    return ggml_view_3d(ctx0, t, d_head, to - from, n_head, t->nb[1], t->nb[2], from * t->nb[1]);
                };
                for (size_t i = 0; i < r.segments.size(); i++) {
                    const auto & s = r.segments[i];
                    const int    q0 = r.base + s.start - r.first;
                    auto attend = [&](int64_t from, int64_t to) {
                        ggml_tensor * out = ggml_flash_attn_ext(ctx0, range(q, q0 + from, q0 + to), range(k_p, 0, s.end), range(v_p, 0, s.end),
                                r.masks[i], 1.0f / std::sqrt((float) d_head), 0.0f, 0.0f);
                        ggml_prec_set_acc(out, GGML_PREC_F32);
                        return ggml_reshape_2d(ctx0, out, n_embd, to - from);
                    };
                    // a text is short and has a mask with a row for each of its tokens
                    ggml_tensor * out = s.image >= 0 ? in_chunks(s.end - s.start, attend) : attend(0, s.end - s.start);
                    h = h ? ggml_concat(ctx0, h, out, 1) : out;
                }
            }
            h = linear(name + ".attn.to_out.0", h);
            ggml_prec_set_acc(h, GGML_PREC_F32);
        }
        x = ggml_add(ctx0, x, modulate(h, 1));
        h = modulate(ggml_norm(ctx0, x, eps), 2);
        h = in_chunks(n_run, [&](int64_t from, int64_t to) {
            return linear(name + ".img_mlp.out", ggml_swiglu(ctx0, linear(name + ".img_mlp.gate_up", to - from == n_run ? h : rows(h, from, to))));
        });
        x = ggml_add(ctx0, x, modulate(h, 3));
    }

    ggml_tensor * made = nullptr; // the noisy picture of each pass
    for (const auto & r : ranges) {
        ggml_tensor * part = rows(x, r.base + r.n_pre, r.base + r.n_run);
        made = made ? ggml_concat(ctx0, made, part, 1) : part;
    }
    x = ggml_norm(ctx0, made, eps);
    x = ggml_mul(ctx0, x, ggml_scale_bias(ctx0, linear("norm_out.linear", rows(time, 0, 1)), 1.0f, 1.0f));
    return finish(linear("proj_out", x));
}
