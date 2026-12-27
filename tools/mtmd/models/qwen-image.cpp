#include "../mtmd-gen-image.h"

#include <cmath>

// Qwen-Image-2.1: the image model is one transformer over the prompt, the input pictures and the picture to make;
// the pictures go through the image half of a video VAE of the Wan 2.2 family. Ported from stable-diffusion.cpp.

static constexpr int QWEN_IMAGE_MAX_NODES = 8192;

// frames that a level of the VAE joins or splits: a single picture is the last frame of its group, the others are empty
static constexpr int QWEN_IMAGE_DOWN_T[5] = { 1, 2, 2, 2, 1 };
static constexpr int QWEN_IMAGE_UP_T[5]   = { 2, 2, 2, 1, 1 };

mtmd_graph_qwen_image::mtmd_graph_qwen_image(const mtmd_model & model, const mtmd_gen_image_weights & weights) : model(model), weights(weights) {
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * QWEN_IMAGE_MAX_NODES + ggml_graph_overhead_custom(QWEN_IMAGE_MAX_NODES, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx0_ptr.reset(ggml_init(params));
    ctx0 = ctx0_ptr.get();
    gf   = ggml_new_graph_custom(ctx0, QWEN_IMAGE_MAX_NODES, false);
}

ggml_tensor * mtmd_graph_qwen_image::weight(const std::string & name) const {
    return weights.at("v.gen." + name);
}

ggml_tensor * mtmd_graph_qwen_image::input(ggml_type type, const char * name, int64_t ne0, int64_t ne1, int64_t ne2) const {
    ggml_tensor * t = ggml_new_tensor_3d(ctx0, type, ne0, ne1, ne2);
    ggml_set_name(t, name);
    ggml_set_input(t);
    return t;
}

ggml_cgraph * mtmd_graph_qwen_image::finish(ggml_tensor * out) const {
    ggml_set_name(out, "out");
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    return gf;
}

//
// VAE, x: [width, height, channels]
//

ggml_tensor * mtmd_graph_qwen_image::conv(ggml_tensor * x, const std::string & name, int stride, int pad) const {
    // the convolutions read their input in F16, whose range the large activations of this model exceed
    static constexpr float range = 128.0f;
    ggml_tensor * b = weight(name + ".bias");
    x = ggml_conv_2d_direct(ctx0, weight(name + ".weight"), ggml_scale(ctx0, x, 1.0f / range), stride, stride, pad, pad, 1, 1);
    return ggml_add(ctx0, ggml_scale(ctx0, x, range), ggml_reshape_3d(ctx0, b, 1, 1, b->ne[0]));
}

// RMS norm over the channels of each pixel
ggml_tensor * mtmd_graph_qwen_image::norm(ggml_tensor * x, const std::string & name) const {
    x = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 2, 0, 3)); // [channels, width, height]
    x = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, 1e-12f), weight(name + ".gamma"));
    return ggml_cont(ctx0, ggml_permute(ctx0, x, 2, 0, 1, 3));
}

ggml_tensor * mtmd_graph_qwen_image::resnet(ggml_tensor * x, const std::string & name) const {
    ggml_tensor * h = conv(ggml_silu(ctx0, norm(x, name + ".norm1")), name + ".conv1");
    h = conv(ggml_silu(ctx0, norm(h, name + ".norm2")), name + ".conv2");
    if (h->ne[2] != x->ne[2]) {
        x = conv(x, name + ".conv_shortcut", 1, 0);
    }
    return ggml_add(ctx0, h, x);
}

ggml_tensor * mtmd_graph_qwen_image::middle(ggml_tensor * x, const std::string & name) const {
    x = resnet(x, name + ".resnets.0");
    {
        // one attention head over all pixels
        const int64_t w = x->ne[0], h = x->ne[1], c = x->ne[2];
        ggml_tensor * qkv = conv(norm(x, name + ".attentions.0.norm"), name + ".attentions.0.to_qkv", 1, 0);
        auto part = [&](int i) {
            return ggml_view_2d(ctx0, qkv, w * h, c, w * h * sizeof(float), i * qkv->nb[2] * c); // [pixels, channels]
        };
        ggml_tensor * q  = ggml_cont(ctx0, ggml_transpose(ctx0, part(0)));
        ggml_tensor * k  = ggml_cont(ctx0, ggml_transpose(ctx0, part(1)));
        ggml_tensor * kq = ggml_soft_max_ext(ctx0, ggml_mul_mat(ctx0, k, q), nullptr, 1.0f / std::sqrt((float) c), 0.0f);
        ggml_tensor * a  = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_mul_mat(ctx0, part(2), kq))); // [pixels, channels]
        x = ggml_add(ctx0, conv(ggml_reshape_3d(ctx0, a, w, h, c), name + ".attentions.0.proj", 1, 0), x);
    }
    return resnet(x, name + ".resnets.1");
}

// shortcut of a level that shrinks the picture: the pixels of a square and the frames of a group become channels, whose neighbours are averaged
ggml_tensor * mtmd_graph_qwen_image::avg_down(ggml_tensor * x, int64_t n_out, int factor_t, int factor_s) const {
    const int64_t s = factor_s, w = x->ne[0] / s, h = x->ne[1] / s, c = x->ne[2];
    x = ggml_reshape_4d(ctx0, x, s, w, s, h * c);
    x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3)); // [s, s, w, h * c]
    x = ggml_reshape_4d(ctx0, x, s * s, w * h, 1, c);
    x = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, x)), w * h, s * s, c);
    if (factor_t > 1) {
        x = ggml_pad_ext(ctx0, x, 0, 0, s * s * (factor_t - 1), 0, 0, 0, 0, 0);
    }
    x = ggml_reshape_3d(ctx0, x, w * h, s * s * factor_t * c / n_out, n_out);
    x = ggml_mean(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, x)));
    return ggml_reshape_3d(ctx0, x, w, h, n_out);
}

// shortcut of a level that doubles the picture: the channels are repeated and spread over the pixels of a square and the frames of a group
ggml_tensor * mtmd_graph_qwen_image::dup_up(ggml_tensor * x, int64_t n_out, int factor_t) const {
    const int64_t w = x->ne[0], h = x->ne[1], c = x->ne[2];
    x = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, x, w * h, 1, c), w * h, n_out * factor_t * 4 / c, c, 1);
    x = ggml_reshape_3d(ctx0, x, w * h * 4, factor_t, n_out);
    x = ggml_view_2d(ctx0, x, w * h * 4, n_out, x->nb[2], (factor_t - 1) * x->nb[1]); // the picture is the last frame
    x = ggml_reshape_4d(ctx0, ggml_cont(ctx0, x), w * h, 2, 2, n_out);
    x = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 0, 2, 3)); // [2, w * h, 2, n_out]
    x = ggml_reshape_4d(ctx0, x, 2 * w, h, 2, n_out);
    x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3)); // [2 * w, 2, h, n_out]
    return ggml_reshape_3d(ctx0, x, 2 * w, 2 * h, n_out);
}

ggml_cgraph * mtmd_graph_qwen_image::build_encode(int width, int height) {
    ggml_tensor * x = conv(input(GGML_TYPE_F32, "inp_pixels", width, height, 4), "vae.encoder.conv_in");
    for (int i = 0; i < 5; i++) {
        const std::string name = "vae.encoder.down_blocks." + std::to_string(i);
        ggml_tensor * h = resnet(resnet(x, name + ".resnets.0"), name + ".resnets.1");
        if (i < 4) {
            h = conv(ggml_pad(ctx0, h, 1, 1, 0, 0), name + ".downsampler.resample.1", 2, 0);
        }
        x = ggml_add(ctx0, h, i < 4 ? avg_down(x, h->ne[2], QWEN_IMAGE_DOWN_T[i], 2) : x);
    }
    x = middle(x, "vae.encoder.mid_block");
    x = conv(ggml_silu(ctx0, norm(x, "vae.encoder.norm_out")), "vae.encoder.conv_out");
    x = conv(x, "vae.quant_conv", 1, 0);

    // the first half of the channels is the mean of the latent, the second half its variance
    const int64_t n = x->ne[0] * x->ne[1];
    x = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_view_2d(ctx0, x, n, n_channels, x->nb[2], 0)));
    return finish(ggml_div(ctx0, ggml_sub(ctx0, x, weight("vae.latent_mean")), weight("vae.latent_std")));
}

ggml_cgraph * mtmd_graph_qwen_image::build_decode(int width, int height) {
    const int w = width / n_downscale, h = height / n_downscale;
    ggml_tensor * x = input(GGML_TYPE_F32, "inp_latent", n_channels, w * h);
    x = ggml_add(ctx0, ggml_mul(ctx0, x, weight("vae.latent_std")), weight("vae.latent_mean"));
    x = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, x)), w, h, n_channels);

    x = conv(conv(x, "vae.post_quant_conv", 1, 0), "vae.decoder.conv_in");
    x = middle(x, "vae.decoder.mid_block");
    for (int i = 0; i < 5; i++) {
        const std::string name = "vae.decoder.up_blocks." + std::to_string(i);
        ggml_tensor * y = x;
        for (int j = 0; j < 3; j++) {
            y = resnet(y, name + ".resnets." + std::to_string(j));
        }
        if (i < 4) {
            y = conv(ggml_upscale(ctx0, y, 2, GGML_SCALE_MODE_NEAREST), name + ".upsampler.resample.1");
            y = ggml_add(ctx0, y, dup_up(x, y->ne[2], QWEN_IMAGE_UP_T[i]));
        }
        x = y;
    }
    return finish(conv(ggml_silu(ctx0, norm(x, "vae.decoder.norm_out")), "vae.decoder.conv_out"));
}

//
// image model
//

ggml_cgraph * mtmd_graph_qwen_image::build_velocity(const mtmd_gen_image_layout & layout, int n_text, const mtmd_gen_image_prefix * prefix) {
    const int64_t n_embd = model.hparams.n_embd;
    const int64_t n_head = model.hparams.n_head;
    const int64_t d_head = n_embd / n_head;
    const float   eps    = model.hparams.eps;
    const int     n_all  = layout.n_tokens();
    const bool    reuse  = prefix && prefix->filled;
    const int     first  = reuse ? layout.n_prefix : 0; // first token this pass runs
    const int     n_run  = n_all - first;
    const int     n_pre  = layout.n_prefix - first;     // tokens of this pass before the picture to make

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
        ggml_tensor * target = ggml_mul(ctx0, rows(x, n_pre, n_run), mod_target[i]);
        return n_pre == 0 ? target : ggml_concat(ctx0, ggml_mul(ctx0, rows(x, 0, n_pre), mod_prefix[i]), target, 1);
    };

    ggml_tensor * text = nullptr;
    if (!reuse) {
        // the weight of the text norm is stored around zero
        text = ggml_rms_norm(ctx0, input(GGML_TYPE_F32, "inp_text", model.hparams.projection_dim, n_text), eps);
        text = ggml_mul(ctx0, text, ggml_scale_bias(ctx0, ggml_cast(ctx0, weight("dit.txt_in.text_norm.weight"), GGML_TYPE_F32), 1.0f, 1.0f));
        text = linear("txt_in.out_layer", ggml_gelu(ctx0, linear("txt_in.in_layer", text)));
    }

    // the runs of tokens of this pass
    std::vector<mtmd_gen_image_segment> segments;
    int n_latent = 0;
    for (const auto & s : layout.segments) {
        if (s.start >= first) {
            segments.push_back(s);
            n_latent += s.image >= 0 ? s.end - s.start : 0;
        }
    }
    ggml_tensor * image = linear("img_in", input(GGML_TYPE_F32, "inp_latent", n_channels, n_latent));

    ggml_tensor * x = nullptr;
    std::vector<ggml_tensor *> masks;
    int i_latent = 0;
    for (const auto & s : segments) {
        const int n = s.end - s.start;
        ggml_tensor * part;
        if (s.image >= 0) {
            part = rows(image, i_latent, i_latent + n);
            i_latent += n;
            masks.push_back(nullptr);
        } else {
            part = rows(text, s.text_start, s.text_start + n);
            masks.push_back(input(GGML_TYPE_F16, ("inp_mask_" + std::to_string(s.start)).c_str(), s.end, n));
        }
        x = x ? ggml_concat(ctx0, x, part, 1) : part;
    }

    // each head turns 16 values by the time position, 56 by the row and 56 by the column
    static constexpr int rope_dims[3] = { 16, 56, 56 };
    GGML_ASSERT(d_head == rope_dims[0] + rope_dims[1] + rope_dims[2]);
    ggml_tensor * pos[3];
    for (int i = 0; i < 3; i++) {
        pos[i] = input(GGML_TYPE_I32, ("inp_pos_" + std::to_string(i)).c_str(), n_run);
    }
    auto rope = [&](ggml_tensor * cur) {
        ggml_tensor * res = nullptr;
        size_t offset = 0;
        for (int i = 0; i < 3; i++) {
            ggml_tensor * part = ggml_view_3d(ctx0, cur, rope_dims[i], n_head, n_run, cur->nb[1], cur->nb[2], offset);
            part = ggml_rope_ext(ctx0, part, pos[i], nullptr, rope_dims[i], GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            res  = res ? ggml_concat(ctx0, res, part, 0) : part;
            offset += rope_dims[i] * sizeof(float);
        }
        return res;
    };

    for (int il = 0; il < model.hparams.n_layer; il++) {
        const std::string name = "transformer_blocks." + std::to_string(il);
        ggml_tensor * h = modulate(ggml_norm(ctx0, x, eps), 0);
        {
            auto heads = [&](const char * proj) {
                return ggml_reshape_3d(ctx0, linear(name + proj, h), d_head, n_head, n_run);
            };
            auto normed = [&](const char * proj, const char * norm) {
                return rope(ggml_mul(ctx0, ggml_rms_norm(ctx0, heads(proj), eps), weight("dit." + name + norm)));
            };
            ggml_tensor * q = ggml_permute(ctx0, normed(".attn.to_q", ".attn.norm_q.weight"), 0, 2, 1, 3);
            ggml_tensor * k = ggml_cast(ctx0, normed(".attn.to_k", ".attn.norm_k.weight"), GGML_TYPE_F16); // [head size, heads, tokens]
            ggml_tensor * v = ggml_cast(ctx0, heads(".attn.to_v"), GGML_TYPE_F16);
            if (reuse) {
                k = ggml_concat(ctx0, prefix->k[il], k, 2);
                v = ggml_concat(ctx0, prefix->v[il], v, 2);
            } else if (prefix) {
                auto keep = [&](ggml_tensor * cur, ggml_tensor * dst) {
                    ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_view_3d(ctx0, cur, d_head, n_head, n_pre, cur->nb[1], cur->nb[2], 0), dst));
                };
                keep(k, prefix->k[il]);
                keep(v, prefix->v[il]);
            }
            k = ggml_permute(ctx0, k, 0, 2, 1, 3);
            v = ggml_permute(ctx0, v, 0, 2, 1, 3);
            auto range = [&](ggml_tensor * t, int from, int to) {
                return ggml_view_3d(ctx0, t, d_head, to - from, n_head, t->nb[1], t->nb[2], from * t->nb[1]);
            };
            h = nullptr;
            for (size_t i = 0; i < segments.size(); i++) {
                const auto & s = segments[i];
                ggml_tensor * out = ggml_flash_attn_ext(ctx0, range(q, s.start - first, s.end - first), range(k, 0, s.end), range(v, 0, s.end),
                        masks[i], 1.0f / std::sqrt((float) d_head), 0.0f, 0.0f);
                ggml_prec_set_acc(out, GGML_PREC_F32);
                out = ggml_reshape_2d(ctx0, out, n_embd, s.end - s.start);
                h   = h ? ggml_concat(ctx0, h, out, 1) : out;
            }
            h = linear(name + ".attn.to_out.0", h);
            ggml_prec_set_acc(h, GGML_PREC_F32);
        }
        x = ggml_add(ctx0, x, modulate(h, 1));
        h = modulate(ggml_norm(ctx0, x, eps), 2);
        h = linear(name + ".img_mlp.out", ggml_swiglu(ctx0, linear(name + ".img_mlp.gate_up", h)));
        x = ggml_add(ctx0, x, modulate(h, 3));
    }

    x = ggml_norm(ctx0, rows(x, n_pre, n_run), eps);
    x = ggml_mul(ctx0, x, ggml_scale_bias(ctx0, linear("norm_out.linear", rows(time, 0, 1)), 1.0f, 1.0f));
    return finish(linear("proj_out", x));
}
