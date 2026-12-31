#include "../mtmd-gen-image.h"
#include "../mtmd-parts.h"
#include "../upscale-frames-fork.h"

#include <cmath>

// SeedVR2 (3B) draws a picture or a clip, enlarged before in a plain way, anew in one step: attention within windows of the clip, each second time moved by half of one, in which every
// window also reads the same few rows of text. Its text never changes and stands in its file. Ported from stable-diffusion.cpp.

static constexpr float SEEDVR2_EPS = 1e-5f;

// without lanes of its own rows: a run of frames for each GPU
ggml_cgraph * mtmd_graph_seedvr2::build(int64_t n_cells, const restore_windows plans[2], int n_runs) {
    ggml_tensor * outs[2] = {};
    make_room(n_runs);
    lane_rows = 1;
    for (int i_run = 0; i_run < n_runs; i_run++) { on_lane(i_run, [&](int, int) {
        const std::string of = i_run == 0 ? "" : "_1";
        auto in     = [&](ggml_type type, const std::string & name, int64_t a, int64_t b = 1) { return input(type, (name + of).c_str(), a, b); };
        auto dit    = [&](const std::string & name) { return weight("dit." + name); };
        auto linear = [&](const std::string & name, ggml_tensor * x) {
            ggml_tensor * y = product(dit(name + ".weight"), x);
            return has("dit." + name + ".bias") ? ggml_add(ctx0, y, dit(name + ".bias")) : y;
        };

        ggml_tensor * vid = linear("vid_in.proj", in(GGML_TYPE_F32, "inp_latent", n_values, n_cells)), * txt = linear("txt_in", dit("positive_conditioning"));
        const int64_t n_embd = vid->ne[0], n_head = n_embd / d_head, n_text = txt->ne[1];

        ggml_tensor * emb = linear("emb_in.proj_in", in(GGML_TYPE_F32, "inp_time", 256));
        emb = linear("emb_in.proj_out", ggml_silu(ctx0, linear("emb_in.proj_hid", ggml_silu(ctx0, emb))));
        emb = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, emb, 6, n_embd))); // shift, scale and gate of the attention, then of the layers behind it
        auto change = [&](const std::string & name, int i) { return ggml_add(ctx0, ggml_view_1d(ctx0, emb, n_embd, i * emb->nb[1]), dit(name)); };
        auto modulate = [&](ggml_tensor * x, const std::string & name, int first) {
            return ggml_add(ctx0, ggml_mul(ctx0, x, change(name + "_scale", first + 1)), change(name + "_shift", first));
        };

        ggml_tensor * order[2], * back[2], * pos[2][3], * text_pos[3];
        text_pos[0] = text_pos[1] = text_pos[2] = in(GGML_TYPE_I32, "inp_text_pos", n_text);
        for (int s = 0; s < 2; s++) {
            order[s] = in(GGML_TYPE_I32, "inp_order_" + std::to_string(s), n_cells);
            back[s]  = in(GGML_TYPE_I32, "inp_back_" + std::to_string(s), n_cells);
            for (int a = 0; a < 3; a++) { pos[s][a] = in(GGML_TYPE_I32, "inp_pos_" + std::to_string(s) + std::to_string(a), n_cells); }
        }
        static constexpr int turned[3] = { 42, 42, 42 }; // of the values of a head, the last two stay

        int n_layer = 0;
        while (has("dit.blocks." + std::to_string(n_layer) + ".attn.proj_qkv." + (has("dit.blocks." + std::to_string(n_layer) + ".attn.proj_qkv.all.weight") ? "all" : "vid") + ".weight")) { n_layer++; }
        for (int il = 0; il < layers_of(n_layer); il++) {
            const std::string name = "blocks." + std::to_string(il) + ".";
            const bool shared = has("dit." + name + "attn.proj_qkv.all.weight"), last = il == n_layer - 1;
            const std::string kind[2] = { shared ? "all" : "vid", shared ? "all" : "txt" };
            const auto & plan = plans[il % 2];

            ggml_tensor * q[2], * k[2], * v[2]; // of the picture in the order of its windows, of the text
            for (int i = 0; i < 2; i++) {
                ggml_tensor * x = ggml_rms_norm(ctx0, i == 0 ? vid : txt, SEEDVR2_EPS);
                x = i == 1 && last ? x : modulate(x, name + "ada." + kind[i] + ".attn", 0);
                x = linear(name + "attn.proj_qkv." + kind[i], x);
                x = i == 0 ? ggml_get_rows(ctx0, x, order[il % 2]) : x;
                auto heads = [&](int64_t part) { return ggml_view_3d(ctx0, x, d_head, n_head, x->ne[1], d_head * x->nb[0], x->nb[1], part * n_embd * x->nb[0]); };
                auto turn  = [&](int64_t part, const char * norm) {
                    ggml_tensor * y = ggml_mul(ctx0, ggml_rms_norm(ctx0, heads(part), SEEDVR2_EPS), dit(name + norm + kind[i] + ".weight"));
                    return ggml_reshape_2d(ctx0, rope(y, i == 0 ? pos[il % 2] : text_pos, turned), n_embd, x->ne[1]);
                };
                q[i] = turn(0, "attn.norm_q.");
                k[i] = ggml_cast(ctx0, turn(1, "attn.norm_k."), GGML_TYPE_F16);
                v[i] = ggml_cast(ctx0, ggml_cont_2d(ctx0, heads(2), n_embd, x->ne[1]), GGML_TYPE_F16);
            }

            ggml_tensor * seen = nullptr, * read = nullptr; // what the cells and what the text take from the windows
            int64_t from = 0, n_windows = 0;
            for (const auto & [n_in, n] : plan.groups) { // windows of one size at once
                const int64_t n_q = n_in + (last ? 0 : n_text), n_k = n_in + n_text;
                auto both = [&](ggml_tensor * const x[2], int64_t n_rows) {
                    ggml_tensor * y = ggml_view_3d(ctx0, x[0], n_embd, n_in, n, x[0]->nb[1], x[0]->nb[1] * n_in, from * x[0]->nb[1]);
                    if (n_rows > n_in) { y = ggml_concat(ctx0, y, ggml_repeat_4d(ctx0, x[1], n_embd, n_text, n, 1), 1); }
                    return ggml_permute(ctx0, ggml_reshape_4d(ctx0, y, d_head, n_head, n_rows, n), 0, 2, 1, 3);
                };
                ggml_tensor * out = ggml_flash_attn_ext(ctx0, both(q, n_q), both(k, n_k), both(v, n_k), nullptr, 1.0f / std::sqrt((float) d_head), 0.0f, 0.0f);
                ggml_prec_set_acc(out, GGML_PREC_F32);
                out = ggml_reshape_3d(ctx0, out, n_embd, n_q, n);
                ggml_tensor * cells = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_view_3d(ctx0, out, n_embd, n_in, n, out->nb[1], out->nb[2], 0)), n_embd, n_in * n);
                seen = seen ? ggml_concat(ctx0, seen, cells, 1) : cells;
                if (!last) {
                    ggml_tensor * rows = ggml_view_3d(ctx0, out, n_embd, n_text, n, out->nb[1], out->nb[2], n_in * out->nb[1]);
                    rows = ggml_reshape_2d(ctx0, ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, rows, 1, 2, 0, 3))), n_embd, n_text);
                    read = read ? ggml_add(ctx0, read, rows) : rows;
                }
                from      += n_in * n;
                n_windows += n;
            }

            auto rest = [&](ggml_tensor * x, ggml_tensor * out, const std::string & of) {
                const std::string ada = name + "ada." + of + ".", mlp = name + "mlp." + of + ".";
                x = ggml_add(ctx0, x, ggml_mul(ctx0, linear(name + "attn.proj_out." + of, out), change(ada + "attn_gate", 2)));
                ggml_tensor * y = modulate(ggml_rms_norm(ctx0, x, SEEDVR2_EPS), ada + "mlp", 3);
                y = linear(mlp + "proj_out", ggml_mul(ctx0, ggml_silu(ctx0, linear(mlp + "proj_in_gate", y)), linear(mlp + "proj_in", y)));
                return ggml_add(ctx0, x, ggml_mul(ctx0, y, change(ada + "mlp_gate", 5)));
            };
            vid = rest(vid, ggml_get_rows(ctx0, seen, back[il % 2]), kind[0]);
            if (!last) { txt = rest(txt, ggml_scale(ctx0, read, 1.0f / n_windows), kind[1]); }
        }
        vid = ggml_mul(ctx0, ggml_rms_norm(ctx0, vid, SEEDVR2_EPS), dit("vid_out_norm.weight"));
        outs[i_run] = linear("vid_out.proj", modulate(vid, "vid_out_ada.out", 0));
    }); }
    if (outs[1]) {
        ggml_set_name(outs[1], "out_1");
        ggml_set_output(outs[1]);
        ggml_build_forward_expand(gf, outs[1]);
    }
    return finish(outs[0]);
}

//
// VAE: that of FLUX.1 with convolutions over time, x: [width, height, channels, frames]
//

// a kernel over time reads two frames before its own; before the first frame that one stands again
ggml_tensor * mtmd_graph_seedvr2_vae::conv(ggml_tensor * x, const std::string & name, int stride, int pad) const {
    if (has(name + ".weight")) {
        return mtmd_graph_flux_vae::conv(x, name, stride, pad);
    }
    static constexpr int n_kernel = 3;
    const int64_t n_past = stride == 1 ? n_kernel - 1 : 1; // what halves the picture halves the frames too
    ggml_tensor * past = history ? kept(name, x, n_past) : nullptr;
    GGML_ASSERT(begins ? x->ne[3] == 1 : past != nullptr);
    auto kernel = [&](int k) { return weight(name + ".weight." + std::to_string(k)); };
    auto keep = [&](ggml_tensor * frames, int64_t at) {
        if (history->in_ram) { frames = ggml_cast(ctx0, frames, GGML_TYPE_F16); }
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, frames, frames_of(past, at, frames->ne[3])));
    };
    ggml_tensor * inp = ggml_scale(ctx0, x, 1.0f / conv_range), * out = nullptr;
    if (begins) {
        for (int64_t i = 0; past && i < n_past; i++) { keep(inp, i); }
        ggml_tensor * sum = ggml_cast(ctx0, kernel(0), GGML_TYPE_F32); // three times the same frame: one kernel does
        for (int k = 1; k < n_kernel; k++) { sum = ggml_add(ctx0, sum, ggml_cast(ctx0, kernel(k), GGML_TYPE_F32)); }
        out = ggml_conv_2d_direct(ctx0, ggml_cast(ctx0, sum, GGML_TYPE_F16), inp, stride, stride, pad, pad, 1, 1);
    } else {
        inp = ggml_concat(ctx0, ggml_cast(ctx0, past, GGML_TYPE_F32), inp, 3);
        keep(frames_of(inp, inp->ne[3] - n_past, n_past), 0);
        const int64_t n_out = (inp->ne[3] - n_kernel) / stride + 1;
        for (int k = 0; k < n_kernel; k++) {
            ggml_tensor * part = ggml_conv_2d_direct(ctx0, kernel(k), frames_of(inp, k, n_out, stride), stride, stride, pad, pad, 1, 1);
            out = out ? ggml_add(ctx0, out, part) : part;
        }
    }
    ggml_tensor * b = weight(name + ".bias");
    return ggml_add(ctx0, ggml_scale(ctx0, out, conv_range), ggml_reshape_3d(ctx0, b, 1, 1, b->ne[0]));
}

// one clip, or two that know nothing of each other, each on a GPU of its own
ggml_cgraph * mtmd_graph_seedvr2_vae::each_clip(const std::function<ggml_tensor *(const std::string & of)> & build) {
    if (n_clips == 1) {
        GGML_ASSERT(lanes.empty());
        return finish(build(""));
    }
    ggml_tensor * outs[2] = {};
    make_room(n_clips);
    lane_rows = 1;
    for (int i = 0; i < n_clips; i++) { on_lane(i, [&](int, int) {
        outs[i] = build(i == 0 ? "" : "_1");
        ggml_build_forward_expand(gf, outs[i]);
    }); }
    ggml_set_name(outs[1], "out_1");
    ggml_set_output(outs[1]);
    return finish(outs[0]);
}

ggml_cgraph * mtmd_graph_seedvr2_vae::build_encode(int width, int height, int n_frames, bool first, int) {
    begins = first;
    return each_clip([&](const std::string & of) {
        const int n_down = n_levels("vae.encoder.down") - 1;
        ggml_tensor * x = conv(input(GGML_TYPE_F32, ("inp_pixels" + of).c_str(), width, height, 3, n_frames), "vae.encoder.conv_in");
        for (int i = 0; i <= n_down; i++) {
            const std::string name = "vae.encoder.down." + std::to_string(i);
            x = resnet(resnet(x, name + ".block.0"), name + ".block.1");
            if (i < n_down) {
                x = conv(ggml_pad(ctx0, x, 1, 1, 0, 0), name + ".downsample.conv", 2, 0);
            }
        }
        x = conv(ggml_silu(ctx0, norm(middle(x, "vae.encoder.mid"), "vae.encoder.norm_out")), "vae.encoder.conv_out");
        const int64_t w = x->ne[0], h = x->ne[1], t = x->ne[3], c = n_channels(); // the first half is the mean of the latent, the second half its variance
        x = ggml_view_4d(ctx0, x, w, h, c, t, x->nb[1], x->nb[2], x->nb[3], 0);
        x = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 2, 0, 3)), c, w * h, t);
        return ggml_div(ctx0, ggml_sub(ctx0, x, weight("vae.latent_mean")), weight("vae.latent_std"));
    });
}

ggml_cgraph * mtmd_graph_seedvr2_vae::build_decode(int width, int height, int n_frames, bool first, int) {
    begins = first;
    return each_clip([&](const std::string & of) {
        const int w = width / n_downscale(), h = height / n_downscale(), c = n_channels(), n_up = n_levels("vae.decoder.up") - 1;
        ggml_tensor * x = input(GGML_TYPE_F32, ("inp_latent" + of).c_str(), c, w * h, n_frames);
        x = ggml_add(ctx0, ggml_mul(ctx0, x, weight("vae.latent_std")), weight("vae.latent_mean"));
        x = ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 0, 2, 3)), w, h, c, n_frames);
        x = middle(conv(x, "vae.decoder.conv_in"), "vae.decoder.mid");
        for (int i = n_up; i >= 0; i--) {
            const std::string name = "vae.decoder.up." + std::to_string(i);
            for (int k = 0; k < 3; k++) {
                x = resnet(x, name + ".block." + std::to_string(k));
            }
            if (i == 0) { break; }
            // the values of 2 x 2 pixels, and of 2 frames in each of them, stand behind each other: channels, frames, columns, rows. The first frame of a clip makes one
            const int64_t cw = x->ne[0], ch = x->ne[1], n_in = x->ne[2], t = x->ne[3];
            x = conv(x, name + ".upsample.spread", 1, 0);
            const int64_t factor = x->ne[2] / (4 * n_in), n_made = begins ? 1 : factor;
            x = ggml_reshape_4d(ctx0, x, cw * ch, n_in * factor, 4, t);
            x = ggml_view_4d(ctx0, x, cw * ch, n_in * n_made, 4, t, x->nb[1], x->nb[2], x->nb[3], 0);
            x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3)); // [cells, 4, channels * frames, groups]
            x = ggml_reshape_4d(ctx0, x, cw * ch * 4, n_in, n_made, t);
            if (n_made > 1) { x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3)); }
            x = spread(ggml_reshape_4d(ctx0, x, cw * ch * 4, n_made, n_in, t), cw, ch, 2, false);
            x = conv(x, name + ".upsample.conv");
        }
        return conv(ggml_silu(ctx0, norm(x, "vae.decoder.norm_out")), "vae.decoder.conv_out");
    });
}
