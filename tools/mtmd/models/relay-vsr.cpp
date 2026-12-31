#include "../mtmd-gen-image.h"

#include <cmath>

// RelayVSR makes a picture or the frames of a clip 2 or 4 times larger: the transformer of Wan in one step, which also reads the small picture, then a
// decoder of its own that adds what is missing to the enlarged frames. Both attend within a window (upscale-window-fork.h).
// Ported from stable-diffusion.cpp.

static ggml_tensor * rows_of_cells(ggml_context * ctx, ggml_tensor * x) { // [width, height, values] -> [values, cells]
    return ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, x, x->ne[0] * x->ne[1], x->ne[2])));
}

ggml_tensor * mtmd_graph_relay_vsr::linear(const std::string & name, ggml_tensor * x) const {
    ggml_tensor * y = product(weight(name + ".weight"), x);
    return has(name + ".bias") ? ggml_add(ctx0, y, weight(name + ".bias")) : y;
}

ggml_tensor * mtmd_graph_relay_vsr::rms(const std::string & name, ggml_tensor * x, float eps) const {
    return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), weight(name + ".weight"));
}

ggml_tensor * mtmd_graph_relay_vsr::kept(const std::string & name, int64_t n_values, int64_t n_cells) const {
    ggml_tensor *& t = history->frames[{ lane_now, name }];
    if (!t) {
        t = ggml_new_tensor_2d(history->ctx.at(lane_now), GGML_TYPE_F16, n_values, n_cells);
    }
    return t;
}

void mtmd_graph_relay_vsr::set_inputs(const std::vector<upscale_plane> & planes) {
    const int n = w * h;
    tiles = &windows->of(w, h, planes);
    for (int i = 0; i < 3; i++) {
        q_pos[i] = in(GGML_TYPE_I32, "inp_q_pos_" + std::to_string(i), n);
        k_pos[i] = in(GGML_TYPE_I32, "inp_k_pos_" + std::to_string(i), n * planes.size());
    }
    int64_t n_reads = 0, n_mask = 0;
    for (const auto & t : tiles->tiles) { n_reads += t.reads.size(); }
    for (const auto & m : tiles->masks) { n_mask += m.size(); }
    inp_cells = in(GGML_TYPE_I32, "inp_cells", n);
    inp_order = tiles->tiles.size() > 1 ? in(GGML_TYPE_I32, "inp_order", n) : nullptr;
    inp_reads = in(GGML_TYPE_I32, "inp_reads", n_reads);
    inp_mask  = n_mask > 0 ? ggml_cast(ctx0, in(GGML_TYPE_F32, "inp_mask", n_mask), GGML_TYPE_F16) : nullptr;
}

// q: [values, cells], k and v: [values, cells of all planes]
ggml_tensor * mtmd_graph_relay_vsr::attend(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, int d_head, const int rope_dims[3]) const {
    const int64_t n_out = q->ne[0];
    q = rope(ggml_reshape_3d(ctx0, q, d_head, q->ne[0] / d_head, q->ne[1]), q_pos, rope_dims);
    k = rope(ggml_reshape_3d(ctx0, k, d_head, k->ne[0] / d_head, k->ne[1]), k_pos, rope_dims);
    q = ggml_reshape_2d(ctx0, q, n_out, q->ne[2]);
    k = ggml_reshape_2d(ctx0, k, d_head * k->ne[1], k->ne[2]);
    // keys and values are read as F16. Converted once and gathered as pairs of them, for ggml gathers I32 as it is and makes F32 of F16: a tile copies a quarter of the bytes
    auto as = [&](ggml_tensor * x, ggml_type type) {
        ggml_tensor * res = ggml_view_2d(ctx0, x, x->ne[0], x->ne[1], x->nb[1], 0);
        res->ne[0] = x->ne[0] * ggml_type_size(x->type) / ggml_type_size(type);
        res->nb[0] = ggml_type_size(type);
        res->type  = type;
        return res;
    };
    k = as(ggml_cast(ctx0, k, GGML_TYPE_F16), GGML_TYPE_I32);
    v = as(ggml_cast(ctx0, v, GGML_TYPE_F16), GGML_TYPE_I32);
    std::vector<int64_t> mask_from;
    int64_t n_mask = 0;
    for (const auto & m : tiles->masks) {
        mask_from.push_back(n_mask);
        n_mask += m.size();
    }
    ggml_tensor * res = nullptr;
    int64_t at_cell = 0, at_read = 0;
    for (const auto & t : tiles->tiles) {
        const int64_t n_q = t.cells.size(), n_k = t.reads.size();
        ggml_tensor * cells = ggml_view_1d(ctx0, inp_cells, n_q, at_cell * sizeof(int32_t));
        ggml_tensor * reads = ggml_view_1d(ctx0, inp_reads, n_k, at_read * sizeof(int32_t));
        auto heads = [&](ggml_tensor * x) {
            return ggml_permute(ctx0, ggml_reshape_3d(ctx0, x, d_head, x->ne[0] / d_head, x->ne[1]), 0, 2, 1, 3);
        };
        ggml_tensor * mask = t.mask < 0 ? nullptr : ggml_view_2d(ctx0, inp_mask, n_k, n_q, n_k * sizeof(ggml_fp16_t), mask_from[t.mask] * sizeof(ggml_fp16_t));
        ggml_tensor * tk = heads(as(ggml_get_rows(ctx0, k, reads), GGML_TYPE_F16)), * tv = heads(as(ggml_get_rows(ctx0, v, reads), GGML_TYPE_F16));
        ggml_tensor * out = ggml_flash_attn_ext(ctx0, heads(ggml_get_rows(ctx0, q, cells)), tk, tv, mask, 1.0f / std::sqrt((float) d_head), 0.0f, 0.0f);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        out = ggml_reshape_2d(ctx0, out, n_out, n_q);
        res = res ? ggml_concat(ctx0, res, out, 1) : out;
        at_cell += n_q;
        at_read += n_k;
    }
    return tiles->tiles.size() == 1 ? res : ggml_get_rows(ctx0, res, inp_order);
}

std::vector<int32_t> mtmd_graph_relay_vsr::places(int w, int h, const std::vector<int> & times, int axis) {
    std::vector<int32_t> res;
    for (int t : times) {
        for (int i = 0; i < w * h; i++) {
            res.push_back(axis == 0 ? t : axis == 1 ? i / w : i % w);
        }
    }
    return res;
}

//
// the network. The keys and values of the last n_past frames lie in a ring: frame i in slot i % n_past, the frame that is computed behind them
//

std::vector<int> mtmd_graph_relay_vsr::times_of(int i_frame) {
    const int origin = std::max(0, i_frame - 7), n = std::min(i_frame, n_past);
    std::vector<int> res(n);
    for (int i = i_frame - n; i < i_frame; i++) {
        res[i % n_past] = i - origin;
    }
    res.push_back(i_frame - origin);
    return res;
}

ggml_cgraph * mtmd_graph_relay_vsr::of_each(int n_runs, const std::function<ggml_tensor * ()> & f) {
    ggml_tensor * outs[2] = {};
    make_room(n_runs);
    lane_rows = 1;
    for (int i = 0; i < n_runs; i++) {
        on_lane(i, [&](int, int) {
            of      = i == 0 ? "" : "_1";
            outs[i] = f();
        });
    }
    if (outs[1]) {
        ggml_set_name(outs[1], "out_1");
        ggml_set_output(outs[1]);
        ggml_build_forward_expand(gf, outs[1]);
    }
    return finish(outs[0]);
}

ggml_cgraph * mtmd_graph_relay_vsr::build_network(int i_frame, bool keeps, int n_runs) { return of_each(n_runs, [&]() { return network(i_frame, keeps); }); }

ggml_cgraph * mtmd_graph_relay_vsr::build_decoder(int slot, int slot_start, int slot_end, bool follows, int n_runs) {
    return of_each(n_runs, [&]() { return decoder(slot, slot_start, slot_end, follows); });
}

ggml_tensor * mtmd_graph_relay_vsr::network(int i_frame, bool keeps) {
    static const int rope_dims[3] = { 44, 42, 42 };
    const int   n = w * h, d_head = 128, planes = std::min(i_frame, n_past) + 1;
    const float eps = 1e-6f;
    const std::string dit = "dit.";
    set_inputs(planes_of_network(planes));

    ggml_tensor * x     = linear(dit + "patch_embedding", in(GGML_TYPE_F32, "inp_latent", weight(dit + "patch_embedding.weight")->ne[0], n));
    ggml_tensor * low_res = in(GGML_TYPE_F32, "inp_small", 2 * w, 2 * h, weight(dit + "lq_proj_in.conv1.weight")->ne[2]);
    low_res = ggml_silu(ctx0, rms(dit + "lq_proj_in.norm1", rows_of_cells(ctx0, conv(low_res, dit + "lq_proj_in.conv1", 1, 0)), eps));
    low_res = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, low_res)), 2 * w, 2 * h, low_res->ne[0]);
    low_res = ggml_silu(ctx0, rms(dit + "lq_proj_in.norm2", rows_of_cells(ctx0, conv(low_res, dit + "lq_proj_in.conv2", 2, 1)), eps));
    x = ggml_add(ctx0, x, linear(dit + "lq_proj_in.linear", low_res));

    const int64_t n_embd = x->ne[0];
    ggml_tensor * time = ggml_timestep_embedding(ctx0, in(GGML_TYPE_F32, "inp_time", 1), (int) weight(dit + "time_embedding.0.weight")->ne[0], 10000);
    time = linear(dit + "time_embedding.2", ggml_silu(ctx0, linear(dit + "time_embedding.0", time)));
    ggml_tensor * mod  = ggml_reshape_2d(ctx0, linear(dit + "time_projection.1", ggml_silu(ctx0, time)), n_embd, 6);
    ggml_tensor * text = linear(dit + "text_embedding.0", weight(dit + "positive_conditioning"));
    text = linear(dit + "text_embedding.2", ggml_gelu(ctx0, text));

    auto part = [&](ggml_tensor * m, int i) { return ggml_view_1d(ctx0, m, n_embd, i * m->nb[1]); };
    auto modulate = [&](ggml_tensor * y, ggml_tensor * m, int i_shift) {
        return ggml_add(ctx0, ggml_mul(ctx0, y, ggml_scale_bias(ctx0, part(m, i_shift + 1), 1.0f, 1.0f)), part(m, i_shift));
    };

    for (int il = 0; il < layers_of(model.hparams.n_layer); il++) {
        const std::string name = dit + "blocks." + std::to_string(il), attn = name + ".self_attn", cross = name + ".cross_attn";
        ggml_tensor * m = ggml_add(ctx0, mod, ggml_reshape_2d(ctx0, weight(name + ".modulation"), n_embd, 6));

        ggml_tensor * y = modulate(ggml_norm(ctx0, x, eps), m, 0);
        ggml_tensor * q = rms(attn + ".norm_q", linear(attn + ".q", y), eps);
        ggml_tensor * k = rms(attn + ".norm_k", linear(attn + ".k", y), eps);
        ggml_tensor * v = linear(attn + ".v", y);
        ggml_tensor * kk = k, * vv = v;
        if (keeps) {
            ggml_tensor * past[2] = { kept(attn + ".k", n_embd, (int64_t) n * n_past), kept(attn + ".v", n_embd, (int64_t) n * n_past) };
            if (planes > 1) {
                auto before = [&](ggml_tensor * t) { return ggml_cast(ctx0, ggml_view_2d(ctx0, t, n_embd, (int64_t) n * (planes - 1), t->nb[1], 0), GGML_TYPE_F32); };
                kk = ggml_concat(ctx0, before(past[0]), k, 1);
                vv = ggml_concat(ctx0, before(past[1]), v, 1);
            }
            y = attend(q, kk, vv, d_head, rope_dims);
            ggml_build_forward_expand(gf, y); // reads the slot before this frame takes it
            for (int i = 0; i < 2; i++) {
                ggml_tensor * t = past[i];
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, i == 0 ? k : v, ggml_view_2d(ctx0, t, n_embd, n, t->nb[1], (size_t) (i_frame % n_past) * n * t->nb[1])));
            }
        } else {
            y = attend(q, kk, vv, d_head, rope_dims);
        }
        x = ggml_add(ctx0, x, ggml_mul(ctx0, linear(attn + ".o", y), part(m, 2)));

        auto heads = [&](ggml_tensor * t) { return ggml_permute(ctx0, ggml_reshape_3d(ctx0, t, d_head, n_embd / d_head, t->ne[1]), 0, 2, 1, 3); };
        y = ggml_add(ctx0, ggml_mul(ctx0, ggml_norm(ctx0, x, eps), weight(name + ".norm3.weight")), weight(name + ".norm3.bias"));
        q = heads(rms(cross + ".norm_q", linear(cross + ".q", y), eps));
        k = ggml_cast(ctx0, heads(rms(cross + ".norm_k", linear(cross + ".k", text), eps)), GGML_TYPE_F16);
        v = ggml_cast(ctx0, heads(linear(cross + ".v", text)), GGML_TYPE_F16);
        y = ggml_flash_attn_ext(ctx0, q, k, v, nullptr, 1.0f / std::sqrt((float) d_head), 0.0f, 0.0f);
        ggml_prec_set_acc(y, GGML_PREC_F32);
        x = ggml_add(ctx0, x, linear(cross + ".o", ggml_reshape_2d(ctx0, y, n_embd, n)));

        y = modulate(ggml_norm(ctx0, x, eps), m, 3);
        y = linear(name + ".ffn.2", ggml_gelu(ctx0, linear(name + ".ffn.0", y)));
        x = ggml_add(ctx0, x, ggml_mul(ctx0, y, part(m, 5)));
    }
    ggml_tensor * m = ggml_add(ctx0, ggml_repeat_4d(ctx0, time, n_embd, 2, 1, 1), ggml_reshape_2d(ctx0, weight(dit + "head.modulation"), n_embd, 2));
    return linear(dit + "head.head", modulate(ggml_norm(ctx0, x, eps), m, 0));
}

//
// the decoder. A keyframe of the latent only leaves its keys and values in slot 0 or 1; a frame reads those of the keyframes on both sides and of the frame before
//

ggml_tensor * mtmd_graph_relay_vsr::decoder(int slot, int slot_start, int slot_end, bool follows) {
    static const int rope_dims[3] = { 16, 24, 24 };
    const int   n = w * h, d_head = 64;
    const float eps = 1e-5f;
    const bool  keyframe = slot >= 0;
    const std::string vae = "vae.decoder.";
    set_inputs(planes_of_decoder(keyframe, follows));

    ggml_tensor * x;
    if (keyframe) {
        ggml_tensor * p = weight(vae + "condition_encoder.projection.weight");
        x = ggml_mul_mat(ctx0, ggml_reshape_2d(ctx0, p, p->ne[2], p->ne[3]), in(GGML_TYPE_F32, "inp_latent", p->ne[2], n));
        x = rms(vae + "condition_encoder.norm", ggml_add(ctx0, x, weight(vae + "condition_encoder.projection.bias")), eps);
    } else {
        x = in(GGML_TYPE_F32, "inp_pixels", w * scale_in, h * scale_in, 3);
        for (int i = 0; i < 3; i++) {
            x = ggml_silu(ctx0, conv(x, vae + "lr_encoder.layers." + std::to_string(2 * i), i < 2 ? 2 : scale_in / 4, 1));
        }
        x = rms(vae + "lr_encoder.norm", rows_of_cells(ctx0, conv(x, vae + "lr_encoder.layers.6", 1, 0)), eps);
    }
    ggml_tensor * kind = weight(vae + (keyframe ? "condition_type_embedding" : "video_type_embedding"));
    x = ggml_add(ctx0, x, ggml_reshape_1d(ctx0, kind, kind->ne[0]));

    for (int il = 0; has(vae + "backbone.blocks." + std::to_string(il) + ".attention.query.weight"); il++) {
        const std::string name = vae + "backbone.blocks." + std::to_string(il), attn = name + ".attention";
        ggml_tensor * y = rms(name + ".attention_norm", x, eps);
        ggml_tensor * q = linear(attn + ".query", y), * kv[2];
        for (int i = 0; i < 2; i++) {
            const std::string what = i == 0 ? "key" : "value";
            ggml_tensor * t = linear(attn + (keyframe ? ".condition_" : ".") + what, y);
            const int64_t n_values = t->ne[0];
            t = ggml_reshape_2d(ctx0, rms(attn + "." + what + "_norm", ggml_reshape_3d(ctx0, t, d_head, n_values / d_head, n), eps), n_values, n);
            ggml_tensor * now = t;
            if (!keyframe) {
                auto of = [&](const std::string & which) { return ggml_cast(ctx0, kept(attn + "." + what + "." + which, n_values, n), GGML_TYPE_F32); };
                ggml_tensor * all = ggml_concat(ctx0, of(std::to_string(slot_start)), of(std::to_string(slot_end)), 1);
                if (follows) {
                    all = ggml_concat(ctx0, all, of("before"), 1);
                }
                t = ggml_concat(ctx0, all, now, 1);
                ggml_build_forward_expand(gf, t); // reads the frame before while it is there
            }
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, now, kept(attn + "." + what + "." + (keyframe ? std::to_string(slot) : "before"), n_values, n)));
            kv[i] = t;
        }
        x = ggml_add(ctx0, x, linear(attn + ".output", attend(q, kv[0], kv[1], d_head, rope_dims)));

        y = linear(name + ".feed_forward.gate_up_proj", rms(name + ".feed_forward_norm", x, eps));
        const int64_t half = y->ne[0] / 2;
        ggml_tensor * gate = ggml_cont(ctx0, ggml_view_2d(ctx0, y, half, n, y->nb[1], 0)), * up = ggml_view_2d(ctx0, y, half, n, y->nb[1], half * sizeof(float));
        x = ggml_add(ctx0, x, linear(name + ".feed_forward.down", ggml_mul(ctx0, ggml_silu(ctx0, gate), up)));
    }
    if (!keyframe) { // the values of 16 x 16 pixels: column, row, color
        x = linear(vae + "residual_projection", ggml_silu(ctx0, linear(vae + "spatial_head.0", x)));
    }
    return x;
}
