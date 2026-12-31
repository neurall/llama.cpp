#include "../mtmd-gen-image.h"

#include <cmath>

// Stable Diffusion 1.5, 2.1 and XL: a U of convolutions with transformers between them, the prompt comes in through cross attention. Ported from stable-diffusion.cpp.
// The three differ in what their weights show: which blocks there are, how deep the transformers are and how wide the rows of the prompt.
// x: [width, height, channels, passes]

ggml_tensor * mtmd_graph_sd::norm(ggml_tensor * x, const std::string & name, float eps) const {
    ggml_tensor * w = weight(name + ".weight"), * b = weight(name + ".bias");
    x = ggml_mul(ctx0, ggml_group_norm(ctx0, x, 32, eps), ggml_reshape_3d(ctx0, w, 1, 1, w->ne[0]));
    return ggml_add(ctx0, x, ggml_reshape_3d(ctx0, b, 1, 1, b->ne[0]));
}

ggml_tensor * mtmd_graph_sd::layer_norm(ggml_tensor * x, const std::string & name) const {
    return ggml_add(ctx0, ggml_mul(ctx0, ggml_norm(ctx0, x, 1e-5f), weight(name + ".weight")), weight(name + ".bias"));
}

ggml_tensor * mtmd_graph_sd::linear(ggml_tensor * x, const std::string & name) const {
    x = product(weight(name + ".weight"), x);
    return has(name + ".bias") ? ggml_add(ctx0, x, weight(name + ".bias")) : x;
}

ggml_tensor * mtmd_graph_sd::resnet(ggml_tensor * x, ggml_tensor * time, const std::string & name) const {
    ggml_tensor * h = conv(ggml_silu(ctx0, norm(x, name + ".in_layers.0", 1e-5f)), name + ".in_layers.2");
    ggml_tensor * t = linear(time, name + ".emb_layers.1");
    h = ggml_add(ctx0, h, ggml_reshape_4d(ctx0, t, 1, 1, t->ne[0], t->ne[1]));
    h = conv(ggml_silu(ctx0, norm(h, name + ".out_layers.0", 1e-5f)), name + ".out_layers.3");
    if (has(name + ".skip_connection.weight")) {
        x = conv(x, name + ".skip_connection", 1, 0);
    }
    return ggml_add(ctx0, h, x);
}

// x: [channels, cells, passes], from: what it reads, x itself or the rows of the prompt
ggml_tensor * mtmd_graph_sd::attention(ggml_tensor * x, ggml_tensor * from, const std::string & name, int n_head) const {
    auto heads = [&](ggml_tensor * t, const char * proj) {
        t = linear(t, name + proj);
        return ggml_permute(ctx0, ggml_reshape_4d(ctx0, t, t->ne[0] / n_head, n_head, t->ne[1], t->ne[2]), 0, 2, 1, 3);
    };
    ggml_tensor * q = heads(x, ".to_q");
    ggml_tensor * k = ggml_cast(ctx0, heads(from, ".to_k"), GGML_TYPE_F16);
    ggml_tensor * v = ggml_cast(ctx0, heads(from, ".to_v"), GGML_TYPE_F16);
    ggml_tensor * out = ggml_flash_attn_ext(ctx0, q, k, v, nullptr, 1.0f / std::sqrt((float) q->ne[0]), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return linear(ggml_reshape_3d(ctx0, out, x->ne[0], x->ne[1], x->ne[2]), name + ".to_out.0");
}

ggml_tensor * mtmd_graph_sd::transformer(ggml_tensor * x, ggml_tensor * text, const std::string & name) const {
    const int64_t w = x->ne[0], h = x->ne[1], c = x->ne[2], n_passes = x->ne[3];
    const int n_head = text->ne[0] == 768 ? 8 : (int) c / 64; // no tensor shows it: 8 heads in the first model, heads of 64 in the later ones
    ggml_tensor * y = norm(x, name + ".norm", 1e-6f);
    y = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, y, w * h, c, n_passes), 1, 0, 2, 3));
    y = linear(y, name + ".proj_in");
    for (int i = 0; has(name + ".t." + std::to_string(i) + ".norm1.weight"); i++) {
        const std::string block = name + ".t." + std::to_string(i);
        ggml_tensor * n = layer_norm(y, block + ".norm1");
        y = ggml_add(ctx0, y, attention(n, n, block + ".attn1", n_head));
        y = ggml_add(ctx0, y, attention(layer_norm(y, block + ".norm2"), text, block + ".attn2", n_head));
        n = linear(layer_norm(y, block + ".norm3"), block + ".ff.net.0.proj");
        y = ggml_add(ctx0, y, linear(ggml_geglu_erf_swapped(ctx0, n), block + ".ff.net.2")); // the first half of the values, times the GELU of the second
    }
    y = linear(y, name + ".proj_out");
    y = ggml_cont(ctx0, ggml_permute(ctx0, y, 1, 0, 2, 3));
    return ggml_add(ctx0, ggml_reshape_4d(ctx0, y, w, h, c, n_passes), x);
}

ggml_cgraph * mtmd_graph_sd::build_velocity(int n_text, int width, int height, int n_passes) {
    // shortcut: a pass runs on one GPU; share the cells of a pass when large pictures come
    const int rows = n_text + width * height; // of a pass
    lane_rows = n_passes * rows;
    const size_t n_lanes = lanes_of(lane_rows).size();
    make_room(n_lanes);
    ggml_tensor * inp_latent = input(GGML_TYPE_F32, "inp_latent", weight("dit.input_blocks.0.0.weight")->ne[2], (int64_t) width * height * n_passes);
    ggml_tensor * inp_text   = input(GGML_TYPE_F32, "inp_text", model.hparams.projection_dim, (int64_t) n_text * n_passes);
    ggml_tensor * inp_time   = input(GGML_TYPE_F32, "inp_time", 1);
    ggml_tensor * inp_seen   = has("dit.control.hint.0.weight") ? input(GGML_TYPE_F32, "inp_seen", inp_latent->ne[0], (int64_t) width * height) : nullptr; // all passes see the same picture
    std::vector<ggml_tensor *> outs;
    for (size_t j = 0; j < n_lanes; j++) {
        on_lane(j, [&](int from, int to) {
            GGML_ASSERT(n_lanes == 1 || (from % rows == 0 && to % rows == 0));
            const int first = from / rows, n = n_lanes == 1 ? n_passes : to / rows - first;
            if (n > 0) {
                auto part = [&](ggml_tensor * x, int64_t of_pass) { return n == n_passes ? x : ggml_view_2d(ctx0, x, x->ne[0], n * of_pass, x->nb[1], first * of_pass * x->nb[1]); };
                outs.push_back(velocity(part(inp_latent, (int64_t) width * height), part(inp_text, n_text), inp_time, inp_seen, n_text, width, height, n));
                ggml_build_forward_expand(gf, outs.back());
            }
        });
    }
    ggml_tensor * out = outs[0];
    on_lane(0, [&](int, int) {
        for (size_t i = 1; i < outs.size(); i++) {
            out = ggml_concat(ctx0, out, outs[i], 1);
        }
    });
    return finish(out);
}

// SUPIR: skip, a picture of the way down, corrected by what the control network saw there, behind x
ggml_tensor * mtmd_graph_sd::join(ggml_tensor * x, ggml_tensor * skip, ggml_tensor * seen, const std::string & name) const {
    if (has(name + ".attn.to_q.weight")) { // reads all of it
        auto cells = [&](ggml_tensor * t) { return ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, t, t->ne[0] * t->ne[1], t->ne[2], t->ne[3]), 1, 0, 2, 3)); };
        ggml_tensor * y = attention(cells(norm(x, name + ".norm1", 1e-5f)), cells(norm(seen, name + ".norm2", 1e-5f)), name + ".attn", (int) x->ne[2] / 64);
        return ggml_add(ctx0, x, ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, y, 1, 0, 2, 3)), x->ne[0], x->ne[1], x->ne[2], x->ne[3]));
    }
    skip = ggml_add(ctx0, skip, conv(seen, name + ".zero_conv", 1, 0));
    x = x ? ggml_concat(ctx0, x, skip, 2) : skip;
    ggml_tensor * shared = ggml_silu(ctx0, conv(seen, name + ".mlp_shared.0"));
    x = norm(x, name + ".param_free_norm", 1e-5f);
    return ggml_add(ctx0, ggml_add(ctx0, x, ggml_mul(ctx0, x, conv(shared, name + ".zero_mul"))), conv(shared, name + ".zero_add"));
}

ggml_tensor * mtmd_graph_sd::velocity(ggml_tensor * inp_latent, ggml_tensor * inp_text, ggml_tensor * inp_time, ggml_tensor * inp_seen, int n_text, int width, int height, int n_passes) {
    const int64_t n_embd_text = model.hparams.projection_dim;

    auto embedded = [&](ggml_tensor * x, const std::string & name) {
        return linear(ggml_silu(ctx0, linear(x, name + ".0")), name + ".2");
    };
    ggml_tensor * angles = ggml_timestep_embedding(ctx0, inp_time, (int) weight("dit.time_embed.0.weight")->ne[0], 10000);
    ggml_tensor * time = embedded(angles, "dit.time_embed"), * time_seen = inp_seen ? embedded(angles, "dit.control.time_embed") : nullptr; // of the control network
    // the last rows of the text of XL are one vector: what the whole prompt means, and the sizes of the picture
    const int64_t n_vector = has("dit.label_emb.0.0.weight") ? weight("dit.label_emb.0.0.weight")->ne[0] : 0;
    const int64_t n_rows   = n_text - (n_vector + n_embd_text - 1) / n_embd_text;
    ggml_tensor * text = ggml_reshape_3d(ctx0, inp_text, n_embd_text, n_text, n_passes);
    if (n_vector > 0) {
        ggml_tensor * vector = ggml_view_2d(ctx0, text, n_vector, n_passes, text->nb[2], n_rows * text->nb[1]);
        time = ggml_add(ctx0, embedded(vector, "dit.label_emb.0"), time);
        time_seen = inp_seen ? ggml_silu(ctx0, ggml_add(ctx0, embedded(vector, "dit.control.label_emb.0"), time_seen)) : nullptr;
        text = ggml_view_3d(ctx0, text, n_embd_text, n_rows, n_passes, text->nb[1], text->nb[2], 0);
    }
    time = ggml_silu(ctx0, time);

    ggml_tensor * x = ggml_reshape_4d(ctx0, inp_latent, inp_latent->ne[0], width, height, n_passes);
    x = ggml_cont(ctx0, ggml_permute(ctx0, x, 2, 0, 1, 3));
    auto down = [&](const std::string & top, ggml_tensor * time, ggml_tensor * hint) { // the way down, for the way up, then the middle
        std::vector<ggml_tensor *> kept;
        ggml_tensor * y = x;
        for (int i = 0; ; i++) {
            const std::string name = top + "input_blocks." + std::to_string(i);
            if (has(name + ".0.weight")) {
                y = conv(y, name + ".0");
                y = hint ? ggml_add(ctx0, y, hint) : y;
            } else if (has(name + ".0.op.weight")) {
                y = conv(y, name + ".0.op", 2);
            } else if (has(name + ".0.in_layers.2.weight")) {
                y = resnet(y, time, name + ".0");
            } else {
                break;
            }
            if (has(name + ".1.norm.weight")) {
                y = transformer(y, text, name + ".1");
            }
            kept.push_back(y);
        }
        y = resnet(y, time, top + "middle_block.0");
        y = transformer(y, text, top + "middle_block.1");
        kept.push_back(resnet(y, time, top + "middle_block.2"));
        return kept;
    };
    std::vector<ggml_tensor *> seen;
    int i_join = -1;
    if (inp_seen) {
        ggml_tensor * hint = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, inp_seen, inp_seen->ne[0], width, height), 2, 0, 1, 3));
        seen = down("dit.control.", time_seen, conv(hint, "dit.control.hint.0"));
        while (has("dit.join." + std::to_string(i_join + 1) + ".zero_conv.weight") || has("dit.join." + std::to_string(i_join + 1) + ".attn.to_q.weight")) { i_join++; }
    }
    auto joined = [&](ggml_tensor * x, ggml_tensor * skip) { return join(x, skip, seen.back(), "dit.join." + std::to_string(i_join--)); };
    std::vector<ggml_tensor *> kept = down("dit.", time, nullptr);
    x = kept.back();
    kept.pop_back();
    if (inp_seen) {
        x = joined(nullptr, x);
        seen.pop_back();
    }
    for (int i = 0; !kept.empty(); i++) {
        const std::string name = "dit.output_blocks." + std::to_string(i);
        x = resnet(inp_seen ? joined(x, kept.back()) : ggml_concat(ctx0, x, kept.back(), 2), time, name + ".0");
        kept.pop_back();
        if (has(name + ".1.norm.weight")) {
            x = transformer(x, text, name + ".1");
        }
        for (const char * at : { ".1.conv", ".2.conv" }) {
            if (has(name + at + ".weight")) {
                x = inp_seen ? joined(x, nullptr) : x;
                x = conv(ggml_upscale(ctx0, x, 2, GGML_SCALE_MODE_NEAREST), name + at);
            }
        }
        if (inp_seen) { seen.pop_back(); }
    }
    x = conv(ggml_silu(ctx0, norm(x, "dit.out.0", 1e-5f)), "dit.out.2");
    x = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 2, 0, 3)); // [channels, width, height, passes]
    return ggml_reshape_2d(ctx0, x, x->ne[0], (int64_t) width * height * n_passes);
}
