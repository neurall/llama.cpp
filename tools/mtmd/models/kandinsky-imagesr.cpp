#include "../mtmd-gen-image.h"

#include <cmath>

// Kandinsky ImageSR 2.0 makes a picture 2 or 4 times larger: tiles of 1024 x 1024 pixels of the enlarged picture go through the VAE of FLUX.1, one step of this transformer and back.
// It reads no prompt: what an empty one adds to each layer is in its file, a row for each noise level that it knows. Ported from the published pipeline.

ggml_cgraph * mtmd_graph_kandinsky_sr::build_velocity(int w, int h, int i_time, int n_tiles) {
    static constexpr int rope_dims[3] = { 48, 48, 0 }, n_still = 32; // of the row and the column; the first values are of a time that is 0
    const int     n = w * h;
    const int64_t n_embd = model.hparams.n_embd, d_head = n_still + rope_dims[0] + rope_dims[1];
    const float   eps = 1e-5f, eps_heads = 1.1920929e-7f;

    auto linear = [&](const std::string & name, ggml_tensor * x) {
        ggml_tensor * y = product(weight("dit." + name + ".weight"), x);
        return has("dit." + name + ".bias") ? ggml_add(ctx0, y, weight("dit." + name + ".bias")) : y;
    };
    // of the row for this noise level the i-th part of n_embd values
    auto of_time = [&](const std::string & name, int i) {
        ggml_tensor * t = weight("dit." + name);
        return ggml_view_1d(ctx0, t, n_embd, i_time * t->nb[1] + i * n_embd * t->nb[0]);
    };
    auto modulate = [&](ggml_tensor * x, ggml_tensor * shift, ggml_tensor * scale) {
        return ggml_add(ctx0, ggml_mul(ctx0, ggml_norm(ctx0, x, eps), ggml_scale_bias(ctx0, scale, 1.0f, 1.0f)), shift);
    };
    ggml_tensor * outs[2] = {};
    make_room(n_tiles);
    lane_rows = n;
    for (int i_tile = 0; i_tile < n_tiles; i_tile++) { on_lane(i_tile, [&](int, int) { // each tile on a card of its own
    const std::string of = i_tile == 0 ? "" : "_1";
    ggml_tensor * inp_x = input(GGML_TYPE_F32, ("inp_latent" + of).c_str(), weight("dit.visual_embeddings.in_layer.weight")->ne[0], n);
    ggml_tensor * pos[3] = { input(GGML_TYPE_I32, ("inp_pos_0" + of).c_str(), n), input(GGML_TYPE_I32, ("inp_pos_1" + of).c_str(), n), nullptr };
    const float value_scale = mtmd_half_sum_scale(n);

    ggml_tensor * x = linear("visual_embeddings.in_layer", inp_x);
    for (int il = 0; il < layers_of(model.hparams.n_layer); il++) {
        const std::string name = "blocks." + std::to_string(il), attn = name + ".self_attention", table = name + ".visual_modulation_table";
        auto heads = [&](const char * what, ggml_tensor * y) {
            y = linear(attn + what, y);
            return ggml_reshape_3d(ctx0, y, d_head, y->ne[0] / d_head, n);
        };
        auto turned = [&](const char * what, const char * norm, ggml_tensor * y) {
            y = ggml_mul(ctx0, ggml_rms_norm(ctx0, heads(what, y), eps_heads), weight("dit." + attn + norm));
            return ggml_permute(ctx0, rope(y, pos, rope_dims, 10000.0f, n_still), 0, 2, 1, 3);
        };
        ggml_tensor * y = modulate(x, of_time(table, 0), of_time(table, 1));
        ggml_tensor * q = turned(".to_query", ".query_norm.weight", y), * k = turned(".to_key", ".key_norm.weight", y);
        ggml_tensor * v = ggml_permute(ctx0, ggml_scale(ctx0, heads(".to_value", y), value_scale), 0, 2, 1, 3);
        y = ggml_flash_attn_ext(ctx0, q, ggml_cast(ctx0, k, GGML_TYPE_F16), ggml_cast(ctx0, v, GGML_TYPE_F16), nullptr, 1.0f / std::sqrt((float) d_head), 0.0f, 0.0f);
        ggml_prec_set_acc(y, GGML_PREC_F32);
        y = linear(attn + ".out_layer", ggml_scale(ctx0, ggml_reshape_2d(ctx0, y, y->ne[0] * y->ne[1], n), 1.0f / value_scale));
        x = ggml_add(ctx0, x, ggml_mul(ctx0, y, of_time(table, 2)));
        x = ggml_add(ctx0, x, of_time(name + ".xattn_bias_table", 0));

        y = modulate(x, of_time(table, 3), of_time(table, 4));
        y = linear(name + ".feed_forward.out_layer", ggml_gelu_erf(ctx0, linear(name + ".feed_forward.in_layer", y)));
        x = ggml_add(ctx0, x, ggml_mul(ctx0, y, of_time(table, 5)));
    }
    ggml_tensor * time = weight("dit.time_embed_table");
    time = ggml_silu(ctx0, ggml_cont(ctx0, ggml_view_1d(ctx0, time, time->ne[0], i_time * time->nb[1])));
    time = linear("out_layer.modulation.out_layer", time);
    auto part = [&](int i) { return ggml_view_1d(ctx0, time, n_embd, i * n_embd * time->nb[0]); };
    outs[i_tile] = linear("out_layer.out_layer", modulate(x, part(0), part(1)));
    }); }
    if (outs[1]) {
        ggml_set_name(outs[1], "out_1");
        ggml_set_output(outs[1]);
        ggml_build_forward_expand(gf, outs[1]);
    }
    return finish(outs[0]);
}
