#include "../mtmd-gen-image.h"

#include <cmath>

// ACE-Step 1.5: music from a description and lyrics. One transformer over the sound, two latent frames a row, which reads the texts through cross attention. The texts come as rows of
// a text model, which small transformers in the same file prepare once. Ported from acestep.cpp.

static constexpr float ACE_EPS = 1e-6f, ACE_ROPE = 1e6f;

ggml_tensor * mtmd_graph_ace::linear(const std::string & name, ggml_tensor * x) const {
    x = product(weight(name + ".weight"), x);
    return has(name + ".bias") ? ggml_add(ctx0, x, weight(name + ".bias")) : x;
}

ggml_tensor * mtmd_graph_ace::normed(const std::string & name, ggml_tensor * x) const {
    return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, ACE_EPS), weight(name + ".weight"));
}

// x reads the rows `from`. pos: nullptr where the rows have no places, mask: nullptr where they read all
ggml_tensor * mtmd_graph_ace::attention(const std::string & name, ggml_tensor * x, ggml_tensor * from, ggml_tensor * pos, ggml_tensor * mask) const {
    const int64_t d_head = weight(name + ".q_norm.weight")->ne[0];
    auto heads = [&](const char * proj, ggml_tensor * y) {
        y = linear(name + proj, y);
        return ggml_reshape_3d(ctx0, y, d_head, y->ne[0] / d_head, y->ne[1]);
    };
    auto turned = [&](ggml_tensor * y) {
        return pos ? ggml_rope_ext(ctx0, y, pos, nullptr, (int) d_head, GGML_ROPE_TYPE_NEOX, 0, ACE_ROPE, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f) : y;
    };
    ggml_tensor * q = turned(normed(name + ".q_norm", heads(".q_proj", x)));
    ggml_tensor * k = turned(normed(name + ".k_norm", heads(".k_proj", from)));
    ggml_tensor * v = heads(".v_proj", from);
    ggml_tensor * out = ggml_flash_attn_ext(ctx0, ggml_permute(ctx0, q, 0, 2, 1, 3), ggml_permute(ctx0, ggml_cast(ctx0, k, GGML_TYPE_F16), 0, 2, 1, 3),
            ggml_permute(ctx0, ggml_cast(ctx0, v, GGML_TYPE_F16), 0, 2, 1, 3), mask, 1.0f / std::sqrt((float) d_head), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return linear(name + ".o_proj", ggml_reshape_2d(ctx0, out, out->ne[0] * out->ne[1], x->ne[1]));
}

ggml_tensor * mtmd_graph_ace::mlp(const std::string & name, ggml_tensor * x) const {
    return linear(name + ".down_proj", ggml_mul(ctx0, ggml_silu(ctx0, linear(name + ".gate_proj", x)), linear(name + ".up_proj", x)));
}

// the small transformers: every second layer reads only the rows near to each
ggml_tensor * mtmd_graph_ace::encoder(const std::string & name, ggml_tensor * x, ggml_tensor * pos, ggml_tensor * mask) const {
    for (int il = 0; has(name + ".layers." + std::to_string(il) + ".input_layernorm.weight"); il++) {
        const std::string layer = name + ".layers." + std::to_string(il);
        ggml_tensor * h = normed(layer + ".input_layernorm", x);
        x = ggml_add(ctx0, x, attention(layer + ".self_attn", h, h, pos, il % 2 == 0 ? mask : nullptr));
        x = ggml_add(ctx0, x, mlp(layer + ".mlp", normed(layer + ".post_attention_layernorm", x)));
    }
    return normed(name + ".norm", x);
}

ggml_cgraph * mtmd_graph_ace::build_text(int n_text, int n_lyrics) {
    make_room(1);
    ggml_tensor * out = nullptr;
    lane_rows = n_text + n_lyrics;
    on_lane(0, [&](int, int) {
        const int64_t width = weight("text.encoder.text_projector.weight")->ne[0];
        ggml_tensor * inp  = input(GGML_TYPE_F32, "inp_text", 2 * width, n_text + n_lyrics);
        ggml_tensor * pos  = input(GGML_TYPE_I32, "inp_pos", n_lyrics);
        ggml_tensor * mask = input(GGML_TYPE_F16, "inp_mask", n_lyrics, n_lyrics);
        auto part = [&](int half, int from, int n) { return ggml_cont(ctx0, ggml_view_2d(ctx0, inp, width, n, inp->nb[1], from * inp->nb[1] + half * width * inp->nb[0])); };

        ggml_tensor * lyrics = encoder("text.encoder.lyric_encoder", linear("text.encoder.lyric_encoder.embed_tokens", part(0, n_text, n_lyrics)), pos, mask);
        // the sound of a given voice or band would be read here. Without one it is a moment of silence
        const std::string timbre = "text.encoder.timbre_encoder";
        ggml_tensor * voice = weight("text.silence");
        voice = linear(timbre + ".embed_tokens", ggml_reshape_2d(ctx0, voice, voice->ne[0], 1));
        if (has(timbre + ".special_token")) {
            voice = ggml_concat(ctx0, ggml_reshape_2d(ctx0, weight(timbre + ".special_token"), voice->ne[0], 1), voice, 1);
        }
        voice = encoder(timbre, voice, ggml_view_1d(ctx0, pos, voice->ne[1], 0), nullptr);
        voice = ggml_cont(ctx0, ggml_view_2d(ctx0, voice, voice->ne[0], 1, voice->nb[1], 0));
        out = ggml_concat(ctx0, ggml_concat(ctx0, lyrics, voice, 1), linear("text.encoder.text_projector", part(1, 0, n_text)), 1);
    });
    return finish(out);
}

// shortcut: one GPU and all rows at once; give it the pieces and lanes of the clip networks when long songs shall run on small or several cards
ggml_cgraph * mtmd_graph_ace::build_velocity(int n_rows, int n_text) {
    make_room(1);
    ggml_tensor * out = nullptr;
    lane_rows = n_rows;
    on_lane(0, [&](int, int) {
        const int64_t n_embd = model.hparams.n_embd, n_values = n_latent / 2, n_frames = 2 * n_rows;
        ggml_tensor * x    = ggml_reshape_2d(ctx0, input(GGML_TYPE_F32, "inp_latent", n_latent, n_rows), n_values, n_frames);
        ggml_tensor * text = linear("dit.condition_embedder", input(GGML_TYPE_F32, "inp_text", weight("dit.condition_embedder.weight")->ne[0], n_text));
        ggml_tensor * time = input(GGML_TYPE_F32, "inp_time", 1);
        ggml_tensor * pos  = input(GGML_TYPE_I32, "inp_pos_0", n_rows);
        ggml_tensor * mask = input(GGML_TYPE_F16, "inp_mask", n_rows, n_rows);

        // beside each frame: the sound that is given there, here silence, and that all of it is to be made
        ggml_tensor * silence = weight("dit.silence");
        silence = ggml_cont(ctx0, ggml_view_2d(ctx0, silence, n_values, n_frames, silence->nb[1], 0));
        x = ggml_concat(ctx0, ggml_concat(ctx0, silence, ggml_scale_bias(ctx0, silence, 0.0f, 1.0f), 0), x, 0);
        x = linear("dit.proj_in.1", ggml_reshape_2d(ctx0, x, 6 * n_values, n_rows));

        // the noise level, and how far the step goes beyond it: 0 for the models of few steps
        ggml_tensor * mod = nullptr, * level = nullptr;
        for (const std::string name : { "dit.time_embed", "dit.time_embed_r" }) {
            ggml_tensor * t = ggml_timestep_embedding(ctx0, name == "dit.time_embed" ? time : ggml_scale(ctx0, time, 0.0f), (int) weight(name + ".linear_1.weight")->ne[0], 10000);
            t = linear(name + ".linear_2", ggml_silu(ctx0, linear(name + ".linear_1", t)));
            ggml_tensor * m = linear(name + ".time_proj", ggml_silu(ctx0, t));
            level = level ? ggml_add(ctx0, level, t) : t;
            mod   = mod   ? ggml_add(ctx0, mod, m)   : m;
        }
        mod   = ggml_reshape_2d(ctx0, mod, n_embd, 6);
        level = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, level, n_embd, 1), n_embd, 2, 1, 1);

        auto part = [&](ggml_tensor * m, int i) { return ggml_view_1d(ctx0, m, n_embd, i * m->nb[1]); };
        auto moved = [&](ggml_tensor * y, ggml_tensor * m, int i_shift, int i_scale) {
            return ggml_add(ctx0, ggml_mul(ctx0, y, ggml_scale_bias(ctx0, part(m, i_scale), 1.0f, 1.0f)), part(m, i_shift));
        };
        for (int il = 0; il < layers_of(model.hparams.n_layer); il++) {
            const std::string name = "dit.layers." + std::to_string(il);
            ggml_tensor * m = ggml_add(ctx0, mod, weight(name + ".scale_shift_table")); // shift, scale and gate of the attention, then of the MLP
            ggml_tensor * h = moved(normed(name + ".self_attn_norm", x), m, 0, 1);
            x = ggml_add(ctx0, x, ggml_mul(ctx0, attention(name + ".self_attn", h, h, pos, il % 2 == 0 ? mask : nullptr), part(m, 2)));
            x = ggml_add(ctx0, x, attention(name + ".cross_attn", normed(name + ".cross_attn_norm", x), text, nullptr, nullptr));
            h = moved(normed(name + ".mlp_norm", x), m, 3, 4);
            x = ggml_add(ctx0, x, ggml_mul(ctx0, mlp(name + ".mlp", h), part(m, 5)));
        }
        x = moved(normed("dit.norm_out", x), ggml_add(ctx0, level, weight("dit.scale_shift_table")), 0, 1);
        x = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, weight("dit.proj_out.1.weight"))), x);
        x = ggml_add(ctx0, ggml_reshape_2d(ctx0, x, n_values, n_frames), weight("dit.proj_out.1.bias"));
        out = ggml_reshape_2d(ctx0, x, n_latent, n_rows);
    });
    return finish(out);
}

std::vector<ggml_fp16_t> mtmd_graph_ace::near_rows(int n, int window) {
    const ggml_fp16_t never = ggml_fp32_to_fp16(-INFINITY);
    std::vector<ggml_fp16_t> res((size_t) n * n, ggml_fp32_to_fp16(0.0f));
    for (int q = 0; q < n; q++) {
        for (int k = 0; k < n; k++) {
            if (std::abs(q - k) > window) { res[(size_t) q * n + k] = never; }
        }
    }
    return res;
}

//
// its sound decoder (Oobleck): 1920 values of each channel at 48000 a second for a latent frame. The file's values as they are read here: see mtmd-parts.cpp
//

ggml_tensor * mtmd_graph_ace_sound::wave(ggml_tensor * x, const std::string & name) const {
    auto of_channels = [&](const char * n) { return ggml_reshape_2d(ctx0, weight("sound." + name + n), 1, x->ne[1]); };
    return ggml_add(ctx0, x, ggml_mul(ctx0, ggml_sqr(ctx0, ggml_sin(ctx0, ggml_mul(ctx0, x, of_channels(".alpha")))), of_channels(".beta")));
}

int mtmd_graph_ace_sound::n_blocks() const {
    int n = 0;
    while (has("sound.decoder.block." + std::to_string(n) + ".conv_t1.weight")) { n++; }
    return n;
}

int mtmd_graph_ace_sound::stride_of(int block) const { return (int) weight("sound.decoder.block." + std::to_string(block) + ".conv_t1.weight")->ne[0] / 2; }

int mtmd_graph_ace_sound::n_per_frame() const {
    int n = 1;
    for (int i = 0; i < n_blocks(); i++) { n *= stride_of(i); }
    return n;
}

int mtmd_graph_ace_sound::n_around() const {
    auto half = [&](const std::string & name) { return (int) (weight("sound.decoder." + name + ".weight")->ne[0] - 1) / 2; };
    int n = half("conv2"); // steps to each side that a value depends on, from the end to the begin
    for (int i = n_blocks() - 1; i >= 0; i--) {
        for (int j = 0; j < 3; j++) { n += half("block." + std::to_string(i) + ".res_unit" + std::to_string(j + 1) + ".conv1") * dilations[j]; }
        const int s = stride_of(i);
        n = (n + 2 * s + s - 1) / s;
    }
    return n + half("conv1");
}

ggml_cgraph * mtmd_graph_ace_sound::build(int n_frames) {
    make_room(1, 4);
    ggml_tensor * out = nullptr;
    lane_rows = n_frames;
    on_lane(0, [&](int, int) {
        ggml_tensor * x = input(GGML_TYPE_F32, "inp_latent", weight("sound.decoder.conv1.weight")->ne[1], n_frames);
        x = conv1d(ggml_cont(ctx0, ggml_transpose(ctx0, before(x))), "decoder.conv1");
        for (int i = 0; i < n_blocks(); i++) {
            const std::string name = "decoder.block." + std::to_string(i);
            x = wave(x, name + ".snake1");
            ggml_tensor * w = weight("sound." + name + ".conv_t1.weight"); // [values, channels out, channels in]
            const int64_t k = w->ne[0], n_out = w->ne[1];
            w = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, w, k * n_out, w->ne[2])));
            x = ggml_col2im_1d(ctx0, ggml_mul_mat(ctx0, w, ggml_cont(ctx0, ggml_transpose(ctx0, x))), stride_of(i), (int) n_out, (int) (k - stride_of(i)) / 2);
            x = ggml_add(ctx0, x, ggml_reshape_2d(ctx0, weight("sound." + name + ".conv_t1.bias"), 1, n_out));
            for (int j = 0; j < 3; j++) {
                const std::string unit = name + ".res_unit" + std::to_string(j + 1);
                ggml_tensor * y = conv1d(wave(x, unit + ".snake1"), unit + ".conv1", dilations[j]);
                x = ggml_add(ctx0, x, conv1d(wave(y, unit + ".snake2"), unit + ".conv2"));
            }
        }
        out = conv1d(wave(x, "decoder.snake1"), "decoder.conv2");
    });
    return finish(out);
}
