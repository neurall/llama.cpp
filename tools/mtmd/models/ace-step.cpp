#include "../mtmd-gen-image.h"

#include <cmath>
#include <tuple>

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

static ggml_tensor * ace_turned(ggml_context * ctx0, ggml_tensor * y, ggml_tensor * pos) {
    return pos ? ggml_rope_ext(ctx0, y, pos, nullptr, (int) y->ne[0], GGML_ROPE_TYPE_NEOX, 0, ACE_ROPE, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f) : y;
}

ggml_tensor * mtmd_graph_ace::heads(const std::string & name, const char * proj, ggml_tensor * x) const {
    const int64_t d_head = weight(name + ".q_norm.weight")->ne[0];
    x = linear(name + proj, x);
    return ggml_reshape_3d(ctx0, x, d_head, x->ne[0] / d_head, x->ne[1]);
}

// what the rows `from` give to those that read them, in half precision
std::pair<ggml_tensor *, ggml_tensor *> mtmd_graph_ace::keys(const std::string & name, ggml_tensor * from, ggml_tensor * pos) const {
    ggml_tensor * k = ace_turned(ctx0, normed(name + ".k_norm", heads(name, ".k_proj", from)), pos);
    return { ggml_cast(ctx0, k, GGML_TYPE_F16), ggml_cast(ctx0, heads(name, ".v_proj", from), GGML_TYPE_F16) };
}

ggml_tensor * mtmd_graph_ace::read(const std::string & name, ggml_tensor * x, ggml_tensor * k, ggml_tensor * v, ggml_tensor * pos, ggml_tensor * mask) const {
    ggml_tensor * q = ace_turned(ctx0, normed(name + ".q_norm", heads(name, ".q_proj", x)), pos);
    ggml_tensor * out = ggml_flash_attn_ext(ctx0, ggml_permute(ctx0, q, 0, 2, 1, 3), ggml_permute(ctx0, k, 0, 2, 1, 3), ggml_permute(ctx0, v, 0, 2, 1, 3), mask, 1.0f / std::sqrt((float) q->ne[0]), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return linear(name + ".o_proj", ggml_reshape_2d(ctx0, out, out->ne[0] * out->ne[1], x->ne[1]));
}

// x reads the rows `from`. pos: nullptr where the rows have no places, mask: nullptr where they read all
ggml_tensor * mtmd_graph_ace::attention(const std::string & name, ggml_tensor * x, ggml_tensor * from, ggml_tensor * pos, ggml_tensor * mask) const {
    const auto [k, v] = keys(name, from, pos);
    return read(name, x, k, v, pos, mask);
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

// the rows of the song lie on one GPU, or a share of them on each: then a row reads the keys and values that the other GPU made.
// shortcut: all rows of a GPU at once; give it the pieces of the clip networks when long songs shall run on small cards
ggml_cgraph * mtmd_graph_ace::build_velocity(int n_rows, int n_text) {
    lane_rows = n_rows;
    const size_t n_lanes = lanes_of(n_rows).size();
    make_room(n_lanes);
    const int64_t n_embd = model.hparams.n_embd, n_values = n_latent / 2, n_frames = 2 * n_rows;
    ggml_tensor * inp_x    = input(GGML_TYPE_F32, "inp_latent", n_latent, n_rows);
    ggml_tensor * inp_text = input(GGML_TYPE_F32, "inp_text", weight("dit.condition_embedder.weight")->ne[0], n_text);
    ggml_tensor * inp_time = input(GGML_TYPE_F32, "inp_time", 1);
    ggml_tensor * inp_pos  = input(GGML_TYPE_I32, "inp_pos_0", n_rows);
    ggml_tensor * inp_mask = input(GGML_TYPE_F16, "inp_mask", n_rows, n_rows);
    struct lane_t { ggml_tensor * x, * text, * mod, * level, * pos, * mask, * m, * h, * k, * v; };
    std::vector<lane_t> ls(n_lanes);
    auto part = [&](ggml_tensor * m, int i) { return ggml_view_1d(ctx0, m, n_embd, i * m->nb[1]); };
    auto moved = [&](ggml_tensor * y, ggml_tensor * m, int i_shift, int i_scale) {
        return ggml_add(ctx0, ggml_mul(ctx0, y, ggml_scale_bias(ctx0, part(m, i_scale), 1.0f, 1.0f)), part(m, i_shift));
    };
    for (size_t j = 0; j < n_lanes; j++) {
        on_lane(j, [&](int from, int to) {
            lane_t & l = ls[j];
            const int n = to - from;
            auto rows = [&](ggml_tensor * x) { return n == n_rows ? x : ggml_view_2d(ctx0, x, x->ne[0], n, x->nb[1], from * x->nb[1]); };
            l.pos  = n == n_rows ? inp_pos : ggml_view_1d(ctx0, inp_pos, n, from * inp_pos->nb[0]);
            l.mask = rows(inp_mask);
            l.text = linear("dit.condition_embedder", inp_text);

            // beside each frame: the sound that is given there, here silence, and that all of it is to be made
            ggml_tensor * silence = weight("dit.silence");
            silence = ggml_cont(ctx0, ggml_view_2d(ctx0, silence, n_values, 2 * n, silence->nb[1], 2 * from * silence->nb[1]));
            ggml_tensor * x = ggml_reshape_2d(ctx0, rows(inp_x), n_values, 2 * n);
            x   = ggml_concat(ctx0, ggml_concat(ctx0, silence, ggml_scale_bias(ctx0, silence, 0.0f, 1.0f), 0), x, 0);
            l.x = linear("dit.proj_in.1", ggml_reshape_2d(ctx0, x, 6 * n_values, n));

            // the noise level, and how far the step goes beyond it: 0 for the models of few steps
            l.mod = l.level = nullptr;
            for (const std::string name : { "dit.time_embed", "dit.time_embed_r" }) {
                ggml_tensor * t = ggml_timestep_embedding(ctx0, name == "dit.time_embed" ? inp_time : ggml_scale(ctx0, inp_time, 0.0f), (int) weight(name + ".linear_1.weight")->ne[0], 10000);
                t = linear(name + ".linear_2", ggml_silu(ctx0, linear(name + ".linear_1", t)));
                ggml_tensor * m = linear(name + ".time_proj", ggml_silu(ctx0, t));
                l.level = l.level ? ggml_add(ctx0, l.level, t) : t;
                l.mod   = l.mod   ? ggml_add(ctx0, l.mod, m)   : m;
            }
            l.mod   = ggml_reshape_2d(ctx0, l.mod, n_embd, 6);
            l.level = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, l.level, n_embd, 1), n_embd, 2, 1, 1);
        });
    }
    for (int il = 0; il < layers_of(model.hparams.n_layer); il++) {
        const std::string name = "dit.layers." + std::to_string(il);
        for (size_t j = 0; j < n_lanes; j++) {
            on_lane(j, [&](int, int) {
                lane_t & l = ls[j];
                l.m = ggml_add(ctx0, l.mod, weight(name + ".scale_shift_table")); // shift, scale and gate of the attention, then of the MLP
                l.h = moved(normed(name + ".self_attn_norm", l.x), l.m, 0, 1);
                std::tie(l.k, l.v) = keys(name + ".self_attn", l.h, l.pos);
                ggml_build_forward_expand(gf, l.k); // all GPUs compute theirs before one reads those of the others
                ggml_build_forward_expand(gf, l.v);
            });
        }
        for (size_t j = 0; j < n_lanes; j++) {
            on_lane(j, [&](int, int) {
                lane_t & l = ls[j];
                ggml_tensor * k = ls[0].k, * v = ls[0].v;
                for (size_t i = 1; i < n_lanes; i++) {
                    k = ggml_concat(ctx0, k, ls[i].k, 2);
                    v = ggml_concat(ctx0, v, ls[i].v, 2);
                }
                l.x = ggml_add(ctx0, l.x, ggml_mul(ctx0, read(name + ".self_attn", l.h, k, v, l.pos, il % 2 == 0 ? l.mask : nullptr), part(l.m, 2)));
                l.x = ggml_add(ctx0, l.x, attention(name + ".cross_attn", normed(name + ".cross_attn_norm", l.x), l.text, nullptr, nullptr));
                l.h = moved(normed(name + ".mlp_norm", l.x), l.m, 3, 4);
                l.x = ggml_add(ctx0, l.x, ggml_mul(ctx0, mlp(name + ".mlp", l.h), part(l.m, 5)));
                ggml_build_forward_expand(gf, l.x);
            });
        }
    }
    ggml_tensor * out = nullptr;
    for (size_t j = 0; j < n_lanes; j++) {
        on_lane(j, [&](int from, int to) {
            lane_t & l = ls[j];
            ggml_tensor * x = moved(normed("dit.norm_out", l.x), ggml_add(ctx0, l.level, weight("dit.scale_shift_table")), 0, 1);
            x = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, weight("dit.proj_out.1.weight"))), x);
            x = ggml_add(ctx0, ggml_reshape_2d(ctx0, x, n_values, 2 * (to - from)), weight("dit.proj_out.1.bias"));
            l.x = ggml_reshape_2d(ctx0, x, n_latent, to - from);
            ggml_build_forward_expand(gf, l.x);
        });
    }
    on_lane(0, [&](int, int) {
        out = ls[0].x;
        for (size_t j = 1; j < n_lanes; j++) { out = ggml_concat(ctx0, out, ls[j].x, 1); }
    });
    GGML_ASSERT(out->ne[1] * 2 == n_frames);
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
    ggml_tensor * a = of_channels(".alpha"), * b = of_channels(".beta");
    for (ggml_tensor * t : { a, b }) { ggml_build_forward_expand(gf, t); } // first, so that the five steps of the wave stand side by side: one kernel does them
    return ggml_add(ctx0, x, ggml_mul(ctx0, ggml_sqr(ctx0, ggml_sin(ctx0, ggml_mul(ctx0, x, a))), b));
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
