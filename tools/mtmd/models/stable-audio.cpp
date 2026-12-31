#include "../mtmd-gen-image.h"

#include "gguf.h"
#include "llama-cpp.h"

#include <cmath>
#include <stdexcept>

// Stable Audio 3: music and sounds from a description. An encoder of the Gemma 2 kind reads the prompt, a transformer over the latent frames of the sound reads its rows through cross
// attention, a second transformer makes the sound of the frames. Both subtract two attentions from each other. Ported from sa3.cpp.

static constexpr float SA_ROPE = 10000.0f;
static constexpr int   SA_HEAD = 64, SA_TURNED = 32; // values of a head, and those of them that turn
static constexpr int   SA_ROWS = 17;                 // of a latent frame in the decoder: the frame itself and 16 that become its sound
static constexpr int   SA_NEAR = 17;                 // the decoder's rows read so many to each side

int mtmd_graph_stable_audio::seconds_of(int n_frames) { return std::max(1, (int) std::ceil((n_frames - 0.5f) / mtmd_graph_ace::rows_a_second)); } // 5 s are 62.5 frames and arrive as 63

int mtmd_graph_stable_audio::latent_frames(int seconds) {
    const int n = ((seconds + n_beyond) * rate + n_each - 1) / n_each;
    return (n + 1) / 2 * 2;
}

std::vector<float> mtmd_graph_stable_audio::levels(int n_steps) {
    std::vector<float> res = { 1.0f };
    for (int i = 1; i < n_steps; i++) {
        const float t = 1.0f - (float) i / n_steps;
        res.push_back(1.0f / (1.0f + std::exp(2.0f - t * (2.0f + 6.2f)))); // even steps in the logarithm of the signal against the noise
    }
    return res;
}

std::vector<float> mtmd_graph_stable_audio::waves(float x) {
    static constexpr int n = 128;
    std::vector<float> res(2 * n);
    for (int i = 0; i < n; i++) {
        const float angle = 2.0f * (float) M_PI * x * 0.5f * std::pow(20000.0f, (float) i / (n - 1)); // 0.5 to 10000 times around
        res[i]     = std::cos(angle);
        res[n + i] = std::sin(angle);
    }
    return res;
}

// the tokens of a prompt, by the file of the tokenizer
std::vector<int32_t> mtmd_graph_stable_audio::tokens(const std::string & path, const std::string & prompt) {
    gguf_context_ptr from(gguf_init_from_file(path.c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ nullptr })), g(gguf_init_empty());
    const int64_t words = from ? gguf_find_key(from.get(), "tok.tokens") : -1, merges = from ? gguf_find_key(from.get(), "tok.merges") : -1;
    if (words < 0 || merges < 0) {
        throw std::runtime_error("the tokenizer of the text encoder cannot be read: " + path);
    }
    gguf_set_val_str(g.get(), "general.architecture", "llama");
    gguf_set_val_str(g.get(), "tokenizer.ggml.model", "gemma4");
    for (const auto & [key, name] : { std::pair<int64_t, const char *>{ words, "tokenizer.ggml.tokens" }, { merges, "tokenizer.ggml.merges" } }) {
        std::vector<const char *> list(gguf_get_arr_n(from.get(), key));
        for (size_t i = 0; i < list.size(); i++) { list[i] = gguf_get_arr_str(from.get(), key, i); }
        gguf_set_arr_str(g.get(), name, list.data(), list.size());
    }
    std::vector<int32_t> types(gguf_get_arr_n(from.get(), words), 1);
    std::fill_n(types.begin(), std::min<size_t>(types.size(), 4), 3); // padding, end, begin and unknown
    gguf_set_arr_data(g.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_bool(g.get(), "tokenizer.ggml.add_bos_token", false);
    llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    llama_model_ptr model(llama_model_init_from_user(g.get(), [](ggml_tensor *, void *) {}, nullptr, params));
    if (!model) {
        throw std::runtime_error("the tokenizer of the text encoder cannot be read: " + path);
    }
    std::vector<int32_t> res(prompt.size() + 1);
    const int n = llama_tokenize(llama_model_get_vocab(model.get()), prompt.data(), (int32_t) prompt.size(), res.data(), (int32_t) res.size(), /* add_special */ false, /* parse_special */ false);
    if (n <= 0) {
        throw std::runtime_error("the prompt cannot be cut into tokens");
    }
    res.resize(std::min(n, n_text)); // the model reads no more
    return res;
}

ggml_tensor * mtmd_graph_stable_audio::linear(const std::string & name, ggml_tensor * x) const {
    x = product(weight(name + ".weight"), x);
    return has(name + ".bias") ? ggml_add(ctx0, x, weight(name + ".bias")) : x;
}

ggml_tensor * mtmd_graph_stable_audio::mlp(const std::string & name, ggml_tensor * x) const {
    return linear(name + ".2", ggml_silu(ctx0, linear(name + ".0", x)));
}

ggml_tensor * mtmd_graph_stable_audio::normed(const std::string & name, ggml_tensor * x, float eps) const {
    return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), weight(name));
}

// the decoder has a curve in the place of a norm
ggml_tensor * mtmd_graph_stable_audio::curved(const std::string & name, ggml_tensor * x) const {
    x = ggml_tanh(ctx0, ggml_mul(ctx0, x, weight(name + ".alpha")));
    return ggml_add(ctx0, ggml_mul(ctx0, x, weight(name + ".gamma")), weight(name + ".beta"));
}

ggml_tensor * mtmd_graph_stable_audio::heads(ggml_tensor * x, int i, int64_t n_embd) const {
    return ggml_view_3d(ctx0, x, SA_HEAD, n_embd / SA_HEAD, x->ne[1], SA_HEAD * x->nb[0], x->nb[1], i * n_embd * x->nb[0]);
}

ggml_tensor * mtmd_graph_stable_audio::turned(ggml_tensor * x, ggml_tensor * pos) const {
    return ggml_rope_ext(ctx0, x, pos, nullptr, SA_TURNED, GGML_ROPE_TYPE_NEOX, 0, SA_ROPE, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
}

// what q reads less what q2 reads, of the same values
ggml_tensor * mtmd_graph_stable_audio::difference(ggml_tensor * q, ggml_tensor * k, ggml_tensor * q2, ggml_tensor * k2, ggml_tensor * v, ggml_tensor * mask) const {
    auto half = [&](ggml_tensor * x) { return ggml_permute(ctx0, ggml_cast(ctx0, x, GGML_TYPE_F16), 0, 2, 1, 3); };
    ggml_tensor * values = half(v);
    auto read = [&](ggml_tensor * q, ggml_tensor * k) {
        ggml_tensor * out = ggml_flash_attn_ext(ctx0, ggml_permute(ctx0, q, 0, 2, 1, 3), half(k), values, mask, 1.0f / std::sqrt((float) SA_HEAD), 0.0f, 0.0f);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        return ggml_reshape_2d(ctx0, out, out->ne[0] * out->ne[1], q->ne[2]);
    };
    ggml_tensor * first = read(q, k);
    return ggml_sub(ctx0, first, read(q2, k2));
}

ggml_cgraph * mtmd_graph_stable_audio::build_text(int n_tokens) {
    make_room(1);
    ggml_tensor * out = nullptr;
    lane_rows = n_tokens;
    on_lane(0, [&](int, int) {
        static constexpr float eps = 1e-6f, most = 50.0f; // no value of an attention is beyond it
        ggml_tensor * x   = ggml_get_rows(ctx0, weight("text.embed.weight"), input(GGML_TYPE_I32, "inp_tokens", n_tokens));
        ggml_tensor * pos = input(GGML_TYPE_I32, "inp_pos", n_tokens);
        const int64_t n_embd = x->ne[0];
        x = ggml_scale(ctx0, x, std::sqrt((float) n_embd));
        for (int il = 0; has("text." + std::to_string(il) + ".q.weight"); il++) {
            const std::string name = "text." + std::to_string(il) + ".";
            ggml_tensor * h = normed(name + "attn_norm.weight", x, eps);
            auto of = [&](const char * proj) { return heads(linear(name + proj, h), 0, n_embd); };
            auto turn = [&](ggml_tensor * y) { return ggml_permute(ctx0, ggml_rope_ext(ctx0, y, pos, nullptr, SA_HEAD, GGML_ROPE_TYPE_NEOX, 0, SA_ROPE, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f), 0, 2, 1, 3); };
            ggml_tensor * likeness = ggml_mul_mat(ctx0, turn(of("k")), turn(of("q"))); // all rows read all: the padding is left out
            likeness = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, likeness, 1.0f / (most * std::sqrt((float) SA_HEAD)))), most);
            ggml_tensor * v = ggml_cont(ctx0, ggml_permute(ctx0, of("v"), 1, 2, 0, 3));
            h = ggml_mul_mat(ctx0, v, ggml_soft_max(ctx0, likeness));
            h = ggml_cont_2d(ctx0, ggml_permute(ctx0, h, 0, 2, 1, 3), n_embd, n_tokens);
            x = ggml_add(ctx0, x, normed(name + "attn_post_norm.weight", linear(name + "o", h), eps));
            h = normed(name + "ffn_norm.weight", x, eps);
            h = linear(name + "down", ggml_mul(ctx0, ggml_gelu(ctx0, linear(name + "gate", h)), linear(name + "up", h)));
            x = ggml_add(ctx0, x, normed(name + "ffn_post_norm.weight", h, eps));
        }
        out = normed("text.norm.weight", x, eps);
        if (n_tokens < n_text) { // the rows behind the prompt are all the same one
            ggml_tensor * rest = ggml_reshape_2d(ctx0, weight("text.padding_embedding"), n_embd, 1);
            out = ggml_concat(ctx0, out, ggml_repeat_4d(ctx0, rest, n_embd, n_text - n_tokens, 1, 1), 1);
        }
    });
    return finish(out);
}

// shortcut: one GPU and all rows at once, as ACE-Step
ggml_cgraph * mtmd_graph_stable_audio::build_velocity(int n_rows) {
    make_room(1);
    ggml_tensor * out = nullptr;
    lane_rows = n_rows;
    on_lane(0, [&](int, int) {
        static constexpr float eps = 1e-5f, eps_head = 1e-6f;
        const int64_t n_embd = model.hparams.n_embd;
        ggml_tensor * x       = input(GGML_TYPE_F32, "inp_latent", n_latent, n_rows);
        ggml_tensor * text    = input(GGML_TYPE_F32, "inp_text", model.hparams.projection_dim, n_text);
        ggml_tensor * time    = input(GGML_TYPE_F32, "inp_time", weight("dit.time_embed.0.weight")->ne[0]);
        ggml_tensor * seconds = input(GGML_TYPE_F32, "inp_seconds", weight("dit.secs.weight")->ne[0]);
        ggml_tensor * begin   = weight("dit.memory_tokens"); // rows of its own in front of the sound
        const int64_t n_begin = begin->ne[1], n_all = n_begin + n_rows;
        ggml_tensor * pos     = input(GGML_TYPE_I32, "inp_pos_0", n_all);

        seconds = linear("dit.secs", seconds); // how long the sound shall be: a last row of the text, and with the noise level it moves the norms
        ggml_tensor * mod = mlp("dit.gce", ggml_add(ctx0, mlp("dit.global_embed", seconds), mlp("dit.time_embed", time)));
        text = mlp("dit.cond_embed", ggml_concat(ctx0, text, ggml_reshape_2d(ctx0, seconds, seconds->ne[0], 1), 1));

        x = linear("dit.proj_in", ggml_add(ctx0, x, linear("dit.pre_conv", x)));
        x = ggml_concat(ctx0, begin, x, 1);
        for (int il = 0; il < layers_of(model.hparams.n_layer); il++) {
            const std::string name = "dit." + std::to_string(il) + ".";
            ggml_tensor * m = ggml_add(ctx0, mod, weight(name + "ssg")); // scale, shift and gate of the attention, then of the MLP
            auto part  = [&](int i) { return ggml_view_1d(ctx0, m, n_embd, i * n_embd * m->nb[0]); };
            auto moved = [&](ggml_tensor * y, int i) { return ggml_add(ctx0, ggml_mul(ctx0, y, ggml_scale_bias(ctx0, part(i), 1.0f, 1.0f)), part(i + 1)); };
            auto gated = [&](ggml_tensor * y, int i) { return ggml_mul(ctx0, y, ggml_sigmoid(ctx0, ggml_scale_bias(ctx0, part(i), -1.0f, 1.0f))); };

            const std::string self = name + "self.", cross = name + "cross.";
            ggml_tensor * h = product(weight(self + "qkv.weight"), moved(normed(name + "pre_norm.gamma", x, eps), 0));
            auto q = [&](int i) { return turned(normed(self + "q_norm.gamma", heads(h, i, n_embd), eps_head), pos); };
            auto k = [&](int i) { return turned(normed(self + "k_norm.gamma", heads(h, i, n_embd), eps_head), pos); };
            x = ggml_add(ctx0, x, gated(linear(self + "out", difference(q(0), k(1), q(3), k(4), heads(h, 2, n_embd), nullptr)), 2));

            ggml_tensor * asks = linear(cross + "q", normed(name + "cross_norm.gamma", x, eps)), * reads = linear(cross + "kv", text);
            auto cq = [&](int i) { return normed(cross + "q_norm.gamma", heads(asks,  i, n_embd), eps_head); };
            auto ck = [&](int i) { return normed(cross + "k_norm.gamma", heads(reads, i, n_embd), eps_head); };
            x = ggml_add(ctx0, x, linear(cross + "out", difference(cq(0), ck(0), cq(1), ck(1), heads(reads, 2, n_embd), nullptr)));

            // beside each frame the model reads the sound that is given there. shortcut: none is given, so this is one row for all; a sound to change needs local.0.weight
            ggml_tensor * none = linear(name + "local.2", ggml_silu(ctx0, weight(name + "local.0.bias")));
            ggml_tensor * front = ggml_view_2d(ctx0, x, n_embd, n_begin, x->nb[1], 0), * sound = ggml_view_2d(ctx0, x, n_embd, n_rows, x->nb[1], n_begin * x->nb[1]);
            x = ggml_concat(ctx0, front, ggml_add(ctx0, sound, none), 1);

            h = linear(name + "ff.proj", moved(normed(name + "ff_norm.gamma", x, eps), 3));
            const int64_t n_ff = h->ne[0] / 2;
            auto side = [&](int i) { return ggml_cont(ctx0, ggml_view_2d(ctx0, h, n_ff, n_all, h->nb[1], i * n_ff * h->nb[0])); };
            x = ggml_add(ctx0, x, gated(linear(name + "ff.out", ggml_mul(ctx0, side(0), ggml_silu(ctx0, side(1)))), 5));
        }
        x = linear("dit.proj_out", ggml_cont(ctx0, ggml_view_2d(ctx0, x, n_embd, n_rows, x->nb[1], n_begin * x->nb[1])));
        out = ggml_add(ctx0, x, linear("dit.post_conv", x));
    });
    return finish(out);
}

int mtmd_graph_stable_audio::n_sound_layers() const {
    int n = 0;
    while (has("sound.dec." + std::to_string(n) + ".self_attn.to_qkv.weight")) { n++; }
    return n;
}

int mtmd_graph_stable_audio::n_around() const { return (n_sound_layers() * SA_NEAR + SA_ROWS - 1) / SA_ROWS; }

std::vector<ggml_fp16_t> mtmd_graph_stable_audio::near_rows(int n_frames) { return mtmd_graph_ace::near_rows(n_frames * SA_ROWS, SA_NEAR); }

ggml_cgraph * mtmd_graph_stable_audio::build_sound(int n_frames) {
    make_room(1);
    ggml_tensor * out = nullptr;
    lane_rows = n_frames;
    on_lane(0, [&](int, int) {
        static constexpr int n_waves = 7, n_side = 256; // the last layers have a sine in their MLP; values of a channel that a row becomes
        const int64_t n_rows = (int64_t) n_frames * SA_ROWS;
        ggml_tensor * x    = input(GGML_TYPE_F32, "inp_latent", n_latent, n_frames);
        ggml_tensor * pos  = input(GGML_TYPE_I32, "inp_pos", n_rows);
        ggml_tensor * mask = input(GGML_TYPE_F16, "inp_mask", n_rows, n_rows);
        x = linear("sound.in_proj", ggml_mul(ctx0, x, weight("sound.running_std")));
        const int64_t n_embd = x->ne[0];
        ggml_tensor * fresh = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, weight("sound.dec.new_tokens"), n_embd, 1, 1), n_embd, SA_ROWS - 1, n_frames, 1);
        x = ggml_reshape_2d(ctx0, ggml_concat(ctx0, ggml_reshape_3d(ctx0, x, n_embd, 1, n_frames), fresh, 1), n_embd, n_rows);
        for (int il = 0, n = n_sound_layers(); il < n; il++) {
            const std::string name = "sound.dec." + std::to_string(il) + ".", self = name + "self_attn.";
            ggml_tensor * h = product(weight(self + "to_qkv.weight"), curved(name + "pre_norm", x));
            auto q = [&](int i) { return turned(curved(self + "q_norm", heads(h, i, n_embd)), pos); };
            auto k = [&](int i) { return turned(curved(self + "k_norm", heads(h, i, n_embd)), pos); };
            x = ggml_add(ctx0, x, linear(self + "to_out", difference(q(0), k(1), q(3), k(4), heads(h, 2, n_embd), mask)));
            h = linear(name + "ff.proj", curved(name + "ff_norm", x));
            const int64_t n_ff = h->ne[0] / 2;
            auto side = [&](int i) { return ggml_cont(ctx0, ggml_view_2d(ctx0, h, n_ff, n_rows, h->nb[1], i * n_ff * h->nb[0])); };
            ggml_tensor * gate = n - il <= n_waves ? ggml_sin(ctx0, ggml_scale(ctx0, side(1), (float) M_PI)) : ggml_silu(ctx0, side(1));
            x = ggml_add(ctx0, x, linear(name + "ff.out", ggml_mul(ctx0, side(0), gate)));
        }
        x = ggml_reshape_3d(ctx0, x, n_embd, SA_ROWS, n_frames);
        x = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, x, n_embd, SA_ROWS - 1, n_frames, x->nb[1], x->nb[2], x->nb[1]), n_embd, (int64_t) (SA_ROWS - 1) * n_frames);
        x = linear("sound.dec.mapping", x);
        x = ggml_reshape_3d(ctx0, x, n_side, 2, x->ne[1]);
        out = ggml_cont_2d(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3), n_side * x->ne[2], 2);
    });
    return finish(out);
}
