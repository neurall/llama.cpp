#include "server-hear-fork.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>

using json = nlohmann::ordered_json;

namespace {

constexpr int RATE = 16000, N_MEL = 80, N_WIN = 400, N_HOP = 160, N_FFT = 512;
constexpr int N_BEAM = 4, MAX_SYMBOLS = 10, MIN_FRAMES = 25;
constexpr int MAX_SPAN = 20 * RATE, QUIET_SEARCH = 5 * RATE, QUIET_WIN = RATE / 10; // the network reads at most 20 s at once
constexpr double PI = 3.14159265358979323846;
const float NONE = -std::numeric_limits<float>::infinity();

// 80 log mel bands of 25 ms every 10 ms: Kaldi's, windows centred (snip_edges = false)
std::vector<float> mel_bands(const float * pcm, int64_t n) {
    static const std::vector<float> window = [] {
        std::vector<float> w(N_WIN);
        for (int i = 0; i < N_WIN; i++) { w[i] = std::pow(0.5 - 0.5 * std::cos(2 * PI * i / (N_WIN - 1)), 0.85); }
        return w;
    }();
    static const std::vector<float> bank = [] {
        const auto  mel = [](float hz) { return 1127.0f * std::log(1.0f + hz / 700.0f); };
        const float lo = mel(20), step = (mel(7600) - lo) / (N_MEL + 1);
        std::vector<float> b(N_MEL * (N_FFT / 2));
        for (int m = 0; m < N_MEL; m++) {
            for (int k = 0; k < N_FFT / 2; k++) { b[m * (N_FFT / 2) + k] = std::max(0.0f, 1.0f - std::abs((mel(k * (float) RATE / N_FFT) - lo) / step - (m + 1))); }
        }
        return b;
    }();
    static const std::vector<std::complex<float>> turn = [] {
        std::vector<std::complex<float>> t(N_FFT / 2);
        for (int i = 0; i < N_FFT / 2; i++) { t[i] = std::polar(1.0, -2 * PI * i / N_FFT); }
        return t;
    }();
    const auto at = [&](int64_t i) { while (i < 0 || i >= n) { i = i < 0 ? -i - 1 : 2 * n - 1 - i; } return pcm[i]; };
    const int64_t n_frames = (n + N_HOP / 2) / N_HOP;
    std::vector<float> res(n_frames * N_MEL);
    std::vector<std::complex<float>> x(N_FFT);
    for (int64_t f = 0; f < n_frames; f++) {
        const int64_t start = f * N_HOP + N_HOP / 2 - N_WIN / 2;
        float mean = 0, before = 0;
        for (int i = 0; i < N_WIN; i++) { mean += at(start + i); }
        mean /= N_WIN;
        for (int i = 0, j = 0; i < N_FFT; i++) { // in the order the transform below takes
            float v = 0;
            if (i < N_WIN) {
                const float now = at(start + i) - mean;
                v = (now - 0.97f * (i == 0 ? now : before)) * window[i];
                before = now;
            }
            x[j] = v;
            int bit = N_FFT / 2;
            for (; j & bit; bit /= 2) { j ^= bit; }
            j |= bit;
        }
        for (int len = 2; len <= N_FFT; len *= 2) {
            for (int i = 0; i < N_FFT; i += len) {
                for (int k = 0; k < len / 2; k++) {
                    const auto a = x[i + k], b = x[i + k + len / 2] * turn[k * (N_FFT / len)];
                    x[i + k] = a + b;
                    x[i + k + len / 2] = a - b;
                }
            }
        }
        for (int m = 0; m < N_MEL; m++) {
            float e = 0;
            for (int k = 0; k < N_FFT / 2; k++) { e += std::norm(x[k]) * bank[m * (N_FFT / 2) + k]; }
            res[f * N_MEL + m] = std::log(std::max(e, std::numeric_limits<float>::epsilon()));
        }
    }
    return res;
}

// what stands for a token in the text: nothing for the special ones, "<dup:ru:word>" is a word
std::string piece_of(const std::string & token) {
    if (token.size() < 2 || token.front() != '<' || token.back() != '>') { return token; }
    const size_t colon = token.compare(0, 5, "<dup:") == 0 ? token.find(':', 5) : std::string::npos;
    return colon == std::string::npos ? "" : piece_of(token.substr(colon + 1, token.size() - colon - 2));
}

} // namespace

struct hear_model_fork {
    gguf_context_ptr gguf;
    ggml_context_ptr weights;
    ggml_backend_ptr cpu;
    ggml_gallocr_ptr alloc, alloc_step;
    json             config;
    std::vector<std::string> languages, tokens;
    std::vector<int64_t>     dims, heads, layers, factors, kernels;
    std::vector<bool>        allowed; // tokens of the language that is read
    int64_t n_shared = 0, n_own = 0, n_dec = 0, n_join = 0, n_pos = 0, blank = 0;
    std::vector<float> embedding, language_dec; // the second: what the language adds to the last two tokens, not in every file
    size_t language = 0;
    std::mutex busy;

    struct state { int32_t token = 0; std::vector<float> hidden, cell, projected; };

    // the graph that is being built, and values it is given before it runs
    ggml_context * ctx = nullptr;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> given;

    explicit hear_model_fork(const std::string & path) {
        ggml_context * data = nullptr;
        gguf.reset(gguf_init_from_file(path.c_str(), { /*.no_alloc =*/ false, /*.ctx =*/ &data }));
        weights.reset(data);
        if (!gguf || !data) { throw std::runtime_error("cannot read " + path); }
        config = json::parse(file("config.json"));
        for (const auto & t : json::parse(file("tokens.json"))) { tokens.push_back(t.get<std::string>()); }
        languages = config.at("languages").get<std::vector<std::string>>();
        dims      = config.at("encoder_dims").get<std::vector<int64_t>>();
        heads     = config.at("num_heads").get<std::vector<int64_t>>();
        layers    = config.at("num_encoder_layers").get<std::vector<int64_t>>();
        factors   = config.at("downsampling_factors").get<std::vector<int64_t>>();
        kernels   = config.at("cnn_module_kernels").get<std::vector<int64_t>>();
        n_shared = config.at("shared_tokens"); n_own = config.at("tokens_per_language"); n_dec = config.at("decoder_dim"); n_join = config.at("joiner_dim");
        n_pos = config.at("pos_dim"); blank = config.at("blank_id");
        if (config.at("model_type") != "tinyasr_zipformer2_tdt" || languages.empty() || (int64_t) tokens.size() != n_shared + n_own * (int64_t) languages.size() ||
                heads.size() != dims.size() || layers.size() != dims.size() || factors.size() != dims.size() || kernels.size() != dims.size()) {
            throw std::runtime_error("this kind of TinyASR file is not known: " + path);
        }
        // shortcut: only packs with an LSTM and token durations (all of Zipformer2 from December 2026), another kind needs its own branch here
        for (const char * name : { "decoder.lstm.weight_ih_l0", "joiner.duration_linear.weight", "lang_embed.weight" }) { w(name); }
        cpu.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        if (!cpu) { throw std::runtime_error("no CPU backend"); }
        alloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu.get())));
        alloc_step.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu.get())));
        embedding = floats("decoder.embedding.weight");
        if (ggml_get_tensor(weights.get(), "lang_dec.weight")) { language_dec = floats("lang_dec.weight"); }
        if (ggml_nelements(w("lang_embed.weight")) < (int64_t) languages.size() * dims[0] || (!language_dec.empty() && language_dec.size() < languages.size() * n_dec)) { throw std::runtime_error("the file lacks languages: " + path); }
    }

    std::string file(const std::string & name) const {
        const auto key = [&](const char * k) { const auto i = gguf_find_key(gguf.get(), (std::string("audiocpp.embedded_files.") + k).c_str()); if (i < 0) { throw std::runtime_error("not a TinyASR file"); } return i; };
        const auto names = key("names"), offsets = key("offsets"), data = key("data");
        const auto offset = [&](size_t i) -> size_t {
            const void * p = gguf_get_arr_data(gguf.get(), offsets);
            return ggml_type_size_of(gguf_get_arr_type(gguf.get(), offsets)) == 8 ? ((const uint64_t *) p)[i] : ((const uint32_t *) p)[i];
        };
        for (size_t i = 0; i < gguf_get_arr_n(gguf.get(), names); i++) {
            if (gguf_get_arr_str(gguf.get(), names, i) != name) { continue; }
            const size_t a = offset(i), b = offset(i + 1);
            if (a > b || b > gguf_get_arr_n(gguf.get(), data) || ggml_type_size_of(gguf_get_arr_type(gguf.get(), data)) != 1) { break; }
            return std::string((const char *) gguf_get_arr_data(gguf.get(), data) + a, b - a);
        }
        throw std::runtime_error("the file lacks " + name);
    }
    static size_t ggml_type_size_of(gguf_type t) { return t == GGUF_TYPE_UINT64 || t == GGUF_TYPE_INT64 ? 8 : t == GGUF_TYPE_UINT32 || t == GGUF_TYPE_INT32 ? 4 : t == GGUF_TYPE_UINT8 || t == GGUF_TYPE_INT8 ? 1 : 0; }

    ggml_tensor * w(const std::string & name) const {
        ggml_tensor * t = ggml_get_tensor(weights.get(), name.c_str());
        if (!t) { throw std::runtime_error("the file lacks " + name); }
        return t;
    }
    std::vector<float> floats(const std::string & name) const {
        const ggml_tensor * t = w(name);
        std::vector<float> res(ggml_nelements(t));
        if (t->type == GGML_TYPE_F32) { memcpy(res.data(), t->data, res.size() * sizeof(float)); return res; }
        const auto to = ggml_get_type_traits(t->type)->to_float;
        for (int64_t r = 0; r < ggml_nrows(t); r++) { to((const char *) t->data + r * t->nb[1], res.data() + r * t->ne[0], t->ne[0]); }
        return res;
    }

    // --- the encoder, tensors [channels, frames] ---

    ggml_tensor * give(int64_t a, int64_t b, int64_t c, std::vector<float> v) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, a, b, c);
        ggml_set_input(t);
        given.emplace_back(t, std::move(v));
        return t;
    }
    ggml_tensor * linear(ggml_tensor * x, const std::string & p) { return ggml_add(ctx, ggml_mul_mat(ctx, w(p + ".weight"), x), w(p + ".bias")); }
    ggml_tensor * swoosh(ggml_tensor * x, float shift, float c) { // softplus(x - shift) - 0.08 x + c
        return ggml_scale_bias(ctx, ggml_add(ctx, ggml_softplus(ctx, ggml_scale_bias(ctx, x, 1, -shift)), ggml_scale(ctx, x, -0.08f)), 1, c);
    }
    ggml_tensor * swoosh_l(ggml_tensor * x) { return swoosh(x, 4, -0.035f); }
    ggml_tensor * swoosh_r(ggml_tensor * x) { return swoosh(x, 1, -0.313261687f); }
    ggml_tensor * part(ggml_tensor * x, int64_t from, int64_t n) { return ggml_view_2d(ctx, x, n, x->ne[1], x->nb[1], from * x->nb[0]); } // channels
    ggml_tensor * bias_norm(ggml_tensor * x, const std::string & p) {
        ggml_tensor * m = ggml_mean(ctx, ggml_sqr(ctx, ggml_sub(ctx, x, w(p + ".bias"))));
        return ggml_scale(ctx, ggml_div(ctx, x, ggml_sqrt(ctx, m)), std::exp(floats(p + ".log_scale")[0]));
    }
    ggml_tensor * bypass(ggml_tensor * a, ggml_tensor * b, const std::string & p) { return ggml_add(ctx, a, ggml_mul(ctx, ggml_sub(ctx, b, a), w(p + ".bypass_scale"))); }

    ggml_tensor * embed(ggml_tensor * x) {
        const auto conv = [&](ggml_tensor * in, const std::string & p, int s_mel, int s_time, int pad_mel) {
            ggml_tensor * b = w(p + ".bias");
            return swoosh_r(ggml_add(ctx, ggml_conv_2d(ctx, w(p + ".weight"), in, s_mel, s_time, pad_mel, 0, 1, 1), ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1)));
        };
        x = conv(x, "encoder_embed.conv.0", 1, 1, 1);
        x = conv(x, "encoder_embed.conv.4", 2, 2, 0);
        x = conv(x, "encoder_embed.conv.7", 2, 1, 0); // [19 bands, frames, 128]
        const std::string p = "encoder_embed.convnext.";
        ggml_tensor * y = ggml_conv_2d_dw_direct(ctx, w(p + "depthwise_conv.weight"), x, 1, 1, 3, 3, 1, 1);
        y = ggml_cont(ctx, ggml_permute(ctx, y, 1, 2, 0, 3)); // channels first
        y = ggml_add(ctx, y, w(p + "depthwise_conv.bias"));
        y = linear(swoosh_l(linear(y, p + "pointwise_conv1")), p + "pointwise_conv2");
        x = ggml_add(ctx, x, ggml_cont(ctx, ggml_permute(ctx, y, 2, 0, 1, 3)));
        const int64_t n_band = x->ne[0], n_time = x->ne[1], n_ch = x->ne[2];
        x = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3)), n_band * n_ch, n_time);
        return bias_norm(linear(x, "encoder_embed.out"), "encoder_embed.out_norm");
    }

    // how much every frame looks at every other: [key, query, heads]
    ggml_tensor * attention(ggml_tensor * x, const std::string & p, int64_t n_head) {
        const int64_t n = x->ne[1], n_rel = 2 * n - 1, d = config.at("query_head_dims")[0], d_pos = config.at("pos_head_dims")[0];
        ggml_tensor * all = linear(x, p + ".in_proj");
        const auto of = [&](int64_t from, int64_t dim) { return ggml_cont(ctx, ggml_permute(ctx, ggml_view_3d(ctx, all, dim, n_head, n, dim * all->nb[0], all->nb[1], from * all->nb[0]), 0, 2, 1, 3)); };
        ggml_tensor * q = of(0, d), * k = of(n_head * d, d), * at = of(2 * n_head * d, d_pos);
        // each distance once, seen through the learned projection
        const std::vector<float> pos = floats(p + ".linear_pos.weight");
        std::vector<float> rel(n_head * n_rel * d_pos), wave(n_pos);
        const double root = std::sqrt((double) n_pos);
        for (int64_t r = 0; r < n_rel; r++) {
            const double away = (double) (r - (n - 1)), sign = away < 0 ? -1 : away > 0 ? 1 : 0;
            const double angle = std::atan(root * sign * (std::log(std::abs(away) + root) - std::log(root)) / (n_pos / (2 * PI)));
            for (int64_t i = 0; i < n_pos / 2; i++) { wave[2 * i] = std::cos(angle * (i + 1)); wave[2 * i + 1] = std::sin(angle * (i + 1)); }
            wave[n_pos - 1] = 1;
            for (int64_t o = 0; o < n_head * d_pos; o++) {
                double v = 0;
                for (int64_t i = 0; i < n_pos; i++) { v += (double) wave[i] * pos[o * n_pos + i]; }
                rel[(o / d_pos * n_rel + r) * d_pos + o % d_pos] = v;
            }
        }
        ggml_tensor * away = ggml_mul_mat(ctx, give(d_pos, n_rel, n_head, std::move(rel)), at); // [distance, query, heads]
        away = ggml_view_3d(ctx, away, n, n, n_head, away->nb[1] - away->nb[0], away->nb[2], (n - 1) * away->nb[0]);
        return ggml_soft_max(ctx, ggml_add(ctx, ggml_mul_mat(ctx, k, q), ggml_cont(ctx, away)));
    }

    ggml_tensor * attend(ggml_tensor * x, ggml_tensor * look, const std::string & p, int64_t n_head) {
        ggml_tensor * v = linear(x, p + ".in_proj");
        const int64_t n = x->ne[1], d = v->ne[0] / n_head;
        v = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, v, d, n_head, n), 1, 2, 0, 3)); // [frames, d, heads]
        v = ggml_cont(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, v, look), 0, 2, 1, 3));
        return ggml_add(ctx, x, linear(ggml_reshape_2d(ctx, v, d * n_head, n), p + ".out_proj"));
    }
    ggml_tensor * forward(ggml_tensor * x, const std::string & p) { return ggml_add(ctx, x, linear(swoosh_l(linear(x, p + ".in_proj")), p + ".out_proj")); }

    ggml_tensor * convolve(ggml_tensor * x, const std::string & p, int64_t kernel) {
        const int64_t c = x->ne[0], n = x->ne[1];
        ggml_tensor * y = linear(x, p + ".in_proj");
        y = ggml_mul(ctx, part(y, 0, c), ggml_sigmoid(ctx, ggml_cont(ctx, part(y, c, c))));
        y = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_transpose(ctx, y)), n, 1, c, 1);
        const auto depthwise = [&](const std::string & name, int pad) {
            ggml_tensor * k = w(p + name + ".weight");
            return ggml_conv_2d_dw_direct(ctx, ggml_reshape_4d(ctx, k, k->ne[0], 1, 1, c), y, 1, 1, pad, 0, 1, 1);
        };
        // one looks back only (its first n results), one both ways and is corrected at both ends
        const auto flat = [&](ggml_tensor * t, const std::string & name) { return ggml_add(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_view_2d(ctx, t, n, c, t->nb[2], 0))), w(p + name + ".bias")); };
        ggml_tensor * back = flat(depthwise(".causal_conv", kernel / 2), ".causal_conv"), * both = flat(depthwise(".chunkwise_conv", kernel / 2), ".chunkwise_conv");
        const std::vector<float> edge = floats(p + ".chunkwise_conv_scale");
        std::vector<float> scale(c * n, 1.0f);
        for (int64_t i = 0; i < c; i++) {
            for (int64_t f = 0; f < std::min(n, kernel); f++) {
                scale[f * c + i] += edge[i * kernel + f];
                scale[(n - 1 - f) * c + i] += edge[(c + i) * kernel + kernel - 1 - f];
            }
        }
        return ggml_add(ctx, x, linear(swoosh_r(ggml_add(ctx, back, ggml_mul(ctx, both, give(c, n, 1, std::move(scale))))), p + ".out_proj"));
    }

    ggml_tensor * layer(ggml_tensor * in, const std::string & p, size_t stack) {
        ggml_tensor * look = attention(in, p + ".self_attn_weights", heads[stack]);
        ggml_tensor * x = forward(in, p + ".feed_forward1");
        {
            const std::string q = p + ".nonlin_attention";
            ggml_tensor * all = linear(x, q + ".in_proj");
            const int64_t d = all->ne[0] / 3, n = x->ne[1];
            ggml_tensor * v = ggml_mul(ctx, part(all, d, d), ggml_tanh(ctx, ggml_cont(ctx, part(all, 0, d))));
            v = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), ggml_view_2d(ctx, look, n, n, look->nb[1], 0)); // through the first head
            x = ggml_add(ctx, x, linear(ggml_mul(ctx, v, part(all, 2 * d, d)), q + ".out_proj"));
        }
        x = attend(x, look, p + ".self_attn1", heads[stack]);
        x = convolve(x, p + ".conv_module1", kernels[stack]);
        x = forward(x, p + ".feed_forward2");
        x = bypass(in, x, p + ".bypass_mid");
        x = attend(x, look, p + ".self_attn2", heads[stack]);
        x = convolve(x, p + ".conv_module2", kernels[stack]);
        x = forward(x, p + ".feed_forward3");
        return bypass(in, bias_norm(x, p + ".norm"), p + ".bypass");
    }

    ggml_tensor * shrink(ggml_tensor * x, const std::string & name) { // groups of frames to one, by learned weights; the last frame fills the last group
        std::vector<float> v = floats(name);
        const int64_t k = v.size(), c = x->ne[0], n = x->ne[1], groups = (n + k - 1) / k;
        float sum = 0;
        for (float & f : v) { f = std::exp(f); sum += f; }
        x = ggml_cont(ctx, x);
        for (int64_t i = n; i < groups * k; i++) { x = ggml_concat(ctx, x, ggml_view_2d(ctx, x, c, 1, x->nb[1], (n - 1) * x->nb[1]), 1); }
        ggml_tensor * res = nullptr;
        for (int64_t i = 0; i < k; i++) {
            ggml_tensor * t = ggml_scale(ctx, ggml_cont(ctx, ggml_view_2d(ctx, x, c, groups, k * x->nb[1], i * x->nb[1])), v[i] / sum);
            res = res ? ggml_add(ctx, res, t) : t;
        }
        return res;
    }
    ggml_tensor * stretch(ggml_tensor * x, int64_t k, int64_t n) {
        const int64_t c = x->ne[0], groups = x->ne[1];
        x = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, x, c, 1, groups), c, k, groups, 1);
        return ggml_view_2d(ctx, x, c, n, x->nb[1], 0);
    }

    void run(ggml_cgraph * g, ggml_gallocr_t where, int threads) {
        if (!ggml_gallocr_alloc_graph(where, g)) { throw std::runtime_error("no memory to write down speech"); }
        for (const auto & [t, v] : given) { memcpy(t->data, v.data(), v.size() * sizeof(float)); }
        if (const auto set = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu.get())), "ggml_backend_set_n_threads")) { set(cpu.get(), threads); }
        if (ggml_backend_graph_compute(cpu.get(), g) != GGML_STATUS_SUCCESS) { throw std::runtime_error("writing down speech failed"); }
        given.clear();
    }
    struct building { // a context for one graph
        hear_model_fork & m;
        ggml_context_ptr  ctx;
        building(hear_model_fork & m, size_t nodes) : m(m), ctx(ggml_init({ nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true })) { m.ctx = ctx.get(); m.given.clear(); }
        ~building() { m.ctx = nullptr; }
    };

    std::vector<float> encode(const float * pcm, int64_t n, int64_t & frames) {
        std::vector<float> sound(pcm, pcm + n);
        sound.resize(std::max<size_t>(n, MIN_FRAMES * N_HOP)); // shorter ones are followed by silence
        const building b(*this, 16384);
        std::vector<float> bands = mel_bands(sound.data(), sound.size());
        const int64_t n_time = bands.size() / N_MEL;
        ggml_tensor * x = embed(give(N_MEL, n_time, 1, std::move(bands)));
        const std::vector<float> table = floats("lang_embed.weight");
        x = ggml_add(ctx, x, give(dims[0], 1, 1, std::vector<float>(table.begin() + language * dims[0], table.begin() + (language + 1) * dims[0])));
        std::vector<ggml_tensor *> outs;
        for (size_t s = 0; s < dims.size(); s++) {
            const std::string p = "encoder." + std::to_string(s);
            x = x->ne[0] > dims[s] ? ggml_cont(ctx, part(x, 0, dims[s])) : x->ne[0] < dims[s] ? ggml_pad(ctx, x, dims[s] - x->ne[0], 0, 0, 0) : x;
            ggml_tensor * in = x;
            if (factors[s] > 1) { x = shrink(x, p + ".downsample.bias"); }
            for (int64_t i = 0; i < layers[s]; i++) { x = layer(x, p + ".layer." + std::to_string(i), s); }
            if (factors[s] > 1) { x = bypass(in, stretch(x, factors[s], in->ne[1]), p + ".out_combiner"); }
            outs.push_back(x);
        }
        for (size_t s = outs.size() - 1; s-- > 0;) { // a channel comes from the last stack that is wide enough to have it
            if (dims[s] > x->ne[0]) { x = ggml_concat(ctx, x, ggml_cont(ctx, part(outs[s], x->ne[0], dims[s] - x->ne[0])), 0); }
        }
        x = linear(shrink(x, "encoder.downsample_output.bias"), "joiner.encoder_proj");
        ggml_set_output(x);
        ggml_cgraph * g = ggml_new_graph_custom(ctx, 16384, false);
        ggml_build_forward_expand(g, x);
        run(g, alloc.get(), std::clamp<int>(std::thread::hardware_concurrency() / 2, 1, 8));
        frames = x->ne[1];
        return std::vector<float>((const float *) x->data, (const float *) x->data + ggml_nelements(x));
    }

    // --- what was said so away, and the next token ---

    state after(const state & s, int32_t token) {
        const float * a = embedding.data() + s.token * n_dec, * b = embedding.data() + token * n_dec, * k = (const float *) w("decoder.conv.weight")->data; // [2, width, n_dec]
        const int64_t width = w("decoder.conv.weight")->ne[1];
        std::vector<float> two(n_dec);
        for (int64_t o = 0; o < n_dec; o++) {
            float sum = 0;
            for (int64_t i = 0, first = o / width * width; i < width; i++) { sum += a[first + i] * k[(o * width + i) * 2] + b[first + i] * k[(o * width + i) * 2 + 1]; }
            two[o] = std::max(sum, 0.0f) + (language_dec.empty() ? 0 : language_dec[language * n_dec + o]);
        }
        const building bu(*this, 64);
        ggml_tensor * in = give(n_dec, 1, 1, std::vector<float>(b, b + n_dec)), * h = give(n_dec, 1, 1, s.hidden), * c = give(n_dec, 1, 1, s.cell);
        ggml_tensor * gates = ggml_add(ctx, ggml_add(ctx, ggml_mul_mat(ctx, w("decoder.lstm.weight_ih_l0"), in), w("decoder.lstm.bias_ih_l0")),
                                            ggml_add(ctx, ggml_mul_mat(ctx, w("decoder.lstm.weight_hh_l0"), h), w("decoder.lstm.bias_hh_l0")));
        const auto gate = [&](int i) { return ggml_view_2d(ctx, gates, n_dec, 1, gates->nb[1], i * n_dec * gates->nb[0]); }; // in, forget, new, out
        c = ggml_add(ctx, ggml_mul(ctx, ggml_sigmoid(ctx, gate(1)), c), ggml_mul(ctx, ggml_sigmoid(ctx, gate(0)), ggml_tanh(ctx, gate(2))));
        h = ggml_mul(ctx, ggml_sigmoid(ctx, gate(3)), ggml_tanh(ctx, c));
        ggml_tensor * p = ggml_add(ctx, give(n_dec, 1, 1, std::move(two)), ggml_scale(ctx, ggml_mul_mat(ctx, w("decoder.lstm_proj.weight"), h), floats("decoder.lstm_gate_m.g")[0]));
        p = linear(p, "joiner.decoder_proj");
        ggml_cgraph * g = ggml_new_graph_custom(ctx, 64, false);
        for (ggml_tensor * t : { h, c, p }) { ggml_set_output(t); ggml_build_forward_expand(g, t); }
        run(g, alloc_step.get(), 1);
        const auto read = [](const ggml_tensor * t) { return std::vector<float>((const float *) t->data, (const float *) t->data + ggml_nelements(t)); };
        return { token, read(h), read(c), read(p) };
    }

    // scores of every token and of every length
    void score(const float * frame, const state & s, std::vector<float> & by_token, std::vector<float> & by_length) {
        const building b(*this, 64);
        std::vector<float> sum(n_join);
        for (int64_t i = 0; i < n_join; i++) { sum[i] = std::tanh(frame[i] + s.projected[i]); }
        ggml_tensor * x = give(n_join, 1, 1, std::move(sum)), * t = linear(x, "joiner.output_linear"), * d = linear(x, "joiner.duration_linear");
        ggml_cgraph * g = ggml_new_graph_custom(ctx, 64, false);
        for (ggml_tensor * o : { t, d }) { ggml_set_output(o); ggml_build_forward_expand(g, o); }
        run(g, alloc_step.get(), 1);
        by_token.assign((const float *) t->data, (const float *) t->data + ggml_nelements(t));
        by_length.assign((const float *) d->data, (const float *) d->data + ggml_nelements(d));
    }

    // Beam search over (token, length) pairs: a token may skip frames, so the texts stand at different frames and the ones furthest behind go first. Equal texts at one frame are one
    void search(const std::vector<float> & frames, int64_t n_frames, state & before, std::vector<int32_t> & said) {
        struct word { int32_t id; std::shared_ptr<word> last; };
        struct guess { std::shared_ptr<guess> from; int32_t token; std::optional<state> is; }; // what follows a text, computed when it is asked for
        struct text { std::shared_ptr<word> last; uint64_t hash = 0; double score = 0; int64_t frame = 0; int symbols = 0; std::shared_ptr<guess> next; };
        const auto state_of = [&](const text & t) -> const state & {
            guess & g = *t.next;
            if (!g.is) { g.is = after(*g.from->is, g.token); g.from.reset(); }
            return *g.is;
        };
        const auto merge = [](std::vector<text> & pool, text t) {
            for (text & o : pool) {
                if (o.frame != t.frame || o.hash != t.hash) { continue; }
                const double hi = std::max(o.score, t.score), lo = std::min(o.score, t.score);
                if (t.score > o.score) { o = std::move(t); }
                o.score = hi + std::log1p(std::exp(lo - hi));
                return;
            }
            pool.push_back(std::move(t));
        };
        const auto total = [](const std::vector<float> & v, const std::vector<bool> * ok) {
            float top = NONE;
            double sum = 0;
            for (size_t i = 0; i < v.size(); i++) { if (!ok || (*ok)[i]) { top = std::max(top, v[i]); } }
            for (size_t i = 0; i < v.size(); i++) { if (!ok || (*ok)[i]) { sum += std::exp((double) v[i] - top); } }
            return top + std::log(sum);
        };
        const auto better = [](const text & a, const text & b) { return a.score > b.score; };
        std::vector<text> beam(1);
        beam[0].next = std::make_shared<guess>(guess { nullptr, before.token, before });
        std::vector<float> by_token, by_length;
        for (;;) {
            int64_t frame = n_frames;
            for (const text & t : beam) { frame = std::min(frame, t.frame); }
            if (frame == n_frames) { break; }
            const auto split = std::stable_partition(beam.begin(), beam.end(), [&](const text & t) { return t.frame == frame; });
            std::vector<text> here(std::make_move_iterator(beam.begin()), std::make_move_iterator(split));
            beam.erase(beam.begin(), split);
            while (!here.empty()) {
                const auto top = std::min_element(here.begin(), here.end(), better);
                const text t = std::move(*top);
                here.erase(top);
                const auto ahead = std::partition(beam.begin(), beam.end(), [&](const text & o) { return better(o, t); });
                if (ahead - beam.begin() >= N_BEAM) { beam.erase(ahead, beam.end()); break; }
                score(frames.data() + frame * n_join, state_of(t), by_token, by_length);
                const double sum_token = total(by_token, &allowed), sum_length = total(by_length, nullptr);
                if (!std::isfinite(sum_token) || !std::isfinite(sum_length)) { throw std::runtime_error("the speech model computed no numbers"); }
                std::vector<int32_t> ids;
                for (size_t i = 0; i < allowed.size(); i++) { if (allowed[i]) { ids.push_back(i); } }
                const size_t n = std::min<size_t>(ids.size(), N_BEAM + 1); // one more: a blank of length 0 and one of length 1 are the same text
                std::partial_sort(ids.begin(), ids.begin() + n, ids.end(), [&](int32_t a, int32_t b) { return by_token[a] > by_token[b]; });
                for (size_t i = 0; i < n; i++) {
                    const bool empty = ids[i] == blank;
                    const auto next = empty ? t.next : std::make_shared<guess>(guess { t.next, ids[i], std::nullopt });
                    for (size_t len = 0; len < by_length.size(); len++) {
                        text c = t;
                        c.score += by_token[ids[i]] - sum_token + by_length[len] - sum_length;
                        int64_t step = len;
                        if (empty) {
                            step = std::max<int64_t>(step, 1);
                        } else {
                            c.last = std::make_shared<word>(word { ids[i], t.last });
                            c.hash = (t.hash ^ (uint64_t) ids[i]) * 0x9E3779B97F4A7C15ull;
                            c.hash ^= c.hash >> 32;
                            c.next = next;
                            if (step == 0 && t.symbols + 1 == MAX_SYMBOLS) { step = 1; }
                        }
                        c.symbols = step == 0 ? t.symbols + 1 : 0;
                        c.frame   = std::min(frame + step, n_frames);
                        merge(step == 0 ? here : beam, std::move(c));
                    }
                }
            }
        }
        const text & best = *std::min_element(beam.begin(), beam.end(), better);
        before = state_of(best);
        const size_t at = said.size();
        for (const word * t = best.last.get(); t; t = t->last.get()) { said.push_back(t->id); }
        std::reverse(said.begin() + at, said.end());
    }

    std::string read(const std::vector<float> & pcm, const std::string & tag) {
        std::lock_guard<std::mutex> lock(busy);
        std::string base = tag.substr(0, tag.find_first_of("-_"));
        std::transform(base.begin(), base.end(), base.begin(), [](unsigned char c) { return std::tolower(c); });
        language = std::find(languages.begin(), languages.end(), base) == languages.end() ? 0 : std::find(languages.begin(), languages.end(), base) - languages.begin();
        // its own pieces, and the English ones: English words stand in every language
        const auto first = tokens.begin() + n_shared + language * n_own;
        const int64_t own = std::all_of(first, first + n_own, [](const std::string & t) { return piece_of(t).empty(); }) ? 0 : language; // a language without pieces uses those of the first
        allowed.assign(tokens.size(), false);
        for (size_t i = 0; i < tokens.size(); i++) {
            const int64_t of = ((int64_t) i - n_shared) / n_own;
            allowed[i] = ((int64_t) i < n_shared || of == own || languages[of] == "en") && piece_of(tokens[i]) != "\"";
        }
        state s = after({ (int32_t) blank, std::vector<float>(n_dec), std::vector<float>(n_dec), {} }, blank);
        std::vector<int32_t> said;
        for (int64_t from = 0, n = pcm.size(); from < n;) {
            int64_t to = n;
            if (n - from > MAX_SPAN) { // cut where it is quietest in the last 5 s; the search goes on behind it
                double least = std::numeric_limits<double>::infinity();
                for (int64_t at = from + MAX_SPAN - QUIET_SEARCH; at + QUIET_WIN <= from + MAX_SPAN; at += QUIET_WIN) {
                    double e = 0;
                    for (int64_t i = at; i < at + QUIET_WIN; i++) { e += (double) pcm[i] * pcm[i]; }
                    if (e < least) { least = e; to = at; }
                }
            }
            int64_t n_frames = 0;
            const std::vector<float> frames = encode(pcm.data() + from, to - from, n_frames);
            search(frames, n_frames, s, said);
            from = to;
        }
        std::string res;
        for (int32_t id : said) { res += piece_of(tokens[id]); }
        for (size_t at; (at = res.find("\xE2\x96\x81")) != std::string::npos;) { res.replace(at, 3, " "); }
        const size_t a = res.find_first_not_of(' '), b = res.find_last_not_of(" ,:;-");
        return a == std::string::npos || b == std::string::npos || b < a ? "" : res.substr(a, b + 1 - a);
    }
};

bool hear_reads_fork(const std::string & path) {
    const gguf_context_ptr g(gguf_init_from_file(path.c_str(), { true, nullptr }));
    const auto key = g ? gguf_find_key(g.get(), "audiocpp.model_spec.family") : -1;
    return key >= 0 && gguf_get_kv_type(g.get(), key) == GGUF_TYPE_STRING && std::string(gguf_get_val_str(g.get(), key)) == "tinyasr";
}

std::shared_ptr<hear_model_fork> hear_load_fork(const std::string & path) { return std::make_shared<hear_model_fork>(path); }
std::vector<std::string> hear_languages_fork(const hear_model_fork & model) { return model.languages; }
std::string hear_fork(hear_model_fork & model, const std::vector<float> & pcm, const std::string & language) { return pcm.empty() ? "" : model.read(pcm, language); }
