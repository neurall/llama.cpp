#include "../mtmd-gen-image.h"
#include "../sentence-motion-fork.h"

#include <chrono>
#include <cmath>

// HY-Motion 1.0 (github.com/Tencent-Hunyuan/HY-Motion-1.0): a sentence becomes the motion of a person. A network of the kind of HunyuanVideo with a row for each frame, which reads the
// sentence through Qwen3 8B and what it means as a whole through CLIP. What stands behind it: sentence-motion-fork.h

static constexpr float TOLD_EPS     = 1e-6f;
static constexpr int   TOLD_HEAD    = 64;
static constexpr float TOLD_SMALL_V = 1.0f / 16.0f; // values of the attention go through half precision
static const std::string TOLD = "told.";

using told = mtmd_graph_hymotion;
namespace sm = sentence_motion;

ggml_tensor * told::attend(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask) const { // [head, heads, rows, passes]
    const auto half = [&](ggml_tensor * x) { return ggml_cast(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3), GGML_TYPE_F16); };
    ggml_tensor * out = ggml_flash_attn_ext(ctx0, ggml_permute(ctx0, q, 0, 2, 1, 3), half(k), half(ggml_scale(ctx0, v, TOLD_SMALL_V)), mask, 1.0f / std::sqrt((float) TOLD_HEAD), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return ggml_scale(ctx0, ggml_reshape_3d(ctx0, out, out->ne[0] * out->ne[1], q->ne[2], q->ne[3]), 1.0f / TOLD_SMALL_V);
}

ggml_tensor * told::mlp(const std::string & name, ggml_tensor * x, bool silu) const {
    x = linear(name + ".fc1", x);
    return linear(name + ".fc2", silu ? ggml_silu(ctx0, x) : ggml_gelu(ctx0, x));
}

ggml_cgraph * told::build(int n, int n_text) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        static constexpr int n_passes = 2; // without the sentence, with it
        ggml_tensor * mask = input(GGML_TYPE_F16, "inp_mask", n + n_text, n + n_text), * pos = input(GGML_TYPE_I32, "inp_pos", n + n_text);
        const auto both = [&](ggml_tensor * a) { return ggml_repeat_4d(ctx0, a, a->ne[0], a->ne[1], n_passes, 1); };
        ggml_tensor * x = both(linear(TOLD + "input_encoder", input(GGML_TYPE_F32, "inp_motion", sm::n_values, n)));
        const int64_t n_embd = x->ne[0], n_heads = n_embd / TOLD_HEAD;
        const auto time = [&](const std::string & name, const char * inp) { return linear(name + ".blocks.2", ggml_silu(ctx0, linear(name + ".blocks.0", input(GGML_TYPE_F32, inp, n_embd)))); };
        const auto two  = [&](const std::string & name, ggml_tensor * y) { return linear(name + ".linears.2", ggml_silu(ctx0, linear(name + ".linears.0", y))); };
        ggml_tensor * none = weight(TOLD + "null_vtxt_feat"), * silent = weight(TOLD + "null_ctxt_input");
        ggml_tensor * whole = ggml_concat(ctx0, ggml_reshape_3d(ctx0, none, none->ne[0], 1, 1), input(GGML_TYPE_F32, "inp_whole", none->ne[0], 1, 1), 2);
        ggml_tensor * c = ggml_silu(ctx0, ggml_add(ctx0, two(TOLD + "vtxt_encoder", whole), time(TOLD + "timestep_encoder", "inp_time")));
        const auto parts_of = [&](const std::string & name, ggml_tensor * how, int k) { // [n_embd, 1, passes] each
            ggml_tensor * all = linear(name, how);
            std::vector<ggml_tensor *> res;
            for (int i = 0; i < k; i++) { res.push_back(ggml_view_3d(ctx0, all, n_embd, 1, n_passes, all->nb[1], all->nb[2], i * n_embd * all->nb[0])); }
            return res;
        };
        const auto changed = [&](ggml_tensor * y, ggml_tensor * shift, ggml_tensor * scale) { y = ggml_norm(ctx0, y, TOLD_EPS); return ggml_add(ctx0, ggml_add(ctx0, y, ggml_mul(ctx0, y, scale)), shift); };
        const auto heads = [&](ggml_tensor * qkv, int i) { return ggml_cont(ctx0, ggml_view_4d(ctx0, qkv, TOLD_HEAD, n_heads, qkv->ne[1], n_passes, TOLD_HEAD * qkv->nb[0], qkv->nb[1], qkv->nb[2], i * n_embd * qkv->nb[0])); };
        const auto rms   = [&](const std::string & name, ggml_tensor * y) { return ggml_mul(ctx0, ggml_rms_norm(ctx0, y, TOLD_EPS), weight(name + ".weight")); };
        const auto turned = [&](ggml_tensor * y) { return ggml_rope_ext(ctx0, y, pos, nullptr, TOLD_HEAD, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f); };
        const auto rows  = [&](ggml_tensor * y, int from, int k) { return ggml_view_3d(ctx0, y, y->ne[0], k, n_passes, y->nb[1], y->nb[2], from * y->nb[1]); };

        // the sentence
        ggml_tensor * text = input(GGML_TYPE_F32, "inp_text", silent->ne[0], n_text, 1);
        text = linear(TOLD + "ctxt_encoder", ggml_concat(ctx0, ggml_repeat_4d(ctx0, silent, silent->ne[0], n_text, 1, 1), text, 2));
        {
            const std::string top = TOLD + "text_refiner.";
            ggml_tensor * mean = ggml_reshape_3d(ctx0, ggml_mean(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, text, 1, 0, 2, 3))), n_embd, 1, n_passes);
            ggml_tensor * how = ggml_silu(ctx0, ggml_add(ctx0, two(top + "context_encoder", mean), time(top + "timestep_encoder", "inp_time_text")));
            text = linear(top + "input_embedder", text);
            for (int il = 0; has(top + "individual_token_refiner.blocks." + std::to_string(il) + ".norm1.weight"); il++) {
                const std::string name = top + "individual_token_refiner.blocks." + std::to_string(il) + ".";
                const auto gates = parts_of(name + "adaLN_modulation.linear", how, 2);
                ggml_tensor * qkv = linear(name + "self_attn_qkv", normed(name + "norm1", text, TOLD_EPS));
                ggml_tensor * a = attend(normed(name + "self_attn_q_norm", heads(qkv, 0), TOLD_EPS), normed(name + "self_attn_k_norm", heads(qkv, 1), TOLD_EPS), heads(qkv, 2), nullptr);
                text = ggml_add(ctx0, text, ggml_mul(ctx0, linear(name + "self_attn_proj", a), gates[0]));
                text = ggml_add(ctx0, text, ggml_mul(ctx0, mlp(name + "mlp", normed(name + "norm2", text, TOLD_EPS), true), gates[1]));
            }
        }
        for (int il = 0; has(TOLD + "double_blocks." + std::to_string(il) + ".motion_qkv.weight"); il++) {
            struct side { std::string name; ggml_tensor *& x; std::vector<ggml_tensor *> how; ggml_tensor * q, * k, * v; };
            const std::string name = TOLD + "double_blocks." + std::to_string(il) + ".";
            side sides[2] = { { name + "motion_", x, {}, nullptr, nullptr, nullptr }, { name + "text_", text, {}, nullptr, nullptr, nullptr } };
            for (auto & s : sides) {
                s.how = parts_of(s.name + "mod.linear", c, 6);
                ggml_tensor * qkv = linear(s.name + "qkv", changed(s.x, s.how[0], s.how[1]));
                s.q = rms(s.name + "q_norm", heads(qkv, 0)); s.k = rms(s.name + "k_norm", heads(qkv, 1)); s.v = heads(qkv, 2);
            }
            ggml_tensor * a = attend(turned(ggml_concat(ctx0, sides[0].q, sides[1].q, 2)), turned(ggml_concat(ctx0, sides[0].k, sides[1].k, 2)), ggml_concat(ctx0, sides[0].v, sides[1].v, 2), mask);
            for (auto & s : sides) {
                const bool first = &s == sides;
                s.x = ggml_add(ctx0, s.x, ggml_mul(ctx0, linear(s.name + "out_proj", rows(a, first ? 0 : n, first ? n : n_text)), s.how[2]));
                s.x = ggml_add(ctx0, s.x, ggml_mul(ctx0, mlp(s.name + "mlp", changed(s.x, s.how[3], s.how[4]), false), s.how[5]));
            }
        }
        x = ggml_concat(ctx0, x, text, 1);
        for (int il = 0; has(TOLD + "single_blocks." + std::to_string(il) + ".linear1.weight"); il++) {
            const std::string name = TOLD + "single_blocks." + std::to_string(il) + ".";
            const auto how = parts_of(name + "modulation.linear", c, 3);
            ggml_tensor * all = linear(name + "linear1", changed(x, how[0], how[1]));
            ggml_tensor * a = attend(turned(rms(name + "q_norm", heads(all, 0))), turned(rms(name + "k_norm", heads(all, 1))), heads(all, 2), mask);
            ggml_tensor * m = ggml_gelu(ctx0, ggml_cont(ctx0, ggml_view_3d(ctx0, all, all->ne[0] - 3 * n_embd, all->ne[1], n_passes, all->nb[1], all->nb[2], 3 * n_embd * all->nb[0])));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, linear(name + "linear2", ggml_concat(ctx0, a, m, 0)), how[2]));
        }
        const auto last = parts_of(TOLD + "final_layer.adaLN_modulation.linear", c, 2);
        out = linear(TOLD + "final_layer.linear", changed(rows(x, 0, n), last[0], last[1])); // [n_values, n, passes]
    });
    return finish(out);
}

//
// mtmd_gen_image_runner
//

bool mtmd_gen_image_runner::moves_as_told() const { return model.cbx_tensors.count("v.gen.told.figure.v_template") > 0; }

template <typename T> static std::pair<const void *, size_t> told_raw(const std::vector<T> & v) { return { v.data(), v.size() * sizeof(T) }; }

// of a place in the noise, width values: cosines, then sines
static std::vector<float> told_waves(float t, int width) {
    std::vector<float> res(width);
    for (int i = 0; i < width / 2; i++) {
        const float a = t * std::exp(-std::log(10000.0f) * i / (width / 2));
        res[i] = std::cos(a); res[width / 2 + i] = std::sin(a);
    }
    return res;
}

bool mtmd_gen_image_runner::make_told(const std::string & prompt, const float * rows, int n_rows, int n_frames, int n_steps, float guidance, uint64_t seed, const std::function<bool(int, int)> & step, const std::string & path) {
    const auto t0 = std::chrono::steady_clock::now();
    const int n = std::clamp(n_frames, sm::n_least, sm::n_most), n_text = std::min(n_rows, sm::n_text_most);
    if (n != n_frames) { LOG_WRN("%s: this model makes %d to %d frames, 30 a second: %d became %d\n", __func__, sm::n_least, sm::n_most, n_frames, n); }
    if (n_rows > n_text) { LOG_WRN("%s: the sentence is too long, its end is not read: %d of %d rows\n", __func__, n_text, n_rows); }
    if (n_text < 1) { return false; }

    // the meaning of the sentence as a whole: the row of its end
    std::vector<float> clip;
    static constexpr int n_places = mtmd_graph_clip::n_places;
    auto words = mtmd_gen_image_clip_tokens(prompt);
    words.resize(std::min<size_t>(words.size(), n_places - 2));
    const auto tokens = mtmd_gen_image_clip_chunks(words, true);
    std::vector<int32_t> place(n_places);
    std::iota(place.begin(), place.end(), 0);
    std::vector<ggml_fp16_t> later(n_places * n_places, ggml_fp32_to_fp16(0.0f));
    for (int q = 0; q < n_places; q++) { std::fill(later.begin() + q * n_places + q + 1, later.begin() + (q + 1) * n_places, ggml_fp32_to_fp16(-INFINITY)); }
    if (!run_text("1 run", [&]() {
        auto g = std::make_unique<mtmd_graph_clip>(weights);
        set_lanes(*g);
        ggml_cgraph * gf = g->build(1);
        graph = std::move(g);
        return gf;
    }, { { "inp_tokens_0", told_raw(tokens) }, { "inp_place", told_raw(place) }, { "inp_mask", told_raw(later) } }, clip) || !mtmd_gen_image_numbers("the sentence", clip)) { return false; }
    const size_t width = clip.size() / n_places, end = (words.size() + 1) * width;
    const std::vector<float> whole(clip.begin() + end, clip.begin() + end + width);

    // the tables
    const std::vector<std::string> names = { "told.mean", "told.std", "told.figure.v_template", "told.figure.j_template", "told.figure.kintree", "told.figure.faces", "told.figure.skinIndice", "told.figure.skinWeights" };
    std::vector<float> all;
    if (!run_part(MOTION_TOLD, "tables", [&]() {
        auto g = std::make_unique<mtmd_graph_gemx>(weights);
        set_lanes(*g);
        ggml_cgraph * gf = g->build_tables(names);
        graph = std::move(g);
        return gf;
    }, {}, all)) { return false; }
    sm::numbers t;
    for (size_t i = 0, at = 0; i < names.size(); i++) {
        const size_t k = ggml_nelements(model.cbx_tensors.at("v.gen." + names[i]));
        t[names[i].substr(names[i].rfind('.') + 1)].assign(all.begin() + at, all.begin() + at + k);
        at += k;
    }
    const auto figure = sm::figure_of(t);

    const auto build = [&]() {
        auto g = std::make_unique<mtmd_graph_hymotion>(weights);
        set_lanes(*g);
        ggml_cgraph * gf = g->build(n, n_text);
        graph = std::move(g);
        return gf;
    };
    std::vector<ggml_fp16_t> mask;
    for (uint8_t h : sm::hidden_of(n, n_text)) { mask.push_back(ggml_fp32_to_fp16(h ? -INFINITY : 0.0f)); }
    std::vector<int32_t> pos(n + n_text);
    for (int i = 0; i < n + n_text; i++) { pos[i] = i < n ? i : sm::n_most + i - n; } // it learned with the sentence behind the longest motion
    const std::vector<float> text(rows, rows + (size_t) n_text * model.hparams.projection_dim);
    std::vector<float> x = mtmd_gen_image_philox(seed, (size_t) sm::n_most * sm::n_values), v;
    x.resize((size_t) n * sm::n_values);
    const int n_wave = model.hparams.n_embd;
    for (int i = 0; i < n_steps; i++) {
        const float at = (float) i / n_steps;
        const auto time = told_waves(at * 1000.0f, n_wave), time_text = told_waves(at, n_wave); // the sentence's own clock runs from 0 to 1
        if (!run_part(MOTION_TOLD, std::to_string(n) + " frames, " + std::to_string(n_text) + " rows", build, { { "inp_motion", told_raw(x) }, { "inp_text", told_raw(text) }, { "inp_whole", told_raw(whole) }, { "inp_time", told_raw(time) },
                { "inp_time_text", told_raw(time_text) }, { "inp_mask", told_raw(mask) }, { "inp_pos", told_raw(pos) } }, v) || !mtmd_gen_image_numbers("the motion", v)) { return false; }
        for (size_t k = 0; k < x.size(); k++) { x[k] += (v[k] + guidance * (v[x.size() + k] - v[k])) / n_steps; }
        if (step && !step(i + 1, n_steps)) { return false; }
    }
    const auto moves = sm::moves_of(x, t.at("mean"), t.at("std"), figure);
    LOG_INF("%s: %.1f s of motion, %d steps in %.1f s\n", __func__, n / sm::fps, n_steps, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return body_motion::write_glb(path, figure, moves, sm::names());
}
