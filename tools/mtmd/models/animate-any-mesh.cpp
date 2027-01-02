#include "../mtmd-gen-image.h"
#include "../mesh-follow-fork.h"

#include <chrono>

// AnimateAnyMesh (github.com/JarrentWu1031/AnimateAnyMesh): a mesh of any kind and a sentence become 16 frames of where its points go. An encoder reads the points and who is beside whom, a network
// makes from noise how some of them move, and a decoder says it of all. What its encoder makes of a motion is left out: a mesh that stands still has none. What needs no network: mesh-follow-fork.h

static constexpr float AAM_EPS = 1e-5f;
static constexpr int   AAM_LATENT = 32, AAM_TEXT = 77, AAM_WAVES = 24, AAM_FLOW_HEADS = 8;
static constexpr float AAM_STILL_MEAN = 0.205227330327034f, AAM_STILL_SPREAD = 9.064417839050293f, AAM_MOVING_MEAN = 0.95684415102005f, AAM_MOVING_SPREAD = 6.397393703460693f;
static const std::string AAM_MESH = "aam_mesh.", AAM_FLOW = "aam_flow.";

using aam = mtmd_graph_aam;
namespace mf = mesh_follow;

// q: [width, rows, passes]
static ggml_tensor * aam_attention(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, int n_heads, ggml_tensor * mask = nullptr) {
    const auto heads = [&](ggml_tensor * x) { return ggml_permute(ctx, ggml_reshape_4d(ctx, x, x->ne[0] / n_heads, n_heads, x->ne[1], x->ne[2]), 0, 2, 1, 3); };
    const auto half  = [&](ggml_tensor * x) { return ggml_cast(ctx, heads(x), GGML_TYPE_F16); };
    ggml_tensor * out = ggml_flash_attn_ext(ctx, heads(q), half(k), half(v), mask, 1.0f / std::sqrt((float) q->ne[0] / n_heads), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return ggml_reshape_3d(ctx, out, out->ne[0] * out->ne[1], q->ne[1], q->ne[2]);
}

ggml_tensor * aam::matrix(const std::string & name, ggml_tensor * x) const { return ggml_mul_mat(ctx0, weight(name + ".weight"), x); }

ggml_tensor * aam::gated(const std::string & name, ggml_tensor * x) const {
    x = linear(name + ".0", x);
    const int64_t n = x->ne[0] / 2;
    const auto part = [&](int i) { return ggml_cont(ctx0, ggml_view_2d(ctx0, x, n, x->ne[1], x->nb[1], i * n * x->nb[0])); };
    return linear(name + ".2", ggml_mul(ctx0, part(0), ggml_gelu_erf(ctx0, part(1))));
}

// one head, norms in front
ggml_tensor * aam::ask(const std::string & name, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask) const {
    return linear(name + ".fn.to_out", aam_attention(ctx0, matrix(name + ".fn.to_q", normed(name + ".norm_q", q, AAM_EPS)), matrix(name + ".fn.to_k", normed(name + ".norm_k", k, AAM_EPS)),
        matrix(name + ".fn.to_v", normed(name + ".norm_v", v, AAM_EPS)), 1, mask));
}

ggml_cgraph * aam::build_points(int n) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        ggml_tensor * x = linear(AAM_MESH + "point_embed.mlp", input(GGML_TYPE_F32, "inp_points", 2 * AAM_WAVES + 3, n)), * mask = input(GGML_TYPE_F16, "inp_mask", n, n);
        out = ggml_add(ctx0, x, ask(AAM_MESH + "neighbor_layers.0", x, x, x, mask));
    });
    return finish(out);
}

ggml_cgraph * aam::build_still(int n, int n_some) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        ggml_tensor * all = input(GGML_TYPE_F32, "inp_points", n_width, n), * x = ggml_get_rows(ctx0, all, input(GGML_TYPE_I32, "inp_some", n_some));
        for (int il = 0; has(AAM_MESH + "enc_blocks." + std::to_string(il) + ".0.attn.to_q.weight"); il++) {
            const std::string name = AAM_MESH + "enc_blocks." + std::to_string(il) + ".", top = name + "0.attn.";
            x = ggml_add(ctx0, x, linear(top + "to_out1", aam_attention(ctx0, matrix(top + "to_q", normed(name + "0.norm_q", x, AAM_EPS)), matrix(top + "to_k", normed(name + "0.norm_k", all, AAM_EPS)),
                matrix(top + "to_v1", normed(name + "0.norm_v1", all, AAM_EPS)), 1)));
            x = ggml_add(ctx0, x, gated(name + "1.ffn.ffn1", normed(name + "1.norm1", x, AAM_EPS)));
        }
        out = linear(AAM_MESH + "mean_fc_x0", x);
    });
    return finish(out);
}

ggml_cgraph * aam::build_flow(int n_some) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        static constexpr int n_passes = 2; // with the sentence, without it
        const auto mlp = [&](const std::string & name, ggml_tensor * x) { return linear(name + ".c_proj", ggml_gelu_erf(ctx0, linear(name + ".c_fc", x))); };
        ggml_tensor * x = linear(AAM_FLOW + "input_proj", ggml_concat(ctx0, input(GGML_TYPE_F32, "inp_still", AAM_LATENT, n_some), input(GGML_TYPE_F32, "inp_moving", AAM_LATENT, n_some), 0));
        const int64_t width = x->ne[0];
        ggml_tensor * time = ggml_silu(ctx0, mlp(AAM_FLOW + "time_embed", input(GGML_TYPE_F32, "inp_time", width)));
        ggml_tensor * words = weight(AAM_FLOW + "clip_token_mlp.weight"), * text = linear(AAM_FLOW + "clip_token_mlp", input(GGML_TYPE_F32, "inp_text", words->ne[0], AAM_TEXT));
        x    = normed(AAM_FLOW + "ln_pre", ggml_repeat_4d(ctx0, x, width, n_some, n_passes, 1), AAM_EPS);
        text = normed(AAM_FLOW + "ln_pre_text", ggml_concat(ctx0, text, ggml_scale(ctx0, text, 0.0f), 2), AAM_EPS);
        const auto changed = [&](ggml_tensor * y, ggml_tensor * shift, ggml_tensor * scale) { return ggml_add(ctx0, ggml_add(ctx0, y, ggml_mul(ctx0, y, scale)), shift); };
        const auto rows = [&](ggml_tensor * y, int from, int n) { return ggml_view_3d(ctx0, y, y->ne[0], n, n_passes, y->nb[1], y->nb[2], from * y->nb[1]); };
        for (int il = 0; has(AAM_FLOW + "backbone.resblocks." + std::to_string(il) + ".attn.c_qkv.weight"); il++) {
            const std::string name = AAM_FLOW + "backbone.resblocks." + std::to_string(il) + ".";
            const auto how = [&](const char * what) {
                ggml_tensor * all = linear(name + what, time);
                std::vector<ggml_tensor *> res;
                for (int i = 0; i < 6; i++) { res.push_back(ggml_view_1d(ctx0, all, width, i * width * all->nb[0])); }
                return res;
            };
            const auto hx = how("adaln_x.linear"), ht = how("adaln_text.linear");
            ggml_tensor * all = linear(name + "attn.c_qkv", ggml_concat(ctx0, changed(ggml_norm(ctx0, x, 1e-6f), hx[0], hx[1]), changed(ggml_norm(ctx0, text, 1e-6f), ht[0], ht[1]), 1));
            const int64_t head = width / AAM_FLOW_HEADS, n = all->ne[1]; // what belongs to a head lies together
            all = ggml_reshape_4d(ctx0, all, 3 * head, AAM_FLOW_HEADS, n, n_passes);
            const auto part = [&](int i) { return ggml_cont_3d(ctx0, ggml_view_4d(ctx0, all, head, AAM_FLOW_HEADS, n, n_passes, all->nb[1], all->nb[2], all->nb[3], i * head * all->nb[0]), width, n, n_passes); };
            ggml_tensor * a = linear(name + "attn.c_proj", aam_attention(ctx0, part(0), part(1), part(2), AAM_FLOW_HEADS));
            x    = ggml_add(ctx0, x,    ggml_mul(ctx0, rows(a, 0, n_some), hx[2]));
            text = ggml_add(ctx0, text, ggml_mul(ctx0, rows(a, n_some, AAM_TEXT), ht[2]));
            ggml_tensor * m = mlp(name + "mlp", ggml_concat(ctx0, changed(normed(name + "ln_x", x, AAM_EPS), hx[3], hx[4]), changed(normed(name + "ln_text", text, AAM_EPS), ht[3], ht[4]), 1));
            x    = ggml_add(ctx0, x,    ggml_mul(ctx0, rows(m, 0, n_some), hx[5]));
            text = ggml_add(ctx0, text, ggml_mul(ctx0, rows(m, n_some, AAM_TEXT), ht[5]));
        }
        x   = linear(AAM_FLOW + "output_proj", normed(AAM_FLOW + "ln_post", x, AAM_EPS));
        out = ggml_cont(ctx0, ggml_view_3d(ctx0, x, AAM_LATENT, n_some, n_passes, x->nb[1], x->nb[2], AAM_LATENT * x->nb[0]));
    });
    return finish(out);
}

ggml_cgraph * aam::build_ways(int n, int n_some) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        ggml_tensor * x = linear(AAM_MESH + "proj_x0", input(GGML_TYPE_F32, "inp_still", AAM_LATENT, n_some)), * y = linear(AAM_MESH + "proj_xt", input(GGML_TYPE_F32, "inp_moving", AAM_LATENT, n_some));
        for (int il = 0; has(AAM_MESH + "dec_blocks." + std::to_string(il) + ".0.attn.to_q.weight"); il++) {
            static constexpr int n_heads = 8;
            const std::string name = AAM_MESH + "dec_blocks." + std::to_string(il) + ".", top = name + "0.attn.";
            ggml_tensor * q = matrix(top + "to_q", normed(name + "0.norm_q", x, AAM_EPS)), * k = matrix(top + "to_k", normed(name + "0.norm_k", x, AAM_EPS));
            ggml_tensor * a = linear(top + "to_out1", aam_attention(ctx0, q, k, matrix(top + "to_v1", normed(name + "0.norm_v1", x, AAM_EPS)), n_heads));
            ggml_tensor * b = linear(top + "to_out2", aam_attention(ctx0, q, k, matrix(top + "to_v2", normed(name + "0.norm_v2", y, AAM_EPS)), n_heads));
            x = ggml_add(ctx0, x, a);
            y = ggml_add(ctx0, y, b);
            x = ggml_add(ctx0, x, gated(name + "1.ffn.ffn1", normed(name + "1.norm1", x, AAM_EPS)));
            y = ggml_add(ctx0, y, gated(name + "1.ffn.ffn2", normed(name + "1.norm2", y, AAM_EPS)));
        }
        out = linear(AAM_MESH + "to_outputs", ask(AAM_MESH + "decoder_final_ca", linear(AAM_MESH + "fc_query", input(GGML_TYPE_F32, "inp_points", n_width, n)), x, y, nullptr));
    });
    return finish(out);
}

//
// mtmd_gen_image_runner
//

bool mtmd_gen_image_runner::moves_meshes() const { return model.cbx_tensors.count("v.gen.aam_mesh.to_outputs.weight") > 0; }

template <typename T> static std::pair<const void *, size_t> aam_raw(const std::vector<T> & v) { return { v.data(), v.size() * sizeof(T) }; }

// the points of a mesh at each frame, the first one is as they are given
bool mtmd_gen_image_runner::make_moves(const std::string & prompt, const std::vector<std::array<float, 3>> & given, const std::vector<uint8_t> & strangers, int n_steps, float guidance, uint64_t seed, const std::function<bool(int, int)> & step,
        std::vector<std::vector<std::array<float, 3>>> & frames) {
    const auto t0 = std::chrono::steady_clock::now();
    const int n = (int) given.size(), n_some = std::max(512, n / 8);
    std::array<float, 3> least = given.at(0), most = least, middle;
    for (const auto & v : given) { for (int c = 0; c < 3; c++) { least[c] = std::min(least[c], v[c]); most[c] = std::max(most[c], v[c]); } }
    const float size = std::max({ most[0] - least[0], most[1] - least[1], most[2] - least[2] }) / 2;
    if (!(size > 0.0f) || !std::isfinite(size)) { LOG_ERR("%s: the mesh has no size\n", __func__); return false; }
    for (int c = 0; c < 3; c++) { middle[c] = (least[c] + most[c]) / 2; }

    const auto of = [&](const std::function<ggml_cgraph * (aam &)> & build) {
        return [this, build]() {
            auto g = std::make_unique<aam>(weights);
            set_lanes(*g);
            ggml_cgraph * gf = build(*g);
            graph = std::move(g);
            return gf;
        };
    };
    std::vector<float> text;
    {
        static constexpr int n_places = mtmd_graph_clip::n_places;
        auto words = mtmd_gen_image_clip_tokens(prompt);
        if (words.size() > n_places - 2) { LOG_WRN("%s: the sentence is too long, its end is not read\n", __func__); words.resize(n_places - 2); }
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
        }, { { "inp_tokens_0", aam_raw(tokens) }, { "inp_place", aam_raw(place) }, { "inp_mask", aam_raw(later) } }, text) || !mtmd_gen_image_numbers("the sentence", text)) { return false; }
    }

    std::vector<float> basis, points, still, waves;
    if (!run_part(AAM_POINTS, "tables", [&]() {
        auto g = std::make_unique<mtmd_graph_gemx>(weights);
        set_lanes(*g);
        ggml_cgraph * gf = g->build_tables({ AAM_MESH + "point_embed.basis" });
        graph = std::move(g);
        return gf;
    }, {}, basis)) { return false; }
    for (const auto & v : given) {
        std::array<float, 3> p;
        for (int c = 0; c < 3; c++) { p[c] = (v[c] - middle[c]) / size; }
        std::array<float, AAM_WAVES> at;
        for (int i = 0; i < AAM_WAVES; i++) { at[i] = p[0] * basis[i] + p[1] * basis[AAM_WAVES + i] + p[2] * basis[2 * AAM_WAVES + i]; }
        for (float x : at) { waves.push_back(std::sin(x)); }
        for (float x : at) { waves.push_back(std::cos(x)); }
        waves.insert(waves.end(), p.begin(), p.end());
    }
    {
        std::vector<ggml_fp16_t> mask(strangers.size());
        const ggml_fp16_t none = ggml_fp32_to_fp16(-INFINITY), all = ggml_fp32_to_fp16(0.0f);
        for (size_t i = 0; i < mask.size(); i++) { mask[i] = strangers[i] ? none : all; }
        if (!run_part(AAM_POINTS, std::to_string(n) + " points", of([n](aam & g) { return g.build_points(n); }), { { "inp_points", aam_raw(waves) }, { "inp_mask", aam_raw(mask) } }, points) || !mtmd_gen_image_numbers("the points", points)) { return false; }
    }
    auto some = mf::far_apart(points, aam::n_width, n_some);
    std::mt19937_64 draw(seed);
    some[0] = (int32_t) (draw() % n); // the first one stands for none where it was trained, and another takes its place
    while ((int) some.size() < n_some) { some.push_back((int32_t) (draw() % n)); }
    if (!run_part(AAM_POINTS, std::to_string(n_some) + " of them", of([n, n_some](aam & g) { return g.build_still(n, n_some); }), { { "inp_points", aam_raw(points) }, { "inp_some", aam_raw(some) } }, still)
        || !mtmd_gen_image_numbers("the mesh", still)) { return false; }

    std::vector<float> even = still, x = mtmd_gen_image_philox(seed, still.size()), v;
    for (float & a : even) { a = (a - AAM_STILL_MEAN) / AAM_STILL_SPREAD; }
    const auto speed = [&](const std::vector<float> & at, float t) {
        const int n_wave = model.hparams.n_embd;
        std::vector<float> time(n_wave);
        for (int i = 0; i < n_wave / 2; i++) { const float a = t * std::exp(-std::log(10000.0f) * i / (n_wave / 2)); time[i] = std::cos(a); time[n_wave / 2 + i] = std::sin(a); }
        if (!run_part(AAM_NETWORK, std::to_string(n_some) + " points", of([n_some](aam & g) { return g.build_flow(n_some); }), { { "inp_still", aam_raw(even) }, { "inp_moving", aam_raw(at) }, { "inp_time", aam_raw(time) }, { "inp_text", aam_raw(text) } }, v)
            || !mtmd_gen_image_numbers("the motion", v)) { return false; }
        for (size_t i = 0; i < at.size(); i++) { v[i] = v[at.size() + i] + guidance * (v[i] - v[at.size() + i]); }
        return true;
    };
    for (int i = 0; i < n_steps; i++) { // half a step tells the speed of the whole one
        if (!speed(x, (float) i / n_steps)) { return false; }
        std::vector<float> half = x;
        for (size_t k = 0; k < x.size(); k++) { half[k] += v[k] * 0.5f / n_steps; }
        if (!speed(half, (i + 0.5f) / n_steps)) { return false; }
        for (size_t k = 0; k < x.size(); k++) { x[k] += v[k] / n_steps; }
        if (step && !step(i + 1, n_steps)) { return false; }
    }
    for (float & a : x) { a = a * AAM_MOVING_SPREAD + AAM_MOVING_MEAN; }
    std::vector<float> ways;
    if (!run_part(AAM_POINTS, "ways of " + std::to_string(n), of([n, n_some](aam & g) { return g.build_ways(n, n_some); }), { { "inp_still", aam_raw(still) }, { "inp_moving", aam_raw(x) }, { "inp_points", aam_raw(points) } }, ways)
        || !mtmd_gen_image_numbers("the ways", ways)) { return false; }
    frames.assign(mf::n_frames, given);
    for (int f = 0; f < mf::n_frames; f++) { for (int i = 0; i < n; i++) { for (int c = 0; c < 3; c++) { frames[f][i][c] += ways[(size_t) i * 3 * mf::n_frames + 3 * f + c] * size; } } }
    LOG_INF("%s: %d points, %d steps in %.1f s\n", __func__, n, n_steps, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}
