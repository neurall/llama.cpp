#include "../mtmd-gen-image.h"
#include "../mesh-skin-fork.h"

#include <chrono>

// UniRig (github.com/VAST-AI-Research/UniRig): bones for a mesh, by the authors of SkinTokens, before it. The bones are written as the same words by another text model; how much a bone moves each
// point says a network of its own, which reads points of the mesh along curves through space, the bones, and a first guess of the answer. What needs no network: mesh-skin-fork.h

static constexpr float RIG_EPS = 1e-5f, RIG_STEM_EPS = 1e-3f;
static constexpr int   RIG_HEAD = 64, RIG_SKIN_HEADS = 16;
static const std::string AT_BONES = "rig_bones.", AT_SKIN = "rig_skin.";

using unirig = mtmd_graph_unirig;

// q, k, v: [head, heads, rows, pieces], a piece reads itself alone
static ggml_tensor * rig_attention(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v) {
    const auto half = [&](ggml_tensor * x) { return ggml_cast(ctx, ggml_permute(ctx, x, 0, 2, 1, 3), GGML_TYPE_F16); };
    ggml_tensor * a = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), half(k), half(v), nullptr, 1.0f / std::sqrt((float) q->ne[0]), 0.0f, 0.0f);
    ggml_prec_set_acc(a, GGML_PREC_F32);
    return ggml_reshape_2d(ctx, a, q->ne[0] * q->ne[1], q->ne[2] * q->ne[3]);
}

ggml_tensor * unirig::read_mesh(const std::string & top, int n_points) const {
    ggml_tensor * x = block(top + "cross_attn.", linear(top + "input_proj", input(GGML_TYPE_F32, "inp_ask", n_wave, n_ask)), linear(top + "input_proj", input(GGML_TYPE_F32, "inp_points", n_wave, n_points)));
    for (int il = 0; has(top + "self_attn.resblocks." + std::to_string(il) + ".ln_1.weight"); il++) { x = block(top + "self_attn.resblocks." + std::to_string(il) + ".", x, nullptr); }
    return normed(top + "ln_post", x, RIG_EPS);
}

ggml_cgraph * unirig::build_front(int n_points) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) { out = linear(AT_BONES + "output_proj", read_mesh(AT_BONES + "mesh_encoder.encoder.", n_points)); });
    return finish(out);
}

ggml_cgraph * unirig::build_words(mtmd_gen_image_history & history, int n_rows_front, int n_words, int n_out, int n_cells) { // OPT
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string top = AT_BONES + "transformer.model.decoder.";
        const int64_t n = n_rows_front + n_words;
        ggml_tensor * x = ggml_get_rows(ctx0, weight(top + "embed_tokens.weight"), input(GGML_TYPE_I32, "inp_words", n_words)), * places = weight(top + "embed_positions.weight");
        const int64_t width = x->ne[0], n_heads = width / RIG_HEAD;
        if (n_rows_front > 0) { x = ggml_concat(ctx0, input(GGML_TYPE_F32, "inp_front", width, n_rows_front), x, 1); }
        ggml_tensor * cells = input(GGML_TYPE_I32, "inp_cells", n), * mask = ggml_cast(ctx0, input(GGML_TYPE_F32, "inp_mask", n_cells, n), GGML_TYPE_F16);
        places = ggml_view_2d(ctx0, places, width, places->ne[1] - 2, places->nb[1], 2 * places->nb[1]); // its first two are for no text
        x = ggml_add(ctx0, x, ggml_get_rows(ctx0, places, input(GGML_TYPE_I32, "inp_pos", n)));
        for (int il = 0; has(top + "layers." + std::to_string(il) + ".fc1.weight"); il++) {
            const std::string name = top + "layers." + std::to_string(il) + ".", attn = name + "self_attn.";
            ggml_tensor * y = normed(name + "self_attn_layer_norm", x, RIG_EPS);
            auto keep = [&](const char * what) { // all rows so far, with these
                ggml_tensor *& all = history.frames[{ lane_now, name + what }];
                if (!all) { all = ggml_new_tensor_2d(history.ctx.at(lane_now), GGML_TYPE_F16, width, n_cells); }
                ggml_tensor * t = ggml_set_rows(ctx0, n_rows_front > 0 ? ggml_fill_inplace(ctx0, all, 0.0f) : all, linear(attn + what, y), cells);
                return ggml_permute(ctx0, ggml_reshape_3d(ctx0, t, RIG_HEAD, n_heads, n_cells), 0, 2, 1, 3);
            };
            ggml_tensor * q = ggml_permute(ctx0, ggml_reshape_3d(ctx0, linear(attn + "q_proj", y), RIG_HEAD, n_heads, n), 0, 2, 1, 3), * k = keep("k_proj"), * v = keep("v_proj");
            ggml_tensor * a = ggml_flash_attn_ext(ctx0, q, k, v, mask, 1.0f / std::sqrt((float) RIG_HEAD), 0.0f, 0.0f);
            ggml_prec_set_acc(a, GGML_PREC_F32);
            x = ggml_add(ctx0, x, linear(attn + "out_proj", ggml_reshape_2d(ctx0, a, width, n)));
            x = ggml_add(ctx0, x, linear(name + "fc2", ggml_relu(ctx0, linear(name + "fc1", normed(name + "final_layer_norm", x, RIG_EPS)))));
        }
        x   = ggml_cont(ctx0, ggml_view_2d(ctx0, x, width, n_out, x->nb[1], (n - n_out) * x->nb[1]));
        out = ggml_mul_mat(ctx0, weight(AT_BONES + "transformer.lm_head.weight"), normed(top + "final_layer_norm", x, RIG_EPS));
    });
    return finish(out);
}

// x reads rows, then thinks, each time with the norm behind it
ggml_tensor * unirig::ask(const std::string & name, ggml_tensor * x, ggml_tensor * rows) const {
    const auto heads = [&](ggml_tensor * y, int i) {
        const int64_t head = x->ne[0] / RIG_SKIN_HEADS;
        return ggml_view_3d(ctx0, y, head, RIG_SKIN_HEADS, y->ne[1], head * y->nb[0], y->nb[1], i * x->ne[0] * y->nb[0]);
    };
    ggml_tensor * kv = linear(name + "attention.Wkv", rows);
    ggml_tensor * a  = rig_attention(ctx0, heads(linear(name + "attention.Wq", x), 0), heads(kv, 0), heads(kv, 1));
    x = normed(name + "norm1", ggml_add(ctx0, x, linear(name + "attention.out_proj", a)), RIG_EPS);
    return normed(name + "norm2", ggml_add(ctx0, x, linear(name + "ffn.2", ggml_gelu_erf(ctx0, linear(name + "ffn.0", x)))), RIG_EPS);
}

ggml_cgraph * unirig::build_skin_rows(int n_points, int n_bones) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const auto lined = [&](const std::string & name, int i, ggml_tensor * y) { return ggml_gelu_erf(ctx0, normed(name + std::to_string(i + 1), linear(name + std::to_string(i), y), RIG_EPS)); };
        ggml_tensor * whole = lined(AT_SKIN + "out_proj.", 0, read_mesh(AT_SKIN + "global_encoder.encoder.", n_points));
        ggml_tensor * bones = input(GGML_TYPE_F32, "inp_bones", n_bone_wave, n_bones);
        for (int i : { 1, 4, 7 }) { bones = lined(AT_SKIN + "bone_encoder.bone_encoder.", i, bones); }
        ggml_tensor * rows = ggml_concat(ctx0, bones, whole, 1);
        for (int il = 0; has(AT_SKIN + "bone_encoder.attn." + std::to_string(il) + ".norm1.weight"); il++) { bones = ask(AT_SKIN + "bone_encoder.attn." + std::to_string(il) + ".", bones, rows); }

        // each point with those around it, by small cubes, and with n_piece of them along a curve
        const std::string top = AT_SKIN + "mesh_encoder.";
        ggml_tensor * p = input(GGML_TYPE_F32, "inp_values", 9, n_points), * near_ones = input(GGML_TYPE_I32, "inp_cubes_3", (int64_t) 27 * n_points);
        ggml_tensor * order[4], * back[4];
        for (int i = 0; i < 4; i++) { order[i] = input(GGML_TYPE_I32, ("inp_order_" + std::to_string(i)).c_str(), n_points); back[i] = input(GGML_TYPE_I32, ("inp_back_" + std::to_string(i)).c_str(), n_points); }
        const std::string stem = top + "embedding.stem.norm.";
        ggml_tensor * x = ggml_sub(ctx0, around(top + "embedding.stem.conv", p, input(GGML_TYPE_I32, "inp_cubes_5", (int64_t) 125 * n_points)), weight(stem + "running_mean"));
        x = ggml_div(ctx0, x, ggml_sqrt(ctx0, ggml_scale_bias(ctx0, weight(stem + "running_var"), 1.0f, RIG_STEM_EPS)));
        x = ggml_gelu_erf(ctx0, ggml_add(ctx0, ggml_mul(ctx0, x, weight(stem + "weight")), weight(stem + "bias")));
        x = ggml_add(ctx0, x, linear(top + "embedding.res_linear", p));
        static constexpr int heads_of[] = { 2, 4, 8, 16, 24 };
        for (int s = 0; has(top + "enc.enc" + std::to_string(s) + ".block0.norm1.0.weight"); s++) {
            const std::string stage = top + "enc.enc" + std::to_string(s) + ".";
            if (s > 0) { x = linear(stage + "0", x); }
            const int64_t width = x->ne[0], head = width / heads_of[s];
            for (int il = 0; has(stage + "block" + std::to_string(il) + ".norm1.0.weight"); il++) {
                const std::string name = stage + "block" + std::to_string(il) + ".";
                x = ggml_add(ctx0, x, normed(name + "cpe.2", linear(name + "cpe.1", around(name + "cpe.0", x, near_ones)), RIG_EPS));
                ggml_tensor * qkv = ggml_get_rows(ctx0, linear(name + "attn.qkv", normed(name + "norm1.0", x, RIG_EPS)), order[il % 4]);
                const auto part = [&](int i) { return ggml_cont(ctx0, ggml_view_4d(ctx0, qkv, head, heads_of[s], n_piece, n_points / n_piece, head * qkv->nb[0], qkv->nb[1], n_piece * qkv->nb[1], i * width * qkv->nb[0])); };
                ggml_tensor * a = rig_attention(ctx0, ggml_norm(ctx0, part(0), RIG_EPS), ggml_norm(ctx0, part(1), RIG_EPS), part(2));
                x = ggml_add(ctx0, x, linear(name + "attn.proj", ggml_get_rows(ctx0, a, back[il % 4])));
                x = ggml_add(ctx0, x, linear(name + "mlp.0.fc2", ggml_gelu_erf(ctx0, linear(name + "mlp.0.fc1", normed(name + "norm2.0", x, RIG_EPS)))));
            }
        }
        x    = lined(AT_SKIN + "feat_map.", 0, x);
        rows = ggml_concat(ctx0, bones, whole, 1);
        for (int il = 0; has(AT_SKIN + "mesh_bone_attn." + std::to_string(il) + ".norm1.weight"); il++) { x = ask(AT_SKIN + "mesh_bone_attn." + std::to_string(il) + ".", x, rows); }
        out = ggml_concat(ctx0, x, bones, 1);
    });
    return finish(out);
}

ggml_cgraph * unirig::build_skin(int n_points, int n_bones) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const auto heads = [&](const char * name, const char * inp, int64_t n) {
            ggml_tensor * y = linear(AT_SKIN + name, input(GGML_TYPE_F32, inp, n_skin, n));
            return ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, y, n_skin, RIG_SKIN_HEADS, n), 0, 2, 1, 3));
        };
        ggml_tensor * share = ggml_mul_mat(ctx0, heads("kmesh", "inp_bones", n_bones), heads("qmesh", "inp_rows", n_points)); // [bones, points, heads]
        share = ggml_soft_max(ctx0, ggml_scale(ctx0, share, 1.0f / std::sqrt((float) n_skin)));
        share = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, share, 1, 2, 0, 3)), RIG_SKIN_HEADS, (int64_t) n_bones * n_points); // heads first
        ggml_tensor * guess = linear(AT_SKIN + "voxel_skin_embed", input(GGML_TYPE_F32, "inp_guess", 1, (int64_t) n_bones * n_points));
        ggml_tensor * x = ggml_concat(ctx0, normed(AT_SKIN + "attn_skin_norm", share, RIG_EPS), normed(AT_SKIN + "voxel_skin_norm", guess, RIG_EPS), 0);
        x = ggml_gelu_erf(ctx0, normed(AT_SKIN + "downscale.1", linear(AT_SKIN + "downscale.0", x), RIG_EPS));
        const std::string net = AT_SKIN + "skinweight_pred.net.";
        for (int i : { 0, 3, 6, 9 }) { x = ggml_gelu_erf(ctx0, normed(net + std::to_string(i + 1), linear(net + std::to_string(i), x), RIG_EPS)); }
        out = ggml_soft_max(ctx0, ggml_reshape_2d(ctx0, linear(net + "12", x), n_bones, n_points));
    });
    return finish(out);
}

//
// mtmd_gen_image_runner
//

bool mtmd_gen_image_runner::is_unirig() const { return model.cbx_tensors.count("v.gen.rig_bones.output_proj.weight") > 0; }

template <typename T> static std::pair<const void *, size_t> rig_raw(const std::vector<T> & v) { return { v.data(), v.size() * sizeof(T) }; }

// mesh: from -1 to 1, as the joints that come out
bool mtmd_gen_image_runner::make_rig(const voxel_mesh & mesh, uint64_t seed, const std::function<bool(const char *)> & said, mesh_bones & made, std::vector<std::vector<float>> & skin) {
    namespace sk = mesh_skin;
    static constexpr int n_read = 65536, n_points = unirig::n_points, n_corners = 8192; // as it learned it
    auto of = [&](const std::function<ggml_cgraph * (unirig &)> & build) {
        return [this, build]() {
            auto g = std::make_unique<unirig>(weights);
            set_lanes(*g);
            ggml_cgraph * gf = build(*g);
            graph = std::move(g);
            return gf;
        };
    };
    if (!said("reading the mesh")) { return false; }
    std::vector<float> front;
    {
        const auto p = sk::points_of(mesh, n_read, n_corners, seed);
        if (p.at.empty()) { LOG_ERR("%s: the mesh has no surface\n", __func__); return false; }
        const auto asked = points_apart(p, unirig::n_ask, seed + 1);
        const auto a = point_waves(asked.at, asked.normals, false), b = point_waves(p.at, p.normals, false);
        if (!run_part(RIG_BONES, "the mesh", of([](unirig & g) { return g.build_front(n_read); }), { { "inp_ask", rig_raw(a) }, { "inp_points", rig_raw(b) } }, front) || !mtmd_gen_image_numbers("the mesh", front)) { return false; }
    }
    if (!said("bones")) { return false; }
    bone_search start(15, seed);
    start.again = 3.0f; start.heat = 1.5f; start.n_all = bone_words::skin; start.texts.assign(15, { {}, 0.0, bone_grammar { .bones_alone = true } });
    if (!write_bones(RIG_BONES, front, unirig::n_ask, start, [this](int n_front, int n_words, int n_out, int n_cells) {
        auto g = std::make_unique<unirig>(weights);
        set_lanes(*g);
        ggml_cgraph * gf = g->build_words(history, n_front, n_words, n_out, n_cells);
        graph = std::move(g);
        return gf;
    }, made)) { return false; }

    if (!said("skin")) { return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const int n_bones = (int) made.joints.size();
    const auto p = sk::points_of(mesh, n_points, n_corners, seed + 2);
    std::vector<float> guess((size_t) n_points * n_bones), rows, bones, all((size_t) n_points * n_bones);
    {
        const auto far_off = sk::by_distance(mesh, made.joints);
        for (size_t i = 0; i < (size_t) n_points; i++) { for (int b = 0; b < n_bones; b++) { for (int k = 0; k < 3; k++) { guess[i * n_bones + b] += p.parts[i][k] * far_off[b][p.corners[i][k]]; } } }
    }
    const auto t1 = std::chrono::steady_clock::now();
    {
        const auto asked = points_apart(p, unirig::n_ask, seed + 3);
        const auto a = point_waves(asked.at, asked.normals, false), b = point_waves(p.at, p.normals, false);
        sk::place least = p.at[0];
        for (const auto & q : p.at) { for (int c = 0; c < 3; c++) { least[c] = std::min(least[c], q[c]); } }
        std::vector<float> waves, values;
        for (const auto & j : made.joints) {
            for (int c = 0; c < 3; c++) { waves.push_back(j[c] - least[c]); }
            for (bool sine : { true, false }) { for (int c = 0; c < 3; c++) { for (int s = 0; s < 6; s++) { const double x = (j[c] - least[c]) * 3.14159265358979323846 * (1 << s); waves.push_back((float) (sine ? std::sin(x) : std::cos(x))); } } }
        }
        for (size_t i = 0; i < p.at.size(); i++) {
            values.insert(values.end(), p.at[i].begin(), p.at[i].end());
            values.insert(values.end(), p.normals[i].begin(), p.normals[i].end());
            values.insert(values.end(), 3, 0.0f);
        }
        const auto cubes = sk::cubes_of(p.at, 0.005f);
        const auto by_3 = sk::neighbours_of(cubes, 3), by_5 = sk::neighbours_of(cubes, 5);
        std::array<std::vector<int32_t>, 2> order[4];
        inputs in = { { "inp_ask", rig_raw(a) }, { "inp_points", rig_raw(b) }, { "inp_bones", rig_raw(waves) }, { "inp_values", rig_raw(values) }, { "inp_cubes_3", rig_raw(by_3) }, { "inp_cubes_5", rig_raw(by_5) } };
        static const char * names[4][2] = { { "inp_order_0", "inp_back_0" }, { "inp_order_1", "inp_back_1" }, { "inp_order_2", "inp_back_2" }, { "inp_order_3", "inp_back_3" } };
        for (int i = 0; i < 4; i++) { order[i] = sk::order_of(sk::along(cubes, i)); for (int k = 0; k < 2; k++) { in.insert(in.end(), { names[i][k], rig_raw(order[i][k]) }); } }
        if (!run_part(RIG_SKIN, std::to_string(n_bones) + " bones", of([=](unirig & g) { return g.build_skin_rows(n_points, n_bones); }), in, rows) || !mtmd_gen_image_numbers("the points", rows)) { return false; }
        bones.assign(rows.begin() + (size_t) n_points * unirig::n_skin, rows.end());
    }
    static constexpr int n_once = 2048; // suspect: points whose answers are made at once
    for (size_t from = 0; from < (size_t) n_points; from += n_once) {
        const std::vector<float> some(rows.begin() + from * unirig::n_skin, rows.begin() + (from + n_once) * unirig::n_skin), first(guess.begin() + from * n_bones, guess.begin() + (from + n_once) * n_bones);
        std::vector<float> part;
        if (!run_part(RIG_SKIN, std::to_string(n_bones) + " bones for some points", of([=](unirig & g) { return g.build_skin(n_once, n_bones); }), { { "inp_rows", rig_raw(some) }, { "inp_bones", rig_raw(bones) }, { "inp_guess", rig_raw(first) } }, part)
            || !mtmd_gen_image_numbers("the skin", part)) { return false; }
        std::copy(part.begin(), part.end(), all.begin() + from * n_bones);
    }
    for (size_t i = 0; i < (size_t) n_points; i++) { // what lies far from a bone and all that hang on it follows others
        float * with = &guess[i * n_bones], sum = 0.0f;
        for (int b = n_bones - 1; b >= 0; b--) { if (made.parents[b] >= 0) { with[made.parents[b]] += with[b]; } }
        for (int b = 0; b < n_bones; b++) { sum += all[i * n_bones + b] *= with[b] * with[b] * with[b]; }
        for (int b = 0; b < n_bones; b++) { all[i * n_bones + b] = sum > 0.0f ? all[i * n_bones + b] / sum : with[b]; }
    }
    skin = sk::to_corners(mesh, p.at, all, made.parents);
    const auto seconds = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    LOG_INF("%s: skin of %d bones: distances %.1f s, network and corners %.1f s\n", __func__, n_bones, seconds(t0, t1), seconds(t1, std::chrono::steady_clock::now()));
    return true;
}
