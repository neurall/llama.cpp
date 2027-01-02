#include "../mtmd-gen-image.h"
#include "../mesh-bones-fork.h"
#include "llama-fork.h"

#include <chrono>

// SkinTokens (github.com/VAST-AI-Research/SkinTokens): bones for a mesh. Points of the mesh become rows in front of a text; the text model writes the joints as words and then four words a bone.
// A decoder makes of these words, with other rows of the points, how much a bone moves each corner of the mesh.

static constexpr float BONES_EPS = 1e-5f, BONES_TEXT_EPS = 1e-6f;
static constexpr float BONES_FRONT_EPS = 0.0078125f; // the reference computes this norm in BF16 and takes the smallest step of that
static constexpr int   BONES_HEAD = 64, BONES_TEXT_HEAD = 128;

// the values of all heads lie by head: n_parts pieces of it beside each other
static ggml_tensor * bones_cut(ggml_context * ctx, ggml_tensor * x, int n_parts, int i) {
    const int64_t n_heads = x->ne[0] / (n_parts * BONES_HEAD);
    x = ggml_reshape_3d(ctx, x, n_parts * BONES_HEAD, n_heads, x->ne[1]);
    return n_parts == 1 ? x : ggml_cont(ctx, ggml_view_3d(ctx, x, BONES_HEAD, n_heads, x->ne[2], x->nb[1], x->nb[2], i * BONES_HEAD * x->nb[0]));
}

ggml_tensor * mtmd_graph_skintokens::block(const std::string & name, ggml_tensor * x, ggml_tensor * from) const {
    auto part = [&](const std::string & n, ggml_tensor * y) { return ggml_mul_mat(ctx0, weight(name + n + ".weight"), y); };
    if (has(name + "ln_1.weight")) { // of the rows for the text
        ggml_tensor * y = normed(name + "ln_1", x, BONES_EPS), * a;
        if (from) {
            ggml_tensor * kv = part("attn.c_kv", normed(name + "ln_2", from, BONES_EPS));
            a = attention(bones_cut(ctx0, part("attn.c_q", y), 1, 0), bones_cut(ctx0, kv, 2, 0), bones_cut(ctx0, kv, 2, 1));
        } else {
            ggml_tensor * qkv = part("attn.c_qkv", y);
            a = attention(bones_cut(ctx0, qkv, 3, 0), bones_cut(ctx0, qkv, 3, 1), bones_cut(ctx0, qkv, 3, 2));
        }
        x = ggml_add(ctx0, x, linear(name + "attn.c_proj", a));
        return ggml_add(ctx0, x, linear(name + "mlp.c_proj", ggml_gelu_erf(ctx0, linear(name + "mlp.c_fc", normed(name + (from ? "ln_3" : "ln_2"), x, BONES_EPS)))));
    }
    const std::string attn = from ? "attn2." : "attn1.";
    ggml_tensor * y = normed(name + (from ? "norm2" : "norm1"), x, BONES_EPS), * z = from ? normed(name + "attn2.norm_cross", from, BONES_EPS) : y;
    ggml_tensor * q = part(attn + "to_q", y), * joined = ggml_concat(ctx0, part(attn + "to_k", z), part(attn + "to_v", z), 0), * a;
    if (from) {
        a = attention(bones_cut(ctx0, q, 1, 0), bones_cut(ctx0, joined, 2, 0), bones_cut(ctx0, joined, 2, 1));
    } else {
        joined = ggml_concat(ctx0, q, joined, 0);
        a = attention(bones_cut(ctx0, joined, 3, 0), bones_cut(ctx0, joined, 3, 1), bones_cut(ctx0, joined, 3, 2));
    }
    x = ggml_add(ctx0, x, linear(name + attn + "to_out.0", a));
    return ggml_add(ctx0, x, linear(name + "ff.net.2", ggml_gelu_erf(ctx0, linear(name + "ff.net.0.proj", normed(name + "norm3", x, BONES_EPS)))));
}

ggml_cgraph * mtmd_graph_skintokens::build_mesh(int n_points) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string text = "bones.mesh_encoder.encoder.", skin = "bones.vae.model.cond_encoder.";
        ggml_tensor * x = block(text + "cross_attn.", linear(text + "input_proj", input(GGML_TYPE_F32, "inp_ask", n_wave, n_front)), linear(text + "input_proj", input(GGML_TYPE_F32, "inp_points", n_wave, n_points)));
        for (int il = 0; has(text + "self_attn.resblocks." + std::to_string(il) + ".ln_1.weight"); il++) { x = block(text + "self_attn.resblocks." + std::to_string(il) + ".", x, nullptr); }
        x = linear("bones.output_proj.0", normed(text + "ln_post", x, BONES_EPS));
        x = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, BONES_FRONT_EPS), weight("bones.output_proj.1.weight"));
        ggml_tensor * y = block(skin + "blocks.0.", linear(skin + "proj_in", input(GGML_TYPE_F32, "inp_skin_ask", n_wave, n_beside)), linear(skin + "proj_in", input(GGML_TYPE_F32, "inp_skin_points", n_wave, n_points)));
        for (int il = 1; has(skin + "blocks." + std::to_string(il) + ".norm1.weight"); il++) { y = block(skin + "blocks." + std::to_string(il) + ".", y, nullptr); }
        y = linear("bones.vae.model.cond_quant", normed(skin + "norm_out", y, BONES_EPS));
        out = ggml_concat(ctx0, ggml_reshape_1d(ctx0, x, ggml_nelements(x)), ggml_reshape_1d(ctx0, y, ggml_nelements(y)), 0);
    });
    return finish(out);
}

ggml_cgraph * mtmd_graph_skintokens::build_text(mtmd_gen_image_history & history, int n_rows_front, int n_words, int n_out, int n_cells) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string top = "bones.transformer.model.";
        const int64_t n = n_rows_front + n_words;
        ggml_tensor * x = ggml_get_rows(ctx0, weight(top + "embed_tokens.weight"), input(GGML_TYPE_I32, "inp_words", n_words));
        const int64_t width = x->ne[0];
        if (n_rows_front > 0) { x = ggml_concat(ctx0, input(GGML_TYPE_F32, "inp_front", width, n_rows_front), x, 1); }
        ggml_tensor * pos = input(GGML_TYPE_I32, "inp_pos", n), * cells = input(GGML_TYPE_I32, "inp_cells", n), * mask = ggml_cast(ctx0, input(GGML_TYPE_F32, "inp_mask", n_cells, n), GGML_TYPE_F16);
        auto part  = [&](const std::string & name, ggml_tensor * y) { return ggml_mul_mat(ctx0, weight(name + ".weight"), y); };
        auto rms   = [&](const std::string & name, ggml_tensor * y) { return ggml_mul(ctx0, ggml_rms_norm(ctx0, y, BONES_TEXT_EPS), weight(name + ".weight")); };
        auto turned = [&](ggml_tensor * y) { return ggml_rope_ext(ctx0, y, pos, nullptr, BONES_TEXT_HEAD, GGML_ROPE_TYPE_NEOX, 0, 1e6f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f); };
        for (int il = 0; has(top + "layers." + std::to_string(il) + ".input_layernorm.weight"); il++) {
            const std::string name = top + "layers." + std::to_string(il) + ".", attn = name + "self_attn.";
            ggml_tensor * y = rms(name + "input_layernorm", x);
            auto heads = [&](ggml_tensor * t) { return ggml_reshape_3d(ctx0, t, BONES_TEXT_HEAD, t->ne[0] / BONES_TEXT_HEAD, t->ne[1]); };
            ggml_tensor * q = turned(rms(attn + "q_norm", heads(part(attn + "q_proj", y)))), * k = turned(rms(attn + "k_norm", heads(part(attn + "k_proj", y)))), * v = part(attn + "v_proj", y);
            const int64_t n_heads = k->ne[1];
            auto keep = [&](const char * what, ggml_tensor * t) { // all rows so far, with these
                ggml_tensor *& all = history.frames[{ lane_now, name + what }];
                if (!all) { all = ggml_new_tensor_2d(history.ctx.at(lane_now), GGML_TYPE_F16, BONES_TEXT_HEAD * n_heads, n_cells); }
                // with the rows in front a text begins. What was never written may hold what is no number, and that goes through any mask
                t = ggml_set_rows(ctx0, n_rows_front > 0 ? ggml_fill_inplace(ctx0, all, 0.0f) : all, ggml_reshape_2d(ctx0, t, BONES_TEXT_HEAD * n_heads, n), cells);
                return ggml_permute(ctx0, ggml_reshape_3d(ctx0, t, BONES_TEXT_HEAD, n_heads, n_cells), 0, 2, 1, 3);
            };
            k = keep("k", k);
            v = keep("v", v);
            ggml_tensor * a = ggml_flash_attn_ext(ctx0, ggml_permute(ctx0, q, 0, 2, 1, 3), k, v, mask, 1.0f / std::sqrt((float) BONES_TEXT_HEAD), 0.0f, 0.0f);
            ggml_prec_set_acc(a, GGML_PREC_F32);
            x = ggml_add(ctx0, x, part(attn + "o_proj", ggml_reshape_2d(ctx0, a, a->ne[0] * a->ne[1], n)));
            y = rms(name + "post_attention_layernorm", x);
            x = ggml_add(ctx0, x, part(name + "mlp.down_proj", ggml_mul(ctx0, ggml_silu(ctx0, part(name + "mlp.gate_proj", y)), part(name + "mlp.up_proj", y))));
        }
        x   = ggml_cont(ctx0, ggml_view_2d(ctx0, x, width, n_out, x->nb[1], (n - n_out) * x->nb[1]));
        out = part("bones.transformer.lm_head", rms(top + "norm", x));
    });
    return finish(out);
}

ggml_cgraph * mtmd_graph_skintokens::build_skin(int n_corners) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string top = "bones.vae.model.", name = top + "decoder.";
        ggml_tensor * x = linear(top + "FSQ.project_out", input(GGML_TYPE_F32, "inp_code", 5, bone_words::per_bone));
        x = linear(top + "post_quant", ggml_concat(ctx0, x, input(GGML_TYPE_F32, "inp_beside", x->ne[0], n_beside), 1));
        int il = 0;
        for (; has(name + "blocks." + std::to_string(il) + ".norm1.weight"); il++) { x = block(name + "blocks." + std::to_string(il) + ".", x, nullptr); }
        x   = block(name + "blocks." + std::to_string(il) + ".", linear(name + "proj_query", input(GGML_TYPE_F32, "inp_corners", n_wave, n_corners)), x);
        out = ggml_sigmoid(ctx0, linear(name + "proj_out", normed(name + "norm_out", x, BONES_EPS)));
    });
    return finish(out);
}

//
// mtmd_gen_image_runner
//

using skintokens = mtmd_graph_skintokens;

bool mtmd_gen_image_runner::gives_bones() const { return model.cbx_tensors.count("v.gen.bones.output_proj.0.weight") > 0 || is_unirig(); }

template <typename T> static std::pair<const void *, size_t> bones_raw(const std::vector<T> & v) { return { v.data(), v.size() * sizeof(T) }; }

bool mtmd_gen_image_runner::write_bones(int part, const std::vector<float> & front, int n_front, const bone_search & start, const std::function<ggml_cgraph * (int, int, int, int)> & build, mesh_bones & made) {
    static constexpr int n_words = 2040; // that a text may have
    const char * o = llama_moe_get_opt("bone-texts");
    const int n_texts = std::clamp(o ? atoi(o) : (int) start.texts.size(), 1, 64), n_first = n_front + 2, n_cells = n_first + n_texts * n_words;
    const std::function<ggml_cgraph * ()> first = [=, &build] { return build(n_front, 2, 1, n_cells); }, next = [=, &build] { return build(0, n_texts, n_texts, n_cells); };
    bool ok = false;
    const auto t0 = std::chrono::steady_clock::now();
    auto write = [&](bool & no_room) {
        const float never = -std::numeric_limits<float>::infinity();
        bone_search search = start;
        search.texts.resize(n_texts, start.texts[0]);
        std::vector<float> logits, mask((size_t) n_cells * n_first, never);
        std::vector<int32_t> words = { bone_words::begin, bone_words::last_class }, pos(n_first), cells(n_first); // the class is the one of all kinds of things
        for (int i = 0; i < n_first; i++) { pos[i] = cells[i] = i; std::fill_n(&mask[(size_t) i * n_cells], i + 1, 0.0f); }
        if (!compute(first, { { "inp_front", bones_raw(front) }, { "inp_words", bones_raw(words) }, { "inp_pos", bones_raw(pos) }, { "inp_cells", bones_raw(cells) }, { "inp_mask", bones_raw(mask) } }, logits, no_room, "front")
            || !mtmd_gen_image_numbers("the first word", logits)) { return false; }
        const size_t n_all = logits.size();
        GGML_ASSERT(n_all == (size_t) start.n_all);
        for (int i = 1; i < n_texts; i++) { logits.insert(logits.end(), logits.begin(), logits.begin() + n_all); }
        // each row that was computed stays where it is; which of them a text consists of, its mask says
        std::vector<std::vector<int32_t>> lies(n_texts);
        words.resize(n_texts); pos.resize(n_texts); cells.resize(n_texts);
        for (int step = 0; ; step++) {
            const auto from = search.step(logits.data());
            if (search.over() || step + 1 >= n_words) { break; }
            std::vector<std::vector<int32_t>> to(n_texts);
            mask.assign((size_t) n_cells * n_texts, never);
            for (int i = 0; i < n_texts; i++) {
                const bool there = i < (int) from.size(); // fewer go on when many have ended: the rows of the others are of no use
                cells[i] = n_first + step * n_texts + i;
                pos[i]   = n_first + step;
                words[i] = there ? search.texts[i].words.back() : 0;
                if (there) { to[i] = lies[from[i]]; }
                to[i].push_back(cells[i]);
                float * row = &mask[(size_t) i * n_cells];
                std::fill_n(row, n_first, 0.0f);
                for (int32_t c : to[i]) { row[c] = 0.0f; }
            }
            lies = std::move(to);
            if (!compute(next, { { "inp_words", bones_raw(words) }, { "inp_pos", bones_raw(pos) }, { "inp_cells", bones_raw(cells) }, { "inp_mask", bones_raw(mask) } }, logits, no_room, "words")) { return false; }
        }
        if (search.done.empty()) { LOG_ERR("%s: the model found no end in %d words\n", "make_bones", n_words); return false; }
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        made = bones_of_words(search.done[0].words, start.texts[0].grammar.bones_alone);
        LOG_INF("%s: %zu bones in %zu words, the best of %zu texts, %.1f s, %.1f words/s each\n", "make_bones", made.joints.size(), search.done[0].words.size(), search.done.size(), t, search.done[0].words.size() / t);
        return true;
    };
    for (bool cpu : { false, true }) {
        running stage_next;
        stage_next.part      = part;
        stage_next.shape     = std::to_string(n_texts) + " texts";
        stage_next.graphs    = { first, next };
        stage_next.choices   = { { true, true }, { false, true } };
        if (cpu) { stage_next.choices = { { false, true, 1, true } }; }
        stage_next.make_kept = [&](ggml_context * ctx) {
            history.ctx = { ctx };
            for (const auto & g : { first, next }) { g(); }
            history.ctx.clear();
        };
        bool no_room = false;
        for (bool there = enter(std::move(stage_next)); there; there = enter_smaller()) {
            no_room = false;
            ok = write(no_room);
            if (!no_room) { break; }
        }
        leave();
        history.frames.clear();
        if (ok || !no_room) { break; }
    }
    return ok;
}

bool mtmd_gen_image_runner::make_bones(voxel_mesh mesh, uint64_t seed, const std::function<bool(const char *)> & said, std::vector<std::array<float, 3>> & joints, std::vector<int> & parents, std::vector<std::vector<float>> & skin) {
    static constexpr int n_points = 54000, n_corners = 65536; // as it learned it; suspect: so many corners at once
    std::array<float, 3> least = mesh.vertices.at(0), most = least;
    for (const auto & v : mesh.vertices) { for (int c = 0; c < 3; c++) { least[c] = std::min(least[c], v[c]); most[c] = std::max(most[c], v[c]); } }
    const float size = std::max({ most[0] - least[0], most[1] - least[1], most[2] - least[2] }) / 2;
    if (!(size > 0.0f) || !std::isfinite(size)) { LOG_ERR("%s: the mesh has no size\n", __func__); return false; }
    for (auto & v : mesh.vertices) { for (int c = 0; c < 3; c++) { v[c] = (v[c] - (least[c] + most[c]) / 2) / size; } }

    const auto back = [&](const mesh_bones & made) {
        joints  = made.joints;
        parents = made.parents;
        for (auto & j : joints) { for (int c = 0; c < 3; c++) { j[c] = j[c] * size + (least[c] + most[c]) / 2; } }
        return true;
    };
    if (is_unirig()) {
        mesh_bones made;
        return make_rig(mesh, seed, said, made, skin) && back(made);
    }

    auto of = [&](const std::function<ggml_cgraph * (skintokens &)> & build) {
        return [this, build]() {
            auto g = std::make_unique<skintokens>(weights);
            set_lanes(*g);
            ggml_cgraph * gf = build(*g);
            graph = std::move(g);
            return gf;
        };
    };
    if (!said("reading the mesh")) { return false; }
    std::vector<float> front, beside;
    {
        const auto p = points_on_mesh(mesh, n_points, seed), ask = points_apart(p, skintokens::n_front, seed + 1), skin_ask = points_apart(p, skintokens::n_beside, seed + 2);
        if (p.at.empty()) { LOG_ERR("%s: the mesh has no surface\n", __func__); return false; }
        const auto a = point_waves(ask.at, ask.normals, false), b = point_waves(p.at, p.normals, false), c = point_waves(skin_ask.at, skin_ask.normals, true), d = point_waves(p.at, p.normals, true);
        std::vector<float> made;
        if (!run_part(BONES, "the mesh", of([](skintokens & g) { return g.build_mesh(n_points); }), { { "inp_ask", bones_raw(a) }, { "inp_points", bones_raw(b) }, { "inp_skin_ask", bones_raw(c) }, { "inp_skin_points", bones_raw(d) } }, made)
            || !mtmd_gen_image_numbers("the mesh", made)) { return false; }
        const size_t n = made.size() - (size_t) skintokens::n_beside * skintokens::n_latent;
        front.assign(made.begin(), made.begin() + n);
        beside.assign(made.begin() + n, made.end());
    }

    if (!said("bones")) { return false; }
    mesh_bones made;
    if (!write_bones(BONES, front, skintokens::n_front, bone_search(10, seed), [this](int n_rows_front, int n_words, int n_out, int n_cells) {
        auto g = std::make_unique<skintokens>(weights);
        set_lanes(*g);
        ggml_cgraph * gf = g->build_text(history, n_rows_front, n_words, n_out, n_cells);
        graph = std::move(g);
        return gf;
    }, made)) { return false; }

    if (!said("skin")) { return false; }
    const size_t n = mesh.vertices.size();
    const auto waves = point_waves(mesh.vertices, mesh_normals(mesh), true);
    skin.assign(made.joints.size(), {});
    for (size_t b = 0; b < made.joints.size(); b++) {
        std::vector<float> code, part, corners;
        for (int c : made.skin[b]) { const auto v = skin_values(c); code.insert(code.end(), v.begin(), v.end()); }
        for (size_t from = 0; from < n; from += n_corners) {
            const size_t m = std::min<size_t>(n_corners, n - from);
            corners.assign((size_t) n_corners * skintokens::n_wave, 0.0f);
            std::copy_n(&waves[from * skintokens::n_wave], m * skintokens::n_wave, corners.begin());
            if (!run_part(BONES, "the skin", of([](skintokens & g) { return g.build_skin(n_corners); }), { { "inp_code", bones_raw(code) }, { "inp_beside", bones_raw(beside) }, { "inp_corners", bones_raw(corners) } }, part)) { return false; }
            skin[b].insert(skin[b].end(), part.begin(), part.begin() + m);
        }
        if (!mtmd_gen_image_numbers("the skin of a bone", skin[b])) { return false; }
    }
    return back(made);
}
