#include "../mtmd-gen-image.h"
#include "../body-motion-fork.h"

#include <chrono>

// GEM-X (github.com/NVlabs/GEM-X): a clip of a person becomes a body that moves. YOLOX-X finds the person in each frame, a DINOv3 ViT-H with a small decoder 77 points of them,
// and a transformer over up to 120 frames makes the motion of the points. What stands between them: body-motion-fork.h. The sentence, the sound and the large picture encoder that
// its publisher can add are not used.

static constexpr float BODY_EPS = 1e-6f;
static constexpr int   BODY_HEAD = 64;
static constexpr int   BODY_FRAMES = 8; // that the network of the points sees at once; suspect: so many

using gemx = mtmd_graph_gemx;
namespace bm = body_motion;

ggml_cgraph * gemx::build_tables(const std::vector<std::string> & names) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        for (const auto & name : names) {
            ggml_tensor * t = weight(name);
            t   = ggml_reshape_1d(ctx0, t, ggml_nelements(t));
            out = out ? ggml_concat(ctx0, out, t, 0) : ggml_cont(ctx0, t);
        }
    });
    return finish(out);
}

ggml_cgraph * gemx::build_finder(const std::vector<float> & steps, const std::vector<float> & last) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        ggml_tensor * picture = input(GGML_TYPE_F32, "inp_picture", bm::n_finder / 2, bm::n_finder / 2, 12);
        std::vector<ggml_tensor *> made;
        int n_conv = 0;
        const auto of = [&](float i) { return i < 0 ? picture : made.at((size_t) i); };
        for (size_t i = 0; i + 4 < steps.size(); i += 5) {
            const float * s = &steps[i];
            ggml_tensor * x = of(s[1]);
            switch ((char) s[0]) {
                case 'C': {
                    char name[40];
                    std::snprintf(name, sizeof(name), "body_finder.conv.%03d.", n_conv++);
                    ggml_tensor * w = weight(name + std::string("weight")), * b = weight(name + std::string("bias"));
                    const int step = (int) s[2], pad = (int) w->ne[0] / 2;
                    x = ggml_add(ctx0, ggml_conv_2d_direct(ctx0, w, x, step, step, pad, pad, 1, 1), ggml_reshape_3d(ctx0, b, 1, 1, b->ne[0]));
                } break;
                case 'S': x = ggml_sigmoid(ctx0, x); break;
                case 'M': x = ggml_mul(ctx0, x, of(s[2])); break;
                case 'A': x = ggml_add(ctx0, x, of(s[2])); break;
                case 'T': for (int k = 2; k < 5 && s[k] > -2; k++) { x = ggml_concat(ctx0, x, of(s[k]), 2); } break;
                case 'P': x = ggml_pool_2d(ctx0, x, GGML_OP_POOL_MAX, (int) s[2], (int) s[2], 1, 1, (float) ((int) s[2] / 2), (float) ((int) s[2] / 2)); break;
                case 'U': x = ggml_upscale(ctx0, x, 2, GGML_SCALE_MODE_NEAREST); break;
                default: throw std::runtime_error("the finder of GEM-X has a step that is not known");
            }
            made.push_back(x);
        }
        GGML_ASSERT(last.size() == 9);
        for (size_t i = 0; i < last.size(); i++) { // of each size of cells: the kinds of things, of which the first is a person, the box, and whether there is a thing
            ggml_tensor * x = of(last[i]);
            x   = ggml_view_1d(ctx0, x, x->ne[0] * x->ne[1] * (i % 3 == 1 ? 4 : 1), 0);
            out = out ? ggml_concat(ctx0, out, x, 0) : ggml_cont(ctx0, x);
        }
    });
    return finish(out);
}

ggml_cgraph * gemx::build_points(int n) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string top = "body_points.backbone.";
        ggml_tensor * w = weight(top + "patch.weight");
        const int64_t n_values = w->ne[0] * w->ne[1] * w->ne[2], n_embd = w->ne[3], n_front = 1 + weight(top + "storage_tokens")->ne[1], n_all = n_front + bm::n_patches, n_heads = n_embd / BODY_HEAD;
        ggml_tensor * x = ggml_mul_mat(ctx0, ggml_reshape_2d(ctx0, w, n_values, n_embd), input(GGML_TYPE_F32, "inp_patches", n_values, (int64_t) bm::n_patches * n));
        x = ggml_reshape_3d(ctx0, ggml_add(ctx0, x, weight(top + "patch.bias")), n_embd, bm::n_patches, n);
        ggml_tensor * front = ggml_concat(ctx0, ggml_reshape_2d(ctx0, weight(top + "cls_token"), n_embd, 1), ggml_reshape_2d(ctx0, weight(top + "storage_tokens"), n_embd, n_front - 1), 1);
        x = ggml_concat(ctx0, ggml_repeat_4d(ctx0, front, n_embd, n_front, n, 1), x, 1);
        ggml_tensor * angles = weight(top + "rope_angles");
        ggml_tensor * sin = ggml_sin(ctx0, angles), * cos = ggml_cos(ctx0, angles); // [head, rows]
        for (int il = 0; has(top + "block." + std::to_string(il) + ".norm1.weight"); il++) {
            const std::string name = top + "block." + std::to_string(il) + ".";
            ggml_tensor * qkv = linear(name + "attn.qkv", normed(name + "norm1", x, BODY_EPS));
            const auto part = [&](int i) { // [head, rows, heads, pictures]
                return ggml_permute(ctx0, ggml_view_4d(ctx0, qkv, BODY_HEAD, n_heads, n_all, n, BODY_HEAD * qkv->nb[0], qkv->nb[1], qkv->nb[2], i * n_embd * qkv->nb[0]), 0, 2, 1, 3);
            };
            const auto turned = [&](ggml_tensor * y) {
                y = ggml_cont(ctx0, y);
                ggml_tensor * a = ggml_view_4d(ctx0, y, BODY_HEAD / 2, n_all, n_heads, n, y->nb[1], y->nb[2], y->nb[3], 0);
                ggml_tensor * b = ggml_view_4d(ctx0, y, BODY_HEAD / 2, n_all, n_heads, n, y->nb[1], y->nb[2], y->nb[3], BODY_HEAD / 2 * y->nb[0]);
                return ggml_add(ctx0, ggml_mul(ctx0, y, cos), ggml_mul(ctx0, ggml_concat(ctx0, ggml_neg(ctx0, b), a, 0), sin));
            };
            ggml_tensor * a = ggml_flash_attn_ext(ctx0, turned(part(0)), ggml_cast(ctx0, turned(part(1)), GGML_TYPE_F16), ggml_cast(ctx0, part(2), GGML_TYPE_F16), nullptr, 1.0f / std::sqrt((float) BODY_HEAD), 0.0f, 0.0f);
            ggml_prec_set_acc(a, GGML_PREC_F32);
            a = linear(name + "attn.proj", ggml_reshape_3d(ctx0, a, n_embd, n_all, n));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, a, weight(name + "ls1.gamma")));
            ggml_tensor * y = normed(name + "norm2", x, BODY_EPS);
            y = linear(name + "mlp.w3", ggml_mul(ctx0, ggml_silu(ctx0, linear(name + "mlp.w1", y)), linear(name + "mlp.w2", y)));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, y, weight(name + "ls2.gamma")));
        }
        x = normed(top + "norm", x, BODY_EPS);
        x = ggml_view_4d(ctx0, x, n_embd, bm::crop_w / bm::patch, bm::crop_h / bm::patch, n, x->nb[1], x->nb[1] * (bm::crop_w / bm::patch), x->nb[2], n_front * x->nb[1]);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 2, 0, 1, 3)); // [w, h, values, pictures]
        for (const char * k : { "0", "1" }) {
            const std::string name = std::string("body_points.head.deconv.") + k;
            x = ggml_conv_transpose_2d_p0(ctx0, weight(name + ".weight"), x, 2);
            x = ggml_cont(ctx0, ggml_view_4d(ctx0, x, x->ne[0] - 2, x->ne[1] - 2, x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3], x->nb[0] + x->nb[1]));
            x = ggml_relu(ctx0, ggml_add(ctx0, x, ggml_reshape_3d(ctx0, weight(name + ".bias"), 1, 1, x->ne[2])));
        }
        x   = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 2, 0, 3)); // [values, w, h, pictures]
        w   = weight("body_points.head.final.weight");
        out = ggml_add(ctx0, ggml_mul_mat(ctx0, ggml_reshape_2d(ctx0, w, x->ne[0], bm::n_points), ggml_reshape_2d(ctx0, x, x->ne[0], x->ne[1] * x->ne[2] * x->ne[3])), weight("body_points.head.final.bias"));
    });
    return finish(out);
}

ggml_tensor * gemx::two(const std::string & name, ggml_tensor * x, int how) const {
    x = linear("body_motion." + name + ".0", x);
    return linear("body_motion." + name + ".2", how == 0 ? ggml_gelu_erf(ctx0, x) : ggml_silu(ctx0, x));
}

ggml_cgraph * gemx::build_motion(int n) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string top = "body_motion.";
        // the points, for one that is not seen a row of its own
        ggml_tensor * there = input(GGML_TYPE_F32, "inp_there", 1, bm::n_read, n), * known = input(GGML_TYPE_F32, "inp_known", 1, n), * pos = input(GGML_TYPE_I32, "inp_pos", n);
        ggml_tensor * x = linear(top + "obs.xy", input(GGML_TYPE_F32, "inp_xy", 2, bm::n_read, n)), * none = weight(top + "obs.missing");
        x = ggml_add(ctx0, ggml_mul(ctx0, x, there), ggml_mul(ctx0, ggml_repeat(ctx0, none, x), ggml_scale_bias(ctx0, there, -1.0f, 1.0f)));
        x = two("obs.mlp", ggml_reshape_2d(ctx0, x, x->ne[0] * x->ne[1], n), 0);
        // where the person is in the picture
        ggml_tensor * y = ggml_mul(ctx0, two("cliff.mlp", input(GGML_TYPE_F32, "inp_camera", 3, n), 1), known);
        y = ggml_add(ctx0, linear(top + "cliff.exists.0", y), ggml_mul_mat(ctx0, weight(top + "cliff.exists.presence"), known));
        x = ggml_add(ctx0, x, linear(top + "cliff.exists.2", ggml_silu(ctx0, y)));
        // the large encoder is not there, the camera does not turn
        x = ggml_add(ctx0, x, weight(top + "image.absent"));
        y = ggml_div(ctx0, ggml_sub(ctx0, input(GGML_TYPE_F32, "inp_still", 6), weight(top + "angular.mean")), weight(top + "angular.std"));
        x = ggml_add(ctx0, x, two("angular.exists", two("angular.mlp", y, 1), 1));
        x = ggml_add(ctx0, x, two("time.mlp", weight(top + "time.position"), 1));
        x = linear(top + "input", x);
        const int64_t n_embd = x->ne[0], n_heads = n_embd / BODY_HEAD;
        for (int il = 0; has(top + "block." + std::to_string(il) + ".norm1.weight"); il++) {
            const std::string name = top + "block." + std::to_string(il) + ".";
            ggml_tensor * qkv = linear(name + "attn.qkv", normed(name + "norm1", x, BODY_EPS));
            const auto part = [&](int i) { return ggml_cont(ctx0, ggml_view_3d(ctx0, qkv, BODY_HEAD, n_heads, n, BODY_HEAD * qkv->nb[0], qkv->nb[1], i * n_embd * qkv->nb[0])); };
            const auto turned = [&](ggml_tensor * t) { return ggml_rope_ext(ctx0, t, pos, nullptr, BODY_HEAD, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f); };
            x = ggml_add(ctx0, x, ggml_mul(ctx0, linear(name + "attn.output", attention(turned(part(0)), turned(part(1)), part(2))), weight(name + "attn.gate")));
            y = linear(name + "mlp.2", ggml_gelu(ctx0, linear(name + "mlp.0", normed(name + "norm2", x, BODY_EPS))));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, y, weight(name + "mlp.gate")));
        }
        out = ggml_concat(ctx0, ggml_concat(ctx0, two("output.mlp", x, 0), two("camera.mlp", x, 0), 0), two("contact.mlp", x, 0), 0);
    });
    return finish(out);
}

//
// mtmd_gen_image_runner
//

static const char * BODY_TABLES = "v.gen.body_motion.";

bool mtmd_gen_image_runner::gives_motion() const { return model.cbx_tensors.count(std::string(BODY_TABLES) + "names") > 0; }

template <typename T> static std::pair<const void *, size_t> body_raw(const std::vector<T> & v) { return { v.data(), v.size() * sizeof(T) }; }

bool mtmd_gen_image_runner::make_motion(int width, int height, float fps, const std::function<bool(unsigned char *)> & next, const std::function<bool(const char *)> & said, const std::string & path) {
    auto of = [&](const std::function<ggml_cgraph * (gemx &)> & build) {
        return [this, build]() {
            auto g = std::make_unique<gemx>(weights);
            set_lanes(*g);
            ggml_cgraph * gf = build(*g);
            graph = std::move(g);
            return gf;
        };
    };
    // tables of a file: those with such a begin
    const auto read = [&](int part, const std::string & top, const std::vector<std::string> & begins, bm::numbers & to) {
        std::vector<std::string> names;
        for (const auto & [name, t] : model.cbx_tensors) {
            for (const auto & b : begins) { if (name.rfind("v.gen." + top + b, 0) == 0) { names.push_back(name.substr(6)); break; } }
        }
        std::vector<float> all;
        if (!run_part(part, "tables", of([names](gemx & g) { return g.build_tables(names); }), {}, all)) { return false; }
        size_t at = 0;
        for (const auto & name : names) {
            const size_t n = ggml_nelements(model.cbx_tensors.at("v.gen." + name));
            to[name.substr(top.size())].assign(all.begin() + at, all.begin() + at + n);
            at += n;
        }
        return true;
    };
    bm::numbers tables;
    if (!said("finding the person")) { return false; }
    if (!read(BODY_FINDER, "body_finder.", { "steps", "last" }, tables) || !read(BODY_MOTION, "body_motion.", { "mhr.", "soma.", "motion.", "output.scale_", "names" }, tables)) { return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const auto find = of([steps = tables.at("steps"), last = tables.at("last")](gemx & g) { return g.build_finder(steps, last); });

    std::vector<unsigned char> rgb((size_t) width * height * 3);
    std::vector<float> points, patches, heat, found;
    std::vector<bm::square> squares;
    bm::box now = {};
    int n_read = 0, n_lost = 0, n_waiting = 0;
    const auto look = [&]() { // the points of the frames that wait
        if (n_waiting == 0) { return true; }
        patches.resize((size_t) BODY_FRAMES * 2 * bm::n_patches * 3 * bm::patch * bm::patch);
        if (!run_part(BODY_POINTS, "points", of([](gemx & g) { return g.build_points(BODY_FRAMES * 2); }), { { "inp_patches", body_raw(patches) } }, heat) || !mtmd_gen_image_numbers("the points", heat)) { return false; }
        const size_t n_one = heat.size() / BODY_FRAMES;
        for (int i = 0; i < n_waiting; i++) { bm::add_points(&heat[i * n_one], squares[squares.size() - n_waiting + i], points); }
        n_waiting = 0;
        patches.clear();
        return true;
    };
    while (next(rgb.data())) {
        float ratio = 1.0f;
        const auto picture = bm::finder_input(rgb.data(), width, height, ratio);
        if (!run_part(BODY_FINDER, "person", find, { { "inp_picture", body_raw(picture) } }, found) || !mtmd_gen_image_numbers("the person", found)) { return false; }
        const auto all = bm::people(found, ratio);
        const auto * it = bm::the_person(all, now);
        n_read++;
        if (it) { now = *it; } else { n_lost++; if (squares.empty()) { continue; } } // one that is hidden for a while stays where it was
        squares.push_back(bm::around(now));
        bm::add_patches(rgb.data(), width, height, squares.back(), patches);
        if (++n_waiting == BODY_FRAMES && !look()) { return false; }
        if (n_read % 64 == 0 && !said((std::to_string(n_read) + " frames").c_str())) { return false; }
    }
    if (!look()) { return false; }
    if (squares.empty()) { LOG_ERR("%s: no person was found in %d frames\n", __func__, n_read); return false; }
    bm::at_its_rate(fps, points, squares);

    if (bm::legs_seen(points) < 0.5f) {
        LOG_WRN("%s: most frames do not show the legs, so how they stand is guessed: a clip with the whole person gives the right body\n", __func__);
        if (!said("most frames do not show the legs, how they stand is a guess")) { return false; }
    }
    if (!said("motion")) { return false; }
    const std::vector<float> still = { 1, 0, 0, 0, 1, 0 };
    std::vector<float> out;
    const int n_all = (int) squares.size();
    for (int from = 0; from < n_all; from += bm::n_window) { // shortcut: windows do not know of each other, as its publisher runs it. Should a seam be seen, let them lie over each other
        const int n = std::min(bm::n_window, n_all - from);
        const auto s = bm::seen_of(points, squares, from, n, width, height);
        std::vector<float> made;
        if (!run_part(BODY_MOTION, std::to_string(n) + " frames", of([n](gemx & g) { return g.build_motion(n); }), { { "inp_xy", body_raw(s.xy) }, { "inp_there", body_raw(s.there) }, { "inp_camera", body_raw(s.camera) },
                { "inp_known", body_raw(s.known) }, { "inp_pos", body_raw(s.pos) }, { "inp_still", body_raw(still) } }, made) || !mtmd_gen_image_numbers("the motion", made)) { return false; }
        out.insert(out.end(), made.begin(), made.end());
    }
    auto moves = bm::moves_of(out, tables);
    const auto body = bm::body_of(tables, moves.identity, moves.scales);
    bm::stand(moves, body);
    std::vector<std::string> names = { "" };
    for (float c : tables.at("names")) { if (c == '\n') { names.emplace_back(); } else { names.back() += (char) c; } }
    names.erase(names.begin()); // what holds all of it
    LOG_INF("%s: %d frames, the person was hidden in %d of them, %.1f s of motion in %.1f s\n", __func__, n_read, n_lost, n_all / bm::fps, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return bm::write_glb(path, body, moves, names, { points.begin(), points.begin() + bm::n_points * 3 });
}
