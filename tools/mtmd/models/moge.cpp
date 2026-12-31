#include "../mtmd-gen-image.h"
#include "../panorama-fork.h"

#include <chrono>

// MoGe-3 (github.com/microsoft/MoGe): how far each pixel of a picture is, how its surface lies and where there is none. DINOv2 sees, convolutions grow its rows to maps, and a network over
// the pixels as voxels makes the distances exact. With it a panorama becomes a scene of Gaussians, as Orb and Mundus do it.

using moge = mtmd_graph_moge;

static constexpr int MOGE_SEES[] = { 5, 11, 17, 23 }; // layers of the encoder that are read
static constexpr float MOGE_EPS = 1e-6f;

std::vector<float> mtmd_graph_moge::plane(int w, int h, double aspect) {
    const double len = std::sqrt(1.0 + aspect * aspect), across = aspect / len, down = 1.0 / len;
    std::vector<float> res((size_t) 2 * w * h);
    for (int i = 0; i < w * h; i++) {
        res[i]         = (float) (across * ((2 * (i % w) + 1.0) / w - 1.0));
        res[i + w * h] = (float) (down   * ((2 * (i / w) + 1.0) / h - 1.0));
    }
    return res;
}

mtmd_graph_moge::sizes mtmd_graph_moge::size_of(int w, int h) {
    const double aspect = (double) w / h;
    return { (int) std::nearbyint(std::sqrt(n_rows_most * aspect)), (int) std::nearbyint(std::sqrt(n_rows_most / aspect)) };
}

mtmd_graph_moge::voxel_levels mtmd_graph_moge::levels_of(const std::vector<float> & logs, int w, int h) {
    voxel_levels res;
    std::vector<int32_t> z(logs.size());
    int32_t least = std::numeric_limits<int32_t>::max();
    for (size_t i = 0; i < z.size(); i++) { z[i] = (int32_t) std::nearbyint(logs[i] * 256.0f); least = std::min(least, z[i]); }
    std::vector<voxel> at(z.size());
    for (size_t i = 0; i < z.size(); i++) { z[i] -= least; at[i] = { (int32_t) (i / w), (int32_t) (i % w), z[i] }; }
    for (int level = 0; level < n_levels; level++) {
        auto & l = res.levels[level];
        l.n = (int) at.size();
        if (level == 0) { // a pixel has one voxel: no search
            l.reads.resize(27 * at.size());
            pano_rows(h, [&](int y) {
                for (int x = 0; x < w; x++) {
                    const size_t i = (size_t) y * w + x;
                    for (int k = 0; k < 27; k++) {
                        const int yy = y + k / 9 - 1, xx = x + k / 3 % 3 - 1;
                        const size_t j = (size_t) yy * w + xx;
                        l.reads[27 * i + k] = yy >= 0 && yy < h && xx >= 0 && xx < w && z[j] == z[i] + k % 3 - 1 ? (int32_t) j : l.n;
                    }
                }
            });
        } else {
            l.reads = voxel_neighbours(at);
        }
        if (level + 1 == n_levels) {
            for (const auto & v : at) { l.above.push_back(v[0] * (w >> level) + v[1]); }
            break;
        }
        // two by two by two become one
        std::vector<voxel> next;
        std::vector<int32_t> last((size_t) ((w >> level) / 2) * ((h >> level) / 2), -1), before; // the voxels over a cell are a chain
        l.above.resize(at.size());
        for (size_t i = 0; i < at.size(); i++) {
            const voxel v = { at[i][0] / 2, at[i][1] / 2, at[i][2] / 2 };
            int32_t & top = last[(size_t) v[0] * ((w >> level) / 2) + v[1]];
            int32_t j = top;
            while (j >= 0 && next[j][2] != v[2]) { j = before[j]; }
            if (j < 0) { j = (int32_t) next.size(); next.push_back(v); before.push_back(top); top = j; }
            l.above[i] = j;
        }
        l.below.assign(8 * next.size(), l.n);
        l.part.assign(next.size(), 0.0f);
        for (size_t i = 0; i < at.size(); i++) { const int32_t j = l.above[i]; l.below[(size_t) l.part[j]++ * next.size() + j] = (int32_t) i; }
        for (float & p : l.part) { p = 1.0f / p; }
        at = std::move(next);
    }
    return res;
}

// a 3 x 3 convolution, what lies outside is as the edge
ggml_tensor * mtmd_graph_moge::edged(const std::string & name, ggml_tensor * x) const {
    const int64_t w = x->ne[0], h = x->ne[1], n = x->ne[2];
    auto row = [&](int64_t y) { return ggml_view_3d(ctx0, x, w, 1, n, x->nb[1], x->nb[2], y * x->nb[1]); };
    ggml_tensor * tall = ggml_concat(ctx0, ggml_concat(ctx0, row(0), x, 1), row(h - 1), 1);
    auto column = [&](int64_t c) { return ggml_cont(ctx0, ggml_view_3d(ctx0, tall, 1, h + 2, n, tall->nb[1], tall->nb[2], c * tall->nb[0])); };
    return conv(ggml_concat(ctx0, ggml_concat(ctx0, column(0), tall, 0), column(w - 1), 0), name, 1, 0);
}

// maps that double their size with each level. in: what each level reads
std::vector<ggml_tensor *> mtmd_graph_moge::grown(const std::string & top, const std::vector<ggml_tensor *> & in) const {
    std::vector<ggml_tensor *> res;
    ggml_tensor * x = nullptr;
    for (int level = 0; level < n_levels; level++) {
        const std::string of = std::to_string(level);
        ggml_tensor * y = conv(in[level], top + "input_blocks." + of, 1, 0);
        x = x ? ggml_add(ctx0, x, y) : y;
        for (int i = 0; has(top + "res_blocks." + of + "." + std::to_string(i) + ".layers.2.weight"); i++) {
            const std::string name = top + "res_blocks." + of + "." + std::to_string(i) + ".layers.";
            x = ggml_add(ctx0, x, edged(name + "5", ggml_relu(ctx0, edged(name + "2", ggml_relu(ctx0, x)))));
        }
        res.push_back(x);
        if (level + 1 == n_levels) { break; }
        const std::string name = top + "resamplers." + of + ".";
        if (has(name + "0.weight")) {
            ggml_tensor * b = weight(name + "0.bias");
            x = ggml_add(ctx0, ggml_conv_transpose_2d_p0(ctx0, weight(name + "0.weight"), x, 2), ggml_reshape_3d(ctx0, b, 1, 1, b->ne[0]));
        } else {
            x = ggml_interpolate(ctx0, x, 2 * x->ne[0], 2 * x->ne[1], x->ne[2], 1, GGML_SCALE_MODE_BILINEAR);
        }
        x = edged(name + "1", x);
    }
    return res;
}

ggml_cgraph * mtmd_graph_moge::build_maps(sizes s) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string top = "moge.", eye = top + "encoder.backbone.";
        const int64_t n = (int64_t) s.w * s.h;
        ggml_tensor * x = linear(eye + "patch_embed.proj", input(GGML_TYPE_F32, "inp_patches", 3 * n_patch_side * n_patch_side, n));
        const int64_t width = x->ne[0], n_head = width / 64;
        ggml_tensor * pos = weight(eye + "pos_embed");
        const int64_t side = (int64_t) std::lround(std::sqrt((double) pos->ne[1] - 1));
        ggml_tensor * places = ggml_reshape_3d(ctx0, ggml_view_2d(ctx0, pos, width, side * side, pos->nb[1], pos->nb[1]), width, side, side);
        // shortcut: the reference scales by (size + 0.1) / side, which moves a place by at most 0.06 of a cell
        places = ggml_interpolate(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, places, 2, 0, 1, 3)), s.w, s.h, width, 1, GGML_SCALE_MODE_BICUBIC);
        x = ggml_add(ctx0, x, ggml_cont_2d(ctx0, ggml_permute(ctx0, places, 1, 2, 0, 3), width, n));
        x = ggml_concat(ctx0, ggml_add(ctx0, ggml_reshape_2d(ctx0, weight(eye + "cls_token"), width, 1), ggml_view_2d(ctx0, pos, width, 1, pos->nb[1], 0)), x, 1);
        ggml_tensor * seen = nullptr, * first = nullptr;
        for (int il = 0; il <= MOGE_SEES[3]; il++) {
            const std::string name = eye + "blocks." + std::to_string(il) + ".";
            ggml_tensor * h = linear(name + "attn.qkv", normed(name + "norm1", x, MOGE_EPS));
            auto heads = [&](int i) { return ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, h, width, n + 1, h->nb[1], i * width * h->nb[0])), width / n_head, n_head, n + 1); };
            x = ggml_add(ctx0, x, ggml_mul(ctx0, linear(name + "attn.proj", attention(heads(0), heads(1), heads(2))), weight(name + "ls1.gamma")));
            h = linear(name + "mlp.fc2", ggml_gelu_erf(ctx0, linear(name + "mlp.fc1", normed(name + "norm2", x, MOGE_EPS))));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, h, weight(name + "ls2.gamma")));
            for (int i = 0; i < 4; i++) {
                if (MOGE_SEES[i] != il) { continue; }
                h     = normed(eye + "norm", x, MOGE_EPS);
                first = ggml_view_2d(ctx0, h, width, 1, h->nb[1], 0);
                h     = linear(top + "encoder.output_projections." + std::to_string(i), ggml_view_2d(ctx0, h, width, n, h->nb[1], h->nb[1]));
                seen  = seen ? ggml_add(ctx0, seen, h) : h;
            }
        }
        std::vector<ggml_tensor *> in;
        for (int level = 0; level < n_levels; level++) {
            in.push_back(input(GGML_TYPE_F32, ("inp_plane_" + std::to_string(level)).c_str(), (int64_t) s.w << level, (int64_t) s.h << level, 2));
        }
        in[0] = ggml_concat(ctx0, ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, seen)), s.w, s.h, seen->ne[0]), in[0], 2);
        const auto known = grown(top + "neck.", in);
        for (const char * head : { "points_head.", "normal_head.", "mask_head." }) {
            ggml_tensor * map = conv(grown(top + head, known).back(), top + head + "output_blocks." + std::to_string(n_levels - 1), 1, 0);
            map = ggml_reshape_1d(ctx0, map, ggml_nelements(map));
            out = out ? ggml_concat(ctx0, out, map, 0) : map;
        }
        ggml_tensor * scale = linear(top + "scale_head.4", ggml_relu(ctx0, linear(top + "scale_head.2", ggml_relu(ctx0, linear(top + "scale_head.0", first)))));
        out = ggml_concat(ctx0, ggml_concat(ctx0, out, ggml_reshape_1d(ctx0, seen, ggml_nelements(seen)), 0), ggml_reshape_1d(ctx0, scale, 1), 0);
    });
    return finish(out);
}

ggml_cgraph * mtmd_graph_moge::build_exact(const voxel_levels & v, int n_seen) {
    make_room(1);
    lane_rows = 1;
    ggml_tensor * out = nullptr;
    on_lane(0, [&](int, int) {
        const std::string top = "moge.refiner.";
        ggml_tensor * near_[n_levels], * skip[n_levels], * above[n_levels];
        auto of = [](const char * name, int level) { return std::string(name) + "_" + std::to_string(level); };
        auto block = [&](const std::string & name, ggml_tensor * x, int level) {
            ggml_tensor * h = around(name + "conv1", ggml_silu(ctx0, normed(name + "norm1", x, MOGE_EPS)), near_[level]);
            return ggml_add(ctx0, x, around(name + "conv2", ggml_silu(ctx0, h), near_[level]));
        };
        ggml_tensor * x = linear(top + "input_proj", input(GGML_TYPE_F32, "inp_points", 3, v.levels[0].n));
        for (int level = 0; level < n_levels; level++) {
            const auto & l = v.levels[level];
            near_[level] = input(GGML_TYPE_I32, of("inp_near", level).c_str(), 27 * (int64_t) l.n);
            above[level] = input(GGML_TYPE_I32, of("inp_above", level).c_str(), l.n);
            x = skip[level] = block(top + "down_stages." + std::to_string(level) + ".0.", x, level);
            if (level + 1 == n_levels) { break; }
            const int64_t m = v.levels[level + 1].n;
            ggml_tensor * below = input(GGML_TYPE_I32, of("inp_below", level).c_str(), 8 * m), * all = ggml_pad(ctx0, x, 0, 1, 0, 0), * sum = nullptr; // the row of zeros
            for (int i = 0; i < 8; i++) {
                ggml_tensor * one = ggml_get_rows(ctx0, all, ggml_view_1d(ctx0, below, m, i * m * below->nb[0]));
                sum = sum ? ggml_add(ctx0, sum, one) : one;
            }
            x = linear(top + "downsample_blocks." + std::to_string(level) + ".linear", ggml_mul(ctx0, sum, input(GGML_TYPE_F32, of("inp_part", level).c_str(), 1, m)));
        }
        ggml_tensor * seen = linear(top + "encoder_fuse", input(GGML_TYPE_F32, "inp_seen", n_seen_width + 2, n_seen));
        x = ggml_concat(ctx0, x, ggml_get_rows(ctx0, seen, above[n_levels - 1]), 0);
        x = linear(top + "fuse_proj.2", ggml_silu(ctx0, linear(top + "fuse_proj.0", x)));
        x = block(top + "bottleneck_stage.0.", x, n_levels - 1);
        for (int i = 0; i + 1 < n_levels; i++) {
            const int level = n_levels - 2 - i;
            x = ggml_get_rows(ctx0, linear(top + "upsample_blocks." + std::to_string(i) + ".linear", x), above[level]);
            x = block(top + "up_stages." + std::to_string(i) + ".0.", ggml_add(ctx0, x, skip[level]), level);
        }
        out = linear(top + "out_proj", x);
    });
    return finish(out);
}

//
// mtmd_gen_image_runner
//

bool mtmd_gen_image_runner::is_world() const { return model.cbx_tensors.count("v.gen.moge.encoder.backbone.pos_embed") > 0; }

template <typename T> static std::pair<const void *, size_t> moge_raw(const std::vector<T> & v) { return { v.data(), v.size() * sizeof(T) }; }

bool mtmd_gen_image_runner::see_distances(const std::vector<float> & rgb, int w, int h, int n_exact, distances & res) {
    const auto s = moge::size_of(w, h);
    const double aspect = (double) w / h;
    std::vector<std::vector<float>> planes;
    for (int level = 0; level < moge::n_levels; level++) { planes.push_back(moge::plane(s.w << level, s.h << level, aspect)); }
    const auto patches = pano_patches(rgb, w, h, s.w, s.h, moge::n_patch_side);
    inputs inp = { { "inp_patches", moge_raw(patches) } };
    for (int level = 0; level < moge::n_levels; level++) { inp.push_back({ "inp_plane_" + std::to_string(level), moge_raw(planes[level]) }); }
    std::vector<float> made;
    auto run = [&](const std::string & shape, const std::function<ggml_cgraph * (moge &)> & build, const inputs & in, std::vector<float> & out) {
        return run_part(WORLD_DISTANCE, shape, [&, build]() {
            auto g = std::make_unique<moge>(weights);
            set_lanes(*g);
            ggml_cgraph * gf = build(*g);
            graph = std::move(g);
            return gf;
        }, in, out);
    };
    if (!run("maps of " + std::to_string(s.w) + " x " + std::to_string(s.h) + " patches", [&](moge & g) { return g.build_maps(s); }, inp, made)) { return false; }
    const int mw = s.w << (moge::n_levels - 1), mh = s.h << (moge::n_levels - 1);
    const size_t n = (size_t) mw * mh, n_rows = (size_t) s.w * s.h;
    GGML_ASSERT(made.size() == 7 * n + moge::n_seen_width * n_rows + 1);
    res.w = mw;
    res.h = mh;
    res.points.resize(3 * n);
    res.normals.resize(3 * n);
    for (size_t i = 0; i < 3 * n; i++) { res.points[3 * (i % n) + i / n] = made[i]; res.normals[3 * (i % n) + i / n] = made[3 * n + i]; }
    res.there.assign(made.begin() + 6 * n, made.begin() + 7 * n);
    res.scale = std::exp(made.back());

    std::vector<float> seen((moge::n_seen_width + 2) * n_rows);
    for (size_t i = 0; i < n_rows; i++) {
        float * row = &seen[i * (moge::n_seen_width + 2)];
        std::copy_n(&made[7 * n + i * moge::n_seen_width], moge::n_seen_width, row);
        for (int c = 0; c < 2; c++) { row[moge::n_seen_width + c] = planes[0][c * n_rows + i]; }
    }
    std::vector<float> logs(n), more;
    for (int round = 0; round < n_exact; round++) {
        for (size_t i = 0; i < n; i++) { logs[i] = res.points[3 * i + 2]; }
        const auto v = moge::levels_of(logs, mw, mh);
        inputs in = { { "inp_points", moge_raw(res.points) }, { "inp_seen", moge_raw(seen) } };
        std::string shape = "voxels";
        for (int level = 0; level < moge::n_levels; level++) {
            const auto & l = v.levels[level];
            const std::string of = "_" + std::to_string(level);
            shape += " " + std::to_string(l.n);
            in.push_back({ "inp_near" + of, moge_raw(l.reads) });
            in.push_back({ "inp_above" + of, moge_raw(l.above) });
            if (level + 1 < moge::n_levels) { in.push_back({ "inp_below" + of, moge_raw(l.below) }); in.push_back({ "inp_part" + of, moge_raw(l.part) }); }
        }
        if (!run(shape, [&](moge & g) { return g.build_exact(v, (int) n_rows); }, in, more)) { return false; }
        for (size_t i = 0; i < n; i++) { res.points[3 * i + 2] += more[i]; }
    }
    return true;
}

// shortcut: one view after the other on one GPU; each view knows nothing of the others, so every GPU could take some
bool mtmd_gen_image_runner::make_world(std::vector<float> rgb, int w, int h, const std::function<bool(const char *)> & said, splats_fork & splats) {
    const auto begun = std::chrono::steady_clock::now();
    auto last = begun;
    auto passed = [&](const char * what) {
        const auto now = std::chrono::steady_clock::now();
        LOG_INF("%s: %s: %.0f ms\n", "make_world", what, std::chrono::duration<double, std::milli>(now - last).count());
        last = now;
    };
    static constexpr int w_most = 4096;
    if (w > w_most) { rgb = pano_shrunk(rgb, w, h, w_most, w_most / 2); w = w_most; h = w / 2; }
    if (h != w / 2 || w % 2) { rgb = pano_shrunk(rgb, w, h, w / 2 * 2, w / 2); w = w / 2 * 2; h = w / 2; }

    if (!said("the sky")) { return false; }
    std::vector<float> sure[2];
    distances d;
    for (int i = 0; i < 2; i++) {
        const int sw = std::min(2048, w), sh = sw / 2;
        const auto scaled = pano_resize(i ? pano_turned(rgb, w, h, 3, false) : rgb, w, h, 3, sw, sh);
        if (!see_distances(scaled, sw, sh, 0, d)) { return false; }
        for (float & x : d.there) { x = 1 / (1 + std::exp(-x)); }
        sure[i] = pano_resize(d.there, d.w, d.h, 1, w, h);
    }
    sure[1] = pano_turned(sure[1], w, h, 1, true);
    for (int y = 0; y < h; y++) { const float part = pano_turned_part(y, h); for (int x = 0; x < w; x++) { float & a = sure[0][(size_t) y * w + x]; a = (1 - part) * a + part * sure[1][(size_t) y * w + x]; } }
    const auto sky = pano_sky(sure[0], w, h);
    passed("the sky");

    const auto views = pano_views();
    const int side = pano_view_side(w);
    std::vector<pano_seen> seen;
    for (size_t i = 0; i < views.size(); i++) {
        if (!said(("distances " + std::to_string(i + 1) + " of " + std::to_string(views.size())).c_str())) { return false; }
        if (!see_distances(pano_view_picture(rgb, w, h, views[i], side), side, side, 3, d)) { return false; }
        if (!mtmd_gen_image_numbers("distances", d.points)) { return false; }
        seen.push_back(pano_seen_of(d.points, d.normals, d.there, d.w, d.scale, views[i], side));
    }
    passed("distances of all views");
    if (!said("one scene of all views")) { return false; }
    pano_agree(seen, views);
    passed("their scales");
    const auto fused = pano_fuse(seen, views, w);
    LOG_INF("%s: one distance for each of %d x %d pixels, %d rounds\n", "make_world", w, h, fused.n_rounds);
    passed("one distance for each pixel");
    if (!said("Gaussians")) { return false; }
    const auto scene = pano_scene_of(rgb, fused, sky);
    splats = pano_splats(scene);
    if (splats.n == 0) { LOG_ERR("%s: no surface was found in the picture\n", "make_world"); return false; }
    pano_upright(splats);
    passed("Gaussians");
    LOG_INF("%s: %zu Gaussians, %.1f %% of the picture is sky, %.0f ms\n", "make_world", splats.n, 100.0 * std::count(scene.sky.begin(), scene.sky.end(), 1) / scene.sky.size(),
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begun).count());
    return true;
}
