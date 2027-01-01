#include "../mtmd-gen-image.h"
#include "../mesh-views-fork.h"
#include "../object-picture-fork.h"
#include "llama-fork.h"

#include <algorithm>
#include <cmath>
#include <memory>

// The colours of Kandinsky3D: a picture network of the kind of CogView4 paints six views of a mesh on one sheet. It reads where the surface lies at each pixel and how it is turned, and the picture of the thing stands
// before the sheet. A second sheet beside it holds metal and roughness. Then each corner of the mesh takes its values from the views that show it.
// Ported from the code of its publisher and from diffusers.

using kan_colours = mtmd_graph_kandinsky3d_colours;

static constexpr float KAC_EPS = 1e-5f;

template <typename T> static std::pair<const void *, size_t> kac_raw(const std::vector<T> & v) { return { v.data(), v.size() * sizeof(T) }; }
template <typename T> static std::pair<const void *, size_t> kac_raw(std::vector<T> && v) = delete;

std::vector<float> mtmd_graph_kandinsky3d_colours::levels(int n_steps) {
    std::vector<float> res;
    for (int i = 0; i < n_steps; i++) {
        const float t = time_of(i, n_steps) / 1000.0f;
        res.push_back(n_shift * t / (1.0f + (n_shift - 1.0f) * t));
    }
    res.push_back(0.0f);
    return res;
}

// the network is told the time before the shift
float mtmd_graph_kandinsky3d_colours::time_of(int step, int n_steps) { return n_steps == 1 ? 1000.0f : std::floor((float) (1000.0 - step * 999.0 / (n_steps - 1) + 1e-6)); }

void mtmd_graph_kandinsky3d_colours::places(std::vector<int32_t> & rows, std::vector<int32_t> & columns) {
    rows.assign(n_text, 0);
    columns.assign(n_text, 0);
    for (int i = 0; i < n_seen + n_sheet; i++) {
        const int at = i < n_seen ? i : i + n_seen; // the picture takes the first places of the sheet it was laid out with, two pictures beside each other above the views
        rows.push_back(at / n_wide * 2);
        columns.push_back(at % n_wide * 4);
    }
}

ggml_cgraph * mtmd_graph_kandinsky3d_colours::build_velocity(int n_passes) {
    make_room(n_passes);
    lane_rows = n_passes;
    ggml_tensor * first = nullptr;
    for (int j = 0; j < n_passes; j++) { on_lane(j, [&](int, int) {
        const std::string of = j == 0 ? "" : "_1", top = "kan_paint.";
        const int64_t width = weight(top + "proj_out.weight")->ne[0], n_heads = width / n_head, n = n_text + n_seen + n_sheet;
        ggml_tensor * x    = ggml_concat(ctx0, input(GGML_TYPE_F32, ("inp_seen" + of).c_str(), n_read, n_seen), input(GGML_TYPE_F32, ("inp_latent" + of).c_str(), n_read, n_sheet), 1);
        ggml_tensor * rows = input(GGML_TYPE_I32, ("inp_rows" + of).c_str(), n), * columns = input(GGML_TYPE_I32, ("inp_columns" + of).c_str(), n);
        x = linear(top + "patch_embed.proj", x);
        ggml_tensor * text = ggml_repeat_4d(ctx0, weight(top + "patch_embed.text_proj.bias"), width, n_text, 1, 1); // its text is rows of zeros
        auto embedded = [&](const std::string & name, ggml_tensor * y) { return linear(name + ".linear_2", ggml_silu(ctx0, linear(name + ".linear_1", y))); };
        ggml_tensor * time  = ggml_timestep_embedding(ctx0, input(GGML_TYPE_F32, ("inp_time" + of).c_str(), 1), (int) weight(top + "time_condition_embed.timestep_embedder.linear_1.weight")->ne[0], 10000);
        ggml_tensor * sizes = ggml_timestep_embedding(ctx0, input(GGML_TYPE_F32, ("inp_sizes" + of).c_str(), 6), 256, 10000);
        time = ggml_silu(ctx0, ggml_add(ctx0, embedded(top + "time_condition_embed.timestep_embedder", time), embedded(top + "time_condition_embed.condition_embedder", ggml_reshape_1d(ctx0, sizes, 6 * 256))));
        auto plain = [&](ggml_tensor * y) { return ggml_norm(ctx0, y, KAC_EPS); };
        for (int il = 0; has(top + "transformer_blocks." + std::to_string(il) + ".attn1.to_q.weight"); il++) {
            const std::string name = top + "transformer_blocks." + std::to_string(il) + ".";
            ggml_tensor * mod = linear(name + "norm1.linear", time);
            auto of_mod  = [&](int i) { return ggml_view_1d(ctx0, mod, width, i * width * mod->nb[0]); }; // each thing for the views, then for the text
            auto changed = [&](ggml_tensor * y, int shift, int scale) { return ggml_add(ctx0, ggml_add(ctx0, y, ggml_mul(ctx0, y, of_mod(scale))), of_mod(shift)); };
            ggml_tensor * h = ggml_concat(ctx0, changed(plain(text), 1, 3), changed(plain(x), 0, 2), 1);
            auto turned = [&](const char * proj) {
                ggml_tensor * y = ggml_norm(ctx0, ggml_reshape_3d(ctx0, linear(name + proj, h), n_head, n_heads, n), KAC_EPS);
                // the values of a pair lie half a head apart, those of the rows before those of the columns: with its two middle quarters swapped a head has both halves for themselves
                y = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_4d(ctx0, y, n_head / 4, 2, 2, n_heads * n), 0, 2, 1, 3));
                y = ggml_reshape_3d(ctx0, y, n_head, n_heads, n);
                for (int axis = 0; axis < 2; axis++) {
                    y = ggml_rope_ext(ctx0, y, axis == 0 ? rows : columns, nullptr, n_head / 2, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                    ggml_rope_set_offset(y, axis * n_head / 2);
                }
                return y;
            };
            ggml_tensor * q = turned("attn1.to_q"), * k = turned("attn1.to_k");
            h = linear(name + "attn1.to_out.0", attention(q, k, ggml_reshape_3d(ctx0, linear(name + "attn1.to_v", h), n_head, n_heads, n)));
            auto own = [&](ggml_tensor * y, bool of_text) { return ggml_view_2d(ctx0, y, width, of_text ? n_text : n - n_text, y->nb[1], of_text ? 0 : n_text * y->nb[1]); };
            text = ggml_add(ctx0, text, ggml_mul(ctx0, own(h, true), of_mod(5)));
            x    = ggml_add(ctx0, x, ggml_mul(ctx0, own(h, false), of_mod(4)));
            h = ggml_concat(ctx0, changed(plain(text), 7, 9), changed(plain(x), 6, 8), 1);
            h = linear(name + "ff.net.2", ggml_gelu(ctx0, linear(name + "ff.net.0.proj", h)));
            text = ggml_add(ctx0, text, ggml_mul(ctx0, own(h, true), of_mod(11)));
            x    = ggml_add(ctx0, x, ggml_mul(ctx0, own(h, false), of_mod(10)));
        }
        x = ggml_view_2d(ctx0, x, width, n_sheet, x->nb[1], n_seen * x->nb[1]);
        ggml_tensor * mod = linear(top + "norm_out.linear", time), * y = plain(x);
        y = ggml_add(ctx0, ggml_add(ctx0, y, ggml_mul(ctx0, y, ggml_view_1d(ctx0, mod, width, 0))), ggml_view_1d(ctx0, mod, width, width * mod->nb[0]));
        y = linear(top + "proj_out", y);
        if (j == 0) { first = y; return; }
        ggml_set_name(y, "out_1");
        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);
    }); }
    return finish(first);
}

bool mtmd_gen_image_runner::is_kandinsky3d_coloured() const { return is_kandinsky3d() && model.cbx_tensors.count("v.gen.kan_paint.patch_embed.proj.weight") > 0; }

bool mtmd_gen_image_runner::make_painted(const unsigned char * rgba, int width, int height, uint64_t seed, const std::function<bool(const char *)> & said, const voxel_mesh & mesh, std::vector<float> & looks) {
    static constexpr int side = kan_colours::n_view, n_wide = 2 * side, n_high = 3 * side, n_values = kan_colours::n_values; // of the sheet
    static constexpr size_t n_pixels = (size_t) n_wide * n_high;
    if (!said("views of the mesh")) { return false; }
    const voxel_mesh before = mesh_before_cameras(mesh);
    const auto normals = mesh_normals(before);
    std::vector<mesh_view> views;
    for (const auto & camera : mesh_cameras) { views.push_back(mesh_seen(before, normals, camera, side)); }
    auto at_sheet = [](int view, size_t pixel, int c) { return c * n_pixels + (view / 2 * (size_t) side + pixel / side) * n_wide + view % 2 * (size_t) side + pixel % side; };
    std::vector<float> places(3 * n_pixels), turned(3 * n_pixels), start(3 * n_pixels);
    std::vector<std::array<int, 2>> boxes; // how wide and high the thing is in each view
    for (int v = 0; v < 6; v++) {
        int left = side, top = side, right = -1, bottom = -1;
        for (size_t p = 0; p < (size_t) side * side; p++) {
            const bool there = views[v].depth[p] > 0.0f;
            for (int c = 0; c < 3; c++) {
                places[at_sheet(v, p, c)] = views[v].place[3 * p + c];
                turned[at_sheet(v, p, c)] = 2.0f * views[v].normal[3 * p + c] - 1.0f;
                start[at_sheet(v, p, c)]  = c == 1 && there ? 1.0f : -1.0f; // rough and no metal
            }
            if (!there) { continue; }
            const int x = (int) (p % side), y = (int) (p / side);
            left = std::min(left, x); right = std::max(right, x); top = std::min(top, y); bottom = std::max(bottom, y);
        }
        if (right >= 0) { boxes.push_back({ right + 1 - left, bottom + 1 - top }); }
    }
    const auto shown = object_cut_like(rgba, width, height, boxes, side);
    if (boxes.empty() || shown.empty()) { LOG_ERR("%s: there is nothing to paint\n", __func__); return false; }
    std::vector<float> picture(3 * (size_t) side * side), mask(picture.size());
    for (size_t i = 0; i < picture.size(); i++) {
        const size_t p = i % ((size_t) side * side), c = i / ((size_t) side * side);
        const bool there = shown[4 * p + 3] > 128.0f / 255.0f;
        picture[i] = there ? 2.0f * shown[4 * p + c] - 1.0f : -1.0f;
        mask[i]    = there ? 1.0f : 0.0f;
    }

    if (!said("looking at the views")) { return false; }
    std::vector<float> of_places, of_turned, of_start, of_picture, of_mask;
    if (!run_vae(true, n_wide, n_high, { 1 }, places, of_places) || !run_vae(true, n_wide, n_high, { 1 }, turned, of_turned) || !run_vae(true, n_wide, n_high, { 1 }, start, of_start) ||
        !run_vae(true, side, side, { 1 }, picture, of_picture) || !run_vae(true, side, side, { 1 }, mask, of_mask)) { return false; }
    for (const auto & [name, v] : { std::make_pair("latent of the places", &of_places), std::make_pair("latent of the turns", &of_turned), std::make_pair("latent of the picture", &of_picture) }) {
        if (!mtmd_gen_image_numbers(name, *v)) { return false; }
    }
    static constexpr int n_half = n_values / 2; // the colours, and then metal and roughness: each a latent of the same encoder
    std::vector<float> seen((size_t) kan_colours::n_read * kan_colours::n_seen, 0.0f);
    const std::vector<float> nothing(seen);
    for (size_t i = 0; i < kan_colours::n_seen; i++) {
        std::copy_n(&of_picture[i * n_half], n_half, &seen[i * kan_colours::n_read]);
        std::copy_n(&of_mask[i * n_half], n_half, &seen[(i + 1) * kan_colours::n_read - n_half]);
    }
    std::vector<float> x((size_t) n_values * kan_colours::n_sheet);
    const auto noise = mtmd_gen_image_philox(seed, x.size() / 2, 0);
    for (size_t i = 0; i < kan_colours::n_sheet; i++) {
        std::copy_n(&noise[i * n_half], n_half, &x[i * n_values]);
        std::copy_n(&of_start[i * n_half], n_half, &x[i * n_values + n_half]);
    }

    std::vector<int32_t> rows, columns;
    kan_colours::places(rows, columns);
    const std::vector<float> sizes = { (float) n_high, (float) n_wide, 0.0f, 0.0f, (float) n_high, (float) n_wide };
    const char * o = llama_moe_get_opt("object-steps"); // fewer are faster and less exact
    const int n_steps = o ? std::clamp(std::atoi(o), 1, 100) : kan_colours::n_steps;
    const auto levels = kan_colours::levels(n_steps);
    object_net net;
    net.part   = KAN_PAINT;
    net.n_rows = (int) rows.size();
    net.shape  = "six views of the mesh";
    net.builds = [&](bool with, bool without) {
        const int n_passes = with + without;
        return [this, n_passes]() { auto g = std::make_unique<kan_colours>(weights); set_lanes(*g); ggml_cgraph * gf = g->build_velocity(n_passes); graph = std::move(g); return gf; };
    };
    net.reads = [&](const std::vector<float> & x) {
        std::vector<float> res((size_t) kan_colours::n_read * kan_colours::n_sheet);
        for (size_t i = 0; i < kan_colours::n_sheet; i++) {
            float * to = std::copy_n(&x[i * n_values], n_values, &res[i * kan_colours::n_read]);
            to = std::copy_n(&of_places[i * n_half], n_half, to);
            std::copy_n(&of_turned[i * n_half], n_half, to);
        }
        return res;
    };
    net.give = [&](const std::string & of, bool with, const std::vector<float> & now, const std::vector<float> & time) {
        return inputs{ { "inp_latent" + of, kac_raw(now) }, { "inp_seen" + of, kac_raw(with ? seen : nothing) }, { "inp_time" + of, kac_raw(time) }, { "inp_sizes" + of, kac_raw(sizes) }, { "inp_rows" + of, kac_raw(rows) }, { "inp_columns" + of, kac_raw(columns) } };
    };
    net.waves = [&](float level) {
        size_t i = 0;
        while (i + 1 < levels.size() && levels[i] > level) { i++; }
        return std::vector<float>{ kan_colours::time_of((int) i, n_steps) };
    };
    net.show  = [&](int step, int n_steps, const std::vector<float> &) { return live(step, n_steps, 0, 0, 0, nullptr); };
    net.mixes = [&](std::vector<float> & v, const std::vector<float> & without) {
        for (size_t i = 0; i < v.size(); i++) { v[i] = without[i] + (i % n_values < n_half ? 2.5f : 1.5f) * (v[i] - without[i]); } // the colours listen more to the picture
    };
    object_steps how = { n_steps, 1.0f, 2.5f, 0.0f, 0, 0.0f, 1.0f };
    how.levels = levels;
    if (!said("colours") || !object_walk(net, how, x)) { return false; }

    std::vector<float> half((size_t) n_half * kan_colours::n_sheet), sheets[2];
    for (int k = 0; k < 2; k++) {
        for (size_t i = 0; i < kan_colours::n_sheet; i++) { std::copy_n(&x[i * n_values + k * n_half], n_half, &half[i * n_half]); }
        if (!said("painting the mesh") || !run_vae(false, n_wide, n_high, { 1 }, half, sheets[k]) || !mtmd_gen_image_numbers(k == 0 ? "sheet of the colours" : "sheet of metal and roughness", sheets[k])) { return false; }
        for (float & v : sheets[k]) { v = std::clamp(0.5f * v + 0.5f, 0.0f, 1.0f); }
    }
    std::vector<std::vector<float>> pictures;
    for (int v = 0; v < 6; v++) {
        std::vector<float> all(5 * (size_t) side * side);
        for (size_t p = 0; p < (size_t) side * side; p++) {
            for (int c = 0; c < 5; c++) { all[5 * p + c] = sheets[c / 3][at_sheet(v, p, c % 3)]; } // red, green, blue, metal, rough
        }
        pictures.push_back(std::move(all));
    }
    const size_t n_painted = mesh_paint(before, views, pictures, looks);
    LOG_INF("%s: %zu of %zu corners are seen in the six views\n", __func__, n_painted, mesh.vertices.size());
    return n_painted > 0;
}
