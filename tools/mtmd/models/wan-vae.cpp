#include "../mtmd-gen-image.h"
#include "../mtmd-parts.h"

#include <cmath>

// The causal video VAE of the Wan 2.2 family. A single picture is a clip of one frame: Qwen-Image-2.1 uses the same graph
// with files that lack the convolutions over time. Ported from stable-diffusion.cpp.

static constexpr int GEN_IMAGE_MAX_NODES = 32768;

//
// mtmd_gen_image_graph
//

mtmd_gen_image_graph::mtmd_gen_image_graph(const mtmd_gen_image_weights & weights) : weights(weights) { make_room(1); }

void mtmd_gen_image_graph::make_room(size_t n_lanes, int n_pieces) {
    const size_t n = GEN_IMAGE_MAX_NODES * n_lanes * ((n_pieces + 3) / 4); // 40 layers in 4 pieces have 20,000 operations
    lane_last = nullptr;
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * n + ggml_graph_overhead_custom(n, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx0_ptr.reset(ggml_init(params));
    ctx0 = ctx0_ptr.get();
    gf   = ggml_new_graph_custom(ctx0, n, false);
}

ggml_tensor * mtmd_gen_image_graph::weight(const std::string & name) const {
    return (lane_weights ? *lane_weights : weights).at(mtmd_tensor_name("v.gen." + name));
}

ggml_tensor * mtmd_gen_image_graph::product(ggml_tensor * w, ggml_tensor * x) const {
    ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
    ggml_prec_set_acc(y, GGML_PREC_F16);
    return y;
}

void mtmd_gen_image_graph::on_lane(size_t i, const std::function<void(int from, int to)> & f) {
    auto next = [&](ggml_tensor * t) { return t ? ggml_get_next_tensor(ctx0, t) : ggml_get_first_tensor(ctx0); };
    if (place) { // what was built between two lanes keeps the scheduler's choice
        while (ggml_tensor * t = next(lane_last)) {
            lane_last = t;
        }
    }
    lane_weights = lanes.empty() ? nullptr : lanes[i].weights;
    lane_now     = i;
    f(i == 0 || lanes.empty() ? 0 : lanes[i - 1].to, lanes.empty() ? lane_rows : lanes[i].to);
    lane_weights = nullptr;
    if (place) {
        while (ggml_tensor * t = next(lane_last)) {
            lane_last = t;
            const bool computes = t->op != GGML_OP_NONE && t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_PERMUTE && t->op != GGML_OP_TRANSPOSE;
            if (computes) { // a view is where its source is. An add in place or a copy into kept rows is work of this card: only then it keeps its turn before what reads the same rows
                place(i, t);
            }
        }
    }
}

bool mtmd_gen_image_graph::has(const std::string & name) const {
    return weights.count(mtmd_tensor_name("v.gen." + name)) > 0;
}

ggml_tensor * mtmd_gen_image_graph::input(ggml_type type, const char * name, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) const {
    ggml_tensor * t = ggml_new_tensor_4d(ctx0, type, ne0, ne1, ne2, ne3);
    ggml_set_name(t, name);
    ggml_set_input(t);
    return t;
}

void mtmd_gen_image_graph::tell_change(const std::string & name, const std::vector<ggml_tensor *> & before, const std::vector<ggml_tensor *> & now) const {
    ggml_tensor * sum = nullptr;
    for (size_t i = 0; i < now.size(); i++) {
        ggml_tensor * t = ggml_concat(ctx0, ggml_sum(ctx0, ggml_sqr(ctx0, ggml_sub(ctx0, now[i], before[i]))), ggml_sum(ctx0, ggml_sqr(ctx0, now[i])), 0);
        sum = sum ? ggml_add(ctx0, sum, t) : t;
    }
    ggml_set_name(sum, name.c_str());
    ggml_set_output(sum);
    ggml_build_forward_expand(gf, sum);
}

std::vector<ggml_tensor *> mtmd_gen_image_graph::cut_as(const std::vector<ggml_tensor *> & x, ggml_tensor * kept) const {
    std::vector<ggml_tensor *> res;
    size_t at = 0;
    for (auto * t : x) {
        res.push_back(x.size() == 1 ? kept : ggml_view_2d(ctx0, kept, kept->ne[0], t->ne[1], kept->nb[1], at));
        at += t->ne[1] * kept->nb[1];
    }
    return res;
}

std::vector<ggml_tensor *> mtmd_gen_image_graph::middle_begins(size_t i_lane, std::vector<ggml_tensor *> x) const {
    const auto seen = cut_as(x, mid->seen[i_lane]);
    tell_change("change_in_" + std::to_string(i_lane), seen, x);
    const auto added = mid->take ? cut_as(x, mid->added[i_lane]) : x;
    for (size_t i = 0; i < x.size(); i++) {
        if (mid->take) {
            x[i] = ggml_add_inplace(ctx0, x[i], added[i]);
        } else {
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, x[i], seen[i]));
        }
    }
    return x;
}

void mtmd_gen_image_graph::middle_ends(size_t i_lane, const std::vector<ggml_tensor *> & x) const {
    if (mid->take) {
        return;
    }
    const auto seen = cut_as(x, mid->seen[i_lane]), kept = cut_as(x, mid->added[i_lane]);
    std::vector<ggml_tensor *> added;
    for (size_t i = 0; i < x.size(); i++) {
        added.push_back(ggml_sub(ctx0, x[i], seen[i]));
    }
    tell_change("change_added_" + std::to_string(i_lane), kept, added);
    for (size_t i = 0; i < x.size(); i++) {
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, added[i], kept[i]));
    }
}

ggml_cgraph * mtmd_gen_image_graph::finish(ggml_tensor * out) const {
    ggml_set_name(out, "out");
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    return gf;
}

ggml_tensor * mtmd_gen_image_graph::in_chunks(int64_t n, const std::function<ggml_tensor * (int64_t from, int64_t to)> & f) const {
    const int64_t size = std::max<int64_t>(1, (n + n_chunks - 1) / n_chunks);
    ggml_tensor * res = nullptr;
    for (int64_t from = 0; from < n; from += size) {
        ggml_tensor * part = f(from, std::min(n, from + size));
        res = res ? ggml_concat(ctx0, res, part, 1) : part;
    }
    return res;
}

ggml_tensor * mtmd_gen_image_graph::rope(ggml_tensor * x, ggml_tensor * const pos[3], const int dims[3], float base, int n_still, float scale) const {
    // each part is turned at its place in the rows: cut out and put together again they are copied three times
    for (int i = 0, at = n_still; i < 3 && dims[i] > 0; at += dims[i++]) {
        x = ggml_rope_ext(ctx0, x, pos[i], nullptr, dims[i], GGML_ROPE_TYPE_NORMAL, 0, base, scale, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_rope_set_offset(x, at);
    }
    return x;
}

//
// VAE, x: [width, height, channels, frames]
//

// n frames from `first` on, each `step`-th one; the convolutions need them contiguous
ggml_tensor * mtmd_graph_vae::frames_of(ggml_tensor * x, int64_t first, int64_t n, int64_t step) const {
    x = ggml_view_4d(ctx0, x, x->ne[0], x->ne[1], x->ne[2], n, x->nb[1], x->nb[2], x->nb[3] * step, first * x->nb[3]);
    return step == 1 ? x : ggml_cont(ctx0, x);
}

ggml_tensor * mtmd_graph_vae::kept(const std::string & name, const ggml_tensor * like, int64_t n_past) const {
    ggml_tensor *& t = history->frames[{ lane_now, name }];
    if (!t) {
        t = ggml_new_tensor_4d(history->ctx.at(lane_now), GGML_TYPE_F16, like->ne[0], like->ne[1], like->ne[2], n_past);
    }
    return t;
}

// the pixels of a square and the frames of a group become channels, whose neighbours are averaged
ggml_tensor * mtmd_graph_vae::avg_down(ggml_tensor * x, int64_t n_out, int factor_t, int factor_s) const {
    const int64_t f = factor_s, w = x->ne[0] / f, h = x->ne[1] / f, c = x->ne[2], t = (x->ne[3] + factor_t - 1) / factor_t;
    if (t * factor_t > x->ne[3]) {
        x = ggml_pad_ext(ctx0, x, 0, 0, 0, 0, 0, 0, t * factor_t - x->ne[3], 0); // empty frames in front
    }
    const int64_t n = x->ne[3];
    if (f > 1) {
        x = ggml_reshape_4d(ctx0, x, f, w, f, h * c * n);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3)); // [f, f, w, h * c * n]
        x = ggml_reshape_3d(ctx0, x, f * f, w * h, c * n);
        x = ggml_cont(ctx0, ggml_transpose(ctx0, x));           // [w * h, f * f, c * n]
    }
    if (factor_t > 1) {
        x = ggml_reshape_4d(ctx0, x, w * h * f * f, c, factor_t, t);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3)); // [w * h * f * f, factor_t, c, t]
    }
    x = ggml_reshape_4d(ctx0, x, w * h, f * f * factor_t * c / n_out, n_out, t);
    x = ggml_mean(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, x)));
    return ggml_reshape_4d(ctx0, x, w, h, n_out, t);
}

// the other way, x: [cells * factor_s * factor_s, factor_t, n_out, frames], the values of a cell row by row
ggml_tensor * mtmd_graph_vae::spread(ggml_tensor * x, int64_t w, int64_t h, int factor_s, bool first) const {
    const int64_t f = factor_s, factor_t = x->ne[1], n_out = x->ne[2], t = x->ne[3];
    if (factor_t > 1) {
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3));
    }
    const int64_t n_drop = first ? factor_t - 1 : 0; // the first frame is the last one of its group
    const int64_t n      = factor_t * t - n_drop;
    x = ggml_reshape_3d(ctx0, x, w * h * f * f, n_out, factor_t * t);
    x = ggml_view_3d(ctx0, x, x->ne[0], n_out, n, x->nb[1], x->nb[2], n_drop * x->nb[2]);
    if (f > 1) {
        x = ggml_reshape_4d(ctx0, x, w * h, f, f, n_out * n);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 0, 2, 3)); // [f, w * h, f, n_out * n]
        x = ggml_reshape_4d(ctx0, x, f * w, h, f, n_out * n);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3)); // [f * w, f, h, n_out * n]
    }
    return ggml_reshape_4d(ctx0, x, f * w, f * h, n_out, n);
}

int mtmd_graph_wan_vae::n_channels() const {
    return (int) weight("vae.latent_mean")->ne[0];
}

int mtmd_graph_wan_vae::n_colors() const {
    const std::string name = "vae.encoder.conv_in.weight";
    return (has(name) ? weight(name) : weight(name + ".0"))->ne[2] % 3 == 0 ? 3 : 4;
}

int mtmd_graph_wan_vae::n_patch() const {
    const std::string name = "vae.encoder.conv_in.weight";
    return (int) std::lround(std::sqrt((has(name) ? weight(name) : weight(name + ".0"))->ne[2] / (double) n_colors()));
}

int mtmd_graph_wan_vae::n_levels(const std::string & name) const {
    int n = 0;
    while (has(name + "." + std::to_string(n) + ".resnets.0.norm1.gamma")) {
        n++;
    }
    return n;
}

// in the VAE of Wan 2.1 what doubles the picture halves the channels, the later ones have shortcuts around it instead
bool mtmd_graph_wan_vae::has_shortcuts() const {
    const ggml_tensor * t = weight("vae.decoder.up_blocks.0.upsampler.resample.1.weight");
    return t->ne[2] == t->ne[3];
}

int mtmd_graph_wan_vae::n_downscale() const {
    return n_patch() << (n_levels("vae.encoder.down_blocks") - 1);
}

// n columns (side 0) or rows (side 1) of x from `first` on
static ggml_tensor * cells_of(ggml_context * ctx, ggml_tensor * x, int side, int64_t first, int64_t n) {
    if (n == x->ne[side]) {
        return x;
    }
    return ggml_cont(ctx, ggml_view_4d(ctx, x, side == 0 ? n : x->ne[0], side == 1 ? n : x->ne[1], x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3], first * x->nb[side]));
}

ggml_tensor * mtmd_gen_image_graph::conv(ggml_tensor * x, const std::string & name, int stride, int pad) const {
    ggml_tensor * b = weight(name + ".bias");
    x = ggml_conv_2d_direct(ctx0, weight(name + ".weight"), ggml_scale(ctx0, x, 1.0f / conv_range), stride, stride, pad, pad, 1, 1);
    return ggml_add(ctx0, ggml_scale(ctx0, x, conv_range), ggml_reshape_3d(ctx0, b, 1, 1, b->ne[0]));
}

// each output frame reads its own input frame and the two before it, with one kernel for each; what lies before the clip is zero
ggml_tensor * mtmd_graph_wan_vae::conv_time(ggml_tensor * x, const std::string & name, bool first, int pad, int stride_t) const {
    if (has(name + ".weight")) {
        return conv(x, name, 1, pad);
    }
    static constexpr int n_kernel = 3;
    const int64_t n_past = stride_t == 1 ? n_kernel - 1 : 1; // a group shrinks from an even number of frames and the one before them
    GGML_ASSERT(!first || x->ne[3] == 1);

    ggml_tensor * past = history ? kept(name, x, n_past) : nullptr;
    GGML_ASSERT(first || past);

    ggml_tensor * inp = ggml_scale(ctx0, x, 1.0f / conv_range);
    if (!first) {
        inp = ggml_concat(ctx0, ggml_cast(ctx0, past, GGML_TYPE_F32), inp, 3);
    }
    if (past) {
        const int64_t n_keep = first ? 1 : n_past;
        ggml_tensor * last = frames_of(inp, inp->ne[3] - n_keep, n_keep);
        if (history->in_ram) {
            last = ggml_cast(ctx0, last, GGML_TYPE_F16); // on the card: half as much goes over the link
        }
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, last, frames_of(past, n_past - n_keep, n_keep)));
    }
    if (first && stride_t > 1) {
        return x; // the first frame has nothing to join
    }

    const int64_t n_out = first ? 1 : (inp->ne[3] - n_kernel) / stride_t + 1;
    ggml_tensor * out = nullptr;
    for (int k = first ? n_kernel - 1 : 0; k < n_kernel; k++) {
        ggml_tensor * part = ggml_conv_2d_direct(ctx0, weight(name + ".weight." + std::to_string(k)),
                first ? inp : frames_of(inp, k, n_out, stride_t), 1, 1, pad, pad, 1, 1);
        out = out ? ggml_add(ctx0, out, part) : part;
    }
    ggml_tensor * b = weight(name + ".bias");
    return ggml_add(ctx0, ggml_scale(ctx0, out, conv_range), ggml_reshape_3d(ctx0, b, 1, 1, b->ne[0]));
}

// RMS norm over the channels of each pixel
ggml_tensor * mtmd_graph_wan_vae::norm(ggml_tensor * x, const std::string & name) const {
    x = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 2, 0, 3)); // [channels, width, height, frames]
    x = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, 1e-12f), weight(name + ".gamma"));
    return ggml_cont(ctx0, ggml_permute(ctx0, x, 2, 0, 1, 3));
}

ggml_tensor * mtmd_graph_wan_vae::resnet(ggml_tensor * x, const std::string & name, bool first) const {
    ggml_tensor * h = conv_time(ggml_silu(ctx0, norm(x, name + ".norm1")), name + ".conv1", first);
    h = conv_time(ggml_silu(ctx0, norm(h, name + ".norm2")), name + ".conv2", first);
    if (h->ne[2] != x->ne[2]) {
        x = conv(x, name + ".conv_shortcut", 1, 0);
    }
    return ggml_add(ctx0, h, x);
}

ggml_tensor * mtmd_graph_wan_vae::middle(ggml_tensor * x, const std::string & name, bool first) const {
    x = resnet(x, name + ".resnets.0", first);
    {
        // one attention head over all pixels of a frame
        const int64_t w = x->ne[0], h = x->ne[1], c = x->ne[2], t = x->ne[3];
        ggml_tensor * qkv = conv(norm(x, name + ".attentions.0.norm"), name + ".attentions.0.to_qkv", 1, 0);
        auto part = [&](int i) {
            return ggml_view_3d(ctx0, qkv, w * h, c, t, w * h * sizeof(float), qkv->nb[3], i * qkv->nb[2] * c); // [pixels, channels, frames]
        };
        ggml_tensor * q  = ggml_cont(ctx0, ggml_transpose(ctx0, part(0)));
        ggml_tensor * k  = ggml_cont(ctx0, ggml_transpose(ctx0, part(1)));
        ggml_tensor * kq = ggml_soft_max_ext(ctx0, ggml_mul_mat(ctx0, k, q), nullptr, 1.0f / std::sqrt((float) c), 0.0f);
        ggml_tensor * a  = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_mul_mat(ctx0, ggml_cont(ctx0, part(2)), kq)));
        x = ggml_add(ctx0, conv(ggml_reshape_4d(ctx0, a, w, h, c, t), name + ".attentions.0.proj", 1, 0), x);
    }
    return resnet(x, name + ".resnets.1", first);
}

// shortcut of a level that doubles the clip: the channels are repeated and spread over the pixels of a 2 x 2 square and the frames of a group
ggml_tensor * mtmd_graph_wan_vae::dup_up(ggml_tensor * x, int64_t n_out, int factor_t, bool first) const {
    const int64_t w = x->ne[0], h = x->ne[1], c = x->ne[2], t = x->ne[3];
    x = ggml_repeat_4d(ctx0, ggml_reshape_4d(ctx0, x, w * h, 1, c, t), w * h, n_out * factor_t * 4 / c, c, t);
    return spread(ggml_reshape_4d(ctx0, x, w * h * 4, factor_t, n_out, t), w, h, 2, first);
}

ggml_cgraph * mtmd_graph_wan_vae::build_encode(int width, int height, int n_frames, bool first, int) {
    const int p = n_patch(), n_down = n_levels("vae.encoder.down_blocks") - 1;
    // The lanes divide the longer side as in build_decode: each card also computes the cells beyond its border that its later convolutions read.
    // The attention behind the levels reads all cells: the first card joins the parts and computes the rest, which has the size of the latent
    static constexpr int n_conv = 4; // of a level
    const bool shortcuts = has_shortcuts();
    const int side = width < height ? 1 : 0;
    lane_rows = (side == 0 ? width : height) / n_downscale();

    ggml_tensor * pixels = input(GGML_TYPE_F32, "inp_pixels", width / p, height / p, n_colors() * p * p, n_frames);
    std::vector<ggml_tensor *> parts;
    for (size_t j = 0; j < lanes_of(lane_rows).size(); j++) {
        on_lane(j, [&](int from, int to) {
            struct range { int begin, end; };
            auto wider = [&](range r, int more, int i) { return range{ std::max(0, r.begin - more), std::min(lane_rows << (n_down - i), r.end + more) }; };
            std::vector<range> in(n_down + 1), out(n_down + 1); // cells of each level that go in, and that the next one reads
            out[n_down] = { from, to };
            for (int i = n_down; i >= 0; i--) {
                in[i] = wider(out[i], n_conv, i);
                if (i > 0) { // cell c of the smaller level reads 2c, 2c + 1 and 2c + 2
                    out[i - 1] = { 2 * in[i].begin, std::min(2 * in[i].end + 1, lane_rows << (n_down - i + 1)) };
                }
            }
            auto narrow = [&](ggml_tensor * x, range has, range r) { return cells_of(ctx0, x, side, r.begin - has.begin, r.end - r.begin); };

            const range first_in = wider(in[0], 1, 0);
            ggml_tensor * x = conv_time(narrow(pixels, { 0, lane_rows << n_down }, first_in), "vae.encoder.conv_in", first);
            x = narrow(x, first_in, in[0]);
            for (int i = 0; i <= n_down; i++) {
                const std::string name = "vae.encoder.down_blocks." + std::to_string(i);
                ggml_tensor * h = resnet(resnet(x, name + ".resnets.0", first), name + ".resnets.1", first);
                if (i < n_down) {
                    // the first level keeps the frames, the others join two
                    const int factor_t = i == 0 ? 1 : 2;
                    const range next = { 2 * in[i + 1].begin, 2 * in[i + 1].end };
                    const int at_end = next.end + 1 - out[i].end; // 1: the picture ends here, else the cell behind the part is there
                    h = ggml_pad(ctx0, narrow(h, in[i], out[i]), side == 0 ? at_end : 1, side == 1 ? at_end : 1, 0, 0);
                    h = conv(h, name + ".downsampler.resample.1", 2, 0);
                    if (factor_t > 1 && (history || !first)) {
                        h = conv_time(h, name + ".downsampler.time_conv", first, 0, factor_t);
                    }
                    x = shortcuts ? avg_down(narrow(x, in[i], next), h->ne[2], factor_t) : x;
                }
                x = shortcuts ? ggml_add(ctx0, h, x) : h;
            }
            x = narrow(x, in[n_down], out[n_down]);
            ggml_build_forward_expand(gf, x);
            parts.push_back(x);
        });
    }
    ggml_tensor * res = nullptr;
    on_lane(0, [&](int, int) {
        ggml_tensor * x = parts[0];
        for (size_t j = 1; j < parts.size(); j++) {
            x = ggml_concat(ctx0, x, parts[j], side);
        }
        x = middle(x, "vae.encoder.mid_block", first);
        x = conv_time(ggml_silu(ctx0, norm(x, "vae.encoder.norm_out")), "vae.encoder.conv_out", first);
        x = conv(x, "vae.quant_conv", 1, 0);

        // the first half of the channels is the mean of the latent, the second half its variance
        const int64_t n = x->ne[0] * x->ne[1];
        x = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_view_3d(ctx0, x, n, n_channels(), x->ne[3], x->nb[2], x->nb[3], 0)));
        res = ggml_div(ctx0, ggml_sub(ctx0, x, weight("vae.latent_mean")), weight("vae.latent_std"));
    });
    return finish(res);
}

ggml_cgraph * mtmd_graph_wan_vae::build_decode(int width, int height, int n_frames, bool first, int) {
    const int w = width / n_downscale(), h = height / n_downscale(), c = n_channels(), n_up = n_levels("vae.decoder.up_blocks") - 1;
    // The lanes divide the longer side. A card also computes what the convolutions behind it read beyond its border: each of the six of a level reads one cell more on
    // both sides, as the last one and the one behind each doubling do. So its part has the values of the whole picture and no card waits for another. Only the
    // attention in front of the levels reads all cells: each card computes those few whole
    static constexpr int n_conv = 6;
    const bool shortcuts = has_shortcuts();
    const int side = w < h ? 1 : 0;
    lane_rows = side == 0 ? w : h;
    std::vector<int> beyond(n_up + 1, n_conv + 1); // cells of each level beyond the border
    for (int i = n_up - 1; i >= 0; i--) {
        beyond[i] = n_conv + (beyond[i + 1] + 2) / 2;
    }

    ggml_tensor * latent = input(GGML_TYPE_F32, "inp_latent", c, w * h, n_frames);
    std::vector<ggml_tensor *> parts;
    for (size_t j = 0; j < lanes_of(lane_rows).size(); j++) {
        on_lane(j, [&](int from, int to) {
            int begin = 0; // the first cell of what the card has, of its level
            auto narrow = [&](ggml_tensor * x, int i, int more) { // to its own cells of level i and so many beyond them
                const int a = std::max(0, (from << i) - more), b = std::min(lane_rows << i, (to << i) + more);
                x = cells_of(ctx0, x, side, a - begin, b - a);
                begin = a;
                return x;
            };
            auto level = [&](ggml_tensor * x, int i) {
                const std::string name = "vae.decoder.up_blocks." + std::to_string(i);
                ggml_tensor * y = x;
                for (int k = 0; k < n_conv / 2; k++) {
                    y = resnet(y, name + ".resnets." + std::to_string(k), first);
                }
                if (i == n_up) {
                    return y;
                }
                begin *= 2;
                // the last level that doubles the picture keeps the frames, the others split each one in two
                const int factor_t = i == n_up - 1 ? 1 : 2;
                if (factor_t > 1 && !first) {
                    y = conv_time(y, name + ".upsampler.time_conv", false, 0); // twice the channels: the two frames
                    y = ggml_reshape_4d(ctx0, y, y->ne[0], y->ne[1], y->ne[2] / 2, y->ne[3] * 2);
                }
                y = conv(ggml_upscale(ctx0, y, 2, GGML_SCALE_MODE_NEAREST), name + ".upsampler.resample.1");
                return shortcuts ? ggml_add(ctx0, y, dup_up(x, y->ne[2], factor_t, first)) : y;
            };

            ggml_tensor * x = ggml_add(ctx0, ggml_mul(ctx0, latent, weight("vae.latent_std")), weight("vae.latent_mean"));
            x = ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, x)), w, h, c, n_frames);
            x = conv_time(conv(x, "vae.post_quant_conv", 1, 0), "vae.decoder.conv_in", first);
            x = middle(x, "vae.decoder.mid_block", first);
            for (int i = 0; i < n_up - 1; i++) {
                x = level(narrow(x, i, beyond[i]), i);
            }
            x = narrow(x, n_up - 1, beyond[n_up - 1]);
            // all frames exist now. The large levels run them one after the other, which takes a quarter of the memory:
            // each frame is in the graph as a whole before the next one, which reads the history that it leaves
            const int begin_all = begin;
            std::vector<ggml_tensor *> done;
            for (int64_t t = 0; t < x->ne[3]; t++) {
                begin = begin_all;
                ggml_tensor * y = level(frames_of(x, t, 1), n_up - 1);
                y = level(narrow(y, n_up, beyond[n_up]), n_up);
                y = conv_time(ggml_silu(ctx0, norm(y, "vae.decoder.norm_out")), "vae.decoder.conv_out", first);
                done.push_back(narrow(y, n_up, 0));
                ggml_build_forward_expand(gf, done.back());
            }
            ggml_tensor * part = done[0];
            for (size_t t = 1; t < done.size(); t++) {
                part = ggml_concat(ctx0, part, done[t], 3);
            }
            ggml_build_forward_expand(gf, part);
            parts.push_back(part);
        });
    }
    ggml_tensor * out = parts[0];
    on_lane(0, [&](int, int) {
        for (size_t j = 1; j < parts.size(); j++) {
            out = ggml_concat(ctx0, out, parts[j], side);
        }
    });
    return finish(out);
}
