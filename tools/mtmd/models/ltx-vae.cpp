#include "../mtmd-gen-image.h"

#include <algorithm>
#include <cmath>

// The video VAE of LTX 2.3: 32 x 32 pixels and 8 frames are one latent cell of 128 values. Its decoder reads frames on both sides of each one: a clip goes through it in groups that
// also hold the first latent frame of the next group, as stable-diffusion.cpp does it. Ported from there.

static constexpr float LTX_VAE_EPS = 1e-6f, LTX_VAE_EPS_OUT = 1e-8f;

int mtmd_graph_ltx_vae::n_channels() const {
    return (int) weight("vae.latent_mean")->ne[0];
}

// every kernel over time has three frames
ggml_tensor * mtmd_graph_ltx_vae::conv_time(ggml_tensor * x, const std::string & name, bool first, int n_ahead) const {
    const int64_t n = x->ne[3];
    ggml_tensor * past = history ? kept(name, x, 1) : nullptr;
    GGML_ASSERT(first || past);
    x = ggml_scale(ctx0, x, 1.0f / conv_range);
    ggml_tensor * inp = ggml_concat(ctx0, first ? frames_of(x, 0, 1) : ggml_cast(ctx0, past, GGML_TYPE_F32), x, 3);
    if (past) { // the last frame of the group itself: the next group begins with the frame behind it
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, frames_of(inp, n - n_ahead, 1), past));
    }
    inp = ggml_concat(ctx0, inp, frames_of(x, n - 1, 1), 3);
    return kernels(name, [&](int k) { return frames_of(inp, k, n); });
}

// of a picture: before the first frame there are only copies of it, so each kernel reads the same
ggml_tensor * mtmd_graph_ltx_vae::conv_still(ggml_tensor * x, const std::string & name) const {
    x = ggml_scale(ctx0, x, 1.0f / conv_range);
    return kernels(name, [&](int) { return x; });
}

ggml_tensor * mtmd_graph_ltx_vae::kernels(const std::string & name, const std::function<ggml_tensor * (int)> & frames) const {
    ggml_tensor * out = nullptr;
    for (int k = 0; k < 3; k++) {
        ggml_tensor * part = ggml_conv_2d_direct(ctx0, weight(name + ".conv.weight." + std::to_string(k)), frames(k), 1, 1, 1, 1, 1, 1);
        out = out ? ggml_add(ctx0, out, part) : part;
    }
    ggml_tensor * b = weight(name + ".conv.bias");
    return ggml_add(ctx0, ggml_scale(ctx0, out, conv_range), ggml_reshape_3d(ctx0, b, 1, 1, b->ne[0]));
}

// over the channels of each pixel
ggml_tensor * mtmd_graph_ltx_vae::norm(ggml_tensor * x, float eps) const {
    x = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 2, 0, 3));
    return ggml_cont(ctx0, ggml_permute(ctx0, ggml_rms_norm(ctx0, x, eps), 2, 0, 1, 3));
}

ggml_tensor * mtmd_graph_ltx_vae::levels(ggml_tensor * x, const std::string & part, const conv_t & conv, const std::function<ggml_tensor * (ggml_tensor *, const std::string &, int, int)> & resize) const {
    for (int i = 0;; i++) {
        const std::string name = part + "." + std::to_string(i);
        if (has(name + ".conv.conv.bias")) {
            // the values that become pixels and frames show what the block does: 8 for one double all three sides, 4 the picture, 2 the frames
            const int64_t n_conv = weight(name + ".conv.conv.bias")->ne[0], n_next = weight(part + "." + std::to_string(i + 1) + ".resnets.0.conv1.conv.bias")->ne[0];
            const int64_t factor = std::max(n_conv, n_next) / std::min(n_conv, n_next);
            GGML_ASSERT(factor == 8 || factor == 4 || factor == 2);
            x = resize(x, name + ".conv", factor == 4 ? 1 : 2, factor == 2 ? 1 : 2);
            continue;
        }
        if (!has(name + ".resnets.0.conv1.conv.bias")) {
            return x;
        }
        for (int k = 0; has(name + ".resnets." + std::to_string(k) + ".conv1.conv.bias"); k++) {
            const std::string block = name + ".resnets." + std::to_string(k);
            ggml_tensor * h = conv(ggml_silu(ctx0, norm(x, LTX_VAE_EPS)), block + ".conv1");
            x = ggml_add(ctx0, conv(ggml_silu(ctx0, norm(h, LTX_VAE_EPS)), block + ".conv2"), x);
        }
    }
}

// shortcut: a single picture, which a clip begins with. A clip as input needs the kept frames of the decoder here too
ggml_cgraph * mtmd_graph_ltx_vae::build_encode(int width, int height, int n_frames, bool first, int) {
    if (n_frames != 1 || !first) {
        throw std::runtime_error("the VAE of LTX takes a single picture, not a clip");
    }
    const int p = n_patch();
    ggml_tensor * res = nullptr;
    lane_rows = std::max(width, height) / n_downscale();
    on_lane(0, [&](int, int) {
        const conv_t conv = [&](ggml_tensor * x, const std::string & name) { return conv_still(x, name); };
        ggml_tensor * x = conv(input(GGML_TYPE_F32, "inp_pixels", width / p, height / p, 3 * p * p, 1), "vae.encoder.conv_in");
        x = levels(x, "vae.encoder.down_blocks", conv, [&](ggml_tensor * x, const std::string & name, int factor_t, int factor_s) {
            ggml_tensor * h = conv(x, name);
            const int64_t n_out = h->ne[2] * factor_t * factor_s * factor_s;
            auto twice = [&](ggml_tensor * t) { return factor_t == 1 ? t : ggml_concat(ctx0, t, t, 3); }; // with the copy in front of it
            return ggml_add(ctx0, avg_down(twice(h), n_out, factor_t, factor_s), avg_down(twice(x), n_out, factor_t, factor_s));
        });
        x = conv(ggml_silu(ctx0, norm(x, LTX_VAE_EPS_OUT)), "vae.encoder.conv_out");
        const int64_t n = x->ne[0] * x->ne[1]; // the first values of a cell are the mean of the latent
        x = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_view_3d(ctx0, x, n, n_channels(), 1, x->nb[2], x->nb[3], 0)));
        res = ggml_div(ctx0, ggml_sub(ctx0, x, weight("vae.latent_mean")), weight("vae.latent_std"));
    });
    return finish(res);
}

ggml_cgraph * mtmd_graph_ltx_vae::build_decode(int width, int height, int n_frames, bool first, int n_ahead) {
    const int w = width / n_downscale(), h = height / n_downscale();
    ggml_tensor * res = nullptr;
    lane_rows = std::max(w, h);
    on_lane(0, [&](int, int) {
        int ahead = n_ahead; // frames of the next group, which doubles with the others
        const conv_t conv = [&](ggml_tensor * x, const std::string & name) { return conv_time(x, name, first, ahead); };
        ggml_tensor * x = input(GGML_TYPE_F32, "inp_latent", n_channels(), w * h, n_frames);
        x = ggml_add(ctx0, ggml_mul(ctx0, x, weight("vae.latent_std")), weight("vae.latent_mean"));
        x = ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, x)), w, h, n_channels(), n_frames);
        x = levels(conv(x, "vae.decoder.conv_in"), "vae.decoder.up_blocks", conv, [&](ggml_tensor * x, const std::string & name, int factor_t, int factor_s) {
            ggml_tensor * y = conv(x, name);
            const int64_t n = y->ne[2] / (factor_t * factor_s * factor_s);
            y = spread(ggml_reshape_4d(ctx0, y, y->ne[0] * y->ne[1] * factor_s * factor_s, factor_t, n, y->ne[3]), x->ne[0], x->ne[1], factor_s, first);
            ahead *= factor_t;
            return y;
        });
        x = conv(ggml_silu(ctx0, norm(x, LTX_VAE_EPS_OUT)), "vae.decoder.conv_out");
        res = ahead > 0 ? frames_of(x, 0, x->ne[3] - ahead) : x;
        res = ggml_is_contiguous(res) && !res->view_src ? res : ggml_cont(ctx0, res);
    });
    return finish(res);
}
