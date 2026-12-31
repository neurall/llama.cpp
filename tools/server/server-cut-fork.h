#pragma once
// fork: cuts a thing out of a picture. A box around it goes in, a soft mask comes out: the network is Segment Anything ViT-B (Kirillov et al. 2023, Apache 2.0), as it is
// published in model.safetensors. It runs on the CPU, in seconds, so no other model has to leave a card for it

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// planes of w x h values to w2 x h2, with a triangle as wide as a pixel of the coarser picture
inline std::vector<float> cut_resample(const std::vector<float> & in, int w, int h, int planes, int w2, int h2) {
    const auto along = [](const std::vector<float> & src, int n, int n2, int step, int lines, int line_step, int blocks, int block_in, int block_out, int step_out, int line_out) {
        std::vector<float> res((size_t) block_out * blocks, 0.0f);
        const double scale = (double) n / n2, reach = std::max(1.0, scale);
        for (int i = 0; i < n2; i++) {
            const double at = (i + 0.5) * scale - 0.5;
            const int from = std::max(0, (int) std::ceil(at - reach)), to = std::min(n - 1, (int) std::floor(at + reach));
            double sum = 0;
            for (int k = from; k <= to; k++) { sum += 1 - std::fabs(k - at) / reach; }
            for (int k = from; k <= to; k++) {
                const float part = (float) ((1 - std::fabs(k - at) / reach) / sum);
                for (int b = 0; b < blocks; b++) { for (int l = 0; l < lines; l++) { res[(size_t) b * block_out + (size_t) l * line_out + (size_t) i * step_out] += part * src[(size_t) b * block_in + (size_t) l * line_step + (size_t) k * step]; } }
            }
        }
        return res;
    };
    const auto wide = along(in, w, w2, 1, h, w, planes, w * h, w2 * h, 1, w2);
    return along(wide, h, h2, w2, w2, 1, planes, w2 * h, w2 * h2, w2, 1);
}

struct cut_network {
    static constexpr int SIDE = 1024, CELLS = 64, WINDOW = 14, WIDTH = 256;

    ggml_backend_t backend = nullptr;
    ggml_context * weights = nullptr, * ctx = nullptr;
    ggml_backend_buffer_t held = nullptr;
    std::map<std::string, ggml_tensor *> named;

    explicit cut_network(const std::string & path) {
        std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
        uint64_t size = 0;
        in.read((char *) &size, 8);
        if (!in || size > (100u << 20)) { throw std::runtime_error(path + " is no safetensors file"); }
        std::string head(size, 0);
        in.read(&head[0], (std::streamsize) size);
        const auto all = nlohmann::json::parse(head);
        backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        weights = ggml_init({ ggml_tensor_overhead() * (all.size() + 1), nullptr, true });
        for (const auto & [name, one] : all.items()) {
            if (name == "__metadata__") { continue; }
            if (one.at("dtype") != "F32") { throw std::runtime_error(path + ": " + name + " is not F32"); }
            auto shape = one.at("shape").get<std::vector<int64_t>>();
            std::reverse(shape.begin(), shape.end());
            named[name] = ggml_new_tensor(weights, name.find(".rel_pos_") != std::string::npos ? GGML_TYPE_F16 : GGML_TYPE_F32, (int) shape.size(), shape.data()); // ggml_get_rel_pos takes 16 bits only
        }
        held = ggml_backend_alloc_ctx_tensors(weights, backend);
        if (!held) { throw std::runtime_error("no memory for " + path); }
        for (const auto & [name, t] : named) {
            std::vector<float> data(ggml_nelements(t));
            in.seekg((std::streamoff) (8 + size + all.at(name).at("data_offsets").at(0).get<uint64_t>()));
            in.read((char *) data.data(), (std::streamsize) (data.size() * sizeof(float)));
            if (!in) { throw std::runtime_error(path + " is not complete"); }
            std::vector<ggml_fp16_t> half;
            if (t->type == GGML_TYPE_F16) { half.resize(data.size()); ggml_fp32_to_fp16_row(data.data(), half.data(), (int64_t) data.size()); }
            ggml_backend_tensor_set(t, half.empty() ? (const void *) data.data() : half.data(), 0, ggml_nbytes(t));
        }
    }
    cut_network(const cut_network &) = delete;
    ~cut_network() { ggml_backend_buffer_free(held); ggml_free(weights); ggml_backend_free(backend); }

    ggml_tensor * weight(const std::string & name) const {
        const auto it = named.find(name);
        if (it == named.end()) { throw std::runtime_error("the mask model has no " + name); }
        return it->second;
    }
    ggml_tensor * linear(const std::string & name, ggml_tensor * x) const { return ggml_add(ctx, ggml_mul_mat(ctx, weight(name + ".weight"), x), weight(name + ".bias")); }
    ggml_tensor * normed(const std::string & name, ggml_tensor * x) const { return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-6f), weight(name + ".weight")), weight(name + ".bias")); }
    ggml_tensor * channels_first(ggml_tensor * x) const { return ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3)); } // [w, h, c] -> [c, w, h]
    ggml_tensor * channels_last(ggml_tensor * x) const { return ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3)); }

    // [w, h, 3] -> [cells, cells, 256]
    ggml_tensor * encoder(ggml_tensor * picture) const {
        const std::string top = "vision_encoder.";
        ggml_tensor * x = channels_first(ggml_conv_2d(ctx, weight(top + "patch_embed.projection.weight"), picture, 16, 16, 0, 0, 1, 1));
        x = ggml_add(ctx, ggml_add(ctx, x, weight(top + "patch_embed.projection.bias")), weight(top + "pos_embed"));
        const int64_t n = x->ne[0], heads = 12, d = n / heads;
        for (int il = 0; named.count(top + "layers." + std::to_string(il) + ".attn.qkv.weight"); il++) {
            const std::string name = top + "layers." + std::to_string(il) + ".";
            const bool whole = il % 3 == 2; // the others look at windows
            ggml_tensor * y = normed(name + "layer_norm1", x);
            if (!whole) { y = ggml_win_part(ctx, y, WINDOW); }
            const int64_t w = y->ne[1], h = y->ne[2], b = y->ne[3];
            ggml_tensor * all = ggml_reshape_4d(ctx, linear(name + "attn.qkv", y), d, heads, 3, w * h * b), * qkv[3];
            for (int i = 0; i < 3; i++) {
                ggml_tensor * one = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_view_3d(ctx, all, d, heads, w * h * b, all->nb[1], all->nb[3], i * all->nb[2])), d, heads, w * h, b);
                qkv[i] = ggml_reshape_3d(ctx, ggml_cont(ctx, i < 2 ? ggml_permute(ctx, one, 0, 2, 1, 3) : ggml_permute(ctx, one, 1, 2, 0, 3)), i < 2 ? d : w * h, i < 2 ? w * h : d, heads * b);
            }
            ggml_tensor * at = ggml_scale(ctx, ggml_mul_mat(ctx, qkv[1], qkv[0]), 1.0f / std::sqrt((float) d));
            ggml_tensor * q  = ggml_reshape_4d(ctx, qkv[0], d, w, h, heads * b);
            ggml_tensor * by_w = ggml_mul_mat(ctx, ggml_get_rel_pos(ctx, weight(name + "attn.rel_pos_w"), (int) w, (int) w), ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3)));
            ggml_tensor * by_h = ggml_mul_mat(ctx, ggml_get_rel_pos(ctx, weight(name + "attn.rel_pos_h"), (int) h, (int) h), q);
            at = ggml_soft_max(ctx, ggml_add_rel_pos_inplace(ctx, at, ggml_cont(ctx, ggml_permute(ctx, by_w, 0, 2, 1, 3)), by_h));
            y = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, qkv[2], at), d, w * h, heads, b);
            y = linear(name + "attn.proj", ggml_cont_4d(ctx, ggml_permute(ctx, y, 0, 2, 1, 3), n, w, h, b));
            if (!whole) { y = ggml_win_unpart(ctx, y, CELLS, CELLS, WINDOW); }
            x = ggml_add(ctx, x, y);
            x = ggml_add(ctx, x, linear(name + "mlp.lin2", ggml_gelu_erf(ctx, linear(name + "mlp.lin1", normed(name + "layer_norm2", x)))));
        }
        x = ggml_conv_2d(ctx, weight(top + "neck.conv1.weight"), channels_last(x), 1, 1, 0, 0, 1, 1);
        x = channels_last(normed(top + "neck.layer_norm1", channels_first(x)));
        x = ggml_conv_2d(ctx, weight(top + "neck.conv2.weight"), x, 1, 1, 1, 1, 1, 1);
        return channels_last(normed(top + "neck.layer_norm2", channels_first(x)));
    }

    ggml_tensor * attention(const std::string & name, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v) const {
        const int heads = 8;
        const auto split = [&](const char * part, ggml_tensor * x) { x = linear(name + part, x); return ggml_permute(ctx, ggml_reshape_3d(ctx, x, x->ne[0] / heads, heads, x->ne[1]), 0, 2, 1, 3); };
        ggml_tensor * qs = split(".q_proj", q), * ks = split(".k_proj", k), * vs = split(".v_proj", v);
        ggml_tensor * at = ggml_soft_max(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, ks, qs), 1.0f / std::sqrt((float) qs->ne[0])));
        ggml_tensor * y = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, vs)), at);
        return linear(name + ".out_proj", ggml_cont_2d(ctx, ggml_permute(ctx, y, 0, 2, 1, 3), y->ne[0] * heads, q->ne[1]));
    }

    // cells: [cells, cells, 256]; places: [256, cells * cells]; corners: [256, 2] of the box -> the mask, [4 * cells, 4 * cells]
    ggml_tensor * decoder(ggml_tensor * cells, ggml_tensor * places, ggml_tensor * corners) const {
        const std::string top = "mask_decoder.", ends = "prompt_encoder.point_embed.";
        ggml_tensor * tokens = ggml_concat(ctx, weight(top + "iou_token.weight"), weight(top + "mask_tokens.weight"), 1);
        ggml_tensor * where  = ggml_concat(ctx, tokens, ggml_add(ctx, corners, ggml_concat(ctx, weight(ends + "2.weight"), weight(ends + "3.weight"), 1)), 1);
        ggml_tensor * x = where, * y = ggml_add(ctx, ggml_reshape_2d(ctx, channels_first(cells), WIDTH, CELLS * CELLS), weight("prompt_encoder.no_mask_embed.weight"));
        for (int il = 0; il < 2; il++) {
            const std::string name = top + "transformer.layers." + std::to_string(il) + ".";
            const auto at = [&](ggml_tensor * t) { return ggml_add(ctx, t, where); };
            const auto in = [&](ggml_tensor * t) { return ggml_add(ctx, t, places); };
            x = normed(name + "layer_norm1", ggml_add(ctx, x, attention(name + "self_attn", at(x), at(x), x)));
            x = normed(name + "layer_norm2", ggml_add(ctx, x, attention(name + "cross_attn_token_to_image", at(x), in(y), y)));
            x = normed(name + "layer_norm3", ggml_add(ctx, x, linear(name + "mlp.lin2", ggml_relu(ctx, linear(name + "mlp.lin1", x)))));
            y = normed(name + "layer_norm4", ggml_add(ctx, y, attention(name + "cross_attn_image_to_token", in(y), at(x), x)));
        }
        x = normed(top + "transformer.layer_norm_final_attn", ggml_add(ctx, x, attention(top + "transformer.final_attn_token_to_image", ggml_add(ctx, x, where), ggml_add(ctx, y, places), y)));
        const auto larger = [&](const std::string & name, ggml_tensor * t) { ggml_tensor * bias = weight(name + ".bias"); return ggml_add(ctx, ggml_conv_transpose_2d_p0(ctx, weight(name + ".weight"), t, 2), ggml_reshape_3d(ctx, bias, 1, 1, bias->ne[0])); };
        ggml_tensor * fine = larger(top + "upscale_conv1", channels_last(ggml_reshape_3d(ctx, y, WIDTH, CELLS, CELLS)));
        fine = ggml_gelu_erf(ctx, channels_last(normed(top + "upscale_layer_norm", channels_first(fine))));
        fine = ggml_gelu_erf(ctx, larger(top + "upscale_conv2", fine));
        const std::string net = top + "output_hypernetworks_mlps.0."; // of its four masks the one for a prompt that leaves no doubt
        ggml_tensor * by = ggml_view_2d(ctx, x, WIDTH, 1, x->nb[1], x->nb[1]);
        by = linear(net + "proj_out", ggml_relu(ctx, linear(net + "layers.0", ggml_relu(ctx, linear(net + "proj_in", by)))));
        return ggml_mul_mat(ctx, ggml_reshape_2d(ctx, channels_first(fine), fine->ne[2], fine->ne[0] * fine->ne[1]), by);
    }

    // rgb: w x h pixels. box: left, top, right, bottom in pixels. 255 = the thing, 0 = what is around it
    std::vector<uint8_t> mask(const unsigned char * rgb, int w, int h, const std::array<double, 4> & box, int threads = 0) {
        const double scale = (double) SIDE / std::max(w, h);
        const int sw = std::max(1, (int) std::lround(w * scale)), sh = std::max(1, (int) std::lround(h * scale));
        const float mean[3] = { 123.675f, 116.28f, 103.53f }, dev[3] = { 58.395f, 57.12f, 57.375f };
        std::vector<float> planes((size_t) w * h * 3), input((size_t) SIDE * SIDE * 3, 0.0f);
        for (int c = 0; c < 3; c++) { for (size_t i = 0; i < (size_t) w * h; i++) { planes[c * (size_t) w * h + i] = (rgb[i * 3 + c] - mean[c]) / dev[c]; } }
        planes = cut_resample(planes, w, h, 3, sw, sh);
        for (int c = 0; c < 3; c++) { for (int y = 0; y < sh; y++) { std::copy_n(&planes[((size_t) c * sh + y) * sw], sw, &input[((size_t) c * SIDE + y) * SIDE]); } }

        // a place in the picture, 0 to 1, as sines and cosines of its way along fixed directions
        std::vector<float> ways(WIDTH);
        ggml_backend_tensor_get(weight("shared_image_embedding.positional_embedding"), ways.data(), 0, ways.size() * sizeof(float));
        const auto place = [&](double x, double y, float * out) {
            for (int i = 0; i < WIDTH / 2; i++) {
                const double a = 2 * 3.14159265358979323846 * ((2 * x - 1) * ways[i] + (2 * y - 1) * ways[WIDTH / 2 + i]);
                out[i] = (float) std::sin(a);
                out[WIDTH / 2 + i] = (float) std::cos(a);
            }
        };
        std::vector<float> places((size_t) CELLS * CELLS * WIDTH), corners(2 * WIDTH);
        for (int y = 0; y < CELLS; y++) { for (int x = 0; x < CELLS; x++) { place((x + 0.5) / CELLS, (y + 0.5) / CELLS, &places[((size_t) y * CELLS + x) * WIDTH]); } }
        for (int i = 0; i < 2; i++) { place((box[i * 2] * scale + 0.5) / SIDE, (box[i * 2 + 1] * scale + 0.5) / SIDE, &corners[i * WIDTH]); }

        const std::unique_ptr<ggml_context, void (*)(ggml_context *)> own(ggml_init({ ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false), nullptr, true }), ggml_free);
        ctx = own.get();
        ggml_tensor * picture = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, SIDE, SIDE, 3), * p = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, WIDTH, CELLS * CELLS), * c = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, WIDTH, 2);
        for (auto * t : { picture, p, c }) { ggml_set_input(t); }
        ggml_tensor * out = decoder(encoder(picture), p, c);
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, 4096, false);
        ggml_build_forward_expand(graph, out);
        const std::unique_ptr<ggml_gallocr, void (*)(ggml_gallocr *)> room(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free);
        if (!ggml_gallocr_alloc_graph(room.get(), graph)) { throw std::runtime_error("no memory for the mask"); }
        ggml_backend_tensor_set(picture, input.data(), 0, ggml_nbytes(picture));
        ggml_backend_tensor_set(p, places.data(), 0, ggml_nbytes(p));
        ggml_backend_tensor_set(c, corners.data(), 0, ggml_nbytes(c));
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        if (auto * set = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads")) { set(backend, threads > 0 ? threads : std::max(1, (int) std::thread::hardware_concurrency() / 2)); }
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) { throw std::runtime_error("the mask was not computed"); }
        constexpr int FINE = 4 * CELLS;
        std::vector<float> coarse((size_t) FINE * FINE);
        ggml_backend_tensor_get(out, coarse.data(), 0, coarse.size() * sizeof(float));
        ctx = nullptr;

        const auto large = cut_resample(coarse, FINE, FINE, 1, SIDE, SIDE);
        std::vector<float> inner((size_t) sw * sh);
        for (int y = 0; y < sh; y++) { std::copy_n(&large[(size_t) y * SIDE], sw, &inner[(size_t) y * sw]); }
        inner = cut_resample(inner, sw, sh, 1, w, h);
        std::vector<uint8_t> res(inner.size());
        for (size_t i = 0; i < res.size(); i++) { res[i] = (uint8_t) std::lround(255 / (1 + std::exp(-4 * inner[i]))); }
        return res;
    }
};
