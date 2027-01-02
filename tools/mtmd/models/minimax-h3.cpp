#include "../mtmd-gen-image.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

// MiniMax H3: one transformer over the prompt, the sound and the tokens of all frames, which share all its matrices. Only the values that scale, move and gate the rows differ by kind. The
// prompt comes as rows of the text model, which a small transformer in the same file prepares once. Ported from stable-diffusion.cpp.

static constexpr float H3_EPS = 1e-5f;

// what prepares the prompt runs once, before the network: a part of its own
static std::string h3_name(const std::string & name) {
    return (name.rfind("token_refiner.", 0) == 0 || name.rfind("condition_proj", 0) == 0 ? "text." : "dit.") + name;
}

// x: [head size, heads, rows]. The first part of a head turns in two halves, the rest of it stays. c, s: [half of what turns, 1, rows]
static ggml_tensor * h3_turned(ggml_context * ctx0, ggml_tensor * x, ggml_tensor * c, ggml_tensor * s) {
    const int64_t half = c->ne[0], rest = x->ne[0] - 2 * half;
    auto values = [&](int64_t at, int64_t n) { return ggml_view_3d(ctx0, x, n, x->ne[1], x->ne[2], x->nb[1], x->nb[2], at * x->nb[0]); };
    ggml_tensor * a = values(0, half), * b = values(half, half);
    ggml_tensor * out = ggml_concat(ctx0, ggml_sub(ctx0, ggml_mul(ctx0, a, c), ggml_mul(ctx0, b, s)), ggml_add(ctx0, ggml_mul(ctx0, a, s), ggml_mul(ctx0, b, c)), 0);
    return rest > 0 ? ggml_concat(ctx0, out, values(2 * half, rest), 0) : out;
}

// the values of some rows are larger than half precision holds, and attention reads them in it: they go through it as this part of them
static constexpr float H3_PART = 1.0f / 128.0f;

// all rows see each other. q, k, v: [head size, heads, rows]
static ggml_tensor * h3_attention(ggml_context * ctx0, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v) {
    ggml_tensor * a = ggml_flash_attn_ext(ctx0, ggml_permute(ctx0, q, 0, 2, 1, 3), ggml_permute(ctx0, ggml_cast(ctx0, k, GGML_TYPE_F16), 0, 2, 1, 3),
            ggml_permute(ctx0, ggml_cast(ctx0, ggml_scale(ctx0, v, H3_PART), GGML_TYPE_F16), 0, 2, 1, 3), nullptr, 1.0f / std::sqrt((float) q->ne[0]), 0.0f, 0.0f);
    ggml_prec_set_acc(a, GGML_PREC_F32);
    return ggml_reshape_2d(ctx0, ggml_scale(ctx0, a, 1.0f / H3_PART), a->ne[0] * a->ne[1], q->ne[2]);
}

// many matrices of the pruned model are the product of two narrow ones
ggml_tensor * mtmd_graph_h3::linear(const std::string & name, ggml_tensor * x) const {
    const std::string full = h3_name(name);
    // what is added to the rows: one channel of the first word grows with every layer, past what a sum in half precision holds (65504)
    const auto ends = [&](const char * e) { const std::string t = e; return name.size() > t.size() && name.compare(name.size() - t.size(), t.size(), t) == 0; };
    const bool wide = ends(".mlp.fc2") || ends(".attn.out_proj");
    const auto times = [&](ggml_tensor * w, ggml_tensor * y) {
        if (!wide) { return product(w, y); }
        y = ggml_mul_mat(ctx0, w, y);
        ggml_prec_set_acc(y, GGML_PREC_F32);
        return y;
    };
    if (has(full + ".down.weight")) {
        return times(weight(full + ".up.weight"), times(weight(full + ".down.weight"), x));
    }
    x = times(weight(full + ".weight"), x);
    return has(full + ".bias") ? ggml_add(ctx0, x, weight(full + ".bias")) : x;
}

ggml_tensor * mtmd_graph_h3::normed(const std::string & name, ggml_tensor * x) const {
    return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, H3_EPS), weight(h3_name(name + ".weight")));
}

ggml_tensor * mtmd_graph_h3::mlp(const std::string & name, ggml_tensor * x) const {
    return linear(name + ".mlp.fc2", ggml_swiglu(ctx0, linear(name + ".mlp.fc1", x)));
}

// q, k and v of rows: [head size, heads, rows]
std::array<ggml_tensor *, 3> mtmd_graph_h3::heads(const std::string & name, ggml_tensor * x) const {
    std::array<ggml_tensor *, 3> res;
    const int64_t d_head = weight(h3_name(name + ".q_norm.weight"))->ne[0];
    const bool    joined = has(h3_name(name + ".qkv_proj.weight"));
    ggml_tensor * all = joined ? linear(name + ".qkv_proj", x) : nullptr;
    for (int i = 0; i < 3; i++) {
        ggml_tensor * y = joined ? all : linear(name + (i == 0 ? ".q_proj" : i == 1 ? ".k_proj" : ".v_proj"), x);
        const int64_t width = y->ne[0] / (joined ? 3 : 1);
        res[i] = ggml_view_3d(ctx0, y, d_head, width / d_head, y->ne[1], d_head * y->nb[0], y->nb[1], joined ? i * width * y->nb[0] : 0);
    }
    res[0] = normed(name + ".q_norm", res[0]);
    res[1] = normed(name + ".k_norm", res[1]);
    return res;
}

// the values j and j + 48 of a head turn together, by one of three places each
ggml_tensor * mtmd_graph_h3::turned(ggml_tensor * x, const turn_t & t, int64_t from) const {
    const int n = (int) t.wait->ne[0];
    int parts[GGML_MROPE_SECTIONS] = { n / 3, n / 3, n / 3, 0 };
    ggml_tensor * pos = t.pos;
    if (pos->ne[0] != x->ne[2] || !ggml_is_contiguous(pos)) {
        pos = ggml_cont(ctx0, ggml_view_2d(ctx0, pos, x->ne[2], pos->ne[1], pos->nb[1], from * pos->nb[0]));
    }
    return ggml_rope_multi(ctx0, x, ggml_reshape_1d(ctx0, pos, ggml_nelements(pos)), t.wait, 2 * n, parts, GGML_ROPE_TYPE_MROPE, 0, 1.0f, 1.0f / mtmd_gen_image_h3_fine, 0.0f, 1.0f, 0.0f, 0.0f);
}

ggml_cgraph * mtmd_graph_h3::build_text(int n_tokens) {
    make_room(1);
    ggml_tensor * out = nullptr;
    lane_rows = n_tokens;
    on_lane(0, [&](int, int) {
        // summed in 32 bits, unlike the other products: a text encoder's first row holds values above 16000, and the product passes the 65504 that 16 bits can hold
        ggml_tensor * w = weight("text.condition_proj.weight");
        ggml_tensor * x = ggml_mul_mat(ctx0, w, input(GGML_TYPE_F32, "inp_text", w->ne[0], n_tokens));
        ggml_prec_set_acc(x, GGML_PREC_F32);
        if (has("text.condition_proj.bias")) {
            x = ggml_add(ctx0, x, weight("text.condition_proj.bias"));
        }
        for (int il = 0; has("text.token_refiner.blocks." + std::to_string(il) + ".norm1.weight"); il++) {
            const std::string name = "token_refiner.blocks." + std::to_string(il);
            const auto h = heads(name + ".attn", normed(name + ".norm1", x));
            x = ggml_add(ctx0, x, linear(name + ".attn.out_proj", h3_attention(ctx0, h[0], h[1], h[2])));
            x = ggml_add(ctx0, x, mlp(name, normed(name + ".norm2", x)));
        }
        out = normed("token_refiner.final_norm", x);
    });
    return finish(out);
}

ggml_cgraph * mtmd_graph_h3::build_velocity(int n_text, int n_given, int n_sound, int n_clip, int n_passes) {
    const int64_t n_embd = model.hparams.n_embd;
    const int     n_image = n_given + n_sound + n_clip;

    rows_begin(n_text, n_image, n_passes);

    // the kinds of rows in a pass, one behind the other. Each reads a row of the values: 3 for each time (clip, sound, given frames, given sound), of the video, the text and the sound
    struct kind_t { int to, row; bool sound; };
    const kind_t kinds[4] = { { n_text, 0 * 3 + 1, false }, { n_text + n_given, 2 * 3 + 0, false }, { n_text + n_given + n_sound, 1 * 3 + 2, true }, { n_tokens, 0 * 3 + 0, false } };
    // calls fn(from, to, kind) for each run of one kind in a piece, counted from its first row, and joins the results.
    // alike: fn is the same but for the values it reads. The longest run's goes over all rows then and the others are written over it: that copies a few rows and not all of them
    auto by_kind = [&](const lane_t & l, const piece_t & c, bool alike, auto fn) {
        ggml_tensor * out = nullptr;
        const int first = l.from + c.from - c.pass * n_tokens, end = l.from + c.to - c.pass * n_tokens; // of the pass
        struct run_t { int a, b; const kind_t * k; };
        std::vector<run_t> runs;
        int from = 0;
        for (const auto & k : kinds) {
            const int a = std::max(first, from), b = std::min(end, k.to);
            if (a < b) {
                runs.push_back({ a - first, b - first, &k });
            }
            from = k.to;
        }
        const auto most = std::max_element(runs.begin(), runs.end(), [](const run_t & x, const run_t & y) { return x.b - x.a < y.b - y.a; });
        if (alike) {
            out = fn(0, end - first, *most->k);
        }
        for (auto r = runs.begin(); r != runs.end(); r++) {
            if (alike && r == most) {
                continue;
            }
            ggml_tensor * y = fn(r->a, r->b, *r->k);
            out = !out ? y : alike ? ggml_set_2d_inplace(ctx0, out, y, out->nb[1], r->a * out->nb[1]) : ggml_concat(ctx0, out, y, 1);
        }
        return out;
    };

    // rows of 2 x 2 cells with all their values each, as the latent has them, to a value of all four cells and then the next one, as the network wants them. back: the other way
    auto by_cell = [&](ggml_tensor * x, bool back) {
        const int64_t n = x->ne[0], first = back ? 4 : n / 4;
        x = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, x, first, n / first, x->ne[1]), 1, 0, 2, 3));
        return ggml_reshape_2d(ctx0, x, n, x->ne[2]);
    };

    const int n_times = 4;
    const int64_t n_cell = weight("dit.video_patch_proj.weight")->ne[0];
    ggml_tensor * inp_x    = input(GGML_TYPE_F32, "inp_latent", n_cell, n_passes * n_image);
    ggml_tensor * inp_text = input(GGML_TYPE_F32, "inp_text", n_embd, n_passes * n_text);
    ggml_tensor * inp_curve = has("dit.adaln_t_table") ? input(GGML_TYPE_F32, "inp_curve", weight("dit.adaln_t_table")->ne[1], n_times) : nullptr;
    ggml_tensor * inp_time = inp_curve ? nullptr : input(GGML_TYPE_F32, "inp_time", n_times);
    const int     n_heads  = (int) (weight("dit.final_layer.video_out.weight")->ne[1] / n_cell); // the picture model has one for each of its steps
    ggml_tensor * inp_heads = n_heads > 1 ? input(GGML_TYPE_F32, "inp_heads", n_heads) : nullptr;
    ggml_tensor * inp_next = has("dit.endpoint_time_embedder.proj_in.weight") ? input(GGML_TYPE_F32, "inp_time_next", n_times) : nullptr;
    ggml_tensor * inp_pos  = input(GGML_TYPE_I32, "inp_pos", lane_rows, 4);
    ggml_tensor * no_pos[3] = {};

    struct mods_t {
        ggml_tensor * time;
        ggml_tensor * m; // of the layer that is built, [n_embd, 6, 3 * n_times]
        turn_t turn;
    };
    std::vector<mods_t> ms(ls.size());
    auto embedded = [&](const std::string & name, ggml_tensor * t) {
        t = ggml_timestep_embedding(ctx0, t, (int) weight("dit." + name + ".proj_in.weight")->ne[0], 10000);
        return linear(name + ".proj_out", ggml_silu(ctx0, linear(name + ".proj_in", t)));
    };
    for (size_t j = 0; j < ls.size(); j++) {
        on_lane(j, [&](int from, int to) {
            lane_t & l = ls[j];
            mods_t & m = ms[j];
            lane_begins(l, from, to, no_pos);
            for (auto & c : l.pieces) {
                const int at = row_of(l, c), n = c.to - c.from;
                if (!c.image) {
                    c.x = rows(inp_text, at, at + n);
                    continue;
                }
                c.x = by_kind(l, c, false, [&](int a, int b, const kind_t & k) {
                    ggml_tensor * x = rows(inp_x, at + a, at + b);
                    if (!k.sound) {
                        return linear("video_patch_proj", by_cell(x, false));
                    }
                    return linear("audio_patch_proj", ggml_cont(ctx0, ggml_view_2d(ctx0, x, weight("dit.audio_patch_proj.weight")->ne[0], b - a, x->nb[1], 0))); // zeros behind them
                });
            }
            in_new_pieces(l, false);
            if (inp_curve) { // models with a table of times: a row between two of its rows
                m.time = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, weight("dit.adaln_t_table"))), inp_curve);
            } else {
                m.time = embedded("time_embedder", inp_time);
            }
            if (inp_next) { // models of few steps also know where the step ends
                m.time = ggml_add(ctx0, m.time, ggml_mul(ctx0, ggml_sub(ctx0, embedded("endpoint_time_embedder", inp_next), m.time), weight("dit.hyperflow_gate")));
            }
            m.time = inp_curve ? m.time : ggml_silu(ctx0, m.time);
            ggml_build_forward_expand(gf, m.time);
            ggml_tensor * speed = weight("dit.rope.inv_freq");
            speed  = ggml_repeat_4d(ctx0, speed, 3 * speed->ne[0], 1, 1, 1);
            m.turn = { ggml_view_2d(ctx0, inp_pos, to - from, 4, inp_pos->nb[1], from * inp_pos->nb[0]), ggml_div(ctx0, ggml_fill(ctx0, speed, 1.0f), speed) };
            ggml_build_forward_expand(gf, m.turn.wait);
        });
    }

    // the rows of a piece normed, times (1 + part i_scale), plus part i_shift. m: [n_embd, parts, rows of values]
    auto part = [&](ggml_tensor * m, int row, int i) { return ggml_view_1d(ctx0, m, n_embd, row * m->nb[2] + i * m->nb[1]); };
    auto modulated = [&](ggml_tensor * x, ggml_tensor * norm, ggml_tensor * m, int row, int i_shift, int i_scale) {
        ggml_tensor * scale = ggml_mul(ctx0, ggml_scale_bias(ctx0, part(m, row, i_scale), 1.0f, 1.0f), norm), * shift = part(m, row, i_shift);
        ggml_build_forward_expand(gf, scale); // before the norm of x: norm, scale and shift follow each other then, and CUDA has one kernel for them
        ggml_build_forward_expand(gf, shift);
        return ggml_add(ctx0, ggml_mul(ctx0, ggml_rms_norm(ctx0, x, H3_EPS), scale), shift);
    };

    const int last = layers_of(model.hparams.n_layer) - 1;
    for (int il = 0; il <= last; il++) {
        if (mid && mid->take && il > 0 && il < last) {
            continue;
        }
        const bool alone = il == last; // behind the last layer nobody reads the text, which gives its keys and values there and no more
        const std::string name = "blocks." + std::to_string(il);
        auto begins = [&](size_t j, const piece_t & c, const char * norm, int i_shift) { // of the attention, then of the MLP
            ggml_tensor * w = weight("dit." + name + norm);
            return by_kind(ls[j], c, true, [&](int a, int b, const kind_t & k) { return modulated(rows(c.x, a, b), w, ms[j].m, k.row, i_shift, i_shift + 1); });
        };
        auto gated = [&](size_t j, const piece_t & c, ggml_tensor * y, int i) {
            return by_kind(ls[j], c, true, [&](int a, int b, const kind_t & k) { return ggml_mul(ctx0, rows(y, a, b), part(ms[j].m, k.row, i)); });
        };
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) { // all cards compute this part before one reads what the others made
                lane_t & l = ls[j];
                mods_t & m = ms[j];
                m.m = ggml_reshape_3d(ctx0, linear(name + ".adaln_proj.linear", m.time), n_embd, 6, 3 * n_times);
                if (alone) {
                    in_new_pieces(l, true);
                }
                l.k = l.v = nullptr;
                for (auto & c : l.pieces) {
                    const auto h = heads(name + ".attn", begins(j, c, ".norm1.weight", 0));
                    keep(l, c, alone && !c.image ? nullptr : turned(h[0], m.turn, c.from), turned(h[1], m.turn, c.from), ggml_scale(ctx0, h[2], H3_PART));
                }
            });
        }
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) {
                attend(ls[j], [&](piece_t & c, ggml_tensor * out) {
                    add(c, gated(j, c, linear(name + ".attn.out_proj", ggml_scale(ctx0, out, 1.0f / H3_PART)), 2));
                    add(c, gated(j, c, mlp(name, begins(j, c, ".norm2.weight", 3)), 5));
                });
                middle(j, il, last);
            });
        }
    }

    // the first head and what the others add to it in this step
    auto picked = [&](ggml_tensor * x) {
        ggml_tensor * out = nullptr;
        for (int i = 0; inp_heads && i < n_heads; i++) {
            ggml_tensor * y = ggml_mul(ctx0, ggml_view_2d(ctx0, x, n_cell, x->ne[1], x->nb[1], i * n_cell * x->nb[0]), ggml_view_1d(ctx0, inp_heads, 1, i * inp_heads->nb[0]));
            out = out ? ggml_add(ctx0, out, y) : y;
        }
        return out ? out : x;
    };

    std::vector<size_t> at(ls.size(), 0);
    return finish_lanes([&](size_t j, ggml_tensor * x) {
        const auto & l = ls[j];
        if (at[j] == 0) {
            ms[j].m = ggml_reshape_3d(ctx0, linear("final_layer.adaln_proj.linear", ms[j].time), n_embd, 2, n_times);
        }
        while (!l.pieces[at[j]].image) {
            at[j]++;
        }
        ggml_tensor * w = weight("dit.final_layer.norm.weight");
        ggml_tensor * out = by_kind(l, l.pieces[at[j]++], false, [&](int a, int b, const kind_t & k) {
            ggml_tensor * h = modulated(rows(x, a, b), w, ms[j].m, k.row / 3, 0, 1);
            return k.sound ? ggml_pad(ctx0, linear("final_layer.audio_out", h), (int) (n_cell - weight("dit.final_layer.audio_out.weight")->ne[1]), 0, 0, 0) : by_cell(picked(linear("final_layer.video_out", h)), true);
        });
        return ggml_neg(ctx0, out); // the network gives the way from the noise to the clip
    });
}

//
// its picture decoder: a transformer over the cells of 7 latent frames
//

int mtmd_graph_h3_vae::n_channels() const {
    return (int) weight("vae.latent_mean")->ne[0];
}

ggml_cgraph * mtmd_graph_h3_vae::build_encode(int, int, int, bool, int) {
    throw std::runtime_error("MiniMax H3 makes clips from text alone here"); // shortcut: its encoder is for given frames, add it with them
}

ggml_cgraph * mtmd_graph_h3_vae::build_decode(int width, int height, int n_frames, bool, int) {
    const int w = width / n_downscale(), h = height / n_downscale(), n_cells = w * h * n_frames;
    make_room(1);
    ggml_tensor * res = nullptr;
    lane_rows = n_cells;
    on_lane(0, [&](int, int) {
        auto linear = [&](const std::string & name, ggml_tensor * x) { return ggml_add(ctx0, product(weight(name + ".weight"), x), weight(name + ".bias")); };
        ggml_tensor * x = ggml_reshape_2d(ctx0, input(GGML_TYPE_F32, "inp_latent", n_channels(), w * h, n_frames), n_channels(), n_cells);
        x = ggml_add(ctx0, ggml_mul(ctx0, x, weight("vae.latent_std")), weight("vae.latent_mean"));
        x = linear("vae.decoder.x_embedder", linear("vae.post_quant_conv", x));
        ggml_tensor * more = weight("vae.decoder.register_tokens"); // rows that are no cells, and one of zeros
        more = ggml_pad(ctx0, ggml_reshape_2d(ctx0, more, more->ne[0], ggml_nelements(more) / more->ne[0]), 0, 1, 0, 0);
        x = ggml_concat(ctx0, x, more, 1);
        const int64_t width_x = x->ne[0], n_rows = x->ne[1], n_head = width_x / d_head;
        ggml_tensor * angle = input(GGML_TYPE_F32, "inp_angle", weight("vae.decoder.proj_out.weight")->ne[1] == n_downscale() * n_downscale() * n_colors() ? 16 : 24, 1, n_rows);
        ggml_tensor * c = ggml_cos(ctx0, angle), * s = ggml_sin(ctx0, angle);
        for (int il = 0; has("vae.decoder.transformer_blocks." + std::to_string(il) + ".scale1"); il++) {
            const std::string name = "vae.decoder.transformer_blocks." + std::to_string(il);
            auto normed = [&](const char * n) { return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, H3_EPS), weight(name + n)); };
            ggml_tensor * all = linear(name + ".attn.to_qkv", normed(".norm1.weight")), * qkv[3];
            for (int i = 0; i < 3; i++) { // they lie side by side in each head
                qkv[i] = ggml_view_3d(ctx0, all, d_head, n_head, n_rows, 3 * d_head * all->nb[0], all->nb[1], i * d_head * all->nb[0]);
            }
            auto turned = [&](ggml_tensor * y) { return h3_turned(ctx0, ggml_rms_norm(ctx0, y, H3_EPS), c, s); };
            ggml_tensor * y = linear(name + ".attn.to_out", h3_attention(ctx0, turned(qkv[0]), turned(qkv[1]), qkv[2]));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, y, weight(name + ".scale1")));
            y = linear(name + ".ff.w2", ggml_swiglu(ctx0, linear(name + ".ff.w1", normed(".norm2.weight"))));
            x = ggml_add(ctx0, x, ggml_mul(ctx0, y, weight(name + ".scale2")));
        }
        x = ggml_view_2d(ctx0, x, width_x, n_cells, x->nb[1], 0);
        x = ggml_add(ctx0, ggml_mul(ctx0, ggml_norm(ctx0, x, H3_EPS), weight("vae.decoder.norm_out.weight")), weight("vae.decoder.norm_out.bias"));
        x = linear("vae.decoder.proj_out", x);

        // [column, row in a cell, frame of a cell * color, cells] to pixels [width, height, colors, frames]
        const int64_t p = n_downscale(), n_time = x->ne[0] / (p * p * n_colors());
        x = ggml_reshape_4d(ctx0, x, p, p * n_time * n_colors(), w, h * n_frames);
        x = ggml_cont_4d(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3), p * w, p, n_time * n_colors(), h * n_frames);
        x = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_4d(ctx0, x, p * w * p, n_time * n_colors(), h, n_frames), 0, 2, 1, 3)); // [.., h, time * colors, frames]
        x = ggml_reshape_4d(ctx0, x, width * height, n_time, n_colors(), n_frames);
        x = ggml_cont_4d(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3), width, height, n_colors(), n_time * n_frames);
        // the decoder's own levels to [-1, 1]
        static constexpr float mean[3] = { 0.485f, 0.456f, 0.406f }, dev[3] = { 0.229f, 0.224f, 0.225f };
        for (int i = 0; i < 3; i++) {
            ggml_tensor * color = ggml_view_4d(ctx0, x, width, height, 1, x->ne[3], x->nb[1], x->nb[2], x->nb[3], i * x->nb[2]);
            color = ggml_clamp(ctx0, ggml_scale_bias(ctx0, ggml_cont(ctx0, color), 2.0f * dev[i], 2.0f * mean[i] - 1.0f), -1.0f, 1.0f);
            res = res ? ggml_concat(ctx0, res, color, 2) : color;
        }
    });
    return finish(res);
}

//
// its sound decoder. Its file holds the channels' own values as they are read here (mtmd-parts.cpp): the wave functions' alpha and 1 / beta, and the one filter that all of them share
//

ggml_tensor * mtmd_graph_h3_sound::conv1d(ggml_tensor * x, const std::string & name, int dilation) const {
    ggml_tensor * w = weight("sound." + name + ".weight"); // [values, channels in, channels out]
    ggml_tensor * col = ggml_im2col(ctx0, w, x, 1, 0, (int) (w->ne[0] - 1) / 2 * dilation, 0, dilation, 0, false, GGML_TYPE_F32);
    x = ggml_mul_mat(ctx0, ggml_reshape_2d(ctx0, col, col->ne[0], col->ne[1]), ggml_reshape_2d(ctx0, w, w->ne[0] * w->ne[1], w->ne[2]));
    return has("sound." + name + ".bias") ? ggml_add(ctx0, x, ggml_reshape_2d(ctx0, weight("sound." + name + ".bias"), 1, x->ne[1])) : x;
}

ggml_tensor * mtmd_graph_h3_sound::held(ggml_tensor * x, int n_before, int n_after) const {
    auto one = [&](int64_t at, int n) { return ggml_repeat_4d(ctx0, ggml_view_2d(ctx0, x, 1, x->ne[1], x->nb[1], at * x->nb[0]), n, x->ne[1], 1, 1); };
    ggml_tensor * a = one(0, n_before), * b = one(x->ne[0] - 1, n_after);
    return ggml_concat(ctx0, ggml_concat(ctx0, a, x, 0), b, 0);
}

ggml_tensor * mtmd_graph_h3_sound::filtered(ggml_tensor * x, const char * filter, int stride) const {
    const int64_t n_channels = x->ne[1]; // the filter goes over them one after the other
    ggml_tensor * w = weight(filter);
    ggml_tensor * col = ggml_im2col(ctx0, ggml_reshape_3d(ctx0, w, w->ne[0], 1, w->ne[1]), ggml_reshape_3d(ctx0, x, x->ne[0], 1, n_channels), stride, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
    ggml_tensor * y = ggml_mul_mat(ctx0, w, col);
    return ggml_reshape_2d(ctx0, y, y->ne[0] * y->ne[1], n_channels);
}

ggml_tensor * mtmd_graph_h3_sound::wave(ggml_tensor * x, const std::string & name) const {
    const int64_t n = x->ne[0], n_channels = x->ne[1];
    x = filtered(held(x, 3, 3), "sound.up", 1);
    ggml_tensor * a = ggml_reshape_2d(ctx0, weight("sound." + name + ".alpha"), 1, n_channels), * b = ggml_reshape_2d(ctx0, weight("sound." + name + ".beta"), 1, n_channels);
    for (ggml_tensor * t : { a, b }) { ggml_build_forward_expand(gf, t); } // first, so that the five steps of the wave stand side by side: one kernel does them
    x = ggml_add(ctx0, x, ggml_mul(ctx0, ggml_sqr(ctx0, ggml_sin(ctx0, ggml_mul(ctx0, x, a))), b));
    x = filtered(held(x, 5, 6), "sound.down", 2);
    GGML_ASSERT(x->ne[0] == n);
    return x;
}

ggml_tensor * mtmd_graph_h3_sound::voice(ggml_tensor * x, const std::string & of, const std::vector<int> & rates) const {
    static constexpr int dilations[3] = { 1, 3, 5 };
    x = conv1d(x, of + "conv_pre");
    for (int i = 0; i < (int) rates.size(); i++) {
        const std::string up = of + "ups." + std::to_string(i) + ".0";
        ggml_tensor * w = weight("sound." + up + ".weight"); // [values, channels out, channels in]
        const int64_t k = w->ne[0], n_out = w->ne[1];
        w = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, w, k * n_out, w->ne[2])));
        x = ggml_mul_mat(ctx0, w, ggml_cont(ctx0, ggml_transpose(ctx0, x)));
        x = ggml_col2im_1d(ctx0, x, rates[i], (int) n_out, (int) (k - rates[i]) / 2);
        x = ggml_add(ctx0, x, ggml_reshape_2d(ctx0, weight("sound." + up + ".bias"), 1, n_out));
        ggml_tensor * sum = nullptr;
        for (int j = 0; j < 3; j++) {
            const std::string name = of + "resblocks." + std::to_string(3 * i + j);
            ggml_tensor * y = x;
            for (int l = 0; l < 3; l++) {
                ggml_tensor * h = conv1d(wave(y, name + ".activations." + std::to_string(2 * l) + ".act"), name + ".convs1." + std::to_string(l), dilations[l]);
                h = conv1d(wave(h, name + ".activations." + std::to_string(2 * l + 1) + ".act"), name + ".convs2." + std::to_string(l));
                y = ggml_add(ctx0, y, h);
            }
            sum = sum ? ggml_add(ctx0, sum, y) : y;
        }
        x = ggml_scale(ctx0, sum, 1.0f / 3.0f);
    }
    return conv1d(wave(x, of + "activation_post.act"), of + "conv_post");
}

ggml_cgraph * mtmd_graph_h3_sound::build(int n_steps) {
    make_room(1, 16);
    ggml_tensor * out = nullptr;
    lane_rows = n_steps;
    on_lane(0, [&](int, int) {
        ggml_tensor * x = input(GGML_TYPE_F32, "inp_latent", weight("sound.latents_mean")->ne[0], n_steps);
        x = ggml_add(ctx0, ggml_mul(ctx0, x, weight("sound.latents_std")), weight("sound.latents_mean"));
        x = conv1d(ggml_cont(ctx0, ggml_transpose(ctx0, x)), "dec_in_proj");
        out = ggml_clamp(ctx0, voice(x, "decoder.", { 5, 5, 2, 2, 2, 2, 2 }), -1.0f, 1.0f);
    });
    return finish(out);
}
