#include "../mtmd-gen-image.h"

#include <cmath>

// The video model of LTX 2.3 and 2.5: one transformer over the tokens of all frames, which reads the prompt through cross attention. The prompt comes as the states of all layers of the text
// model, which a small transformer in the same file turns into the rows the network reads. The sound half of the network is left out. Ported from stable-diffusion.cpp.

static constexpr float LTX_EPS = 1e-6f, LTX_EPS_QK = 1e-5f;

ggml_tensor * mtmd_graph_ltx::linear(const std::string & name, ggml_tensor * x) const {
    x = product(weight(net + "." + name + ".weight"), x);
    return has(net + "." + name + ".bias") ? ggml_add(ctx0, x, weight(net + "." + name + ".bias")) : x;
}

mtmd_graph_ltx::turn_t mtmd_graph_ltx::turns(ggml_tensor * freq, ggml_tensor * pos) const {
    // each frequency belongs to one direction: the product of both matrices has one term
    ggml_tensor * angle = ggml_mul_mat(ctx0, freq, pos);
    angle = ggml_reshape_3d(ctx0, angle, d_head / 2, angle->ne[0] / (d_head / 2), angle->ne[1]);
    turn_t res = { ggml_cos(ctx0, angle), ggml_sin(ctx0, angle) };
    ggml_build_forward_expand(gf, res.cos);
    ggml_build_forward_expand(gf, res.sin);
    return res;
}

// x: [head size, heads, rows]. The first half of a head turns with its second half, and every head by its own frequencies
ggml_tensor * mtmd_graph_ltx::turned(ggml_tensor * x, const turn_t & t, int64_t from) const {
    auto half = [&](int i) { return ggml_view_3d(ctx0, x, x->ne[0] / 2, x->ne[1], x->ne[2], x->nb[1], x->nb[2], i * (x->nb[1] / 2)); };
    auto part = [&](ggml_tensor * y) { return y->ne[2] == x->ne[2] ? y : ggml_view_3d(ctx0, y, y->ne[0], y->ne[1], x->ne[2], y->nb[1], y->nb[2], from * y->nb[2]); };
    ggml_tensor * a = half(0), * b = half(1), * c = part(t.cos), * s = part(t.sin);
    return ggml_concat(ctx0, ggml_sub(ctx0, ggml_mul(ctx0, a, c), ggml_mul(ctx0, b, s)), ggml_add(ctx0, ggml_mul(ctx0, a, s), ggml_mul(ctx0, b, c)), 0);
}

ggml_tensor * mtmd_graph_ltx::heads(ggml_tensor * x) const {
    return ggml_reshape_3d(ctx0, x, d_head, x->ne[0] / d_head, x->ne[1]);
}

ggml_tensor * mtmd_graph_ltx::normed(const std::string & name, const char * proj, const char * norm, ggml_tensor * x) const {
    return heads(ggml_mul(ctx0, ggml_rms_norm(ctx0, linear(name + proj, x), LTX_EPS_QK), weight(net + "." + name + norm + ".weight")));
}

// how much of each head's result goes on, from the rows that asked: [1, heads, rows]
ggml_tensor * mtmd_graph_ltx::gate(const std::string & name, ggml_tensor * x) const {
    ggml_tensor * g = ggml_scale(ctx0, ggml_sigmoid(ctx0, linear(name + ".to_gate_logits", x)), 2.0f);
    return ggml_reshape_3d(ctx0, g, 1, g->ne[0], g->ne[1]);
}

// out: [head size * heads, rows] of an attention
ggml_tensor * mtmd_graph_ltx::gated(const std::string & name, ggml_tensor * out, ggml_tensor * gate) const {
    ggml_tensor * h = ggml_mul(ctx0, heads(out), gate);
    return linear(name + ".to_out.0", ggml_reshape_2d(ctx0, h, out->ne[0], out->ne[1]));
}

// q, k, v: [head size, heads, rows]
ggml_tensor * mtmd_graph_ltx::attention(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v) const {
    ggml_tensor * out = ggml_flash_attn_ext(ctx0, ggml_permute(ctx0, q, 0, 2, 1, 3), ggml_permute(ctx0, ggml_cast(ctx0, k, GGML_TYPE_F16), 0, 2, 1, 3),
            ggml_permute(ctx0, ggml_cast(ctx0, v, GGML_TYPE_F16), 0, 2, 1, 3), nullptr, 1.0f / std::sqrt((float) d_head), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return ggml_reshape_2d(ctx0, out, d_head * q->ne[1], q->ne[2]);
}

ggml_tensor * mtmd_graph_ltx::mlp(const std::string & name, ggml_tensor * x) const {
    return linear(name + ".net.2", ggml_gelu(ctx0, linear(name + ".net.0.proj", x)));
}

ggml_cgraph * mtmd_graph_ltx::build_text(int n_tokens, int n_states) {
    make_room(1);
    net = "text"; // of the names of these weights
    ggml_tensor * out = nullptr;
    lane_rows = n_text;
    on_lane(0, [&](int, int) {
        const std::string to_rows = "to_rows", conn = "connector";
        ggml_tensor * w = weight(net + "." + to_rows + ".weight");
        const int64_t n_embd = w->ne[1], n_embd_text = w->ne[0] / n_states;
        ggml_tensor * x = input(GGML_TYPE_F32, "inp_text", w->ne[0], n_tokens); // the states behind each other in each row
        ggml_tensor * freq = input(GGML_TYPE_F32, "inp_freq", 1, n_embd / 2), * pos = input(GGML_TYPE_F32, "inp_pos", 1, n_text);
        x = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, x, n_embd_text, n_states, n_tokens), LTX_EPS);
        x = ggml_cont_2d(ctx0, ggml_permute(ctx0, x, 1, 0, 2, 3), w->ne[0], n_tokens); // a value of all states, then the next one
        x = linear(to_rows, ggml_scale(ctx0, x, std::sqrt((float) n_embd / n_embd_text)));
        // behind the prompt come learned rows, each at its own place of a run that is repeated
        ggml_tensor * more = weight(net + "." + conn + ".learnable_registers");
        more = more->type == GGML_TYPE_F32 ? more : ggml_cast(ctx0, more, GGML_TYPE_F32);
        for (int at = n_tokens; at < n_text;) {
            const int64_t i = at % more->ne[1], n = std::min<int64_t>(more->ne[1] - i, n_text - at);
            x = ggml_concat(ctx0, x, ggml_view_2d(ctx0, more, n_embd, n, more->nb[1], i * more->nb[1]), 1);
            at += (int) n;
        }
        const turn_t t = turns(freq, pos);
        for (int il = 0; has(net + "." + conn + ".blocks." + std::to_string(il) + ".attn1.to_q.weight"); il++) {
            const std::string name = conn + ".blocks." + std::to_string(il), attn = name + ".attn1";
            ggml_tensor * h = ggml_rms_norm(ctx0, x, LTX_EPS);
            ggml_tensor * a = attention(turned(normed(attn, ".to_q", ".q_norm", h), t, 0), turned(normed(attn, ".to_k", ".k_norm", h), t, 0), heads(linear(attn + ".to_v", h)));
            x = ggml_add(ctx0, x, gated(attn, a, gate(attn, h)));
            x = ggml_add(ctx0, x, mlp(name + ".ff", ggml_rms_norm(ctx0, x, LTX_EPS)));
        }
        out = ggml_rms_norm(ctx0, x, LTX_EPS);
    });
    return finish(out);
}

ggml_cgraph * mtmd_graph_ltx::build_velocity(int n_image, int n_given, int n_passes) {
    const int64_t n_embd = model.hparams.n_embd;

    rows_begin(0, n_image, n_passes);

    const int n_times = n_given > 0 ? 2 : 1; // of the clip, then of a given first frame
    ggml_tensor * inp_x    = input(GGML_TYPE_F32, "inp_latent", weight(net + ".patchify_proj.weight")->ne[0], lane_rows);
    ggml_tensor * inp_text = input(GGML_TYPE_F32, "inp_text", n_embd, n_passes * n_text);
    ggml_tensor * inp_time = input(GGML_TYPE_F32, "inp_time", n_times);
    ggml_tensor * inp_freq = input(GGML_TYPE_F32, "inp_freq", 3, n_embd / 2);
    ggml_tensor * inp_pos  = input(GGML_TYPE_F32, "inp_pos", 3, lane_rows);
    ggml_tensor * no_pos[3] = {};

    struct mods_t {
        ggml_tensor * time, * all, * prompt;
        ggml_tensor * m; // of the layer that is built, [n_embd, 9, n_times]
        turn_t turn;
        std::vector<ggml_tensor *> gates; // of the pieces
    };
    std::vector<mods_t> ms(ls.size());
    auto embedded = [&](const std::string & name, ggml_tensor * t) {
        t = ggml_timestep_embedding(ctx0, t, (int) weight(net + "." + name + ".emb.linear_1.weight")->ne[0], 10000);
        return linear(name + ".emb.linear_2", ggml_silu(ctx0, linear(name + ".emb.linear_1", t)));
    };
    for (size_t j = 0; j < ls.size(); j++) {
        on_lane(j, [&](int from, int to) {
            lane_t & l = ls[j];
            mods_t & m = ms[j];
            lane_begins(l, from, to, no_pos);
            ggml_tensor * x = linear("patchify_proj", rows(inp_x, from, to));
            for (auto & c : l.pieces) {
                c.x = rows(x, c.from, c.to);
                const std::string first = net + ".keyframes_abs_pos_embedding"; // of LTX 2.5: the rows of the first latent frame are told that they are
                const int n = std::min(c.to - c.from, n_first - (l.from + c.from - c.pass * n_tokens));
                if (has(first) && n > 0) {
                    ggml_tensor * w = weight(first);
                    ggml_tensor * y = ggml_add(ctx0, rows(c.x, 0, n), w->type == GGML_TYPE_F32 ? w : ggml_cast(ctx0, w, GGML_TYPE_F32));
                    c.x = n < c.to - c.from ? ggml_concat(ctx0, y, rows(c.x, n, c.to - c.from), 1) : y;
                }
            }
            in_new_pieces(l, false);
            m.time   = embedded("adaln_single", inp_time);
            m.all    = ggml_reshape_3d(ctx0, linear("adaln_single.linear", ggml_silu(ctx0, m.time)), n_embd, 9, n_times);
            m.prompt = embedded("prompt_adaln_single", ggml_view_1d(ctx0, inp_time, 1, 0));
            m.prompt = ggml_reshape_2d(ctx0, linear("prompt_adaln_single.linear", ggml_silu(ctx0, m.prompt)), n_embd, 2);
            m.turn   = turns(inp_freq, rows(inp_pos, from, to));
        });
    }

    // the rows of c with y = y * (1 + part i_scale) + part i_shift, an index of -1 leaves its half out. m: [n_embd, parts, n_times]
    auto modulate = [&](const lane_t & l, const piece_t & c, ggml_tensor * x, ggml_tensor * m, int i_scale, int i_shift) {
        auto run = [&](int64_t from, int64_t to, int row) {
            auto part = [&](int i) { return ggml_view_1d(ctx0, m, n_embd, row * m->nb[2] + i * m->nb[1]); };
            ggml_tensor * y = rows(x, from, to);
            if (i_shift < 0) {
                return ggml_mul(ctx0, y, part(i_scale));
            }
            ggml_tensor * scale = ggml_scale_bias(ctx0, part(i_scale), 1.0f, 1.0f), * shift = part(i_shift);
            ggml_build_forward_expand(gf, scale); // before the norm of x: norm, scale and shift follow each other then, and CUDA has one kernel for them
            ggml_build_forward_expand(gf, shift);
            return ggml_add(ctx0, ggml_mul(ctx0, y, scale), shift);
        };
        const int n = c.to - c.from, given = std::min(n, std::max(0, n_given - (l.from + c.from - c.pass * n_tokens))); // of its rows
        ggml_tensor * first = given > 0 ? run(0, given, 1) : nullptr, * clip = given < n ? run(given, n, 0) : nullptr;
        return first && clip ? ggml_concat(ctx0, first, clip, 1) : first ? first : clip;
    };
    auto normed_x = [&](const piece_t & c) { return ggml_rms_norm(ctx0, c.x, LTX_EPS); };

    const int last = layers_of(model.hparams.n_layer) - 1;
    for (int il = 0; il <= last; il++) {
        if (mid && mid->take && il > 0 && il < last) {
            continue;
        }
        const std::string name = "transformer_blocks." + std::to_string(il), attn = name + ".attn1", cross = name + ".attn2";
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) { // all cards compute this part before one reads what the others made
                lane_t & l = ls[j];
                mods_t & m = ms[j];
                m.m = ggml_add(ctx0, m.all, weight(net + "." + name + ".scale_shift_table"));
                m.gates.clear();
                l.k = l.v = nullptr;
                for (auto & c : l.pieces) {
                    ggml_tensor * h = modulate(l, c, normed_x(c), m.m, 1, 0);
                    keep(l, c, turned(normed(attn, ".to_q", ".q_norm", h), m.turn, c.from), turned(normed(attn, ".to_k", ".k_norm", h), m.turn, c.from), heads(linear(attn + ".to_v", h)));
                    m.gates.push_back(gate(attn, h));
                    ggml_build_forward_expand(gf, m.gates.back());
                }
            });
        }
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) {
                lane_t & l = ls[j];
                mods_t & m = ms[j];
                size_t i = 0;
                attend(l, [&](piece_t & c, ggml_tensor * out) { add(c, modulate(l, c, gated(attn, out, m.gates[i++]), m.m, 2, -1)); });
                // the prompt, its rows scaled and moved by the noise level
                ggml_tensor * p = ggml_add(ctx0, m.prompt, weight(net + "." + name + ".prompt_scale_shift_table"));
                ggml_tensor * scale = ggml_scale_bias(ctx0, ggml_view_1d(ctx0, p, n_embd, p->nb[1]), 1.0f, 1.0f), * k = nullptr, * v = nullptr;
                int pass = -1;
                for (auto & c : l.pieces) {
                    if (c.pass != pass) {
                        pass = c.pass;
                        ggml_tensor * text = ggml_add(ctx0, ggml_mul(ctx0, rows(inp_text, pass * n_text, (pass + 1) * n_text), scale), ggml_view_1d(ctx0, p, n_embd, 0));
                        k = normed(cross, ".to_k", ".k_norm", text);
                        v = heads(linear(cross + ".to_v", text));
                    }
                    ggml_tensor * h = modulate(l, c, normed_x(c), m.m, 7, 6);
                    ggml_tensor * out = attention(normed(cross, ".to_q", ".q_norm", h), k, v);
                    add(c, modulate(l, c, gated(cross, out, gate(cross, h)), m.m, 8, -1));
                }
                for (auto & c : l.pieces) {
                    add(c, modulate(l, c, mlp(name + ".ff", modulate(l, c, normed_x(c), m.m, 4, 3)), m.m, 5, -1));
                }
                middle(j, il, last);
            });
        }
    }

    // both rows of the head take the same time row
    std::vector<size_t> at(ls.size(), 0);
    return finish_lanes([&](size_t j, ggml_tensor * x) {
        ggml_tensor * m = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, ms[j].time, n_embd, 1, n_times), n_embd, 2, n_times, 1);
        m = ggml_add(ctx0, m, weight(net + ".scale_shift_table"));
        return linear("proj_out", modulate(ls[j], ls[j].pieces[at[j]++], ggml_norm(ctx0, x, LTX_EPS), m, 1, 0));
    });
}
