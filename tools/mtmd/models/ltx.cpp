#include "../mtmd-gen-image.h"

#include <cmath>

// The video model of LTX 2.3 and 2.5: one transformer over the tokens of all frames, which reads the prompt through cross attention. The prompt comes as the states of all layers of the text
// model, which a small transformer in the same file turns into the rows the network reads. The sound of the clip is a second, narrower
// transformer beside it: in each layer both read each other. Without a sound decoder that half is left out. Ported from stable-diffusion.cpp.

static constexpr float LTX_EPS = 1e-6f, LTX_EPS_QK = 1e-5f;

ggml_tensor * mtmd_graph_ltx::linear(const std::string & name, ggml_tensor * x) const {
    x = product(weight(net + "." + name + ".weight"), x);
    return has(net + "." + name + ".bias") ? ggml_add(ctx0, x, weight(net + "." + name + ".bias")) : x;
}

mtmd_graph_ltx::turn_t mtmd_graph_ltx::turns(ggml_tensor * freq, ggml_tensor * pos, int64_t d) const {
    // each frequency belongs to one direction: the product of both matrices has one term
    ggml_tensor * angle = ggml_mul_mat(ctx0, freq, pos);
    angle = ggml_reshape_3d(ctx0, angle, d / 2, angle->ne[0] / (d / 2), angle->ne[1]);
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

int64_t mtmd_graph_ltx::head_size(const std::string & name) const {
    return weight(net + "." + name + ".q_norm.weight")->ne[0] / weight(net + "." + name + ".to_gate_logits.weight")->ne[1];
}

ggml_tensor * mtmd_graph_ltx::heads(const std::string & name, ggml_tensor * x) const {
    const int64_t d = head_size(name);
    return ggml_reshape_3d(ctx0, x, d, x->ne[0] / d, x->ne[1]);
}

ggml_tensor * mtmd_graph_ltx::normed(const std::string & name, const char * proj, const char * norm, ggml_tensor * x) const {
    return heads(name, ggml_mul(ctx0, ggml_rms_norm(ctx0, linear(name + proj, x), LTX_EPS_QK), weight(net + "." + name + norm + ".weight")));
}

// how much of each head's result goes on, from the rows that asked: [1, heads, rows]
ggml_tensor * mtmd_graph_ltx::gate(const std::string & name, ggml_tensor * x) const {
    ggml_tensor * g = ggml_scale(ctx0, ggml_sigmoid(ctx0, linear(name + ".to_gate_logits", x)), 2.0f);
    return ggml_reshape_3d(ctx0, g, 1, g->ne[0], g->ne[1]);
}

// out: [head size * heads, rows] of an attention
ggml_tensor * mtmd_graph_ltx::gated(const std::string & name, ggml_tensor * out, ggml_tensor * gate) const {
    ggml_tensor * h = ggml_mul(ctx0, heads(name, out), gate);
    return linear(name + ".to_out.0", ggml_reshape_2d(ctx0, h, out->ne[0], out->ne[1]));
}

// q, k, v: [head size, heads, rows]
ggml_tensor * mtmd_graph_ltx::attention(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v) const {
    auto half = [&](ggml_tensor * t) { return t->type == GGML_TYPE_F16 ? t : ggml_cast(ctx0, t, GGML_TYPE_F16); };
    ggml_tensor * out = ggml_flash_attn_ext(ctx0, ggml_permute(ctx0, q, 0, 2, 1, 3), ggml_permute(ctx0, half(k), 0, 2, 1, 3), ggml_permute(ctx0, half(v), 0, 2, 1, 3),
            nullptr, 1.0f / std::sqrt((float) q->ne[0]), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return ggml_reshape_2d(ctx0, out, q->ne[0] * q->ne[1], q->ne[2]);
}

ggml_tensor * mtmd_graph_ltx::mlp(const std::string & name, ggml_tensor * x) const {
    return linear(name + ".net.2", ggml_gelu(ctx0, linear(name + ".net.0.proj", x)));
}

ggml_cgraph * mtmd_graph_ltx::build_text(int n_tokens, int n_states, bool of_sound) {
    make_room(1);
    net = "text"; // of the names of these weights
    ggml_tensor * out = nullptr;
    lane_rows = n_text;
    on_lane(0, [&](int, int) {
        const std::string to_rows = of_sound ? "sound_to_rows" : "to_rows", conn = of_sound ? "sound_connector" : "connector";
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
        const turn_t t = turns(freq, pos, head_size(conn + ".blocks.0.attn1"));
        for (int il = 0; has(net + "." + conn + ".blocks." + std::to_string(il) + ".attn1.to_q.weight"); il++) {
            const std::string name = conn + ".blocks." + std::to_string(il), attn = name + ".attn1";
            ggml_tensor * h = ggml_rms_norm(ctx0, x, LTX_EPS);
            ggml_tensor * a = attention(turned(normed(attn, ".to_q", ".q_norm", h), t, 0), turned(normed(attn, ".to_k", ".k_norm", h), t, 0), heads(attn, linear(attn + ".to_v", h)));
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
    // the sound: all of it on the first lane, narrow and short beside the clip
    const std::string to_clip = ".audio_to_video_attn", to_sound = ".video_to_audio_attn"; // the attentions in which clip and sound read each other
    const int64_t n_embd_sound = n_sound > 0 ? weight(net + ".audio_patchify_proj.weight")->ne[1] : 0;
    ggml_tensor * inp_sound      = n_sound > 0 ? input(GGML_TYPE_F32, "inp_sound", weight(net + ".audio_patchify_proj.weight")->ne[0], n_passes * n_sound) : nullptr;
    ggml_tensor * inp_sound_text = n_sound > 0 ? input(GGML_TYPE_F32, "inp_sound_text", n_embd_sound, n_passes * n_text) : nullptr;
    ggml_tensor * inp_sound_pos  = n_sound > 0 ? input(GGML_TYPE_F32, "inp_sound_pos", 3, n_sound) : nullptr;
    ggml_tensor * inp_time_freq  = n_sound > 0 ? input(GGML_TYPE_F32, "inp_time_freq", 3, n_embd_sound / 2) : nullptr;
    struct {
        ggml_tensor * time, * all, * prompt, * both, * gate; // of the noise level. both, gate: for what goes between sound and clip
        ggml_tensor * m, * m_both;                           // of the layer that is built
        turn_t turn;
        std::vector<ggml_tensor *> x, h, k, v;               // of each pass: its rows, the same behind their norm, and what the clip reads
    } snd;

    struct mods_t {
        ggml_tensor * time, * all, * prompt;
        ggml_tensor * m; // of the layer that is built, [n_embd, 9, n_times]
        turn_t turn;
        ggml_tensor * both, * gate, * m_both; // as those of the sound
        turn_t when;                          // by the time alone
        std::vector<ggml_tensor *> gates; // of the pieces
    };
    std::vector<mods_t> ms(ls.size());
    auto embedded = [&](const std::string & name, ggml_tensor * t) {
        t = ggml_timestep_embedding(ctx0, t, (int) weight(net + "." + name + ".emb.linear_1.weight")->ne[0], 10000);
        return linear(name + ".emb.linear_2", ggml_silu(ctx0, linear(name + ".emb.linear_1", t)));
    };
    // n vectors for each time in t
    auto vectors = [&](const std::string & name, ggml_tensor * t, int64_t width, int n) { return ggml_reshape_3d(ctx0, linear(name + ".linear", ggml_silu(ctx0, embedded(name, t))), width, n, t->ne[0]); };
    // rows of the sound, as modulate() for those of the clip
    auto modulate_sound = [&](ggml_tensor * x, ggml_tensor * m, int i_scale, int i_shift) {
        auto part = [&](int i) { return ggml_view_1d(ctx0, m, n_embd_sound, i * m->nb[1]); };
        return i_shift < 0 ? ggml_mul(ctx0, x, part(i_scale)) : ggml_add(ctx0, ggml_mul(ctx0, x, ggml_scale_bias(ctx0, part(i_scale), 1.0f, 1.0f)), part(i_shift));
    };
    auto add_sound = [&](size_t pass, ggml_tensor * more) {
        snd.x[pass] = ggml_add(ctx0, snd.x[pass], more);
        ggml_build_forward_expand(gf, snd.x[pass]);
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
            m.turn   = turns(inp_freq, rows(inp_pos, from, to), d_head);
            if (n_sound == 0) {
                return;
            }
            ggml_tensor * now = ggml_view_1d(ctx0, inp_time, 1, 0);
            m.both = vectors("av_ca_video", inp_time, n_embd, 4);
            m.gate = vectors("av_ca_a2v_gate_adaln_single", now, n_embd, 1);
            m.when = turns(inp_time_freq, rows(inp_pos, from, to), head_size("transformer_blocks.0" + to_clip));
            if (j == 0) {
                snd.time   = embedded("audio_adaln_single", now);
                snd.all    = ggml_reshape_2d(ctx0, linear("audio_adaln_single.linear", ggml_silu(ctx0, snd.time)), n_embd_sound, 9);
                snd.prompt = vectors("audio_prompt_adaln_single", now, n_embd_sound, 2);
                snd.both   = vectors("av_ca_audio", now, n_embd_sound, 4);
                snd.gate   = vectors("av_ca_v2a_gate_adaln_single", now, n_embd_sound, 1);
                snd.turn   = turns(inp_time_freq, inp_sound_pos, head_size("transformer_blocks.0.audio_attn1"));
                ggml_tensor * y = linear("audio_patchify_proj", inp_sound);
                for (int p = 0; p < n_passes; p++) {
                    snd.x.push_back(rows(y, p * n_sound, (p + 1) * n_sound));
                }
                snd.h.resize(n_passes); snd.k.resize(n_passes); snd.v.resize(n_passes);
            }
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
                    keep(l, c, turned(normed(attn, ".to_q", ".q_norm", h), m.turn, c.from), turned(normed(attn, ".to_k", ".k_norm", h), m.turn, c.from), heads(attn, linear(attn + ".to_v", h)));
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
                        v = heads(cross, linear(cross + ".to_v", text));
                    }
                    ggml_tensor * h = modulate(l, c, normed_x(c), m.m, 7, 6);
                    ggml_tensor * out = attention(normed(cross, ".to_q", ".q_norm", h), k, v);
                    add(c, modulate(l, c, gated(cross, out, gate(cross, h)), m.m, 8, -1));
                }
                if (n_sound == 0) {
                    for (auto & c : l.pieces) {
                        add(c, modulate(l, c, mlp(name + ".ff", modulate(l, c, normed_x(c), m.m, 4, 3)), m.m, 5, -1));
                    }
                    middle(j, il, last);
                }
            });
        }
        if (n_sound == 0) {
            continue;
        }
        const std::string from_sound = name + to_clip, from_clip = name + to_sound;
        on_lane(0, [&](int, int) {
            const std::string own = name + ".audio_attn1", text = name + ".audio_attn2";
            snd.m      = ggml_add(ctx0, snd.all, weight(net + "." + name + ".audio_scale_shift_table"));
            ggml_tensor * t = weight(net + "." + name + ".scale_shift_table_a2v_ca_audio");
            snd.m_both = ggml_add(ctx0, snd.both, ggml_view_2d(ctx0, t, n_embd_sound, 4, t->nb[1], 0));
            ggml_tensor * p = ggml_add(ctx0, snd.prompt, weight(net + "." + name + ".audio_prompt_scale_shift_table"));
            for (int i = 0; i < n_passes; i++) {
                ggml_tensor * h = modulate_sound(ggml_rms_norm(ctx0, snd.x[i], LTX_EPS), snd.m, 1, 0);
                ggml_tensor * out = attention(turned(normed(own, ".to_q", ".q_norm", h), snd.turn, 0), turned(normed(own, ".to_k", ".k_norm", h), snd.turn, 0), heads(own, linear(own + ".to_v", h)));
                add_sound(i, modulate_sound(gated(own, out, gate(own, h)), snd.m, 2, -1));
                ggml_tensor * prompt = modulate_sound(rows(inp_sound_text, i * n_text, (i + 1) * n_text), p, 1, 0);
                h   = modulate_sound(ggml_rms_norm(ctx0, snd.x[i], LTX_EPS), snd.m, 7, 6);
                out = attention(normed(text, ".to_q", ".q_norm", h), normed(text, ".to_k", ".k_norm", prompt), heads(text, linear(text + ".to_v", prompt)));
                add_sound(i, modulate_sound(gated(text, out, gate(text, h)), snd.m, 8, -1));
                snd.h[i] = ggml_rms_norm(ctx0, snd.x[i], LTX_EPS);
                h        = modulate_sound(snd.h[i], snd.m_both, 0, 1);
                snd.k[i] = ggml_cast(ctx0, turned(normed(from_sound, ".to_k", ".k_norm", h), snd.turn, 0), GGML_TYPE_F16);
                snd.v[i] = ggml_cast(ctx0, heads(from_sound, linear(from_sound + ".to_v", h)), GGML_TYPE_F16);
                ggml_build_forward_expand(gf, snd.k[i]);
                ggml_build_forward_expand(gf, snd.v[i]);
            }
        });
        for (size_t j = 0; j < ls.size(); j++) { // the clip: both directions start from its rows as they are here
            on_lane(j, [&](int, int) {
                lane_t & l = ls[j];
                mods_t & m = ms[j];
                ggml_tensor * t = weight(net + "." + name + ".scale_shift_table_a2v_ca_video");
                m.m_both = ggml_add(ctx0, m.both, ggml_view_2d(ctx0, t, n_embd, 4, t->nb[1], 0));
                ggml_tensor * open = ggml_add(ctx0, ggml_reshape_1d(ctx0, m.gate, n_embd), ggml_view_1d(ctx0, t, n_embd, 4 * t->nb[1]));
                l.k = l.v = nullptr;
                for (auto & c : l.pieces) {
                    ggml_tensor * x = normed_x(c), * h = modulate(l, c, x, m.m_both, 2, 3);
                    keep(l, c, nullptr, turned(normed(from_clip, ".to_k", ".k_norm", h), m.when, c.from), heads(from_clip, linear(from_clip + ".to_v", h)));
                    h = modulate(l, c, x, m.m_both, 0, 1);
                    ggml_tensor * out = attention(turned(normed(from_sound, ".to_q", ".q_norm", h), m.when, c.from), snd.k[c.pass], snd.v[c.pass]);
                    add(c, ggml_mul(ctx0, gated(from_sound, out, gate(from_sound, h)), open));
                }
                for (auto & c : l.pieces) {
                    add(c, modulate(l, c, mlp(name + ".ff", modulate(l, c, normed_x(c), m.m, 4, 3)), m.m, 5, -1));
                }
            });
        }
        on_lane(0, [&](int, int) {
            ggml_tensor * t = weight(net + "." + name + ".scale_shift_table_a2v_ca_audio");
            ggml_tensor * open = ggml_add(ctx0, ggml_reshape_1d(ctx0, snd.gate, n_embd_sound), ggml_view_1d(ctx0, t, n_embd_sound, 4 * t->nb[1]));
            for (int i = 0; i < n_passes; i++) {
                ggml_tensor * h = modulate_sound(snd.h[i], snd.m_both, 2, 3);
                ggml_tensor * out = attention(turned(normed(from_clip, ".to_q", ".q_norm", h), snd.turn, 0), of_lanes(i * n_tokens, (i + 1) * n_tokens, &lane_t::k), of_lanes(i * n_tokens, (i + 1) * n_tokens, &lane_t::v));
                add_sound(i, ggml_mul(ctx0, gated(from_clip, out, gate(from_clip, h)), open));
                add_sound(i, modulate_sound(mlp(name + ".audio_ff", modulate_sound(ggml_rms_norm(ctx0, snd.x[i], LTX_EPS), snd.m, 4, 3)), snd.m, 5, -1));
            }
        });
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) {
                if (j > 0 || !mid || (il != 0 && il != last - 1)) {
                    middle(j, il, last);
                    return;
                }
                // the sound goes with the rows of the first lane, in rows as wide as those of the clip
                ggml_tensor * y = nullptr;
                for (auto * x : snd.x) {
                    y = y ? ggml_concat(ctx0, y, x, 1) : x;
                }
                const int64_t n = n_passes * n_sound, per_row = n_embd / n_embd_sound, n_rows = sound_rows_wide(n, n_embd_sound, n_embd);
                y = n_rows * per_row > n ? ggml_pad(ctx0, y, 0, (int) (n_rows * per_row - n), 0, 0) : y;
                y = ggml_reshape_2d(ctx0, ggml_cont(ctx0, y), n_embd, n_rows);
                middle(j, il, last, &y);
                y = ggml_reshape_2d(ctx0, y, n_embd_sound, n_rows * per_row);
                for (int i = 0; i < n_passes; i++) {
                    snd.x[i] = rows(y, i * n_sound, (i + 1) * n_sound);
                }
            });
        }
    }

    ggml_tensor * front = nullptr;
    if (n_sound > 0) {
        on_lane(0, [&](int, int) {
            ggml_tensor * m = ggml_add(ctx0, ggml_repeat_4d(ctx0, snd.time, n_embd_sound, 2, 1, 1), weight(net + ".audio_scale_shift_table"));
            for (auto * x : snd.x) {
                ggml_tensor * y = linear("audio_proj_out", modulate_sound(ggml_norm(ctx0, x, LTX_EPS), m, 1, 0));
                front = front ? ggml_concat(ctx0, front, y, 1) : y;
            }
            ggml_build_forward_expand(gf, front);
        });
    }
    // both rows of the head take the same time row
    std::vector<size_t> at(ls.size(), 0);
    return finish_lanes([&](size_t j, ggml_tensor * x) {
        ggml_tensor * m = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, ms[j].time, n_embd, 1, n_times), n_embd, 2, n_times, 1);
        m = ggml_add(ctx0, m, weight(net + ".scale_shift_table"));
        return linear("proj_out", modulate(ls[j], ls[j].pieces[at[j]++], ggml_norm(ctx0, x, LTX_EPS), m, 1, 0));
    }, front);
}

//
// its sound decoder: rows to the loudness of 64 tones, 4 times for each row but 1 for the first one, those to the sound at 16000 a second, and the tones of that to what 48000 a second have more
//

ggml_tensor * mtmd_graph_ltx_sound::conv2d(ggml_tensor * x, const std::string & name) const {
    ggml_tensor * w = weight("sound." + name + ".weight"); // [tones, times, channels in, channels out]
    const int side = (int) w->ne[0] / 2;
    if (side > 0) {
        x = ggml_pad_ext(ctx0, x, side, side, (int) w->ne[1] - 1, 0, 0, 0, 0, 0);
    }
    x = ggml_conv_2d(ctx0, w, x, 1, 1, 0, 0, 1, 1);
    return ggml_add(ctx0, x, ggml_reshape_3d(ctx0, weight("sound." + name + ".bias"), 1, 1, x->ne[2]));
}

ggml_tensor * mtmd_graph_ltx_sound::even(ggml_tensor * x) const {
    x = ggml_rms_norm(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 2, 0, 3)), 1e-6f);
    return ggml_cont(ctx0, ggml_permute(ctx0, x, 2, 0, 1, 3));
}

ggml_tensor * mtmd_graph_ltx_sound::resnet(ggml_tensor * x, const std::string & name) const {
    ggml_tensor * h = conv2d(ggml_silu(ctx0, even(x)), name + ".conv1");
    h = conv2d(ggml_silu(ctx0, even(h)), name + ".conv2");
    return ggml_add(ctx0, x->ne[2] == h->ne[2] ? x : conv2d(x, name + ".nin_shortcut"), h);
}

ggml_tensor * mtmd_graph_ltx_sound::tones(ggml_tensor * x) const {
    static constexpr int hop = 80; // a time of the tones every 5 ms
    ggml_tensor * waves = weight("sound.stft"), * mel = weight("sound.mel_basis"); // [512 values, 1, 257 cosines and 257 sines] and [257, 64]
    const int64_t n = waves->ne[0], n_freqs = mel->ne[0], n_channels = x->ne[1];
    x = ggml_pad_ext(ctx0, ggml_reshape_3d(ctx0, x, x->ne[0], 1, n_channels), (int) n - hop, 0, 0, 0, 0, 0, 0, 0);
    ggml_tensor * col = ggml_im2col(ctx0, waves, x, hop, 0, 0, 0, 1, 0, false, GGML_TYPE_F32); // [512, times, channels]
    x = ggml_mul_mat(ctx0, ggml_reshape_2d(ctx0, waves, n, waves->ne[2]), col);
    auto part = [&](int64_t at) { return ggml_sqr(ctx0, ggml_cont(ctx0, ggml_view_3d(ctx0, x, n_freqs, x->ne[1], x->ne[2], x->nb[1], x->nb[2], at * n_freqs * x->nb[0]))); };
    x = ggml_mul_mat(ctx0, mel, ggml_sqrt(ctx0, ggml_add(ctx0, part(0), part(1))));
    return ggml_log(ctx0, ggml_clamp(ctx0, x, 1e-5f, INFINITY));
}

ggml_cgraph * mtmd_graph_ltx_sound::build(int n_rows) {
    static constexpr int n_tones = mtmd_gen_image_ltx_sound_tones, n_channels = mtmd_gen_image_ltx_sound_values / n_tones;
    make_room(1, 24);
    ggml_tensor * out = nullptr;
    lane_rows = n_rows;
    on_lane(0, [&](int, int) {
        ggml_tensor * x = input(GGML_TYPE_F32, "inp_latent", mtmd_gen_image_ltx_sound_values, n_rows);
        x = ggml_add(ctx0, ggml_mul(ctx0, x, weight("sound.latent_std")), weight("sound.latent_mean"));
        x = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, x, n_tones, n_channels, n_rows), 0, 2, 1, 3)); // [tones, rows, channels]
        x = resnet(resnet(conv2d(x, "conv_in"), "mid.block_1"), "mid.block_2");
        for (int level = 2; level >= 0; level--) {
            const std::string up = "up." + std::to_string(level);
            for (int i = 0; i < 3; i++) {
                x = resnet(x, up + ".block." + std::to_string(i));
            }
            if (level > 0) { // twice the tones and the times, without the first of these
                x = conv2d(ggml_upscale(ctx0, x, 2, GGML_SCALE_MODE_NEAREST), up + ".upsample.conv");
                x = ggml_cont(ctx0, ggml_view_3d(ctx0, x, x->ne[0], x->ne[1] - 1, x->ne[2], x->nb[1], x->nb[2], x->nb[1]));
            }
        }
        x = conv2d(ggml_silu(ctx0, even(x)), "conv_out");
        GGML_ASSERT(x->ne[1] == 4 * n_rows - 3);
        // [64 tones, times, left and right] to [times, 128 tones]
        auto by_time = [&](ggml_tensor * x) { return ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, x)), x->ne[1], x->ne[0] * x->ne[2]); };
        x = ggml_clamp(ctx0, voice(by_time(x), "first.", { 5, 2, 2, 2, 2, 2 }), -1.0f, 1.0f);
        ggml_tensor * more = voice(by_time(tones(x)), "second.", { 6, 5, 2, 2, 2 });
        out = ggml_clamp(ctx0, ggml_add(ctx0, more, filtered(held(x, 7, 7), "sound.up3", 1)), -1.0f, 1.0f);
    });
    return finish(out);
}
