#include "../mtmd-gen-image.h"

#include <cmath>

// The video model of Wan: one transformer over the tokens of all frames, which reads the prompt through cross attention.
// Ported from stable-diffusion.cpp.

ggml_cgraph * mtmd_graph_wan::build_velocity(int n_tokens, int n_given, int n_passes) {
    const int64_t n_embd = model.hparams.n_embd;
    const int64_t n_head = model.hparams.n_head;
    const int64_t d_head = n_embd / n_head;
    const float   eps    = model.hparams.eps;
    const int     n_rows = n_passes * n_tokens;

    make_room(lanes_of(n_rows).size(), n_chunks);

    auto linear = [&](const std::string & name, ggml_tensor * x) {
        return ggml_add(ctx0, ggml_mul_mat(ctx0, weight(net + "." + name + ".weight"), x), weight(net + "." + name + ".bias"));
    };

    lane_rows = n_rows;
    struct run_t { int pass, from, to; ggml_tensor * x; }; // rows of one pass, counted from the first one of the lane. x: these rows as the last addition left them
    struct lane_t {
        int from, to;
        ggml_tensor * x, * time, * mod;
        std::vector<ggml_tensor *> text; // of each pass
        ggml_tensor * pos[3];
        std::vector<run_t> pieces;
        ggml_tensor * m, * h, * k, * v; // of the layer that is built
    };
    std::vector<lane_t> ls(lanes_of(n_rows).size());

    // the rows of a lane by their pass, at most `size` of them in one piece
    auto runs = [&](const lane_t & l, int size) {
        std::vector<run_t> res;
        for (int a = l.from; a < l.to;) {
            const int pass = a / n_tokens, b = std::min({ l.to, (pass + 1) * n_tokens, a + size });
            res.push_back({ pass, a - l.from, b - l.from, nullptr });
            a = b;
        }
        return res;
    };
    auto rows = [&](ggml_tensor * x, int64_t from, int64_t to) {
        return to - from == x->ne[1] ? x : ggml_view_2d(ctx0, x, x->ne[0], to - from, x->nb[1], from * x->nb[1]);
    };

    // the first row belongs to the clip, the second to a given first frame
    const int n_times = n_given > 0 ? 2 : 1;
    ggml_tensor * inp_x      = input(GGML_TYPE_F32, "inp_latent", weight(net + ".patch_embedding.weight")->ne[0], n_rows);
    ggml_tensor * inp_text   = input(GGML_TYPE_F32, "inp_text", model.hparams.projection_dim, n_passes * n_text);
    ggml_tensor * inp_time   = input(GGML_TYPE_F32, "inp_time", n_times);
    ggml_tensor * inp_pos[3];
    for (int i = 0; i < 3; i++) {
        inp_pos[i] = input(GGML_TYPE_I32, ("inp_pos_" + std::to_string(i)).c_str(), n_rows);
    }
    for (size_t j = 0; j < ls.size(); j++) {
        on_lane(j, [&](int from, int to) {
            lane_t & l = ls[j];
            l.from   = from;
            l.to     = to;
            l.pieces = runs(l, std::max(1, (to - from + n_chunks - 1) / n_chunks));
            l.x      = linear("patch_embedding", rows(inp_x, from, to));
            for (auto & c : l.pieces) {
                c.x = rows(l.x, c.from, c.to);
            }
            const int first = from / n_tokens, last = (to - 1) / n_tokens;
            ggml_tensor * text = linear("text_embedding.0", rows(inp_text, first * n_text, (last + 1) * n_text));
            text = linear("text_embedding.2", ggml_gelu(ctx0, text));
            l.text.assign(n_passes, nullptr);
            for (int p = first; p <= last; p++) {
                l.text[p] = rows(text, (p - first) * n_text, (p - first + 1) * n_text);
            }
            l.time = ggml_timestep_embedding(ctx0, inp_time, (int) weight(net + ".time_embedding.0.weight")->ne[0], 10000);
            l.time = linear("time_embedding.2", ggml_silu(ctx0, linear("time_embedding.0", l.time)));
            l.mod  = ggml_reshape_3d(ctx0, linear("time_projection.1", ggml_silu(ctx0, l.time)), n_embd, 6, n_times);
            for (int i = 0; i < 3; i++) {
                l.pos[i] = to - from == n_rows ? inp_pos[i] : ggml_view_1d(ctx0, inp_pos[i], to - from, from * sizeof(int32_t));
            }
        });
    }

    // x: the rows c of the lane. m: [n_embd, parts, n_times]; x = x * (1 + part i_scale) + part i_shift, an index of -1 leaves its half out
    auto modulate = [&](const lane_t & l, const run_t & c, ggml_tensor * x, ggml_tensor * m, int i_scale, int i_shift) {
        auto run = [&](int64_t from, int64_t to, int row) {
            auto part = [&](int i) {
                return ggml_view_1d(ctx0, m, n_embd, row * m->nb[2] + i * m->nb[1]);
            };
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
        ggml_tensor * clip = given < n ? run(given, n, 0) : nullptr;
        ggml_tensor * first = given > 0 ? run(0, given, 1) : nullptr;
        return first && clip ? ggml_concat(ctx0, first, clip, 1) : first ? first : clip;
    };

    const int rope_dims[3] = { (int) (d_head - 4 * (d_head / 6)), (int) (2 * (d_head / 6)), (int) (2 * (d_head / 6)) }; // of the time, the row and the column

    auto norm_heads = [&](ggml_tensor * t) {
        if (!split) {
            return ggml_rms_norm(ctx0, t, eps);
        }
        ggml_tensor * row  = ggml_reshape_3d(ctx0, t, n_embd, 1, t->ne[1]);
        ggml_tensor * size = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, row, row), 1, t->ne[1]);
        return ggml_div(ctx0, t, ggml_sqrt(ctx0, ggml_scale_bias(ctx0, size, 1.0f / n_embd, eps)));
    };

    // each of them of the rows of x: [head size, heads, tokens]. c: those rows of the lane, set when the heads know their positions
    auto heads = [&](ggml_tensor * t) {
        return ggml_reshape_3d(ctx0, t, d_head, n_head, t->ne[1]);
    };
    auto normed = [&](const lane_t & l, const std::string & name, const char * proj, const char * norm, ggml_tensor * x, const run_t * c) {
        x = heads(ggml_mul(ctx0, norm_heads(linear(name + proj, x)), weight(net + "." + name + norm)));
        if (!c) {
            return x;
        }
        ggml_tensor * pos[3];
        for (int i = 0; i < 3; i++) {
            pos[i] = c->to - c->from == l.to - l.from ? l.pos[i] : ggml_view_1d(ctx0, l.pos[i], c->to - c->from, c->from * sizeof(int32_t));
        }
        return rope(x, pos, rope_dims);
    };
    auto make_q = [&](const lane_t & l, const std::string & name, ggml_tensor * x, const run_t * c) {
        return ggml_permute(ctx0, normed(l, name, ".q", ".norm_q.weight", x, c), 0, 2, 1, 3);
    };
    auto make_k = [&](const lane_t & l, const std::string & name, ggml_tensor * x, const run_t * c) {
        return ggml_cast(ctx0, normed(l, name, ".k", ".norm_k.weight", x, c), GGML_TYPE_F16);
    };
    auto make_v = [&](const std::string & name, ggml_tensor * x) {
        return ggml_cast(ctx0, heads(linear(name + ".v", x)), GGML_TYPE_F16);
    };
    auto attend = [&](const std::string & name, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v) {
        ggml_tensor * out = ggml_flash_attn_ext(ctx0, q, k, v, nullptr, 1.0f / std::sqrt((float) d_head), 0.0f, 0.0f);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        return linear(name + ".o", ggml_reshape_2d(ctx0, out, n_embd, q->ne[1]));
    };
    // the keys or values of all rows of a pass, from each lane that has some
    auto of_pass = [&](int p, ggml_tensor * lane_t::* which) {
        ggml_tensor * res = nullptr;
        for (const auto & o : ls) {
            const int a = std::max(o.from, p * n_tokens), b = std::min(o.to, (p + 1) * n_tokens);
            if (a < b) {
                ggml_tensor * t = o.*which;
                t   = b - a == t->ne[2] ? t : ggml_view_3d(ctx0, t, d_head, n_head, b - a, t->nb[1], t->nb[2], (a - o.from) * t->nb[2]);
                res = res ? ggml_concat(ctx0, res, t, 2) : t;
            }
        }
        return ggml_permute(ctx0, res, 0, 2, 1, 3);
    };

    // Each piece adds its result to its own rows of x where they lie: beside x, k and v only one piece of anything exists. What reads the rows of the other pieces, k and v,
    // is computed before the first piece writes
    auto add = [&](run_t & c, ggml_tensor * more) {
        c.x = ggml_add_inplace(ctx0, c.x, more);
        ggml_build_forward_expand(gf, c.x);
    };

    const int last = layers_of(model.hparams.n_layer) - 1;
    for (int il = 0; il <= last; il++) {
        if (mid && mid->take && il > 0 && il < last) {
            continue;
        }
        const std::string name = "blocks." + std::to_string(il);
        const std::string attn = name + ".self_attn", cross = name + ".cross_attn";
        auto before_attn = [&](const lane_t & l, const run_t & c) {
            return modulate(l, c, ggml_norm(ctx0, c.x, eps), l.m, 1, 0);
        };
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) { // all cards compute this part before one reads what the others made
                lane_t & l = ls[j];
                l.m = ggml_add(ctx0, l.mod, weight(net + "." + name + ".modulation")); // shift, scale and gate of the attention, then of the MLP
                l.k = l.v = nullptr;
                for (const auto & c : l.pieces) {
                    l.h = before_attn(l, c);
                    ggml_tensor * k = make_k(l, attn, l.h, &c), * v = make_v(attn, l.h);
                    l.k = l.k ? ggml_concat(ctx0, l.k, k, 2) : k;
                    l.v = l.v ? ggml_concat(ctx0, l.v, v, 2) : v;
                    ggml_build_forward_expand(gf, l.k);
                    ggml_build_forward_expand(gf, l.v);
                }
            });
        }
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) {
                lane_t & l = ls[j];
                ggml_tensor * k = nullptr, * v = nullptr;
                for (size_t i = 0; i < l.pieces.size(); i++) {
                    auto & c = l.pieces[i];
                    if (i == 0 || c.pass != l.pieces[i - 1].pass) {
                        k = of_pass(c.pass, &lane_t::k);
                        v = of_pass(c.pass, &lane_t::v);
                    }
                    ggml_tensor * q = make_q(l, attn, l.pieces.size() == 1 ? l.h : before_attn(l, c), &c);
                    add(c, modulate(l, c, attend(attn, q, k, v), l.m, 2, -1));
                }
                std::vector<ggml_tensor *> k_text(n_passes, nullptr), v_text(n_passes, nullptr);
                for (int p = 0; p < n_passes; p++) {
                    if (l.text[p]) {
                        k_text[p] = ggml_permute(ctx0, make_k(l, cross, l.text[p], nullptr), 0, 2, 1, 3);
                        v_text[p] = ggml_permute(ctx0, make_v(cross, l.text[p]), 0, 2, 1, 3);
                        ggml_build_forward_expand(gf, k_text[p]);
                        ggml_build_forward_expand(gf, v_text[p]);
                    }
                }
                for (auto & c : l.pieces) {
                    ggml_tensor * h = ggml_mul(ctx0, ggml_norm(ctx0, c.x, eps), weight(net + "." + name + ".norm3.weight"));
                    h = ggml_add(ctx0, h, weight(net + "." + name + ".norm3.bias"));
                    add(c, attend(cross, make_q(l, cross, h, nullptr), k_text[c.pass], v_text[c.pass]));
                }
                for (auto & c : l.pieces) {
                    ggml_tensor * h = modulate(l, c, ggml_norm(ctx0, c.x, eps), l.m, 4, 3);
                    h = linear(name + ".ffn.2", ggml_gelu(ctx0, linear(name + ".ffn.0", h)));
                    add(c, modulate(l, c, h, l.m, 5, -1));
                }
                if (mid && (il == 0 || il == last - 1)) {
                    std::vector<ggml_tensor *> xs;
                    for (const auto & c : l.pieces) {
                        xs.push_back(c.x);
                    }
                    if (il > 0) {
                        middle_ends(j, xs);
                    } else {
                        xs = middle_begins(j, xs);
                    }
                    for (size_t i = 0; i < xs.size(); i++) {
                        l.pieces[i].x = xs[i];
                    }
                }
            });
        }
    }

    for (size_t j = 0; j < ls.size(); j++) {
        on_lane(j, [&](int, int) {
            lane_t & l = ls[j];
            // both rows of the head take the same time row
            ggml_tensor * m = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, l.time, n_embd, 1, n_times), n_embd, 2, n_times, 1);
            m = ggml_add(ctx0, m, weight(net + ".head.modulation"));
            ggml_tensor * out = nullptr;
            for (const auto & c : l.pieces) {
                ggml_tensor * h = linear("head.head", modulate(l, c, ggml_norm(ctx0, c.x, eps), m, 1, 0));
                out = out ? ggml_concat(ctx0, out, h, 1) : h;
            }
            l.x = out;
            ggml_build_forward_expand(gf, l.x);
        });
    }
    ggml_tensor * out = ls[0].x;
    on_lane(0, [&](int, int) {
        for (size_t j = 1; j < ls.size(); j++) {
            out = ggml_concat(ctx0, out, ls[j].x, 1);
        }
    });
    return finish(out);
}
