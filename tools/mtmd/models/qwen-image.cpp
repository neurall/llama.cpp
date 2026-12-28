#include "../mtmd-gen-image.h"

#include <cmath>

// Qwen-Image-2.1: one transformer over the prompt, the input pictures and the picture to make. Ported from stable-diffusion.cpp.

ggml_cgraph * mtmd_graph_qwen_image::build_velocity(const std::vector<mtmd_gen_image_pass> & passes) {
    const int64_t n_embd = model.hparams.n_embd;
    const int64_t n_head = model.hparams.n_head;
    const int64_t d_head = n_embd / n_head;
    const float   eps    = model.hparams.eps;
    const bool    reuse  = passes[0].prefix && passes[0].prefix->filled;

    struct range_t {
        int base;  // its first row among the rows of all passes
        int first; // first token it runs
        int n_run;
        int n_pre; // tokens it runs before the picture to make
        std::vector<mtmd_gen_image_segment> segments; // the runs of tokens it runs
        std::vector<ggml_tensor *> masks;
    };
    std::vector<range_t> ranges;
    int n_run = 0, n_text = 0;
    for (const auto & p : passes) {
        GGML_ASSERT((p.prefix && p.prefix->filled) == reuse);
        const int first = reuse ? p.layout->n_prefix : 0;
        ranges.push_back({ n_run, first, p.layout->n_tokens() - first, p.layout->n_prefix - first, {}, {} });
        n_run  += ranges.back().n_run;
        n_text += p.n_text;
    }
    make_room(lanes_of(n_run).size(), n_chunks);

    auto linear = [&](const std::string & name, ggml_tensor * x) {
        return ggml_mul_mat(ctx0, weight("dit." + name + ".weight"), x);
    };
    auto rows = [&](ggml_tensor * x, int64_t first, int64_t last) {
        return ggml_view_2d(ctx0, x, x->ne[0], last - first, x->nb[1], first * x->nb[1]);
    };

    lane_rows = n_run;
    struct lane_t {
        int from, to;
        ggml_tensor * x, * time;
        ggml_tensor * mod_target[4], * mod_prefix[4]; // scale before attention, gate after it, scale before the MLP, gate after it
        ggml_tensor * pos[3];
        ggml_tensor * q, * k, * v; // of the layer that is built
    };
    std::vector<lane_t> ls(lanes_of(n_run).size());
    GGML_ASSERT(ls.size() == 1 || !passes[0].prefix); // shortcut: cards that share the rows keep none of them, the text is short; keep them when long texts come

    // the first row belongs to the picture to make, the second to everything before it
    ggml_tensor * inp_time = input(GGML_TYPE_F32, "inp_time", 2);
    ggml_tensor * inp_text = reuse ? nullptr : input(GGML_TYPE_F32, "inp_text", model.hparams.projection_dim, n_text);
    int n_latent = 0;
    for (size_t p = 0; p < passes.size(); p++) {
        for (const auto & s : passes[p].layout->segments) {
            if (s.start >= ranges[p].first) {
                ranges[p].segments.push_back(s);
                ranges[p].masks.push_back(s.image >= 0 ? nullptr : input(GGML_TYPE_F16, ("inp_mask_" + std::to_string(ranges[p].base + s.start)).c_str(), s.end, s.end - s.start));
                n_latent += s.image >= 0 ? s.end - s.start : 0;
            }
        }
    }
    ggml_tensor * inp_latent = input(GGML_TYPE_F32, "inp_latent", weight("dit.img_in.weight")->ne[0], n_latent);
    static constexpr int rope_dims[3] = { 16, 56, 56 }; // of the time, the row and the column
    GGML_ASSERT(d_head == rope_dims[0] + rope_dims[1] + rope_dims[2]);
    ggml_tensor * inp_pos[3];
    for (int i = 0; i < 3; i++) {
        inp_pos[i] = input(GGML_TYPE_I32, ("inp_pos_" + std::to_string(i)).c_str(), n_run);
    }

    for (size_t j = 0; j < ls.size(); j++) {
        on_lane(j, [&](int from, int to) {
            lane_t & l = ls[j];
            const bool all = to - from == n_run;
            l.from = from;
            l.to   = to;
            ggml_tensor * time = ggml_timestep_embedding(ctx0, inp_time, 256, 10000);
            time = ggml_silu(ctx0, linear("time_text_embed.timestep_embedder.linear_1", time));
            time = ggml_silu(ctx0, linear("time_text_embed.timestep_embedder.linear_2", time));
            l.time = time;
            ggml_tensor * mod = linear("modulation.1", time);
            for (int i = 0; i < 4; i++) {
                auto part = [&](int row) {
                    ggml_tensor * m = ggml_view_1d(ctx0, mod, n_embd, row * mod->nb[1] + i * n_embd * sizeof(float));
                    m = i % 2 ? ggml_tanh(ctx0, ggml_cont(ctx0, m)) : ggml_scale_bias(ctx0, m, 1.0f, 1.0f);
                    ggml_build_forward_expand(gf, m);
                    return m;
                };
                l.mod_target[i] = part(0);
                l.mod_prefix[i] = part(1);
            }

            for (int i = 0; i < 3; i++) {
                l.pos[i] = all ? inp_pos[i] : ggml_view_1d(ctx0, inp_pos[i], to - from, from * sizeof(int32_t));
            }

            ggml_tensor * text = nullptr;
            if (!reuse) {
                // the weight of the text norm is stored around zero
                text = ggml_rms_norm(ctx0, inp_text, eps);
                text = ggml_mul(ctx0, text, ggml_scale_bias(ctx0, ggml_cast(ctx0, weight("dit.txt_in.text_norm.weight"), GGML_TYPE_F32), 1.0f, 1.0f));
                text = linear("txt_in.out_layer", ggml_gelu(ctx0, linear("txt_in.in_layer", text)));
            }
            ggml_tensor * image = linear("img_in", inp_latent);

            // shortcut: each card embeds all rows and takes its own, that is one small matrix
            ggml_tensor * x = nullptr;
            int i_latent = 0, i_text = 0;
            for (size_t p = 0; p < passes.size(); p++) {
                for (const auto & s : ranges[p].segments) {
                    const int n = s.end - s.start;
                    ggml_tensor * part;
                    if (s.image >= 0) {
                        part = rows(image, i_latent, i_latent + n);
                        i_latent += n;
                    } else {
                        part = rows(text, i_text + s.text_start, i_text + s.text_start + n);
                    }
                    x = x ? ggml_concat(ctx0, x, part, 1) : part;
                }
                i_text += passes[p].n_text;
            }
            l.x = all ? x : rows(x, from, to);
        });
    }

    // f(first and last row in x, of the picture to make?) for the runs of rows of a card, the results behind each other
    auto runs = [&](const lane_t & l, const std::function<ggml_tensor * (int, int, bool)> & f) {
        ggml_tensor * res = nullptr;
        for (const auto & r : ranges) {
            for (bool target : { false, true }) {
                const int a = std::max(l.from, target ? r.base + r.n_pre : r.base), b = std::min(l.to, target ? r.base + r.n_run : r.base + r.n_pre);
                ggml_tensor * part = a < b ? f(a - l.from, b - l.from, target) : nullptr;
                res = res && part ? ggml_concat(ctx0, res, part, 1) : part ? part : res;
            }
        }
        return res;
    };
    auto modulate = [&](const lane_t & l, ggml_tensor * x, int i) {
        return runs(l, [&](int a, int b, bool target) { return ggml_mul(ctx0, rows(x, a, b), target ? l.mod_target[i] : l.mod_prefix[i]); });
    };

    const int last = layers_of(model.hparams.n_layer) - 1;
    for (int il = 0; il <= last; il++) {
        if (mid && mid->take && il > 0 && il < last) {
            continue;
        }
        const std::string name = "transformer_blocks." + std::to_string(il);
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int from, int to) {
                lane_t & l = ls[j];
                ggml_tensor * h = modulate(l, ggml_norm(ctx0, l.x, eps), 0);
                auto heads = [&](const char * proj) {
                    return ggml_reshape_3d(ctx0, linear(name + proj, h), d_head, n_head, to - from);
                };
                auto normed = [&](const char * proj, const char * norm) {
                    return rope(ggml_mul(ctx0, ggml_rms_norm(ctx0, heads(proj), eps), weight("dit." + name + norm)), l.pos, rope_dims);
                };
                l.q = ggml_permute(ctx0, normed(".attn.to_q", ".attn.norm_q.weight"), 0, 2, 1, 3);
                l.k = ggml_cast(ctx0, normed(".attn.to_k", ".attn.norm_k.weight"), GGML_TYPE_F16); // [head size, heads, tokens]
                l.v = ggml_cast(ctx0, heads(".attn.to_v"), GGML_TYPE_F16);
                if (ls.size() > 1) { // all cards compute this part before one reads what the others made
                    for (ggml_tensor * t : { l.q, l.k, l.v }) {
                        ggml_build_forward_expand(gf, t);
                    }
                }
            });
        }
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int from, int to) {
                lane_t & l = ls[j];
                ggml_tensor * h = nullptr;
                for (size_t p = 0; p < passes.size(); p++) {
                    const auto & r      = ranges[p];
                    const auto * prefix = passes[p].prefix;
                    if (std::min(to, r.base + r.n_run) <= std::max(from, r.base)) {
                        continue; // another card has it
                    }
                    auto tokens = [&](ggml_tensor * t, int from, int to) { // of [head size, heads, tokens]
                        return from == 0 && to == t->ne[2] ? t : ggml_view_3d(ctx0, t, d_head, n_head, to - from, t->nb[1], t->nb[2], from * t->nb[2]);
                    };
                    ggml_tensor * k_p = nullptr, * v_p = nullptr; // of all rows of the pass, from each card that has some
                    for (const auto & o : ls) {
                        const int a = std::max(o.from, r.base), b = std::min(o.to, r.base + r.n_run);
                        if (a < b) {
                            ggml_tensor * k_o = tokens(o.k, a - o.from, b - o.from), * v_o = tokens(o.v, a - o.from, b - o.from);
                            k_p = k_p ? ggml_concat(ctx0, k_p, k_o, 2) : k_o;
                            v_p = v_p ? ggml_concat(ctx0, v_p, v_o, 2) : v_o;
                        }
                    }
                    if (reuse) {
                        k_p = ggml_concat(ctx0, prefix->k[il], k_p, 2);
                        v_p = ggml_concat(ctx0, prefix->v[il], v_p, 2);
                    } else if (prefix) {
                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, tokens(k_p, 0, r.n_pre), prefix->k[il]));
                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, tokens(v_p, 0, r.n_pre), prefix->v[il]));
                    }
                    k_p = ggml_permute(ctx0, k_p, 0, 2, 1, 3);
                    v_p = ggml_permute(ctx0, v_p, 0, 2, 1, 3);
                    auto range = [&](ggml_tensor * t, int from, int to) {
                        return ggml_view_3d(ctx0, t, d_head, to - from, n_head, t->nb[1], t->nb[2], from * t->nb[1]);
                    };
                    for (size_t i = 0; i < r.segments.size(); i++) {
                        const auto & s  = r.segments[i];
                        const int    s0 = r.base + s.start - r.first;
                        const int    a  = std::max(from, s0), b = std::min(to, s0 + s.end - s.start);
                        if (a >= b) {
                            continue;
                        }
                        // a text is short and has a mask with a row for each of its tokens
                        GGML_ASSERT(s.image >= 0 || b - a == s.end - s.start);
                        ggml_tensor * q = l.q;
                        auto attend = [&](int64_t x0, int64_t x1) {
                            ggml_tensor * out = ggml_flash_attn_ext(ctx0, range(q, a - from + x0, a - from + x1), range(k_p, 0, s.end), range(v_p, 0, s.end),
                                    r.masks[i], 1.0f / std::sqrt((float) d_head), 0.0f, 0.0f);
                            ggml_prec_set_acc(out, GGML_PREC_F32);
                            return ggml_reshape_2d(ctx0, out, n_embd, x1 - x0);
                        };
                        ggml_tensor * out = s.image >= 0 ? in_chunks(b - a, attend) : attend(0, b - a);
                        h = h ? ggml_concat(ctx0, h, out, 1) : out;
                    }
                }
                h = linear(name + ".attn.to_out.0", h);
                ggml_prec_set_acc(h, GGML_PREC_F32);
                ggml_tensor * x = ggml_add(ctx0, l.x, modulate(l, h, 1));
                h = modulate(l, ggml_norm(ctx0, x, eps), 2);
                h = in_chunks(to - from, [&](int64_t a, int64_t b) {
                    return linear(name + ".img_mlp.out", ggml_swiglu(ctx0, linear(name + ".img_mlp.gate_up", b - a == to - from ? h : rows(h, a, b))));
                });
                l.x = ggml_add(ctx0, x, modulate(l, h, 3));
                if (ls.size() > 1) {
                    ggml_build_forward_expand(gf, l.x);
                }
                if (mid && il == 0) {
                    l.x = middle_begins(j, { l.x })[0];
                } else if (mid && il == last - 1) {
                    middle_ends(j, { l.x });
                }
            });
        }
    }

    ggml_tensor * out = nullptr;
    for (size_t j = 0; j < ls.size(); j++) {
        on_lane(j, [&](int, int) {
            lane_t & l = ls[j];
            ggml_tensor * x = runs(l, [&](int a, int b, bool target) { return target ? rows(l.x, a, b) : nullptr; }); // the noisy picture of each pass
            if (x) {
                x = ggml_norm(ctx0, x, eps);
                x = ggml_mul(ctx0, x, ggml_scale_bias(ctx0, linear("norm_out.linear", rows(l.time, 0, 1)), 1.0f, 1.0f));
                x = linear("proj_out", x);
                if (ls.size() > 1) {
                    ggml_build_forward_expand(gf, x);
                }
            }
            l.x = x;
        });
    }
    on_lane(0, [&](int, int) {
        for (const auto & l : ls) {
            out = out && l.x ? ggml_concat(ctx0, out, l.x, 1) : l.x ? l.x : out;
        }
    });
    return finish(out);
}
