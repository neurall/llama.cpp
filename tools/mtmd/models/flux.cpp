#include "../mtmd-gen-image.h"

#include <numeric>
#include <array>
#include <cmath>

// FLUX.2 klein: a transformer over the prompt and the picture. In its first layers both have their own matrices and share the attention, in the later ones they share all.
// The VAE behind it is the picture autoencoder of FLUX.2. Ported from stable-diffusion.cpp.

//
// rows of text and picture, shared with Krea 2
//

void mtmd_graph_rows::rows_begin(int n_text, int n_image, int n_passes) {
    if (n_texts.empty()) {
        n_texts.assign(n_passes, n_text);
    }
    GGML_ASSERT((int) n_texts.size() == n_passes);
    this->n_image = n_image;
    n_tokens  = *std::max_element(n_texts.begin(), n_texts.end()) + n_image;
    lane_rows = first_of(n_passes);
    make_room(lanes_of(lane_rows).size(), n_chunks);
    ls.assign(lanes_of(lane_rows).size(), {});
}

int mtmd_graph_rows::text_before(int pass) const { return std::accumulate(n_texts.begin(), n_texts.begin() + pass, 0); }

ggml_tensor * mtmd_graph_rows::rows(ggml_tensor * x, int64_t from, int64_t to) const {
    return to - from == x->ne[1] ? x : ggml_view_2d(ctx0, x, x->ne[0], to - from, x->nb[1], from * x->nb[1]);
}

std::vector<mtmd_graph_rows::piece_t> mtmd_graph_rows::cut(const lane_t & l, int size, bool apart) const {
    std::vector<piece_t> res;
    for (int a = l.from; a < l.to;) {
        int pass = 0;
        while (a >= first_of(pass + 1)) { pass++; }
        const bool image = a >= first_of(pass) + n_texts[pass];
        const int  picture = first_of(pass) + n_texts[pass];
        const bool given = image && a < picture + n_given;
        const int  b = std::min({ l.to, apart && !image ? picture : apart && given ? picture + n_given : first_of(pass + 1), a + size });
        piece_t c = {};
        c.pass = pass; c.from = a - l.from; c.to = b - l.from; c.image = image; c.given = apart && given;
        res.push_back(c);
        a = b;
    }
    return res;
}

void mtmd_graph_rows::in_new_pieces(lane_t & l, bool apart) const {
    ggml_tensor * x = nullptr;
    for (const auto & c : l.pieces) {
        x = x ? ggml_concat(ctx0, x, c.x, 1) : c.x;
    }
    l.pieces = cut(l, std::max(1, (l.to - l.from + n_chunks - 1) / n_chunks), apart);
    for (auto & c : l.pieces) {
        c.x = rows(x, c.from, c.to);
    }
}

void mtmd_graph_rows::lane_begins(lane_t & l, int from, int to, ggml_tensor * const inp_pos[3]) const {
    l.from = from;
    l.to   = to;
    for (int i = 0; i < 3; i++) {
        l.pos[i] = !inp_pos[i] || to - from == lane_rows ? inp_pos[i] : ggml_view_1d(ctx0, inp_pos[i], to - from, from * sizeof(int32_t));
    }
    l.which  = !inp_which || to - from == lane_rows ? inp_which : ggml_view_1d(ctx0, inp_which, to - from, from * sizeof(int32_t));
    l.pieces = cut(l, n_tokens, true);
}

int mtmd_graph_rows::row_of(const lane_t & l, const piece_t & c) const {
    return l.from + c.from - (c.image ? text_before(c.pass + 1) : c.pass * n_image);
}

ggml_tensor * mtmd_graph_rows::turned(const lane_t & l, const piece_t & c, ggml_tensor * x, const int dims[3], float base, float scale) const {
    ggml_tensor * pos[3];
    for (int i = 0; i < 3; i++) {
        pos[i] = !l.pos[i] || c.to - c.from == l.to - l.from ? l.pos[i] : ggml_view_1d(ctx0, l.pos[i], c.to - c.from, c.from * sizeof(int32_t));
    }
    const int front = (int) x->ne[0] - dims[0] - dims[1] - dims[2]; // the values that the picture's index turns: it is 0 for all rows when none is given
    if (l.which) {
        ggml_tensor * which[3] = { c.to - c.from == l.to - l.from ? l.which : ggml_view_1d(ctx0, l.which, c.to - c.from, c.from * sizeof(int32_t)), nullptr, nullptr };
        const int of_which[3] = { front, 0, 0 };
        x = rope(x, which, of_which, base, 0, scale);
    }
    return rope(x, pos, dims, base, front, scale);
}

float mtmd_half_sum_scale(int n_rows) {
    int divisor = 1;
    while (divisor * 8 < n_rows) { divisor *= 2; }
    return 1.0f / divisor;
}

void mtmd_graph_rows::keep(lane_t & l, piece_t & c, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v) const {
    c.q = q ? ggml_permute(ctx0, q, 0, 2, 1, 3) : nullptr;
    k   = ggml_cast(ctx0, k, GGML_TYPE_F16);
    if (const float s = value_scale(); s != 1.0f) { v = ggml_mul(ctx0, v, ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1), s)); }
    v   = ggml_cast(ctx0, v, GGML_TYPE_F16);
    l.k = l.k ? ggml_concat(ctx0, l.k, k, 2) : k;
    l.v = l.v ? ggml_concat(ctx0, l.v, v, 2) : v;
    for (ggml_tensor * t : { c.q, l.k, l.v }) {
        if (t) {
            ggml_build_forward_expand(gf, t);
        }
    }
}

ggml_tensor * mtmd_graph_rows::of_lanes(int first, int end, ggml_tensor * lane_t::* which) const {
    ggml_tensor * res = nullptr;
    for (const auto & o : ls) {
        const int a = std::max(o.from, first), b = std::min(o.to, end);
        if (a < b) {
            ggml_tensor * t = o.*which;
            t   = b - a == t->ne[2] ? t : ggml_view_3d(ctx0, t, t->ne[0], t->ne[1], b - a, t->nb[1], t->nb[2], (a - o.from) * t->nb[2]);
            res = res ? ggml_concat(ctx0, res, t, 2) : t;
        }
    }
    return res;
}

void mtmd_graph_rows::attend(lane_t & l, const std::function<void(piece_t & c, ggml_tensor * out)> & then, bool apart) const {
    // the keys or values of all rows that a piece sees, from each lane that has some
    auto seen_by = [&](const piece_t & c, ggml_tensor * lane_t::* which) {
        const int picture = first_of(c.pass) + n_texts[c.pass];
        const int first = !apart || !c.image ? first_of(c.pass) : c.given ? picture : picture + n_given, end = !apart ? first_of(c.pass + 1) : !c.image ? picture : c.given ? picture + n_given : first_of(c.pass + 1);
        return ggml_permute(ctx0, of_lanes(first, end, which), 0, 2, 1, 3);
    };
    ggml_tensor * k = nullptr, * v = nullptr;
    const piece_t * same = nullptr; // a piece that sees them
    for (auto & c : l.pieces) {
        if (!c.q) {
            continue;
        }
        if (!same || c.pass != same->pass || (apart && (c.image != same->image || c.given != same->given))) {
            k = seen_by(c, &lane_t::k);
            v = seen_by(c, &lane_t::v);
            same = &c;
        }
        ggml_tensor * out = ggml_flash_attn_ext(ctx0, c.q, k, v, nullptr, 1.0f / std::sqrt((float) c.q->ne[0]), 0.0f, 0.0f);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        out = ggml_reshape_2d(ctx0, out, out->ne[0] * out->ne[1], c.to - c.from);
        then(c, value_scale() == 1.0f ? out : ggml_scale(ctx0, out, 1.0f / value_scale()));
    }
}

// each piece adds its result to its own rows where they lie: whatever reads the rows of the other pieces, q, k and v, is computed before
void mtmd_graph_rows::add(piece_t & c, ggml_tensor * more) const {
    c.x = ggml_add_inplace(ctx0, c.x, more);
    ggml_build_forward_expand(gf, c.x);
}

void mtmd_graph_rows::middle(size_t i_lane, int il, int last, ggml_tensor ** more) {
    if (!mid || (il != 0 && il != last - 1)) {
        return;
    }
    lane_t & l = ls[i_lane];
    std::vector<ggml_tensor *> xs;
    for (const auto & c : l.pieces) {
        xs.push_back(c.x);
    }
    if (more) {
        xs.push_back(*more);
    }
    if (il > 0) {
        middle_ends(i_lane, xs);
    } else {
        xs = middle_begins(i_lane, xs);
    }
    for (size_t i = 0; i < l.pieces.size(); i++) {
        l.pieces[i].x = xs[i];
    }
    if (more) {
        *more = xs.back();
    }
}

ggml_cgraph * mtmd_graph_rows::finish_lanes(const std::function<ggml_tensor * (size_t i_lane, ggml_tensor * x)> & head, ggml_tensor * front) {
    std::vector<ggml_tensor *> outs;
    for (size_t j = 0; j < ls.size(); j++) {
        on_lane(j, [&](int, int) {
            ggml_tensor * out = nullptr;
            for (const auto & c : ls[j].pieces) {
                if (c.image) {
                    ggml_tensor * h = head(j, c.x);
                    out = out ? ggml_concat(ctx0, out, h, 1) : h;
                }
            }
            if (out) {
                ggml_build_forward_expand(gf, out);
                outs.push_back(out);
            }
        });
    }
    ggml_tensor * out = outs[0];
    on_lane(0, [&](int, int) {
        for (size_t i = 1; i < outs.size(); i++) {
            out = ggml_concat(ctx0, out, outs[i], 1);
        }
        out = front ? ggml_concat(ctx0, front, out, 1) : out;
    });
    return finish(out);
}

ggml_cgraph * mtmd_graph_flux::build_velocity(int n_text, int n_image, int n_passes) {
    const int64_t n_embd = model.hparams.n_embd;
    const int64_t n_head = model.hparams.n_head;
    const int64_t d_head = n_embd / n_head;
    const float   eps    = model.hparams.eps;

    rows_begin(n_text, n_image, n_passes);

    auto linear = [&](const std::string & name, ggml_tensor * x) {
        return product(weight("dit." + name + ".weight"), x);
    };
    using vectors = std::array<ggml_tensor *, 6>; // shift, scale + 1 and gate of the attention, then of the MLP
    struct mods_t {
        ggml_tensor * time;
        vectors text, image, both;
    };
    std::vector<mods_t> ms(ls.size());

    ggml_tensor * inp_x    = input(GGML_TYPE_F32, "inp_latent", weight("dit.img_in.weight")->ne[0], n_passes * n_image);
    ggml_tensor * inp_text = input(GGML_TYPE_F32, "inp_text", model.hparams.projection_dim, text_before(n_passes));
    ggml_tensor * inp_time = input(GGML_TYPE_F32, "inp_time", 2); // the second one is of models that see their prompt as free of noise
    ggml_tensor * inp_pos[3];
    for (int i = 0; i < 3; i++) {
        inp_pos[i] = input(GGML_TYPE_I32, ("inp_pos_" + std::to_string(i)).c_str(), lane_rows);
    }
    inp_which = given ? input(GGML_TYPE_I32, "inp_pos_3", lane_rows) : nullptr;

    auto part = [&](ggml_tensor * m, int i, bool plus_one) {
        ggml_tensor * t = ggml_view_1d(ctx0, m, n_embd, i * n_embd * sizeof(float));
        return plus_one ? ggml_scale_bias(ctx0, t, 1.0f, 1.0f) : t;
    };
    auto modulate = [&](ggml_tensor * x, ggml_tensor * shift, ggml_tensor * scale) {
        return ggml_add(ctx0, ggml_mul(ctx0, ggml_norm(ctx0, x, eps), scale), shift);
    };
    for (size_t j = 0; j < ls.size(); j++) {
        on_lane(j, [&](int from, int to) {
            lane_t & l = ls[j];
            mods_t & m = ms[j];
            m.time = ggml_timestep_embedding(ctx0, ggml_view_1d(ctx0, inp_time, 1, 0), (int) weight("dit.time_in.in_layer.weight")->ne[0], 10000);
            m.time = ggml_silu(ctx0, linear("time_in.out_layer", ggml_silu(ctx0, linear("time_in.in_layer", m.time))));
            auto vectors_of = [&](const char * name, int n) {
                ggml_tensor * y = linear(name, m.time);
                vectors res = {};
                for (int i = 0; i < n; i++) {
                    res[i] = part(y, i, i % 3 == 1);
                }
                return res;
            };
            m.text  = vectors_of("double_stream_modulation_txt.lin", 6);
            m.image = vectors_of("double_stream_modulation_img.lin", 6);
            m.both  = vectors_of("single_stream_modulation.lin", 3);
            lane_begins(l, from, to, inp_pos);
            for (auto & c : l.pieces) {
                c.x = linear(c.image ? "img_in" : "txt_in", rows(c.image ? inp_x : inp_text, row_of(l, c), row_of(l, c) + c.to - c.from));
            }
            in_new_pieces(l, true);
        });
    }

    static constexpr int rope_dims[3] = { 32, 32, 32 }; // of the row, the column and the place in the text
    GGML_ASSERT(d_head == 4 * 32);

    // q, k and v lie behind each other in the rows of y
    auto make_qkv = [&](lane_t & l, piece_t & c, ggml_tensor * y, const std::string & norm, bool with_q) {
        auto heads = [&](int i) {
            return ggml_view_3d(ctx0, y, d_head, n_head, y->ne[1], d_head * sizeof(float), y->nb[1], i * n_embd * sizeof(float));
        };
        auto normed = [&](int i, const char * name) {
            return turned(l, c, ggml_mul(ctx0, ggml_rms_norm(ctx0, heads(i), eps), weight("dit." + norm + name)), rope_dims, 2000.0f);
        };
        ggml_tensor * q = with_q ? normed(0, "query_norm.scale") : nullptr;
        keep(l, c, q, normed(1, "key_norm.scale"), heads(2));
    };

    int n_double = 0; // layers with matrices of their own for text and picture
    while (has("dit.double_blocks." + std::to_string(n_double) + ".img_attn.qkv.weight")) {
        n_double++;
    }
    const int last = layers_of(model.hparams.n_layer) - 1;
    bool apart = true; // the pieces hold either text or picture
    for (int il = 0; il <= last; il++) {
        if (mid && mid->take && il > 0 && il < last) {
            continue;
        }
        const bool twofold = il < n_double;
        const bool alone   = twofold || il == last; // pieces of text or of picture: behind the last layer nobody reads the text, which gives its keys and values there and no more
        const std::string name = twofold ? "double_blocks." + std::to_string(il) : "single_blocks." + std::to_string(il - n_double);
        auto of = [&](const piece_t & c, const char * what) { return name + (c.image ? ".img_" : ".txt_") + what; };
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) { // all cards compute this part before one reads what the others made
                lane_t & l = ls[j];
                if (apart != alone) {
                    in_new_pieces(l, alone);
                }
                l.k = l.v = nullptr;
                for (auto & c : l.pieces) {
                    const bool is_read = il < last || c.image;
                    const vectors & m = !twofold ? ms[j].both : c.image ? ms[j].image : ms[j].text;
                    ggml_tensor * h = modulate(c.x, m[0], m[1]);
                    if (twofold) {
                        make_qkv(l, c, linear(of(c, "attn.qkv"), h), of(c, "attn.norm."), is_read);
                    } else {
                        ggml_tensor * y = linear(name + ".linear1", h); // q, k, v, then both halves of the MLP
                        make_qkv(l, c, y, name + ".norm.", is_read);
                        if (!is_read) {
                            continue;
                        }
                        c.mlp = ggml_swiglu(ctx0, ggml_view_2d(ctx0, y, y->ne[0] - 3 * n_embd, y->ne[1], y->nb[1], 3 * n_embd * sizeof(float)));
                        ggml_build_forward_expand(gf, c.mlp);
                    }
                }
            });
        }
        apart = alone;
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) {
                lane_t & l = ls[j];
                attend(l, [&](piece_t & c, ggml_tensor * out) {
                    if (twofold) {
                        add(c, ggml_mul(ctx0, linear(of(c, "attn.proj"), out), (c.image ? ms[j].image : ms[j].text)[2]));
                    } else {
                        add(c, ggml_mul(ctx0, linear(name + ".linear2", ggml_concat(ctx0, out, c.mlp, 0)), ms[j].both[2]));
                    }
                });
                for (auto & c : l.pieces) {
                    if (twofold && c.q) {
                        const vectors & m = c.image ? ms[j].image : ms[j].text;
                        add(c, ggml_mul(ctx0, linear(of(c, "mlp.2"), ggml_swiglu(ctx0, linear(of(c, "mlp.0"), modulate(c.x, m[3], m[4])))), m[5]));
                    }
                }
                middle(j, il, last);
            });
        }
    }

    ggml_tensor * shift = nullptr, * scale = nullptr;
    size_t of_lane = SIZE_MAX;
    return finish_lanes([&](size_t j, ggml_tensor * x) {
        if (of_lane != j) {
            ggml_tensor * m = linear("final_layer.adaLN_modulation.1", ms[j].time);
            shift = part(m, 0, false);
            scale = part(m, 1, true);
            of_lane = j;
        }
        return linear("final_layer.linear", modulate(x, shift, scale));
    });
}

//
// VAE, x: [width, height, channels]
//

int mtmd_graph_flux_vae::n_channels() const { return (int) weight("vae.latent_mean")->ne[0]; }

int mtmd_graph_flux_vae::n_levels(const std::string & name) const {
    int n = 0;
    while (has(name + "." + std::to_string(n) + ".block.0.norm1.weight")) {
        n++;
    }
    return n;
}

int mtmd_graph_flux_vae::side() const {
    const std::string first = "vae.decoder.conv_in.weight"; // an encoder without a decoder gives a mean and a variance
    return n_channels() == (has(first) ? weight(first)->ne[2] : weight(encoder + ".conv_out.weight")->ne[3] / 2) ? 1 : 2;
}

int mtmd_graph_flux_vae::n_downscale() const { return side() << (n_levels("vae.decoder.up") - 1); }

ggml_tensor * mtmd_graph_flux_vae::norm(ggml_tensor * x, const std::string & name) const {
    ggml_tensor * w = weight(name + ".weight"), * b = weight(name + ".bias");
    x = ggml_mul(ctx0, ggml_group_norm(ctx0, x, 32, 1e-6f), ggml_reshape_3d(ctx0, w, 1, 1, w->ne[0]));
    return ggml_add(ctx0, x, ggml_reshape_3d(ctx0, b, 1, 1, b->ne[0]));
}

ggml_tensor * mtmd_graph_flux_vae::resnet(ggml_tensor * x, const std::string & name) const {
    ggml_tensor * h = conv(ggml_silu(ctx0, norm(x, name + ".norm1")), name + ".conv1");
    h = conv(ggml_silu(ctx0, norm(h, name + ".norm2")), name + ".conv2");
    if (h->ne[2] != x->ne[2]) {
        x = conv(x, name + ".nin_shortcut", 1, 0);
    }
    return ggml_add(ctx0, h, x);
}

ggml_tensor * mtmd_graph_flux_vae::middle(ggml_tensor * x, const std::string & name) const {
    x = resnet(x, name + ".block_1");
    if (!has(name + ".attn_1.norm.weight")) { return resnet(x, name + ".block_2"); } // that of CogView4
    // one attention head over all cells
    const int64_t w = x->ne[0], h = x->ne[1], c = x->ne[2];
    const std::string attn = name + ".attn_1";
    ggml_tensor * y = norm(x, attn + ".norm");
    // No query looks at another one, so the cells ask as several heads that share these keys and values: CUDA has kernels for heads of 512 for such groups only, with a mask and
    // whole blocks of 256 keys (one head went to the CPU). The keys behind the last cell are hidden
    const int64_t n = w * h, n_pad = GGML_PAD(n, 256) - n;
    int64_t n_groups = 1;
    while (n_groups < 64 && n % (2 * n_groups) == 0) {
        n_groups *= 2;
    }
    auto cells = [&](const char * proj) { // [channels, cells]
        return ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, conv(y, attn + proj, 1, 0), n, c)));
    };
    auto keys = [&](const char * proj) {
        ggml_tensor * t = cells(proj);
        return ggml_cast(ctx0, n_pad ? ggml_pad(ctx0, t, 0, n_pad, 0, 0) : t, GGML_TYPE_F16);
    };
    auto seen = [&](int64_t n_keys, float value) {
        return ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_keys, n / n_groups), value);
    };
    ggml_tensor * q = ggml_permute(ctx0, ggml_reshape_3d(ctx0, cells(".q"), c, n_groups, n / n_groups), 0, 2, 1, 3), * k = keys(".k"), * v = keys(".v");
    ggml_tensor * mask = seen(n, 0.0f);
    if (n_pad) {
        mask = ggml_concat(ctx0, mask, seen(n_pad, -INFINITY), 0);
    }
    ggml_tensor * a = ggml_flash_attn_ext(ctx0, q, k, v, ggml_cast(ctx0, mask, GGML_TYPE_F16), 1.0f / std::sqrt((float) c), 0.0f, 0.0f);
    ggml_prec_set_acc(a, GGML_PREC_F32);
    a = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, a, c, n)));
    x = ggml_add(ctx0, conv(ggml_reshape_3d(ctx0, a, w, h, c), attn + ".proj_out", 1, 0), x);
    return resnet(x, name + ".block_2");
}

ggml_cgraph * mtmd_graph_flux_vae::build_encode(int width, int height, int n_frames, bool first, int) {
    GGML_ASSERT(n_frames == 1 && first && lanes.empty());
    const int n_down = n_levels(encoder + ".down") - 1;
    ggml_tensor * x = conv(input(GGML_TYPE_F32, "inp_pixels", width, height, 3), encoder + ".conv_in");
    for (int i = 0; i <= n_down; i++) {
        const std::string name = encoder + ".down." + std::to_string(i);
        for (int k = 0; has(name + ".block." + std::to_string(k) + ".norm1.weight"); k++) { x = resnet(x, name + ".block." + std::to_string(k)); }
        if (i < n_down) {
            x = conv(ggml_pad(ctx0, x, 1, 1, 0, 0), name + ".downsample.conv", 2, 0);
        }
    }
    x = middle(x, encoder + ".mid");
    x = conv(ggml_silu(ctx0, norm(x, encoder + ".norm_out")), encoder + ".conv_out");
    x = has(encoder + ".quant_conv.weight") ? conv(x, encoder + ".quant_conv", 1, 0) : x; // FLUX.1 has none
    // the first half of the channels is the mean of the latent, the second half its variance. The 2 x 2 cells of a token follow each other in each channel
    if (side() == 1) {
        const int64_t w = x->ne[0], h = x->ne[1], c = n_channels();
        x = ggml_view_3d(ctx0, x, w, h, c, x->nb[1], x->nb[2], 0);
        x = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 2, 0, 3)), c, w * h);
        return finish(ggml_div(ctx0, ggml_sub(ctx0, x, weight("vae.latent_mean")), weight("vae.latent_std")));
    }
    const int64_t w = x->ne[0] / 2, h = x->ne[1] / 2, c = n_channels() / 4;
    x = ggml_view_3d(ctx0, x, 2 * w, 2 * h, c, x->nb[1], x->nb[2], 0);
    x = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_4d(ctx0, x, 2, w, 2, h * c), 0, 2, 1, 3)); // [2, 2, w, h * c]
    x = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, x, 4, w * h, c), 0, 2, 1, 3));    // [4, c, w * h]
    x = ggml_reshape_2d(ctx0, x, 4 * c, w * h);
    return finish(ggml_div(ctx0, ggml_sub(ctx0, x, weight("vae.latent_mean")), weight("vae.latent_std")));
}

ggml_cgraph * mtmd_graph_flux_vae::build_decode(int width, int height, int n_frames, bool first, int) {
    GGML_ASSERT(n_frames == 1 && first && lanes.empty());
    const int s = side(), w = width / n_downscale(), h = height / n_downscale(), c = n_channels() / (s * s), n_up = n_levels("vae.decoder.up") - 1;
    ggml_tensor * x = input(GGML_TYPE_F32, "inp_latent", n_channels(), w * h);
    x = ggml_add(ctx0, ggml_mul(ctx0, x, weight("vae.latent_std")), weight("vae.latent_mean"));
    if (s == 1) {
        x = ggml_cont(ctx0, ggml_transpose(ctx0, x));
    } else {
        x = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, x, 4, c, w * h), 0, 2, 1, 3));    // [4, w * h, c]
        x = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_4d(ctx0, x, 2, 2, w, h * c), 0, 2, 1, 3)); // [2, w, 2, h * c]
    }
    x = ggml_reshape_3d(ctx0, x, s * w, s * h, c);
    x = has("vae.decoder.post_quant_conv.weight") ? conv(x, "vae.decoder.post_quant_conv", 1, 0) : x;
    x = middle(conv(x, "vae.decoder.conv_in"), "vae.decoder.mid");
    for (int i = n_up; i >= 0; i--) {
        const std::string name = "vae.decoder.up." + std::to_string(i);
        for (int k = 0; has(name + ".block." + std::to_string(k) + ".norm1.weight"); k++) {
            x = resnet(x, name + ".block." + std::to_string(k));
        }
        if (i > 0) {
            x = conv(ggml_upscale(ctx0, x, 2, GGML_SCALE_MODE_NEAREST), name + ".upsample.conv");
        }
    }
    return finish(conv(ggml_silu(ctx0, norm(x, "vae.decoder.norm_out")), "vae.decoder.conv_out"));
}

ggml_cgraph * mtmd_graph_flux3::build_velocity(int n_text, int n_image, int n_passes) {
    const int64_t n_embd = model.hparams.n_embd;
    const int64_t n_head = model.hparams.n_head;
    const int64_t d_head = n_embd / n_head;
    const float   eps    = model.hparams.eps;
    static constexpr int rope_dims[3] = { 32, 32, 32 }; // of the row, the column and the place in the text
    GGML_ASSERT(d_head == 4 * 32);

    rows_begin(n_text, n_image, n_passes);

    auto linear = [&](const std::string & name, ggml_tensor * x) { return product(weight("dit." + name + ".weight"), x); };
    using vectors = std::array<ggml_tensor *, 3>; // shift, scale + 1 and gate
    struct mods_t {
        ggml_tensor * time;
        vectors early[3], both[3]; // of the text, of the picture, of the given ones
    };
    std::vector<mods_t> ms(ls.size());

    ggml_tensor * inp_x    = input(GGML_TYPE_F32, "inp_latent", weight("dit.emb_in.image.weight")->ne[0], n_passes * n_image);
    ggml_tensor * inp_text = input(GGML_TYPE_F32, "inp_text", model.hparams.projection_dim, text_before(n_passes));
    ggml_tensor * inp_time = input(GGML_TYPE_F32, "inp_time", 3);
    ggml_tensor * inp_pos[3];
    for (int i = 0; i < 3; i++) {
        inp_pos[i] = input(GGML_TYPE_I32, ("inp_pos_" + std::to_string(i)).c_str(), lane_rows);
    }

    auto part = [&](ggml_tensor * m, int i) {
        ggml_tensor * t = ggml_view_1d(ctx0, m, n_embd, i * n_embd * sizeof(float));
        return i == 1 ? ggml_scale_bias(ctx0, t, 1.0f, 1.0f) : t;
    };
    auto modulate = [&](ggml_tensor * x, ggml_tensor * shift, ggml_tensor * scale) {
        return ggml_add(ctx0, ggml_mul(ctx0, ggml_norm(ctx0, x, eps), scale), shift);
    };
    for (size_t j = 0; j < ls.size(); j++) {
        on_lane(j, [&](int from, int to) {
            lane_t & l = ls[j];
            mods_t & m = ms[j];
            auto embedded = [&](const std::string & name, int i) {
                ggml_tensor * t = ggml_timestep_embedding(ctx0, ggml_view_1d(ctx0, inp_time, 1, i * sizeof(float)), (int) weight("dit." + name + ".in_layer.weight")->ne[0], 10000);
                return linear(name + ".out_layer", ggml_silu(ctx0, linear(name + ".in_layer", t)));
            };
            ggml_tensor * end = embedded("ref_time_in", 2);
            for (int image : { 0, 2, 1 }) {
                if (image == 2 && n_given == 0) { continue; }
                m.time = ggml_silu(ctx0, ggml_add(ctx0, embedded("time_in", image == 1 ? 0 : 1), end)); // that of the picture stays
                for (const bool early : { true, false }) {
                    ggml_tensor * y = linear(std::string(early ? "early_stream_modulations." : "single_stream_modulations.") + (image == 2 ? "image_cond" : image ? "image" : "txt") + ".lin", m.time);
                    (early ? m.early : m.both)[image] = { part(y, 0), part(y, 1), part(y, 2) };
                }
            }
            lane_begins(l, from, to, inp_pos);
            for (auto & c : l.pieces) {
                c.x = linear(c.given ? "emb_in.image_cond" : c.image ? "emb_in.image" : "txt_in", rows(c.image ? inp_x : inp_text, row_of(l, c), row_of(l, c) + c.to - c.from));
            }
            in_new_pieces(l, true);
        });
    }

    int n_early = 0;
    while (has("dit.txt_mode_blocks." + std::to_string(n_early) + ".attn_out.weight")) {
        n_early++;
    }
    const int last = layers_of(model.hparams.n_layer) - 1;
    for (int il = 0; il <= last; il++) {
        if (mid && mid->take && il > 0 && il < last) {
            continue;
        }
        const bool early = il < n_early;
        auto name = [&](const piece_t & c) { return early ? (c.given ? "content_mode_blocks.image_cond." : c.image ? "content_mode_blocks.image." : "txt_mode_blocks.") + std::to_string(il) : "single_blocks." + std::to_string(il - n_early); };
        auto mods = [&](size_t j, const piece_t & c) -> const vectors & { return (early ? ms[j].early : ms[j].both)[c.given ? 2 : c.image]; };
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) { // all cards compute this part before one reads what the others made
                lane_t & l = ls[j];
                l.k = l.v = nullptr;
                for (auto & c : l.pieces) {
                    const bool is_read = il < last || (c.image && !c.given); // behind the last layer nobody reads the text and the given pictures
                    const std::string of = name(c);
                    ggml_tensor * h = modulate(c.x, mods(j, c)[0], mods(j, c)[1]);
                    ggml_tensor * qkv = has("dit." + of + ".qkv.weight") ? linear(of + ".qkv", h) : nullptr; // in one matrix or in three
                    auto heads = [&](int i, const char * which) {
                        return qkv ? ggml_view_3d(ctx0, qkv, d_head, n_head, qkv->ne[1], d_head * sizeof(float), qkv->nb[1], i * n_embd * sizeof(float)) :
                                     ggml_reshape_3d(ctx0, linear(of + which, h), d_head, n_head, h->ne[1]);
                    };
                    auto normed = [&](int i, const char * which, const char * norm) {
                        return turned(l, c, ggml_mul(ctx0, ggml_rms_norm(ctx0, heads(i, which), eps), weight("dit." + of + norm)), rope_dims, 10000.0f, 0.5f);
                    };
                    ggml_tensor * q = is_read ? normed(0, ".q_proj", ".norm.query_norm.scale") : nullptr;
                    keep(l, c, q, normed(1, ".k_proj", ".norm.key_norm.scale"), heads(2, ".v_proj"));
                    if (is_read) {
                        c.mlp = linear(of + ".mlp_out", ggml_swiglu(ctx0, linear(of + ".mlp_in", h)));
                        ggml_build_forward_expand(gf, c.mlp);
                    }
                }
            });
        }
        for (size_t j = 0; j < ls.size(); j++) {
            on_lane(j, [&](int, int) {
                attend(ls[j], [&](piece_t & c, ggml_tensor * out) {
                    add(c, ggml_mul(ctx0, ggml_add(ctx0, linear(name(c) + ".attn_out", out), c.mlp), mods(j, c)[2]));
                }, early);
                middle(j, il, last);
            });
        }
    }

    ggml_tensor * shift = nullptr, * scale = nullptr;
    size_t of_lane = SIZE_MAX;
    return finish_lanes([&](size_t j, ggml_tensor * x) {
        if (of_lane != j) {
            ggml_tensor * m = linear("final_layer.image.adaLN_modulation.1", ms[j].time);
            shift = part(m, 0);
            scale = part(m, 1);
            of_lane = j;
        }
        return linear("final_layer.image.linear", modulate(x, shift, scale));
    });
}
