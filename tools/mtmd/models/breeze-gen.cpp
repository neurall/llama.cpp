#include "models.h"

#include <cmath>

// one layer of either network: q [d_head, n_head, T, B], K and V grow along the rows when kv is given
ggml_tensor * mtmd_graph_breeze_gen::layer_rows(ggml_tensor * x, const mtmd_layer & l, int64_t n_head, int64_t n_head_kv, const rope_of & rope,
                                                ggml_tensor * pos, ggml_tensor * mask, ggml_tensor ** k_past, ggml_tensor ** v_past, int il) {
    const int64_t T = x->ne[1], B = x->ne[2], d_head = l.q_w->ne[1] / n_head;
    auto norm = [&](ggml_tensor * t, ggml_tensor * w) { return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, rope.eps), w); };
    auto turn = [&](ggml_tensor * t) {
        return ggml_rope_ext(ctx0, t, pos, rope.factors, (int) d_head, GGML_ROPE_TYPE_NEOX, 0, rope.theta, rope.scale, 0.0f, 1.0f, 0.0f, 0.0f);
    };

    ggml_tensor * h = norm(x, l.ln_1_w);
    ggml_tensor * q = ggml_reshape_4d(ctx0, ggml_mul_mat(ctx0, l.q_w, h), d_head, n_head,    T, B);
    ggml_tensor * k = ggml_reshape_4d(ctx0, ggml_mul_mat(ctx0, l.k_w, h), d_head, n_head_kv, T, B);
    ggml_tensor * v = ggml_reshape_4d(ctx0, ggml_mul_mat(ctx0, l.v_w, h), d_head, n_head_kv, T, B);
    if (l.q_norm) {
        q = norm(q, l.q_norm);
        k = norm(k, l.k_norm);
    }
    q = turn(q);
    k = turn(k);
    if (k_past) {
        *k_past = k = *k_past ? ggml_concat(ctx0, *k_past, k, 2) : k;
        *v_past = v = *v_past ? ggml_concat(ctx0, *v_past, v, 2) : v;
    }
    h = build_attn(l.o_w, nullptr, q, k, v, mask, 1.0f / sqrtf((float) d_head), il); // [n_embd, T * B]
    h = ggml_reshape_3d(ctx0, h, h->ne[0], T, B);
    if (l.attn_post_norm_w) { h = norm(h, l.attn_post_norm_w); }
    x = ggml_add(ctx0, x, h);

    h = norm(x, l.ln_2_w);
    ggml_tensor * gate = ggml_mul_mat(ctx0, l.ff_gate_w, h);
    gate = rope.gelu ? ggml_gelu(ctx0, gate) : ggml_silu(ctx0, gate);
    h = ggml_mul_mat(ctx0, l.ff_down_w, ggml_mul(ctx0, gate, ggml_mul_mat(ctx0, l.ff_up_w, h)));
    if (l.ff_post_norm_w) { h = norm(h, l.ff_post_norm_w); }
    return ggml_add(ctx0, x, h);
}

ggml_tensor * mtmd_graph_breeze_gen::positions(int64_t from, int64_t to) {
    return ggml_cast(ctx0, ggml_arange(ctx0, (float) from, (float) to, 1.0f), GGML_TYPE_I32);
}

// the tokens of one piece of text -> its rows for the backbone; every row sees both sides, in most layers 256 rows of each
ggml_cgraph * mtmd_graph_breeze_gen::build_text() {
    const auto & m = model.breeze;
    ggml_tensor * tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rows);
    ggml_set_name(tokens, "inp_codes");
    ggml_set_input(tokens);

    ggml_tensor * mask = nullptr; // a short text lies in everyone's sight
    if (n_rows > text_window) {
        mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_rows, n_rows);
        ggml_set_name(mask, "inp_mask");
        ggml_set_input(mask);
        if (flash_attn_type == MTMD_FLASH_ATTN_TYPE_ENABLED) { mask = ggml_cast(ctx0, mask, GGML_TYPE_F16); }
    }
    const int64_t d = m.text_embd_w->ne[0];
    ggml_tensor * x   = ggml_scale(ctx0, ggml_get_rows(ctx0, m.text_embd_w, tokens), sqrtf((float) d));
    ggml_tensor * pos = positions(0, n_rows);
    x = ggml_reshape_3d(ctx0, x, d, n_rows, 1);
    for (size_t il = 0; il < m.text.size(); il++) {
        const auto &  l    = m.text[il];
        const bool    full = (il + 1) % text_full_every == 0;
        const int64_t dh   = l.q_norm->ne[0];
        rope_of rope;
        rope.eps   = 1e-6f;
        rope.gelu  = true;
        rope.theta = full ? 1e6f : 1e4f;
        rope.scale = full ? 1.0f / 8.0f : 1.0f;
        x = layer_rows(x, l, l.q_w->ne[1] / dh, l.k_w->ne[1] / dh, rope, pos, full ? nullptr : mask, nullptr, nullptr, (int) il);
    }
    x = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, 1e-6f), m.text_norm_w);
    x = ggml_mul_mat(ctx0, m.text_proj_w, x);
    ggml_set_name(x, "out_feats");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    return gf;
}

// one frame: the backbone's state (with and without the instruction) -> 16 codes -> the backbone's next row
ggml_cgraph * mtmd_graph_breeze_gen::build_frame() {
    const auto & m = model.breeze;
    const int64_t B     = n_rows;
    const int64_t n_cb  = model.gen_code_head_w->ne[2] + 1;
    const int64_t n_voc = model.gen_code_head_w->ne[1]; // the last ones are reserved and never spoken

    auto input = [&](const char * name, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        ggml_set_input(t);
        return t;
    };
    ggml_tensor * state   = input("inp_feats", n_mmproj_embd, B);
    ggml_tensor * penalty = input("inp_penalty", n_codes + 1, 1); // 1, or what a code spoken before is weakened by
    ggml_tensor * rnd     = input("inp_rand", n_cb, 1);
    ggml_tensor * factors = input("inp_freqs", model.layers[0].q_w->ne[1] / hparams.n_head / 2, 1);

    mtmd_graph_qwen3tts_gen::code_gen cg(*this, top_k, 1.0f);
    auto guided = [&](ggml_tensor * l) { // without the instruction + scale * (with - without)
        if (B == 1) { return l; }
        ggml_tensor * with    = ggml_view_1d(ctx0, l, l->ne[0], 0);
        ggml_tensor * without = ggml_view_1d(ctx0, l, l->ne[0], l->nb[1]);
        return ggml_add(ctx0, without, ggml_scale(ctx0, ggml_sub(ctx0, with, without), cfg_scale));
    };
    auto sample = [&](ggml_tensor * l, int64_t g) {
        ggml_tensor * code = temp > 0.0f ? cg.do_sampling(ggml_scale(ctx0, l, 1.0f / temp), ggml_view_1d(ctx0, rnd, 1, g * rnd->nb[0]))
                                         : ggml_argmax(ctx0, ggml_reshape_2d(ctx0, l, l->ne[0], 1));
        return ggml_reshape_1d(ctx0, code, 1);
    };
    auto row_of = [&](ggml_tensor * code, int64_t g) { // each codebook has its own part of the table
        return ggml_get_rows(ctx0, ggml_view_2d(ctx0, model.gen_code_embd_w, n_mmproj_embd, n_voc, model.gen_code_embd_w->nb[1], g * n_voc * model.gen_code_embd_w->nb[1]), code);
    };
    auto projected = [&](ggml_tensor * x) { // -> [n_embd, 1, B]
        ggml_tensor * y = ggml_mul_mat(ctx0, model.gen_code_proj_in_w, x);
        y = ggml_reshape_3d(ctx0, y, n_embd, 1, y->ne[1]);
        return y->ne[2] == B ? y : ggml_repeat_4d(ctx0, y, n_embd, 1, B, 1);
    };

    // the first code by the backbone itself: the codes, then the end, which stands behind the reserved ones
    ggml_tensor * head   = m.out_head_w;
    ggml_tensor * logits = guided(ggml_mul_mat(ctx0, head, state));
    logits = ggml_reshape_1d(ctx0, logits, head->ne[1]);
    logits = ggml_concat(ctx0, ggml_view_1d(ctx0, logits, n_codes, 0), ggml_view_1d(ctx0, logits, 1, (head->ne[1] - 1) * logits->nb[0]), 0);
    penalty = ggml_reshape_1d(ctx0, penalty, n_codes + 1);
    logits = ggml_sub(ctx0, ggml_div(ctx0, ggml_relu(ctx0, logits), penalty), ggml_mul(ctx0, ggml_relu(ctx0, ggml_neg(ctx0, logits)), penalty));

    ggml_tensor * code      = sample(logits, 0);
    ggml_tensor * out_codes = code;
    ggml_tensor * row       = row_of(code, 0);
    ggml_tensor * sum       = row;

    rope_of rope;
    rope.eps     = hparams.eps;
    rope.theta   = 500000.0f;
    rope.factors = ggml_reshape_1d(ctx0, factors, factors->ne[0]);

    const size_t n_layer = model.layers.size();
    std::vector<ggml_tensor *> k(n_layer, nullptr), v(n_layer, nullptr);
    ggml_tensor * x = ggml_concat(ctx0, projected(state), projected(row), 1);
    for (int64_t g = 1; g < n_cb; g++) {
        const int64_t T   = x->ne[1];
        ggml_tensor * pos = positions(g + 1 - T, g + 1);
        ggml_tensor * mask = nullptr;
        if (T > 1) {
            mask = ggml_log(ctx0, ggml_tri(ctx0, ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, T, T), 1.0f), GGML_TRI_TYPE_LOWER_DIAG)); // 0 = seen, -inf = not yet
            if (flash_attn_type == MTMD_FLASH_ATTN_TYPE_ENABLED) { mask = ggml_cast(ctx0, mask, GGML_TYPE_F16); }
        }
        for (size_t il = 0; il < n_layer; il++) {
            x = layer_rows(x, model.layers[il], hparams.n_head, hparams.n_head_kv, rope, pos, mask, &k[il], &v[il], (int) il);
        }
        x = ggml_cont(ctx0, ggml_view_2d(ctx0, x, n_embd, B, x->nb[2], (T - 1) * x->nb[1]));
        x = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.eps), model.gen_code_norm_w);
        ggml_tensor * w = ggml_view_2d(ctx0, model.gen_code_head_w, n_embd, n_codes, model.gen_code_head_w->nb[1], (g - 1) * model.gen_code_head_w->nb[2]);
        code      = sample(guided(ggml_mul_mat(ctx0, w, x)), g);
        out_codes = ggml_concat(ctx0, out_codes, code, 0);
        row       = row_of(code, g);
        sum       = ggml_add(ctx0, sum, row);
        x         = projected(row);
    }
    ggml_set_name(out_codes, "out_codes");
    ggml_set_output(out_codes);
    ggml_build_forward_expand(gf, out_codes);

    cb(sum, "gen_audio_out", -1); // the last node: read back as the next row
    ggml_build_forward_expand(gf, sum);
    return gf;
}

ggml_cgraph * mtmd_graph_breeze_gen::build_sound() {
    const int64_t n_cb = model.gen_code_head_w->ne[2] + 1;
    ggml_tensor * codes = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, hparams.wav_tfm_swa, n_cb);
    ggml_set_name(codes, "inp_codes");
    ggml_set_input(codes);

    mtmd_graph_qwen3tts_gen::code2wav c2w(*this);
    for (const auto & slot : list_c2w_state_slots(hparams, model)) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, slot.ne0, slot.ne1);
        ggml_set_name(t, ("state_in_" + slot.name).c_str());
        ggml_set_input(t);
        c2w.state_in[slot.name] = t;
    }
    ggml_tensor * sound = c2w.decode(codes);
    ggml_set_name(sound, "out_audio");
    ggml_set_output(sound);
    for (auto & slot : c2w.state_out) {
        ggml_set_name(slot.second, ("state_out_" + slot.first).c_str());
        ggml_set_output(slot.second);
        ggml_build_forward_expand(gf, slot.second);
    }
    ggml_build_forward_expand(gf, sound);
    return gf;
}

ggml_cgraph * mtmd_graph_breeze_gen::build() {
    switch (gen_process) {
        case MTMD_SUBCTX_GEN_PROCESS_LATENT_IN: return build_text();
        case MTMD_SUBCTX_GEN_PROCESS_GEN_CODE:  return build_frame();
        case MTMD_SUBCTX_GEN_PROCESS_GEN_WAV:   return build_sound();
        default: GGML_ABORT("unknown gen_process");
    }
}

// how far each pair of the depth decoder's rotation is slowed down (the "llama3" rule: 32 times, positions learned up to 16)
std::vector<float> mtmd_graph_breeze_gen::rope_factors(int64_t n) {
    const double base = 500000.0, factor = 32.0, slow = 16.0 / 0.001953125, fast = 16.0 / 0.0078125;
    std::vector<float> res(n);
    for (int64_t i = 0; i < n; i++) {
        const double wave = 2.0 * M_PI * std::pow(base, (double) i / (double) n);
        const double part = (16.0 / wave - 0.001953125) / (0.0078125 - 0.001953125);
        res[i] = (float) (wave < fast ? 1.0 : wave > slow ? factor : 1.0 / ((1.0 - part) / factor + part));
    }
    return res;
}
