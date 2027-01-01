#include "models.h"

// Voxtral TTS: a flow of three layers that makes the 36 values of a frame from a state of the backbone, and the decoder of its codec
// see voxtral_tts.cpp of CrispASR and voxtral-tts.c of mudler

// the reference runs in F32
ggml_tensor * mtmd_graph_voxtral_gen::build_mm(ggml_tensor * w, ggml_tensor * x) const {
    ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
    ggml_prec_set_src(y, GGML_PREC_F32, 1);
    return y;
}

// x: [n_embd, token, sequence], each token sees all of its sequence, without positions
ggml_tensor * mtmd_graph_voxtral_gen::flow(ggml_tensor * x) const {
    const int64_t n_tok = x->ne[1], n_seq = x->ne[2];
    for (size_t il = 0; il < model.voxtral.flow.size(); il++) {
        const auto & layer = model.voxtral.flow[il];
        ggml_tensor * cur = build_norm(x, layer.ln_1_w, nullptr, NORM_TYPE_RMS, flow_eps, (int) il);
        ggml_tensor * q = ggml_reshape_4d(ctx0, build_mm(layer.q_w, cur), head_dim, layer.q_w->ne[1] / head_dim, n_tok, n_seq);
        ggml_tensor * k = ggml_reshape_4d(ctx0, build_mm(layer.k_w, cur), head_dim, layer.k_w->ne[1] / head_dim, n_tok, n_seq);
        ggml_tensor * v = ggml_reshape_4d(ctx0, build_mm(layer.v_w, cur), head_dim, layer.v_w->ne[1] / head_dim, n_tok, n_seq);
        cur = build_attn(layer.o_w, nullptr, q, k, v, nullptr, 1.0f / sqrtf((float) head_dim), (int) il);
        x   = ggml_add(ctx0, x, ggml_reshape_3d(ctx0, cur, cur->ne[0], n_tok, n_seq));
        cur = build_norm(x, layer.ln_2_w, nullptr, NORM_TYPE_RMS, flow_eps, (int) il);
        x   = ggml_add(ctx0, x, build_ffn(cur, layer.ff_up_w, nullptr, layer.ff_gate_w, nullptr, layer.ff_down_w, nullptr, FFN_SILU, (int) il));
    }
    return x;
}

// x: [position, channel]
ggml_tensor * mtmd_graph_voxtral_gen::conv(ggml_tensor * w, ggml_tensor * x) const {
    return ggml_conv_1d(ctx0, w, ggml_pad_reflect_1d(ctx0, x, (int) w->ne[0] - 1, 0), 1, 0, 1);
}

ggml_cgraph * mtmd_graph_voxtral_gen::build() {
    const auto & m = model.voxtral;
    auto input = [&](const char * name, ggml_type type, int64_t n0, int64_t n1 = 1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx0, type, n0, n1);
        ggml_set_name(t, name);
        ggml_set_input(t);
        return t;
    };
    auto output = [&](const char * name, ggml_tensor * t) {
        ggml_set_name(t, name);
        ggml_set_output(t);
        ggml_build_forward_expand(gf, t);
        return gf;
    };

    if (gen_process == MTMD_SUBCTX_GEN_PROCESS_LATENT_IN) { // a row is the sum of the embeddings of its codes
        ggml_tensor * x = ggml_get_rows(ctx0, m.code_embd, input("inp_codes", GGML_TYPE_I32, n_codes));
        x = ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, x)));
        return output("out_feats", ggml_reshape_2d(ctx0, x, x->ne[1], 1));
    }
    if (gen_process == MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT) { // the state and the noise -> logits of the first code, values of the others
        const int64_t n_embd = m.state_w->ne[0];
        ggml_tensor * in    = input("inp_feats", GGML_TYPE_F32, n_embd + n_values);
        ggml_tensor * state = ggml_view_2d(ctx0, in, n_embd, 1, in->nb[1], 0);
        ggml_tensor * x     = ggml_view_2d(ctx0, in, n_values, 1, in->nb[1], n_embd * sizeof(float));
        ggml_tensor * times = build_mm(m.time_w, input("inp_times", GGML_TYPE_F32, n_embd, n_steps));
        ggml_tensor * with  = build_mm(m.state_w, state), * without = ggml_scale(ctx0, with, 0.0f);
        for (int s = 0; s < n_steps; s++) {
            ggml_tensor * both = ggml_concat(ctx0, build_mm(m.in_w, x), ggml_view_2d(ctx0, times, n_embd, 1, times->nb[1], s * times->nb[1]), 1);
            ggml_tensor * cur  = flow(ggml_concat(ctx0, ggml_concat(ctx0, both, with, 1), ggml_concat(ctx0, both, without, 1), 2));
            cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, n_embd, 2, cur->nb[2], 0)); // the first token of both
            cur = build_mm(m.out_w, build_norm(cur, m.norm_w, nullptr, NORM_TYPE_RMS, flow_eps, -1));
            ggml_tensor * yes = ggml_view_2d(ctx0, cur, n_values, 1, cur->nb[1], 0), * no = ggml_view_2d(ctx0, cur, n_values, 1, cur->nb[1], cur->nb[1]);
            ggml_tensor * v = ggml_add(ctx0, ggml_scale(ctx0, yes, guidance), ggml_scale(ctx0, no, 1.0f - guidance));
            x = ggml_add(ctx0, x, ggml_scale(ctx0, v, 1.0f / n_steps));
        }
        return output("out_feats", ggml_concat(ctx0, build_mm(m.first_w, state), x, 0));
    }
    GGML_ASSERT(gen_process == MTMD_SUBCTX_GEN_PROCESS_GEN_WAV);

    ggml_tensor * x = ggml_get_rows(ctx0, m.book, input("inp_codes", GGML_TYPE_I32, n_rows));
    x = ggml_concat(ctx0, x, input("inp_values", GGML_TYPE_F32, n_values, n_rows), 0);
    x = ggml_cont(ctx0, ggml_transpose(ctx0, conv(m.convs[0], ggml_cont(ctx0, ggml_transpose(ctx0, x)))));
    cb(x, "conv_out", -1);
    for (int s = 0; s < n_stages; s++) {
        if (s > 0) { // twice the rate, what reaches past the end is cut
            ggml_tensor * up = ggml_conv_transpose_1d(ctx0, m.convs[s], ggml_cont(ctx0, ggml_transpose(ctx0, x)), 2, 0, 1);
            x = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_view_2d(ctx0, up, 2 * x->ne[1], up->ne[1], up->nb[1], 0)));
        }
        const int64_t n_pos = x->ne[1], n_dim = x->ne[0], n_head = n_dim / head_dim;
        ggml_tensor * mask = input(("inp_far_" + std::to_string(s)).c_str(), GGML_TYPE_F32, n_pos, n_pos); // how far back a position is, -inf when it is not seen
        for (size_t il = 0; il < m.stages[s].size(); il++) {
            const auto & layer = m.stages[s][il];
            ggml_tensor * cur = build_norm(x, layer.ln_1_w, nullptr, NORM_TYPE_RMS, codec_eps, (int) il);
            ggml_tensor * q = build_norm(build_mm(layer.q_w, cur), layer.q_norm, nullptr, NORM_TYPE_RMS, qk_eps, (int) il);
            ggml_tensor * k = build_norm(build_mm(layer.k_w, cur), layer.k_norm, nullptr, NORM_TYPE_RMS, qk_eps, (int) il);
            ggml_tensor * v = build_mm(layer.v_w, cur);
            q = ggml_permute(ctx0, ggml_reshape_3d(ctx0, q, head_dim, n_head, n_pos), 0, 2, 1, 3);
            k = ggml_permute(ctx0, ggml_reshape_3d(ctx0, k, head_dim, n_head, n_pos), 0, 2, 1, 3);
            v = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, v, head_dim, n_head, n_pos), 1, 2, 0, 3));
            // head h loses 2^-(h + 1) for each position back: the slopes of ggml for a bias of n_head
            ggml_tensor * p = ggml_soft_max_ext(ctx0, build_mm(k, q), mask, 1.0f / sqrtf((float) head_dim), (float) n_head);
            cur = ggml_cont_2d(ctx0, ggml_permute(ctx0, build_mm(v, p), 0, 2, 1, 3), n_dim, n_pos);
            x   = ggml_add(ctx0, x, ggml_mul(ctx0, build_mm(layer.o_w, cur), layer.ls_1_w));
            cur = build_norm(x, layer.ln_2_w, nullptr, NORM_TYPE_RMS, codec_eps, (int) il);
            cur = build_ffn(cur, layer.ff_up_w, nullptr, layer.ff_gate_w, nullptr, layer.ff_down_w, nullptr, FFN_SILU, (int) il);
            x   = ggml_add(ctx0, x, ggml_mul(ctx0, cur, layer.ls_2_w));
        }
        cb(x, "stage_out", s);
    }
    x = conv(m.convs[n_stages], ggml_cont(ctx0, ggml_transpose(ctx0, x)));
    x = ggml_cont(ctx0, ggml_transpose(ctx0, x)); // the 240 channels of a position are its samples
    return output("out_audio", ggml_reshape_1d(ctx0, x, ggml_nelements(x)));
}
