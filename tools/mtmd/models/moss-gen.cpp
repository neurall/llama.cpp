#include "models.h"

// MOSS-TTS with the delay pattern, and the decoder of MOSS-Audio-Tokenizer v1: four stages of causal layers, each at twice the rate of the one before
// see OpenMOSS: modeling_moss_tts.py and modeling_moss_audio_tokenizer.py

// the reference runs in F32
ggml_tensor * mtmd_graph_moss_gen::build_mm(ggml_tensor * w, ggml_tensor * x) const {
    ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
    ggml_prec_set_src(y, GGML_PREC_F32, 1);
    return y;
}

int mtmd_graph_moss_gen::rows_of(int stage) const {
    int n = n_rows;
    for (int s = 0; s < stage; s++) { n *= patch[s]; }
    return n;
}

ggml_cgraph * mtmd_graph_moss_gen::build() {
    const auto & r = model.reverb;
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

    if (gen_process == MTMD_SUBCTX_GEN_PROCESS_LATENT_IN) {
        // a row is the embedding of its text token and those of its codes, the ids have the offsets of the codebooks
        ggml_tensor * table = ggml_reshape_2d(ctx0, r.code_embd, r.code_embd->ne[0], n_codebooks * n_codes);
        ggml_tensor * x = ggml_get_rows(ctx0, table, input("inp_codes", GGML_TYPE_I32, (int64_t) n_codebooks * n_rows));
        x = ggml_reshape_3d(ctx0, x, x->ne[0], n_codebooks, n_rows);
        x = ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 0, 2, 3)));
        x = ggml_reshape_2d(ctx0, x, x->ne[1], n_rows);
        return output("out_feats", ggml_add(ctx0, x, ggml_get_rows(ctx0, model.moss_slots, input("inp_slots", GGML_TYPE_I32, n_rows))));
    }
    if (gen_process == MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT) {
        ggml_tensor * x = input("inp_feats", GGML_TYPE_F32, r.code_head->ne[0], n_rows);
        return output("out_feats", build_mm(ggml_reshape_2d(ctx0, r.code_head, r.code_head->ne[0], n_codebooks * n_codes), x));
    }
    GGML_ASSERT(gen_process == MTMD_SUBCTX_GEN_PROCESS_GEN_WAV);

    // the projections of all codebooks are one matrix: their entries one after the other are its input
    ggml_tensor * x = ggml_get_rows(ctx0, model.moss_books, input("inp_codes", GGML_TYPE_I32, (int64_t) n_codebooks * n_rows));
    x = ggml_reshape_2d(ctx0, x, model.moss_books->ne[0] * n_codebooks, n_rows);
    x = ggml_add(ctx0, build_mm(r.rvq_w, x), r.rvq_b);
    cb(x, "rvq_out", -1);

    for (int s = 0; s < n_stages; s++) {
        const auto & stage = model.moss_stages[s];
        const int64_t n_pos = rows_of(s), n_dim = stage.in_w->ne[1], n_head = n_dim / head_dim;
        ggml_tensor * pos  = input(("inp_pos_" + std::to_string(s)).c_str(), GGML_TYPE_I32, n_pos);
        ggml_tensor * mask = build_inp_attn_mask(n_pos, n_pos, s);
        pos = ggml_reshape_1d(ctx0, pos, n_pos);
        x = build_mm(stage.in_w, x);
        for (size_t il = 0; il < stage.layers.size(); il++) {
            const auto & layer = stage.layers[il];
            ggml_tensor * cur = build_norm(x, layer.ln_1_w, layer.ln_1_b, NORM_TYPE_NORMAL, norm_eps, (int) il);
            ggml_tensor * qkv = build_mm(layer.qkv_w, cur);
            auto part = [&](int i) {
                return ggml_cont(ctx0, ggml_view_3d(ctx0, qkv, head_dim, n_head, n_pos, ggml_row_size(qkv->type, head_dim), qkv->nb[1], ggml_row_size(qkv->type, n_dim) * i));
            };
            auto turn = [&](ggml_tensor * t) {
                return ggml_rope_ext(ctx0, t, pos, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            };
            cur = build_attn(layer.o_w, nullptr, turn(part(0)), turn(part(1)), part(2), mask, 1.0f / sqrtf((float) head_dim), (int) il);
            x   = ggml_add(ctx0, x, ggml_mul(ctx0, cur, layer.ls_1_w));
            cur = build_norm(x, layer.ln_2_w, layer.ln_2_b, NORM_TYPE_NORMAL, norm_eps, (int) il);
            cur = build_mm(layer.ff_down_w, ggml_gelu(ctx0, build_mm(layer.ff_up_w, cur)));
            x   = ggml_add(ctx0, x, ggml_mul(ctx0, cur, layer.ls_2_w));
        }
        if (stage.out_w) { x = build_mm(stage.out_w, x); }
        if (s + 1 < n_stages) { // the channels of a row become patch rows
            x = ggml_reshape_3d(ctx0, x, patch[s], x->ne[0] / patch[s], n_pos);
            x = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 0, 2, 3));
            x = ggml_reshape_2d(ctx0, x, x->ne[0], n_pos * patch[s]);
        }
        cb(x, "stage_out", s);
    }
    return output("out_audio", ggml_reshape_1d(ctx0, x, ggml_nelements(x))); // the last rows are the samples
}
