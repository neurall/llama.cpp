// --moe hc-q8 decision (src/llama-hcq8-fork.h): pure.
//   clang++ -std=c++17 -I src tests/test-hcq8-fork.cpp -o test-hcq8-fork && ./test-hcq8-fork
#include "llama-hcq8-fork.h"
#include "llama-draftw-fork.h"
#include "llama-multimax-fork.h"
#include "llama-draftv-fork.h"
#include "ggml-cpu.h"
#include <cmath>
#undef NDEBUG
#include <cassert>
#include <cstdio>
int main() {
    assert(llama_hcq8_wanted_fork(true, "blk.7.hc_attn_up.weight", true, 320, false));
    assert(llama_hcq8_wanted_fork(true, "blk.47.hc_ffn_down.weight", true, 10240, false));
    assert(llama_hcq8_wanted_fork(true, "output_hc_up.weight", true, 320, false));
    assert(!llama_hcq8_wanted_fork(false, "blk.7.hc_attn_up.weight", true, 320, false));   // switch off
    assert(!llama_hcq8_wanted_fork(true, "blk.7.hc_attn_up.weight", false, 320, false));   // not BF16
    assert(!llama_hcq8_wanted_fork(true, "blk.7.hc_attn_up.weight", true, 320, true));     // host buffer
    assert(!llama_hcq8_wanted_fork(true, "blk.7.hc_attn_up.weight", true, 330, false));    // not whole blocks
    assert(!llama_hcq8_wanted_fork(true, "blk.7.hc_attn_inject.weight", true, 10240, false));
    assert(!llama_hcq8_wanted_fork(true, "blk.7.hc_attn_norm.weight", true, 2560, false));
    assert(!llama_hcq8_wanted_fork(true, "blk.7.xhc_attn_up.weight", true, 320, false));   // a longer name ending the same
    assert(!llama_hcq8_wanted_fork(true, "blk.7.ffn_gate_inp.weight", true, 2560, false));
    // --moe dense-q8 (2026-11-29): ERNIE 5.5's dense BF16 matrices; the hc rule alone took none of them
    assert(!llama_hcq8_wanted_fork(true, "blk.3.attn_q_b.weight", true, 1024, false));
    assert(llama_denseq8_wanted_fork(true, "blk.3.attn_q_b.weight", true, 1024, false));
    assert(llama_denseq8_wanted_fork(true, "blk.3.attn_output_a.weight", true, 4096, false));
    assert(llama_denseq8_wanted_fork(true, "blk.5.ffn_down_shexp.weight", true, 2048, false));
    assert(llama_denseq8_wanted_fork(true, "blk.0.ffn_up.weight", true, 4096, false));
    assert(llama_denseq8_wanted_fork(true, "output.weight", true, 4096, false));
    assert(!llama_denseq8_wanted_fork(true, "blk.3.ffn_gate_inp.weight", true, 4096, false));       // the router
    assert(!llama_denseq8_wanted_fork(true, "blk.3.ffn_up_exps.weight", true, 4096, false));        // experts
    assert(!llama_denseq8_wanted_fork(true, "blk.3.indexer.attn_q_b.weight", true, 1024, false));   // the indexer
    assert(!llama_denseq8_wanted_fork(true, "token_embd.weight", true, 4096, false));
    assert(!llama_denseq8_wanted_fork(true, "blk.3.attn_k_b.weight", true, 192, false));
    assert(!llama_denseq8_wanted_fork(true, "blk.3.attn_q_b.weight", true, 1024, true));            // host buffer
    assert(!llama_denseq8_wanted_fork(false, "blk.3.attn_q_b.weight", true, 1024, false));          // switch off
    assert(!llama_denseq8_wanted_fork(true, "blk.3.attn_q_b.weight", false, 1024, false));          // not BF16
    // --moe dense-type (2026-11-29): Q6_K by default (ERNIE: PPL 1.5987 vs BF16 1.6024, Q8_0 1.6078); the rule before gave Q8_0 always
    assert(llama_dense_type_fork(nullptr, 1024) == GGML_TYPE_Q6_K);
    assert(llama_dense_type_fork("q8_0", 1024) == GGML_TYPE_Q8_0);
    assert(llama_dense_type_fork("Q4_K", 4096) == GGML_TYPE_Q4_K);
    assert(llama_dense_type_fork("iq4_xs", 4096) == GGML_TYPE_Q6_K);   // needs an imatrix: not at load
    assert(llama_dense_type_fork("off", 4096) == GGML_TYPE_COUNT);
    assert(llama_dense_type_fork(nullptr, 4160) == GGML_TYPE_Q8_0);    // 4160 = 130 x 32, not whole 256-blocks
    assert(llama_dense_threads_fork(64, 1024) == 64);   // rows / 64 gave 16
    assert(llama_dense_threads_fork(64, 7) == 7);
    assert(llama_dense_threads_fork(0, 1024) == 1);
    // BF16 vectors become F32 (Ergo's DSpark draft, 2026-12-23), matrices and other types stay, and bytes mapped in place are never reinterpreted
    ggml_tensor v {}; v.type = GGML_TYPE_BF16; v.ne[0] = 8192; v.ne[1] = v.ne[2] = v.ne[3] = 1;
    assert(llama_bf16_vector_wanted_fork(&v, false, true));
    assert(llama_bf16_vector_wanted_fork(&v, true, false));
    assert(!llama_bf16_vector_wanted_fork(&v, true, true));
    v.ne[1] = 256;
    assert(!llama_bf16_vector_wanted_fork(&v, false, false));
    v.ne[1] = 1; v.type = GGML_TYPE_F16;
    assert(!llama_bf16_vector_wanted_fork(&v, false, false));
    // --moe draft-type (2026-12-23): a draft over its share of the pool gets smaller weights at load
    const auto mat = [](ggml_type ty, int64_t ne0, int64_t ne1) {
        ggml_tensor m {}; m.type = ty; m.ne[0] = ne0; m.ne[1] = ne1; m.ne[2] = m.ne[3] = 1;
        m.nb[0] = ggml_type_size(ty); m.nb[1] = ggml_row_size(ty, ne0); m.nb[2] = m.nb[3] = m.nb[1] * ne1;
        return m;
    };
    const ggml_tensor q8 = mat(GGML_TYPE_Q8_0, 6144, 64), q4 = mat(GGML_TYPE_Q4_0, 6144, 64), bf = mat(GGML_TYPE_BF16, 6144, 64), one = mat(GGML_TYPE_BF16, 6144, 1), odd = mat(GGML_TYPE_Q8_0, 6176, 64);
    assert(llama_draft_requant_type_fork(&q8, "blk.0.attn_q.weight", GGML_TYPE_Q3_K) == GGML_TYPE_Q3_K);
    assert(llama_draft_requant_type_fork(&bf, "blk.0.attn_q.weight", GGML_TYPE_Q4_K) == GGML_TYPE_Q4_K);
    assert(llama_draft_requant_type_fork(&q8, "blk.0.ffn_down.weight", GGML_TYPE_Q3_K) == GGML_TYPE_Q4_K);
    assert(llama_draft_requant_type_fork(&q8, "output.weight", GGML_TYPE_Q2_K) == GGML_TYPE_Q4_K);
    assert(llama_draft_requant_type_fork(&q4, "blk.0.attn_q.weight", GGML_TYPE_Q3_K, 6) == GGML_TYPE_COUNT);     // a draft with experts: 4 bits stay
    assert(llama_draft_requant_type_fork(&q4, "blk.0.attn_q.weight", GGML_TYPE_Q3_K) == GGML_TYPE_Q3_K);
    assert(llama_draft_requant_type_fork(&q4, "blk.0.attn_q.weight", GGML_TYPE_Q6_K) == GGML_TYPE_COUNT);        // never a bigger type
    assert(llama_draft_requant_type_fork(&one, "blk.0.attn_norm.weight", GGML_TYPE_Q3_K) == GGML_TYPE_COUNT);    // a vector
    assert(llama_draft_requant_type_fork(&odd, "blk.0.attn_q.weight", GGML_TYPE_Q3_K) == GGML_TYPE_COUNT);       // not whole blocks of 256
    assert(llama_draft_requant_type_fork(&bf, "conf_proj.bias", GGML_TYPE_Q3_K) == GGML_TYPE_COUNT);
    const std::vector<ggml_type> ty = { GGML_TYPE_Q4_K, GGML_TYPE_Q3_K };
    const std::vector<size_t> own = { 633, 1352 };   // MiniMax's Q8 draft on two 8 GB cards, MiB
    assert(llama_draft_requant_pick_fork(own, { 1400, 1400 }, ty, { { 340, 730 }, { 270, 613 } }) == GGML_TYPE_COUNT);   // fits its share
    assert(llama_draft_requant_pick_fork(own, { 1200, 1200 }, ty, { { 340, 730 }, { 270, 613 } }) == GGML_TYPE_Q4_K);
    assert(llama_draft_requant_pick_fork(own, { 700, 700 },   ty, { { 340, 730 }, { 270, 613 } }) == GGML_TYPE_Q3_K);
    assert(llama_draft_requant_pick_fork(own, { 200, 200 },   ty, { { 340, 730 }, { 270, 613 } }) == GGML_TYPE_Q3_K);     // none fits: the smallest
    assert(llama_draft_requant_pick_fork(own, { 200, 200 },   ty, { own, own }) == GGML_TYPE_COUNT);                      // nothing to shrink
    {   // ERNIE's MultiMax: the formula on plain logits, blocked tokens stay blocked
        const std::array<float, 8> mm = { 15.625f, 15.9375f, 8.75f, 0.3671875f, -0.1337890625f, 0.279296875f, -0.09765625f, -0.0301513671875f };
        const float in[6] = { -20.0f, 0.0f, 5.0f, 15.0f, 30.0f, -INFINITY };
        ggml_context * c = ggml_init({ 1 << 20, nullptr, false });
        ggml_tensor * x = ggml_new_tensor_1d(c, GGML_TYPE_F32, 6);
        for (int i = 0; i < 6; ++i) { ((float *) x->data)[i] = in[i]; }
        ggml_tensor * y = dspark_multimax_fork(c, x, mm);
        ggml_cgraph * g = ggml_new_graph(c);
        ggml_build_forward_expand(g, y);
        ggml_graph_compute_with_ctx(c, g, 1);
        const auto pos = [](double v) { return v > 0.0 ? v : 0.0; };
        for (int i = 0; i < 5; ++i) {
            const double l = in[i], want = l + mm[4]*pos(mm[0] - l) + mm[5]*pos(l - mm[1]) + mm[6]*pos(mm[2] - l)*pos(mm[2] - l) + mm[7]*pos(l - mm[3])*pos(l - mm[3]);
            assert(std::fabs(((float *) y->data)[i] - want) < 1e-3);
        }
        assert(std::isinf(((float *) y->data)[5]) && ((float *) y->data)[5] < 0.0f);
        ggml_free(c);
    }
    {   // Ergo's draft: V over F16's ceiling. Stored as it is, attention gives Inf/NaN; divided and multiplied back, the exact average. A draft that fits: 1
        // largest V per layer: MiniMax, Glimmer, the edge, Ergo's five layers
        assert(llama_draft_v_div_fork(871) == 1.0f && llama_draft_v_div_fork(134) == 1.0f && llama_draft_v_div_fork(65504) == 1.0f && llama_draft_v_div_fork(65505) == 2.0f);
        assert(llama_draft_v_div_fork(190834) == 4.0f && llama_draft_v_div_fork(318120) == 8.0f && llama_draft_v_div_fork(567766) == 16.0f);
        assert(llama_draft_v_div_fork(1025972) == 16.0f && llama_draft_v_div_fork(1946105) == 32.0f && llama_draft_v_div_fork(INFINITY) == 1.0f);
        const float w[4] = { 3.0f, 4.0f, 1.0f, 1.0f }, g[2] = { 2.0f, 1.0f };   // rows (3,4) and (1,1), norm weights (2,1): sqrt(2) * |(6,4)|
        assert(std::fabs(llama_draft_v_max_fork(w, g, 2, 2) - std::sqrt(104.0)) < 1e-6 && std::fabs(llama_draft_v_max_fork(w, nullptr, 2, 2) - std::sqrt(50.0)) < 1e-6);
        const auto attend = [](float div) {
            ggml_context * c = ggml_init({ 1 << 20, nullptr, false });
            ggml_tensor * q = ggml_new_tensor_4d(c, GGML_TYPE_F32, 4, 1, 1, 1), * k = ggml_new_tensor_4d(c, GGML_TYPE_F16, 4, 2, 1, 1), * v = ggml_new_tensor_4d(c, GGML_TYPE_F16, 4, 2, 1, 1);
            for (int i = 0; i < 4; ++i) { ((float *) q->data)[i] = 0.0f; }   // equal weights: the output is the mean of the two rows
            for (int i = 0; i < 8; ++i) {
                ((ggml_fp16_t *) k->data)[i] = ggml_fp32_to_fp16(1.0f);
                ((ggml_fp16_t *) v->data)[i] = ggml_fp32_to_fp16((i < 4 ? 2000000.0f : 3.0f) / div);
            }
            ggml_tensor * y = ggml_scale(c, ggml_flash_attn_ext(c, q, k, v, nullptr, 0.5f, 0.0f, 0.0f), div);
            ggml_cgraph * g = ggml_new_graph(c);
            ggml_build_forward_expand(g, y);
            ggml_graph_compute_with_ctx(c, g, 1);
            const float r = ((float *) y->data)[0];
            ggml_free(c);
            return r;
        };
        assert(!std::isfinite(attend(1.0f)));
        assert(std::fabs(attend(llama_draft_v_div_fork(2000000.0)) - 1000001.5f) < 1000.0f);
    }
    printf("ok: hc-q8 decision\n");
    return 0;
}
