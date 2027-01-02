#include "ggml-cuda/fuse-miss-fork.h"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "fusion.cuh"
#include "fusion-fork.cuh"
#include <functional>
#include <set>
#include "ew-epi-fork.cuh"   // ggml_cuda_ew_epi (the matvec epilogue chain)
#include "graph.cuh"
#include "media-blocks-fork.cuh"

bool ggml_cuda_no_recording_fork(const ggml_backend_cuda_context * ctx); // ggml-cuda.cu

#include "binbcast.cuh"
#include "dsv4-hc.cuh"
#include "fp8.cuh"
#include "gated_delta_net.cuh"
#include "inkling2.cuh"
#include "mm.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "rope.cuh"
#include "fwht.cuh"   // fork: ggml_cuda_op_mul_mat_use_fwht (the rotated rope chains)
#include "snake.cuh"
#include "softcap.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "topk-moe.cuh"
#include "unary.cuh"

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <unordered_map>
#include "../ggml-bell-fork.h"   // GGML_BELL_MAX_PICKS (the topk bell)
#include "ggml-op-slots-fork.h"   // the fork's MUL_MAT_ID src slots


// fork: the fork's own fusion helpers and kernels (moved here with upstream's fusion code)

static bool ggml_cuda_should_fuse_glu_mmq(const ggml_tensor * glu, const ggml_tensor * dst, const int cc) {
    if (dst->op == GGML_OP_MUL_MAT_ID && glu->ne[1] == 1 && dst->src[2]->ne[0] > 1) {
        return false;
    }

    const ggml_tensor * weight = dst->src[0];
    const ggml_tensor * gate   = glu->src[0];
    const ggml_tensor * up     = glu->src[1] != nullptr ? glu->src[1] : gate;

    // native FP4 has its own activation quantization path
    const bool native_fp4 = blackwell_mma_available(cc) && (weight->type == GGML_TYPE_MXFP4 || weight->type == GGML_TYPE_NVFP4);

    // a padded weight buffer gets cleared on first use; the fused path must not skip that
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(weight->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        ggml_nbytes(weight) != ggml_backend_buffer_get_alloc_size(weight->buffer, weight) && weight->view_src;

    // the fused quantizer reads gate/up with float4 loads at the layout of the GLU output
    const bool layout_ok =
        gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        glu->ne[0] % 4 == 0 &&
        ggml_is_contiguous(glu) && ggml_is_contiguous(gate) && ggml_is_contiguous(up) &&
        ggml_cuda_is_aligned(gate, sizeof(float4)) && ggml_cuda_is_aligned(up, sizeof(float4));

    // only fuse where the plain dispatch would pick MMQ for this batch size
    const bool use_mmq = dst->op == GGML_OP_MUL_MAT ?
        !ggml_cuda_should_use_mmvq(weight->type, cc, glu->ne[1]) &&
            ggml_cuda_should_use_mmq(weight->type, cc, glu->ne[1], /*n_experts=*/0) :
        glu->ne[2] > get_mmvq_mmid_max_batch(weight->type, cc) &&
            ggml_cuda_should_use_mmq(weight->type, cc, glu->ne[2], weight->ne[2]);

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    return layout_ok && !native_fp4 && !bad_padding_clear && use_mmq &&
        std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) != valid_glu_ops.end();
}























// fused MUL -> (ADD | SCALE) -> SIGMOID -> SCALE:
//   dst = sigmoid((x*m + a)*s1 + b1)*k + c, m/a broadcast, a optional
// (DeepSeek-V4 / GLM5-Next hyper-connection gates and the KDA gate: 4 tiny kernels otherwise)
static __global__ void k_mul_add_sigmoid_scale(
        const char * x, const char * m, const char * a, char * dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        size_t xb0, size_t xb1, size_t xb2, size_t xb3,
        int64_t mne0, int64_t mne1, int64_t mne2, int64_t mne3, size_t mb0, size_t mb1, size_t mb2, size_t mb3,
        int64_t ane0, int64_t ane1, int64_t ane2, int64_t ane3, size_t ab0, size_t ab1, size_t ab2, size_t ab3,
        size_t db0, size_t db1, size_t db2, size_t db3, float s1, float b1, float k, float c) {
    const int64_t n = ne0*ne1*ne2*ne3;
    for (int64_t idx = blockIdx.x*(int64_t) blockDim.x + threadIdx.x; idx < n; idx += (int64_t) blockDim.x*gridDim.x) {
        const int64_t i0 = idx % ne0;
        const int64_t i1 = (idx / ne0) % ne1;
        const int64_t i2 = (idx / (ne0*ne1)) % ne2;
        const int64_t i3 = idx / (ne0*ne1*ne2);
        const float xv = *(const float *) (x + i0*xb0 + i1*xb1 + i2*xb2 + i3*xb3);
        const float mv = *(const float *) (m + (i0 % mne0)*mb0 + (i1 % mne1)*mb1 + (i2 % mne2)*mb2 + (i3 % mne3)*mb3);
        const float av = a ? *(const float *) (a + (i0 % ane0)*ab0 + (i1 % ane1)*ab1 + (i2 % ane2)*ab2 + (i3 % ane3)*ab3) : 0.0f;
        const float v  = (xv*mv + av)*s1 + b1;
        *(float *) (dst + i0*db0 + i1*db1 + i2*db2 + i3*db3) = k/(1.0f + expf(-v)) + c;
    }
}

// returns the number of extra nodes consumed (0 = not fused)
static int ggml_cuda_try_fuse_mul_add_sigmoid_scale(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const ggml_op ops_add[4] = { GGML_OP_MUL, GGML_OP_ADD,   GGML_OP_UNARY, GGML_OP_SCALE };
    static const ggml_op ops_scl[4] = { GGML_OP_MUL, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE };

    // the chain's operands are often views of weights created in between (no-op nodes): skip them
    int idx[4] = { i, 0, 0, 0 };
    for (int k = 1, j = i + 1; k < 4; ++j) {
        if (j >= cgraph->n_nodes) {
            return 0;
        }
        const ggml_op op = cgraph->nodes[j]->op;
        if (op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE) {
            continue;
        }
        idx[k++] = j;
    }
    const bool with_add = ggml_can_fuse_ext(cgraph, idx, ops_add, 4);
    if (!with_add && !ggml_can_fuse_ext(cgraph, idx, ops_scl, 4)) {
        return 0;
    }
    const ggml_tensor * mul = cgraph->nodes[idx[0]];
    const ggml_tensor * mid = cgraph->nodes[idx[1]];
    const ggml_tensor * sig = cgraph->nodes[idx[2]];
    const ggml_tensor * scl = cgraph->nodes[idx[3]];
    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || mid->src[0] != mul || sig->src[0] != mid || scl->src[0] != sig) {
        return 0;
    }
    const ggml_tensor * x = mul->src[0];
    const ggml_tensor * m = mul->src[1];
    const ggml_tensor * a = with_add ? mid->src[1] : nullptr;
    for (const ggml_tensor * t : { x, m, a, mul, mid, sig, scl }) {
        if (t && t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (!ggml_are_same_shape(x, mul) || !ggml_are_same_shape(mul, scl) || !ggml_can_repeat(m, x) || (a && !ggml_can_repeat(a, x))) {
        return 0;
    }
    float s1 = 1.0f, b1 = 0.0f;
    if (!with_add) {
        memcpy(&s1, (const float *) mid->op_params + 0, sizeof(float));
        memcpy(&b1, (const float *) mid->op_params + 1, sizeof(float));
    }
    float k, c;
    memcpy(&k, (const float *) scl->op_params + 0, sizeof(float));
    memcpy(&c, (const float *) scl->op_params + 1, sizeof(float));

    static bool fired_logged = false;   // once per process: this fusion fired (on which models it ever matches is not known)
    if (!fired_logged) {
        fired_logged = true;
        GGML_LOG_INFO("%s: gate fusion (mul, %s, sigmoid, scale) fires: shape [%lld, %lld, %lld, %lld]\n", __func__, with_add ? "add" : "scale",
            (long long) scl->ne[0], (long long) scl->ne[1], (long long) scl->ne[2], (long long) scl->ne[3]);
    }

    const int64_t n = ggml_nelements(scl);
    const int block = 256;
    const int grid  = (int) std::min<int64_t>((n + block - 1)/block, 1024);
    k_mul_add_sigmoid_scale<<<grid, block, 0, ctx.stream()>>>(
        (const char *) x->data, (const char *) m->data, a ? (const char *) a->data : nullptr, (char *) scl->data,
        scl->ne[0], scl->ne[1], scl->ne[2], scl->ne[3],
        x->nb[0], x->nb[1], x->nb[2], x->nb[3],
        m->ne[0], m->ne[1], m->ne[2], m->ne[3], m->nb[0], m->nb[1], m->nb[2], m->nb[3],
        a ? a->ne[0] : 1, a ? a->ne[1] : 1, a ? a->ne[2] : 1, a ? a->ne[3] : 1,
        a ? a->nb[0] : 0, a ? a->nb[1] : 0, a ? a->nb[2] : 0, a ? a->nb[3] : 0,
        scl->nb[0], scl->nb[1], scl->nb[2], scl->nb[3], s1, b1, k, c);
    return idx[3] - i;
}


// try and fuse nodes and return the number of nodes to skip
static int ggml_cuda_try_fuse_norm_q8_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);







void ggml_cuda_rms_norm_q8_fork(const float * x, int64_t s_x, const float * w, float * dst, int64_t s_dst, void * q8,
        int ne0, int ne_pad, int rows, float eps, cudaStream_t stream, const float * g = nullptr, int act = 0,
        const int64_t * m = nullptr, const int64_t * gs = nullptr);   // norm-q8-fork.cu
bool ggml_cuda_rms_norm_mul_q8_fork(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * w, float * dst, void * q8, int ne_pad);   // norm.cu

// fork: producer writes q8 (any producer kernel): the q8_1 slot of `out` that a later quantized matvec reading it (the output or a reshape of it)
// looks up in the reuse cache (q8reuse-fork.h), claimed for the producer to fill beside its f32 output; nodes first..last are the producer's.
// nullptr: no such matvec, or no slot. *ne_pad: the padded row length the slot holds (rows past ne0 are zeros). ids_reader: an expert matvec (MUL_MAT_ID) may be
// the reader (the producer writes whole rows of every chosen expert)
void * ggml_cuda_q8_producer_slot_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int first, int last, const ggml_tensor * out, int * ne_pad_out,
                                       bool ids_reader) {
    const int device = ctx.device;
    const int64_t ne0 = out->ne[0], rows = ggml_nrows(out);
    if (g_q8r_buf[device] == nullptr || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out)) {
        return nullptr;
    }
    const int i = first;
    // a later quantized matvec reads it: the output itself or a reshape of it (mmvq keys the slot by data pointer and its own flat rows)
    bool mm = false;
    int64_t q_ne0 = ne0;   // the row length the matvec reads; another split of the rows gives the same q8_1 bytes when neither row needs padding
    for (int k = last + 1; k < cgraph->n_nodes && k <= last + 64 && !mm; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        const ggml_tensor * b = t->src[1];
        mm = t->op == GGML_OP_MUL_MAT && b && b->data == out->data && ggml_nbytes(b) == ggml_nbytes(out) && ggml_is_contiguous(b) && ggml_is_quantized(t->src[0]->type) &&
             rows <= MMVQ_MAX_BATCH_SIZE && ggml_nrows(b) <= MMVQ_MAX_BATCH_SIZE && (b->ne[0] == ne0 || (ne0 % MATRIX_ROW_PADDING == 0 && b->ne[0] % MATRIX_ROW_PADDING == 0));
        // an expert matvec (MUL_MAT_ID) reads its few tokens' rows of all chosen experts as flat rows too (mmvq.cu keys them alike); the slot's size bounds the rows
        mm = mm || (ids_reader && t->op == GGML_OP_MUL_MAT_ID && b && b->data == out->data && ggml_nbytes(b) == ggml_nbytes(out) && ggml_is_contiguous(b) &&
                    ggml_is_quantized(t->src[0]->type) && b->ne[0] == ne0 && b->ne[2] <= MMVQ_MAX_BATCH_SIZE);
        if (mm) {   // the hc mix fusion (hcmix-fork.cu) takes a one-row Q8_0 matvec followed by scale and silu and reads f32: no q8_1 copy wanted
            int n1 = k + 1;
            while (n1 < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[n1])) { ++n1; }
            if (t->src[0]->type == GGML_TYPE_Q8_0 && ggml_nrows(b) == 1 && n1 < cgraph->n_nodes && cgraph->nodes[n1]->op == GGML_OP_SCALE && cgraph->nodes[n1]->src[0] == t) {
                mm = false;
                continue;
            }
            q_ne0 = b->ne[0];
        }
    }
    static int log_left = getenv("GGML_CUDA_NORM_Q8_LOG") ? atoi(getenv("GGML_CUDA_NORM_Q8_LOG")) : 0;   // dev: why a norm is not fused
    if (log_left > 0 && !mm) {
        --log_left;
        int k = last + 1;
        while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) { ++k; }
        const ggml_tensor * nx = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
        GGML_LOG_WARN("norm-q8 skip %s: mul %d mm %d rows %lld uses %d next %s(%s) src1 %s\n", out->name, last != i, mm, (long long) rows, ggml_node_get_use_count(cgraph, last),
                nx ? ggml_op_desc(nx) : "-", nx && nx->src[0] ? ggml_type_name(nx->src[0]->type) : "-", nx && nx->src[1] ? nx->src[1]->name : "-");
    }
    if (!mm) {
        return nullptr;
    }
    if (log_left > 0) {
        --log_left;
        for (int k = last + 1; k < cgraph->n_nodes && k <= last + 64; ++k) {
            const ggml_tensor * t = cgraph->nodes[k];
            if (t->op == GGML_OP_MUL_MAT && t->src[1] && t->src[1]->data == out->data) {
                GGML_LOG_WARN("norm-q8 fuse %s ne %lld x %lld: matvec %s src0 %s src1 ne %lld %lld %lld %lld nb1 %zu\n", out->name, (long long) ne0, (long long) rows, t->name,
                        ggml_type_name(t->src[0]->type), (long long) t->src[1]->ne[0], (long long) t->src[1]->ne[1], (long long) t->src[1]->ne[2], (long long) t->src[1]->ne[3], t->src[1]->nb[1]);
            }
        }
    }
    const int64_t ne_pad = GGML_PAD(ne0, MATRIX_ROW_PADDING);
    const size_t q8_bytes = rows*ne_pad*sizeof(block_q8_1)/QK8_1;
    // the key mmvq.cu builds for a contiguous input: flat rows
    const int64_t q_rows = ne0*rows/q_ne0;
    const int64_t q8_ne[4] = { q_ne0, q_rows, 1, 1 };
    const int64_t q8_s[3]  = { q_ne0, q_ne0*q_rows, q_ne0*q_rows };
    for (int k = i; k <= last; ++k) { ggml_cuda_q8_written_fork(device, cgraph->nodes[k]); }
    bool hit = false;
    void * slot = ggml_cuda_q8_reuse_fork(device, ctx.curr_stream_no, out->data, q8_ne, q8_s, ggml_nbytes(out), q8_bytes, &hit);
    if (slot == nullptr) {
        return nullptr;
    }
    // the node loop marks the producer's skipped nodes written (which drops this claim), then revives it (ggml_cuda_q8_revive_fork)
    g_q8r_revive.device = device; g_q8r_revive.lane = ctx.curr_stream_no;
    g_q8r_revive.k.src = out->data;
    for (int k = 0; k < 4; ++k) { g_q8r_revive.k.ne[k] = q8_ne[k]; }
    for (int k = 0; k < 3; ++k) { g_q8r_revive.k.s[k] = q8_s[k]; }
    g_q8r_revive.lo = (uintptr_t) out->data; g_q8r_revive.hi = (uintptr_t) out->data + ggml_nbytes(out);
    *ne_pad_out = (int) ne_pad;
    return slot;
}

unsigned * ggml_cuda_q8_cnt_fork(ggml_backend_cuda_context & ctx, size_t n);   // ggml-cuda.cu

// fork: the expert gate/up matvec (MUL_MAT_ID, fused GLU) of nodes first..last also writes the GLU output's q8_1 copy, so the expert down matvec reading it runs
// without its quantize kernel (one launch less a MoE layer). Only where the multi-token MoE kernel runs (ggml_cuda_mmvq_moe_q8_tail_ok_fork): a slot claimed and not
// written would be read as the down's input. GGML_CUDA_MOE_Q8_TAIL=0 turns it off.
static void ggml_cuda_moe_q8_tail_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int first, int last, const ggml_tensor * up, const ggml_tensor * glu,
                                       ggml_cuda_mm_fusion_args_host & f) {
    static const bool on = !getenv("GGML_CUDA_MOE_Q8_TAIL") || atoi(getenv("GGML_CUDA_MOE_Q8_TAIL")) != 0;
    // dense (MUL_MAT, the shared-expert or dense FFN): the few-column kernel writes whole 32-row groups of every column, its counters one a group
    // (mmvq.cu, q8_out without ids). GGML_CUDA_DENSE_GLU_Q8=0 turns the dense form off
    extern int ggml_cuda_mmvq_gate_max_cols_fork();   // mmvq.cu
    static const bool dense_on = !getenv("GGML_CUDA_DENSE_GLU_Q8") || atoi(getenv("GGML_CUDA_DENSE_GLU_Q8")) != 0;
    const bool dense = up->op == GGML_OP_MUL_MAT && up->src[2] == nullptr;
    if (!on || (dense ? !dense_on || glu->ne[1] > ggml_cuda_mmvq_gate_max_cols_fork() || glu->ne[2] != 1 || glu->ne[3] != 1 || glu->ne[0] % MATRIX_ROW_PADDING != 0 ||
                         glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || f.epi || f.shared_up
                       : up->op != GGML_OP_MUL_MAT_ID || !ggml_cuda_mmvq_moe_q8_tail_ok_fork(up->src[0], glu, up->src[2], &f))) {
        return;
    }
    unsigned * cnt = ggml_cuda_q8_cnt_fork(ctx, (size_t) (dense ? 1 : glu->ne[1]) * (glu->ne[0] / QK8_1));
    if (cnt == nullptr) {
        return;
    }
    int ne_pad = 0;
    void * slot = ggml_cuda_q8_producer_slot_fork(ctx, cgraph, first, last, glu, &ne_pad, !dense);
    if (slot == nullptr) {
        return;
    }
    GGML_ASSERT(ne_pad == glu->ne[0]);
    f.q8_out = slot;
    f.q8_cnt = cnt;
}

// rms_norm, then optionally mul by a one-row f32 weight, read by a later quantized matvec: one kernel writes the f32 output and the matvec's q8_1 slot.
// GGML_CUDA_NORM_Q8=0 turns it off. Returns the nodes to skip after i.
static int ggml_cuda_try_fuse_norm_q8_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    // on by default again (2026-12-12, q8 producers batch: the quantize launch it saves is ~7% of decode kernel time); it lost the 11-25 pairs, re-paired now
    static const bool on = !getenv("GGML_CUDA_NORM_Q8") || atoi(getenv("GGML_CUDA_NORM_Q8")) != 0;
    const ggml_tensor * rms = cgraph->nodes[i];
    const int device = ctx.device;
    if (!on || rms->op != GGML_OP_RMS_NORM || g_q8r_buf[device] == nullptr || rms->type != GGML_TYPE_F32 || rms->src[0]->type != GGML_TYPE_F32) {
        return 0;
    }
    const ggml_tensor * x = rms->src[0];
    const int64_t ne0 = rms->ne[0], rows = ggml_nrows(rms);
    if (x->nb[0] != sizeof(float) || !ggml_is_contiguous_rows(x) || !ggml_is_contiguous(rms) ||
            (rows > 1 && (x->nb[2] != x->nb[1]*x->ne[1] || x->nb[3] != x->nb[2]*x->ne[2]))) {
        return 0;
    }
    // the weight mul, if the next non-view node is one
    int j = i + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) { ++j; }
    const ggml_tensor * out = rms;
    const ggml_tensor * w = nullptr;
    int last = i;
    if (j < cgraph->n_nodes) {
        const ggml_tensor * mul = cgraph->nodes[j];
        if (mul->op == GGML_OP_MUL && mul->src[0] == rms && mul->src[1]->type == GGML_TYPE_F32 && mul->src[1]->ne[0] == ne0 && ggml_nrows(mul->src[1]) == 1 &&
                ggml_is_contiguous(mul->src[1]) && ggml_are_same_shape(mul, rms) && ggml_is_contiguous(mul) && mul->type == GGML_TYPE_F32 &&
                ggml_node_get_use_count(cgraph, i) == 1 && !(rms->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            out = mul; w = mul->src[1]; last = j;
        }
    }
    // the gated norm: SIGMOID or SILU of a gate, then the mul of the norm (a reshape of it) by it; one kernel reads the gate (GGML_CUDA_GATED_NORM_Q8=0: off)
    static const bool gated_on = !getenv("GGML_CUDA_GATED_NORM_Q8") || atoi(getenv("GGML_CUDA_GATED_NORM_Q8")) != 0;
    const ggml_tensor * gate = nullptr;
    int act = 0;
    if (gated_on && last != i && ne0 % QK8_1 == 0) {
        int k = last + 1;
        while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) { ++k; }
        const ggml_tensor * u = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
        const int a = u && u->op == GGML_OP_UNARY ? (ggml_get_unary_op(u) == GGML_UNARY_OP_SIGMOID ? 1 : ggml_get_unary_op(u) == GGML_UNARY_OP_SILU ? 2 : 0) : 0;
        int m = k + 1;
        while (a && m < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[m])) { ++m; }
        const ggml_tensor * gm = a && m < cgraph->n_nodes ? cgraph->nodes[m] : nullptr;
        const ggml_tensor * g = a ? u->src[0] : nullptr;
        if (gm && gm->op == GGML_OP_MUL && gm->src[1] == u && gm->src[0]->data == out->data && ggml_nelements(gm->src[0]) == ggml_nelements(out) &&
                ggml_is_contiguous(gm->src[0]) && ggml_is_contiguous(gm) && gm->type == GGML_TYPE_F32 && ggml_are_same_shape(gm, u) && gm->ne[0] % MATRIX_ROW_PADDING == 0 &&
                g->type == GGML_TYPE_F32 && g->nb[0] == sizeof(float) && ggml_are_same_shape(g, u) && gm->ne[0] % ne0 == 0 &&
                g->nb[1] % sizeof(float) == 0 && g->nb[2] % sizeof(float) == 0 && g->nb[3] % sizeof(float) == 0 &&
                ggml_node_get_use_count(cgraph, last) == 1 && ggml_node_get_use_count(cgraph, k) == 1 &&
                !(out->flags & GGML_TENSOR_FLAG_OUTPUT) && !(u->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            gate = gm; act = a; last = m;
        }
    }
    const ggml_tensor * gsrc = gate ? gate->src[1]->src[0] : nullptr;
    if (gate) { out = gate; }
    if (ggml_nrows(out) > MMVQ_MAX_BATCH_SIZE) {
        return 0;
    }
    int ne_pad_i = 0;
    void * slot = ggml_cuda_q8_producer_slot_fork(ctx, cgraph, i, last, out, &ne_pad_i, false);
    if (slot == nullptr) {
        return 0;
    }
    GGML_ASSERT(!gate || ne_pad_i == out->ne[0]);   // the norm's rows land as consecutive blocks: the matcher took only unpadded matvec rows
    const int64_t ne_pad = gate ? ne0 : ne_pad_i;
    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));
    const int64_t gm_ne[3] = { out->ne[0], out->ne[1], out->ne[2] };
    const int64_t g_s[3] = { gsrc ? (int64_t) (gsrc->nb[1]/sizeof(float)) : 0, gsrc ? (int64_t) (gsrc->nb[2]/sizeof(float)) : 0, gsrc ? (int64_t) (gsrc->nb[3]/sizeof(float)) : 0 };
    // the vector kernel (four values a thread, 1024 threads) takes half the time of norm-q8-fork.cu's: 5.1 against 10.4 us for a row of 5376, Gemma 4 31B, RTX 3090,
    // 2026-12-25. That one stays for a gate, a bare norm and rows the vector path does not take. GGML_CUDA_NORM_Q8=2: always that one
    static const bool vec_on = !getenv("GGML_CUDA_NORM_Q8") || atoi(getenv("GGML_CUDA_NORM_Q8")) != 2;
    if (!vec_on || gate || !w || !ggml_cuda_rms_norm_mul_q8_fork(ctx, rms, w, (float *) out->data, slot, (int) ne_pad)) {
        ggml_cuda_rms_norm_q8_fork((const float *) x->data, x->nb[1]/sizeof(float), w ? (const float *) w->data : nullptr, (float *) out->data, ne0, slot,
                (int) ne0, (int) ne_pad, (int) rows, eps, ctx.stream(), gsrc ? (const float *) gsrc->data : nullptr, act, gm_ne, g_s);
    }
    if (last == i) {   // a bare norm: no written() calls follow, the claim stands
        g_q8r_revive.device = -1;
        return -1;
    }
    return last - i;
}


// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

// fork: the routed gate and up in two quantizations (mmvq-pair-fork.cu): a short pass of the experts. --moe fuse-off=gate-up-pair runs them apart
static bool ggml_cuda_gate_up_pair_fork(const ggml_tensor * up, const ggml_tensor * gate) {
    extern bool ggml_cuda_moe_pair_supported_fork(ggml_type up, ggml_type gate);
    const ggml_tensor * u = up->src[0];
    const ggml_tensor * g = gate->src[0];
    return up->op == GGML_OP_MUL_MAT_ID && gate->op == GGML_OP_MUL_MAT_ID && ggml_cuda_moe_pair_supported_fork(u->type, g->type) && ggml_cuda_fuse_on_fork("gate-up-pair") &&
           ggml_are_same_shape(u, g) && u->ne[3] == 1 && up->src[GGML_FORK_MMID_SRC_AUX] == gate->src[GGML_FORK_MMID_SRC_AUX] &&
           up->src[GGML_FORK_MMID_SRC_TABLE] == gate->src[GGML_FORK_MMID_SRC_TABLE] &&   // a pass of several tokens carries them for the matrix kernels only
           up->ne[2] <= get_mmvq_mmid_max_batch(u->type, ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        if (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate)) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if ((ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
         !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) && (has_bias || !ggml_cuda_gate_up_pair_fork(ffn_up, ffn_gate))) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const bool mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, mul_mat_id_rule);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, cc, warp_size, ne11, mul_mat_id_rule)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

// fork: max_cols: the columns of a MUL_MAT the caller's fusion runs at (1 for all but the gate, GLU and bias fusion, which the kernel runs per column)
static bool ggml_cuda_should_fuse_mul_mat_vec_q_cols(const ggml_tensor * tensor, int max_cols) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] > max_cols) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], tensor, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    return ggml_cuda_should_fuse_mul_mat_vec_q_cols(tensor, 1);
}

// fork: the gate + GLU (+ bias) fusion: a MUL_MAT of up to the compiled columns (mmvq.cu), so a draft's verify call keeps it
static bool ggml_cuda_should_fuse_mul_mat_vec_q_gate(const ggml_tensor * tensor) {
    extern int ggml_cuda_mmvq_gate_max_cols_fork();
    int max_cols = ggml_cuda_mmvq_gate_max_cols_fork();
#if !defined(GGML_USE_HIP)
    // PTQ1_0 from 2 columns: its own kernel (mmvq-ptq1_0.cuh) takes no fusion and decodes each weight once for all columns; the fused form costs a pass per column (Bonsai 27B on a
    // 3090, 5120 x 17408: 31, 112, 157, 205 us at 1..4 columns, against 23, 24, 25, 26 us for a 10240 x 5120 that ran unfused: its MTP draft never paid, 2026-12-23)
    if (tensor->op == GGML_OP_MUL_MAT && tensor->src[0]->type == GGML_TYPE_PTQ1_0 && tensor->src[0]->ne[0] % 128 == 0) { max_cols = 1; }
#endif
    return ggml_cuda_should_fuse_mul_mat_vec_q_cols(tensor, max_cols);
}

// fork: would fusing nodes [i, end] into the matmul i make it wait for another matmul it does not depend on? Apart, the two run at the same time; fused, the second starts when the
// first has written the operand, and that costs more than the elementwise kernel it saves (a.x + b.x, q4_K 5376x2048 on an RTX 3090: 25.7 us fused, 21.1 apart, 2026-12-25).
// True: an operand of the nodes behind the matmul comes, directly or through a few elementwise steps and views, from a matmul newer than the matmul's own input.
// GGML_CUDA_FUSE_WAITS=1 fuses them all the same
static bool ggml_cuda_fuse_waits_fork(const ggml_cgraph * cgraph, int i, int end) {
    static const bool allow = getenv("GGML_CUDA_FUSE_WAITS") && atoi(getenv("GGML_CUDA_FUSE_WAITS")) != 0;
    if (allow) { return false; }
    const auto base = [](const ggml_tensor * t) {
        while (t && t->src[0] && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE)) { t = t->src[0]; }
        return t;
    };
    const auto index = [&](const ggml_tensor * t) {   // within the nodes a layer spans; older = -1, finished long before
        for (int k = i - 1; k >= 0 && k >= i - 64; --k) { if (cgraph->nodes[k] == t) { return k; } }
        return -1;
    };
    const int input = index(base(cgraph->nodes[i]->src[1]));
    const std::function<bool(const ggml_tensor *, int)> newer_matmul = [&](const ggml_tensor * t, int depth) {
        t = base(t);
        const int k = t ? index(t) : -1;
        if (k <= input) { return false; }
        if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) { return true; }
        if (depth == 0) { return false; }
        return newer_matmul(t->src[0], depth - 1) || newer_matmul(t->src[1], depth - 1);
    };
    for (int k = i + 1; k <= end; ++k) {
        for (int j = 0; j < 2; ++j) {
            const ggml_tensor * t = cgraph->nodes[k]->src[j];
            if (t && newer_matmul(t, 3)) { return true; }
        }
    }
    return false;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            up->src[0]->type != gate->src[0]->type ||   // the kernel with a shared expert reads one type
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(shared_up, 0) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    static const bool mix_off = getenv("GGML_CUDA_SHARED_MIX") && atoi(getenv("GGML_CUDA_SHARED_MIX")) == 0;
    extern bool ggml_cuda_moe_mix_supported_fork(ggml_type routed, ggml_type shared);   // mmvq-mix-fork.cu
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            // fork: a Q8_0 shared expert beside other routed types runs in the same launch (mul_mat_vec_q_moe_mix; Qwen4: IQ4_XS routed)
            (weight->type != shared_weight->type && (mix_off || !ggml_cuda_moe_mix_supported_fork(weight->type, shared_weight->type))) ||
            weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || (weight->type == shared_weight->type && weight->nb[1] != shared_weight->nb[1]) || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    // fork: a matmul of the expert cache chain carries the expert ids and the table id -> block (GGML_FORK_MMID_SRC_TABLE, GGML_FORK_MMID_SRC_AUX, set by the graph). Gate and up of a chain share both, so an expert
    // sits in the same block of the two tensors and the fused kernel reads them at one offset; the fused call hands it the ids and the table. Without that pair (the CPU chain's
    // skip table: GGML_FORK_MMID_SRC_TABLE alone) or with two different ones there is no fusion. --moe chain-fuse=0 keeps the chain as two matmuls.
    static const bool no_chain_fuse = getenv("GGML_CUDA_NO_CHAIN_FUSE") != nullptr;
    if (up->src[GGML_FORK_MMID_SRC_TABLE] != gate->src[GGML_FORK_MMID_SRC_TABLE] || up->src[GGML_FORK_MMID_SRC_AUX] != gate->src[GGML_FORK_MMID_SRC_AUX] || (up->src[GGML_FORK_MMID_SRC_TABLE] == nullptr) != (up->src[GGML_FORK_MMID_SRC_AUX] == nullptr) || (up->src[GGML_FORK_MMID_SRC_AUX] != nullptr && no_chain_fuse)) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (up->src[0]->type != gate->src[0]->type || !ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    // fork: slot 1 is a hint only on a MUL_MAT; on a MUL_MAT_ID it is our "ids may be -1" flag (the GLU rows of skipped experts stay unwritten, and only down
    // reads them, with the same -1 ids, then zeroes its own output in ggml_cuda_mul_mat_id_begin)
    const auto hinted = [](const ggml_tensor * t) { return t->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(t, 1) != GGML_HINT_NONE; };
    if (hinted(up) || hinted(gate)) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    // fork: graph_optimize asks too, before the views are set up: a view takes its source's buffer, and one with none yet is a compute tensor (refused)
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        if (!x->view_src) {
            return false;
        }
        ggml_backend_buffer_t buf = x->buffer ? x->buffer : x->view_src->buffer;
        return !buf || (ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_COMPUTE && ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(buf, x));
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? (up->src[GGML_FORK_MMID_SRC_AUX] ? up->src[GGML_FORK_MMID_SRC_AUX]->ne[1] : x_up->ne[2]) : y->ne[2]*y->ne[3];   // fork: a table: the kernel's grid runs over the experts, not the pool's blocks
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type == GGML_TYPE_Q8_0 || set_rows->type == GGML_TYPE_Q4_0) {
        // fork: a q8_0 / q4_0 cache (rope.cu stages the roped head row and quantizes it as set-rows.cu does; tbq3_0 needs its rotation and stays unfused):
        // an F32 rope only (an F16 / BF16 rope's output is rounded before the unfused set_rows quantizes it), normal or neox, whole blocks per head row,
        // the row in shared memory
        const int qmode = ((const int32_t *) rope->op_params)[2];
        if (rope->type != GGML_TYPE_F32 || rope->src[0]->type != GGML_TYPE_F32 ||
            (qmode != GGML_ROPE_TYPE_NORMAL && qmode != GGML_ROPE_TYPE_NEOX) ||
            rope->ne[0] % QK8_0 != 0 || rope->ne[0] > 4096) {
            return false;
        }
    } else if (set_rows->type == GGML_TYPE_F8_E4M3) {
        // fork: an f8_e4m3 cache: each value converted as set-rows.cu does (saturating e4m3), from an F32 rope only (an F16 / BF16 rope's output is
        // rounded before the unfused set_rows converts it). No Hadamard chain: the KV cache turns the rotation on for block types only (ggml_is_quantized).
        if (rope->type != GGML_TYPE_F32 || rope->src[0]->type != GGML_TYPE_F32) {
            return false;
        }
    } else if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

// fork: once per cache type, that the rotated chain fused (a real run shows it in the log)
static void ggml_cuda_fuse_rope_hdmd_log_fork(const ggml_tensor * set_rows) {
    static bool said[GGML_TYPE_COUNT] = {};
    if (!said[set_rows->type]) {
        said[set_rows->type] = true;
        GGML_LOG_INFO("%s: rope + Hadamard + set_rows fused into a %s cache\n", __func__, ggml_type_name(set_rows->type));
    }
}

// fork: ROPE + RESHAPE + MUL_MAT(Hadamard) + RESHAPE + VIEW + SET_ROWS into a q8_0 / q4_0 / tbq3_0 cache: the rotation a quantized cache turns on
// (llama_mul_mat_hadamard) runs on the staged row of the fused rope kernel (rope.cu, rope_hadamard_row). Returns its size, 0 when it does not fuse.
static int ggml_cuda_fuse_rope_hdmd_n_rot(const ggml_tensor * rope, const ggml_tensor * rs1, const ggml_tensor * mm, const ggml_tensor * rs2,
                                          const ggml_tensor * view, const ggml_tensor * set_rows) {
    if (rope->op != GGML_OP_ROPE || rs1->op != GGML_OP_RESHAPE || mm->op != GGML_OP_MUL_MAT || rs2->op != GGML_OP_RESHAPE ||
        view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return 0;
    }
    if (rs1->src[0] != rope || mm->src[1] != rs1 || rs2->src[0] != mm || view->src[0] != rs2 || set_rows->src[0] != view) {
        return 0;
    }
    if (set_rows->type != GGML_TYPE_Q8_0 && set_rows->type != GGML_TYPE_Q4_0 && set_rows->type != GGML_TYPE_TBQ3_0) {
        return 0;
    }
    if (!ggml_cuda_op_mul_mat_use_fwht(mm)) {   // the unfused rotation is fwht.cu's: the fused one matches it bit for bit
        return 0;
    }
    const int n_rot = (int) mm->src[0]->ne[0];
    if (n_rot < 64 || n_rot > 512 || (n_rot & (n_rot - 1)) != 0 || rope->ne[0] % n_rot != 0 || !ggml_is_contiguous(rope)) {
        return 0;
    }
    if (set_rows->type == GGML_TYPE_TBQ3_0) {   // ggml_cuda_should_fuse_rope_set_rows takes q8_0 / q4_0; tbq3_0 blocks hold QK_TBQ3_0 values
        const int qmode = ((const int32_t *) rope->op_params)[2];
        if (rope->type != GGML_TYPE_F32 || rope->src[0]->type != GGML_TYPE_F32 || (qmode != GGML_ROPE_TYPE_NORMAL && qmode != GGML_ROPE_TYPE_NEOX) ||
            rope->ne[0] % QK_TBQ3_0 != 0 || rope->ne[0] > 4096 || rope->src[0]->ne[3] != 1 || set_rows->src[1]->type != GGML_TYPE_I64 ||
            !ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
            return 0;
        }
        return n_rot;
    }
    return ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows) ? n_rot : 0;
}

// fork: the query of a quantized cache: ROPE + RESHAPE + MUL_MAT(Hadamard) + RESHAPE, rotated rope rows written as f32 into the MUL_MAT (rope.cu,
// ggml_cuda_op_rope_hdmd_f32_fork). Returns the rotation size, 0 when it does not fuse.
static int ggml_cuda_fuse_rope_hdmd_q_fork(const ggml_tensor * rope, const ggml_tensor * rs1, const ggml_tensor * mm, const ggml_tensor * rs2) {
    if (rope->op != GGML_OP_ROPE || rs1->op != GGML_OP_RESHAPE || mm->op != GGML_OP_MUL_MAT || rs2->op != GGML_OP_RESHAPE ||
        rs1->src[0] != rope || mm->src[1] != rs1 || rs2->src[0] != mm || !ggml_cuda_op_mul_mat_use_fwht(mm)) {
        return 0;
    }
    const int n_rot = (int) mm->src[0]->ne[0];
    const int mode  = ((const int32_t *) rope->op_params)[2];
    if (n_rot < 64 || n_rot > 512 || (n_rot & (n_rot - 1)) != 0 || rope->ne[0] % n_rot != 0 || rope->ne[0] > 4096 || !ggml_is_contiguous(rope) ||
        !ggml_is_contiguous(mm) || rope->type != GGML_TYPE_F32 || rope->src[0]->type != GGML_TYPE_F32 || rope->src[0]->ne[3] != 1 ||
        (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX)) {
        return 0;
    }
    return n_rot;
}

// fork: the value of a quantized cache: MUL_MAT(Hadamard) + RESHAPE + VIEW + SET_ROWS, no rope (rope.cu, ggml_cuda_op_hdmd_set_rows_fork). Returns the rotation size.
static int ggml_cuda_fuse_hdmd_set_rows_v_fork(const ggml_tensor * mm, const ggml_tensor * rs2, const ggml_tensor * view, const ggml_tensor * set_rows) {
    if (mm->op != GGML_OP_MUL_MAT || rs2->op != GGML_OP_RESHAPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS ||
        rs2->src[0] != mm || view->src[0] != rs2 || set_rows->src[0] != view || !ggml_cuda_op_mul_mat_use_fwht(mm)) {
        return 0;
    }
    if (set_rows->type != GGML_TYPE_Q8_0 && set_rows->type != GGML_TYPE_Q4_0 && set_rows->type != GGML_TYPE_TBQ3_0) {
        return 0;
    }
    const int n_rot = (int) mm->src[0]->ne[0];
    const int qk    = set_rows->type == GGML_TYPE_TBQ3_0 ? QK_TBQ3_0 : QK8_0;
    if (n_rot < 64 || n_rot > 512 || (n_rot & (n_rot - 1)) != 0 || rs2->ne[0] % n_rot != 0 || rs2->ne[0] % qk != 0 || rs2->ne[0] > 4096 || rs2->ne[3] != 1 ||
        mm->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm->src[1]) || set_rows->src[1]->type != GGML_TYPE_I64 ||
        !ggml_is_contiguous(view) || view->ne[0] != rs2->ne[0] * rs2->ne[1]) {
        return 0;
    }
    return n_rot;
}

// a BF16 rope written as F32 (flash attention reads Q as F32)
static bool ggml_cuda_should_fuse_rope_cpy(const ggml_tensor * rope, const ggml_tensor * cpy) {
    if (rope->op != GGML_OP_ROPE || cpy->op != GGML_OP_CPY || cpy->src[0] != rope) {
        return false;
    }

    // fork: f32 to f16 too, the keys of a picture network
    const bool to_half = rope->src[0]->type == GGML_TYPE_F32 && rope->type == GGML_TYPE_F32 && cpy->type == GGML_TYPE_F16;
    if (!to_half && (rope->src[0]->type != GGML_TYPE_BF16 || rope->type != GGML_TYPE_BF16 || cpy->type != GGML_TYPE_F32)) {
        return false;
    }

    // the kernel writes cpy with the strides of rope
    if (!ggml_is_contiguous(rope) || !ggml_is_contiguous(cpy)) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    return mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX ||
           mode == GGML_ROPE_TYPE_MROPE  || mode == GGML_ROPE_TYPE_IMROPE;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    // x is F32 or BF16, the norm weight is F32
    const ggml_type     type    = rms_norm->src[0]->type;
    const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->type != type ||
        mul_src->type != GGML_TYPE_F32 || mul->type != type || rope->type != type) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    // the fused kernel does not write rms_norm or mul, so they cannot be the weight or the freq factors
    if (mul->src[0] == mul->src[1]) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (rope->src[i] == rms_norm || rope->src[i] == mul) {
            return false;
        }
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// the fused mat-vec kernels read a bias with the element strides of the result
static bool ggml_cuda_bias_has_dst_strides(const ggml_tensor * bias, const ggml_tensor * dst) {
    const size_t ts_bias = ggml_type_size(bias->type);
    const size_t ts_dst  = ggml_type_size(dst->type);
    if (bias->nb[0] != ts_bias || dst->nb[0] != ts_dst) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (bias->nb[i] / ts_bias != dst->nb[i] / ts_dst) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                          const int           node_idx,
                                          const int           node_count,
                                          const int *         out_nodes,
                                          const int           out_count,
                                          const ggml_tensor * may_alias,
                                          const bool          check_inputs) {
    bool is_ok = true;

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                // fork: a SET_ROWS's destination (src[2]) is written in place by design; the KV cache's layer tensors are views of the pooled buffer, not
                // leaves (GGML_OP_NONE), so it read as an overlap and every store fusion was refused (rope + set_rows, the rotation chains: MiMo decode)
                if (src_idx == 2 && cgraph->nodes[j]->op == GGML_OP_SET_ROWS) {
                    continue;
                }
                // src[1] of a CPY is the tensor it writes to, not an input
                if (!src || (src->op == GGML_OP_NONE && (!check_inputs || !src->buffer)) || src == may_alias ||
                    (may_alias && src->data == may_alias->data && src->type == may_alias->type &&
                     ggml_nbytes(src) == ggml_nbytes(may_alias) && ggml_is_contiguous(src) && ggml_is_contiguous(may_alias)) ||
                    (cgraph->nodes[j]->op == GGML_OP_CPY && src_idx == 1)) {
                    continue;
                }

                if (ggml_cuda_tensors_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. fork: asked through ggml_can_fuse_subgraph_ext, which has no node limit (ggml_can_fuse_subgraph takes 31: Hunyuan 4 routes each
// token to 16 experts and ran its sum node by node); the kernel loops over any number
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 64;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    const ggml_tensor * weighted     = nullptr;   // fork: the last MUL (experts times router weight), never written when fused
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS || (n_expert_used > 15 && !ggml_cuda_fuse_on_fork("sum-many"))) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    !((candidate->ne[1] == n_tokens && candidate->ne[2] == 1 && candidate->nb[1] == weighted->nb[2]) ||
                      (candidate->ne[1] == 1 && candidate->ne[2] == n_tokens && candidate->nb[2] == weighted->nb[2] && ggml_cuda_fuse_on_fork("sum-rows"))) || candidate->ne[3] != 1 ||   // fork: also [n, 1, tokens]
                    candidate->nb[0] != weighted->nb[0] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1]*previous->ne[2] != n_tokens || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    std::vector<int> idxs(node_count);
    for (int k = 0; k < node_count; ++k) { idxs[k] = node_idx + k; }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs.data(), node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.weighted     = weighted;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


const char * ggml_cuda_fuse_no_kernel_fork(const ggml_tensor * a, const ggml_tensor * b, const ggml_tensor * out) {
    if (out->op == GGML_OP_SET_ROWS) {
        return a->ne[2] >= 128 ? "by choice: a pass of 128 or more tokens keeps its order, which was measured to be faster" : nullptr;
    }
    if (a->op == GGML_OP_SSM_SCAN) {   // as in ggml_cuda_try_ssm_scan_cache_fusion
        if (a->src[3]->nb[1] != sizeof(float)) { return "Mamba 1: its kernel does not write the state"; }
        return a->src[1]->ne[3] != 1 ? "by choice: several sequences, one may read a state that another writes" : nullptr;
    }
    if (a->op == GGML_OP_NORM) {
        const ggml_tensor * w = out->src[0] == a ? out->src[1] : out->src[0];
        return w && !ggml_is_vector(w) ? "a layer norm with a weight of its own for each head" : nullptr; // none: what follows the norm takes it alone
    }
    if (a->op != GGML_OP_MUL_MAT && a->op != GGML_OP_MUL_MAT_ID) {
        return nullptr;
    }
    if (out->op == GGML_OP_GLU) {
        const ggml_glu_op op = ggml_get_glu_op(out);
        if (op != GGML_GLU_OP_SWIGLU && op != GGML_GLU_OP_GEGLU && op != GGML_GLU_OP_SWIGLU_OAI && op != GGML_GLU_OP_SWIGLU_CLAMP) { return "a gate function that no kernel has"; }
        if (b && (b->op == GGML_OP_MUL_MAT || b->op == GGML_OP_MUL_MAT_ID) && b->src[0]->type != a->src[0]->type &&
            !ggml_cuda_gate_up_pair_fork(b, a)) { return "gate and up in different quantizations"; }
    }
    const int           device = ggml_cuda_get_device();
    const int           cc     = ggml_cuda_info().devices[device].cc;
    const bool          is_id  = a->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * w      = a->src[0];
    const int64_t       ncols  = is_id ? a->src[1]->ne[2] : a->src[1]->ne[1];
    const bool          bias   = b == nullptr || out->src[0] != a;
    if (!ggml_is_quantized(w->type)) {
        return ncols > 1 ? "weights that are not quantized: for one row only" : nullptr;
    }
    if (bias) {
        return ncols > 1 ? "with a bias: for one row only" : nullptr;
    }
    if (!ggml_cuda_should_fuse_mul_mat(b, a, out)) {
        return nullptr;
    }
    extern int ggml_cuda_mmvq_gate_max_cols_fork();   // mmvq.cu
    if (is_id ? ncols <= get_mmvq_mmid_max_batch(w->type, cc) : ggml_cuda_should_use_mmvq(w->type, cc, ncols)) {
        return !is_id && ncols > ggml_cuda_mmvq_gate_max_cols_fork() ? "more rows than the fused vector kernel takes, fewer than the matrix kernel needs" : nullptr;
    }
    if (!is_id && ggml_cuda_should_use_mmq_few(w, b->src[1], nullptr, b, cc)) {
        return "by choice: the kernel for few rows is faster";
    }
    if (ggml_cuda_mmq_needs_fallback(w->ne[1])) {
        return "the rows of the weight do not fill whole tiles";
    }
    const int64_t nch = is_id ? (b->src[GGML_FORK_MMID_SRC_AUX] ? b->src[GGML_FORK_MMID_SRC_AUX]->ne[1] : w->ne[2]) : b->src[1]->ne[2]*b->src[1]->ne[3];
    return !ggml_cuda_mmq_fusion_is_efficient(w->type, ggml_prec_get_src(b, 1), w->ne[1], ncols, nch, device) ? "by choice: the tiles of this pass would stay half empty" : nullptr;
}

// fork: out is written over s other than number for number at the same place: one kernel would read what it has written
static bool ggml_cuda_overlaps_shifted_fork(const ggml_tensor * out, const ggml_tensor * s) {
    return ggml_cuda_tensors_overlap(out, s) && !(out->data == s->data && out->type == s->type && ggml_nbytes(out) == ggml_nbytes(s) && ggml_is_contiguous(out) && ggml_is_contiguous(s));
}

// fork: a norm in groups (or with its rows in another shape), a RESHAPE of it and its weight: the kernel takes the weight in the norm's shape
static bool ggml_cuda_norm_reshape_fork(const ggml_cgraph * cgraph, int i) {
    if (i + 2 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_RMS_NORM || cgraph->nodes[i + 1]->op != GGML_OP_RESHAPE || cgraph->nodes[i + 2]->op != GGML_OP_MUL) {
        return false;
    }
    const ggml_op ops[] = { GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL };
    const int out = i + 2;
    const ggml_tensor * a = cgraph->nodes[i], * r = cgraph->nodes[i + 1], * m = cgraph->nodes[i + 2], * w = m->src[0] == r ? m->src[1] : m->src[0];
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out, 1) || r->src[0] != a || w == r || a->src[0]->type != a->type || m->type != a->type ||
            (a->type != GGML_TYPE_F32 && a->type != GGML_TYPE_BF16) || a->src[0]->nb[0] != ggml_type_size(a->type) || !ggml_is_contiguous(a) || !ggml_is_contiguous(m)) {
        return false;
    }
    const int64_t groups = r->ne[0] / a->ne[0];
    return ggml_are_same_shape(m, r) && w->type == GGML_TYPE_F32 && ggml_is_vector(w) && ggml_is_contiguous(w) && w->ne[0] == r->ne[0] && groups >= 1 && groups*a->ne[0] == r->ne[0] &&
        (groups == 1 || a->ne[1] == groups) && !ggml_cuda_overlaps_shifted_fork(m, a->src[0]) && !ggml_cuda_tensors_overlap(m, w) && ggml_cuda_fuse_on_fork("norm-reshape");
}

// fork: a short convolution and its silu with views between them: of the convolution (the same elements in another shape) or of other results, which compute nothing. A pass split
// by tokens over two cards has both kinds. Returns the index of the silu, -1: not fused
static int ggml_cuda_conv_silu_fork(const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * a = cgraph->nodes[i];
    if (a->op != GGML_OP_SSM_CONV || (a->type != GGML_TYPE_F32 && a->type != GGML_TYPE_BF16) || !ggml_is_contiguous(a)) {
        return -1;
    }
    const auto is_view = [](const ggml_tensor * t) { return t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE; };
    int j = i + 1;
    while (j < cgraph->n_nodes && is_view(cgraph->nodes[j])) { j++; }
    if (j == i + 1 || j >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * b = cgraph->nodes[j];
    if (b->op != GGML_OP_UNARY || ggml_get_unary_op(b) != GGML_UNARY_OP_SILU || b->type != a->type || !ggml_is_contiguous(b) || ggml_nelements(b) != ggml_nelements(a)) {
        return -1;
    }
    // from the silu back to the convolution: every step has one reader, all elements and their order
    const ggml_tensor * t = b->src[0];
    for (int k = j - 1; ; k--) {
        while (k >= i && cgraph->nodes[k] != t) { k--; }
        if (k < i || ggml_node_get_use_count(cgraph, k) != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return -1;
        }
        if (k == i) {
            break;
        }
        if ((t->op != GGML_OP_RESHAPE && t->op != GGML_OP_VIEW) || t->data != a->data || !ggml_is_contiguous(t) || ggml_nelements(t) != ggml_nelements(a)) {
            return -1;
        }
        t = t->src[0];
    }
    const bool reshape = j == i + 2 && cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE;
    return ggml_cuda_check_fusion_memory_ranges(cgraph, i, j - i + 1, &j, 1) && ggml_cuda_fuse_on_fork(reshape ? "conv-reshape" : "conv-views") ? j : -1;
}

// fork: a short convolution, its bias and its silu with views of other results between them, which compute nothing. Returns the index of the silu, -1: not fused
static int ggml_cuda_conv_bias_silu_fork(const ggml_cgraph * cgraph, int i, int & add) {
    const auto is_view = [](const ggml_tensor * t) { return t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE; };
    const auto next = [&](int k) { for (k++; k < cgraph->n_nodes && is_view(cgraph->nodes[k]); k++) {} return k; };
    const auto own  = [&](int k) { return ggml_node_get_use_count(cgraph, k) == 1 && !(cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT); };
    const ggml_tensor * a = cgraph->nodes[i];
    if (a->op != GGML_OP_SSM_CONV || (a->type != GGML_TYPE_F32 && a->type != GGML_TYPE_BF16) || !ggml_is_contiguous(a) || !own(i)) {
        return -1;
    }
    add = next(i);
    const int silu = add < cgraph->n_nodes ? next(add) : add;
    if (silu >= cgraph->n_nodes || silu == i + 2 || cgraph->nodes[add]->op != GGML_OP_ADD || !own(add)) {
        return -1;
    }
    const ggml_tensor * s = cgraph->nodes[add], * b = s->src[0] == a ? s->src[1] : s->src[0], * u = cgraph->nodes[silu];
    return (s->src[0] == a || s->src[1] == a) && b != a && b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) && ggml_nelements(b) == a->ne[0] && b->ne[0] == a->ne[0] &&
        s->type == a->type && ggml_is_contiguous(s) && u->op == GGML_OP_UNARY && ggml_get_unary_op(u) == GGML_UNARY_OP_SILU && u->src[0] == s && u->type == a->type && ggml_is_contiguous(u) &&
        !ggml_cuda_tensors_overlap(u, b) && ggml_cuda_check_fusion_memory_ranges(cgraph, i, silu - i + 1, &silu, 1) && ggml_cuda_fuse_on_fork("conv-views") ? silu : -1;
}

// fork: a matmul of one row, a RESHAPE of it and a bias of as many elements
static bool ggml_cuda_bias_reshape_fork(const ggml_cgraph * cgraph, int i) {
    const ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD };
    const int out = i + 2;
    if (i + 2 >= cgraph->n_nodes || !ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out, 1) || ggml_cuda_fuse_waits_fork(cgraph, i, i + 2)) {
        return false;
    }
    const ggml_tensor * a = cgraph->nodes[i], * r = cgraph->nodes[i + 1], * s = cgraph->nodes[i + 2], * b = s->src[0] == r ? s->src[1] : s->src[0];
    return r->src[0] == a && b != r && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && s->type == GGML_TYPE_F32 && ggml_are_same_shape(s, r) && ggml_are_same_shape(b, r) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(s) && !ggml_cuda_tensors_overlap(s, a->src[1]) && !ggml_cuda_overlaps_shifted_fork(s, b) &&
        (ggml_cuda_should_fuse_mul_mat_vec_f(a) || ggml_cuda_should_fuse_mul_mat_vec_q(a)) && ggml_cuda_fuse_on_fork("bias-reshape");
}

// fork: an activation, a RESHAPE of it, then the product it gates. The elements keep their order
static bool ggml_cuda_act_reshape_fork(const ggml_cgraph * cgraph, int i, ggml_op first, ggml_op then) {
    if (i + 2 >= cgraph->n_nodes || cgraph->nodes[i]->op != first || cgraph->nodes[i + 1]->op != GGML_OP_RESHAPE || cgraph->nodes[i + 2]->op != then) {
        return false;
    }
    const ggml_op ops[] = { first, GGML_OP_RESHAPE, then };
    const int out = i + 2;
    const ggml_tensor * a = cgraph->nodes[i], * r = cgraph->nodes[i + 1], * b = cgraph->nodes[i + 2];
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out, 1) || r->src[0] != a || !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || a->type != b->type ||
            (a->type != GGML_TYPE_F32 && a->type != GGML_TYPE_BF16)) {
        return false;
    }
    const ggml_unary_op op = ggml_get_unary_op(a);
    const ggml_tensor * other = b->src[0] == r ? b->src[1] : b->src[0];
    return (op == GGML_UNARY_OP_SILU || op == GGML_UNARY_OP_SIGMOID || op == GGML_UNARY_OP_SOFTPLUS) && other != r && a->src[0]->type == a->type && ggml_is_contiguous(a->src[0]) &&
        other->type == a->type && ggml_is_contiguous_1(other) && ggml_are_same_shape(other, r) && ggml_are_same_shape(r, b) &&
        !ggml_cuda_overlaps_shifted_fork(b, a->src[0]) && !ggml_cuda_overlaps_shifted_fork(b, other) && ggml_cuda_fuse_on_fork("act-reshape");
}

static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            // mmvq quantizes src1 into a pool buffer before the matmul writes, so the output may overlap src1
            const bool src1_quantized = !ggml_cuda_should_fuse_mul_mat_vec_f(ffn_up, ffn_gate) && ggml_cuda_should_fuse_mul_mat_vec_q_gate(ffn_up);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, src1_quantized ? ffn_up->src[1] : nullptr);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_cpy_ops      = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_CPY };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_cpy_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * cpy      = cgraph->nodes[node_idx + 3];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) && ggml_cuda_should_fuse_rope_cpy(rope, cpy)) {
            // the cpy is allocated after the rope, it may reuse an input that only the fused nodes read (e.g. pos)
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, nullptr, true);
        }
        return false;
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            // a block reads its row before it writes it, so the output may be the norm input itself but must not overlap it otherwise
            const ggml_tensor * x = rms_norm->src[0];
            const bool x_in_place = x->data == rope->data && ggml_are_same_stride(x, rope);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, x_in_place ? x : nullptr);
        }
        return false;
    }

    // fork: the rotated chains into a quantized cache (ggml_cuda_fuse_rope_hdmd_n_rot)
    std::initializer_list<enum ggml_op> rope_hdmd_set_rows_ops = { GGML_OP_ROPE, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_hdmd_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_RESHAPE, GGML_OP_MUL_MAT,
                                                                                GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };
    if (is_equal(rope_hdmd_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 5 })) {
        const ggml_tensor * const * n = cgraph->nodes + node_idx;
        if (ggml_cuda_fuse_rope_hdmd_n_rot(n[0], n[1], n[2], n[3], n[4], n[5])) {
            int out_nodes[] = { node_idx + 5 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }
    if (is_equal({ GGML_OP_ROPE, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_RESHAPE }, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * const * n = cgraph->nodes + node_idx;
        if (ggml_cuda_fuse_rope_hdmd_q_fork(n[0], n[1], n[2], n[3])) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }
    if (is_equal({ GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * const * n = cgraph->nodes + node_idx;
        if (ggml_cuda_fuse_hdmd_set_rows_v_fork(n[0], n[1], n[2], n[3])) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }
    if (is_equal(rms_norm_mul_rope_hdmd_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 7 })) {
        const ggml_tensor * const * n = cgraph->nodes + node_idx;
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}}) && ggml_cuda_should_fuse_rms_norm_mul_rope(n[0], n[1], n[2]) &&
            ggml_cuda_fuse_rope_hdmd_n_rot(n[2], n[3], n[4], n[5], n[6], n[7])) {
            int out_nodes[] = { node_idx + 7 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rope_cpy_ops = { GGML_OP_ROPE, GGML_OP_CPY };

    if (is_equal(rope_cpy_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rope = cgraph->nodes[node_idx];
        const ggml_tensor * cpy  = cgraph->nodes[node_idx + 1];

        // normal rope stores a pair of F32 values with one 8-byte store
        const bool aligned = ((const int32_t *) rope->op_params)[2] != GGML_ROPE_TYPE_NORMAL || ggml_cuda_is_aligned(cpy, 2*sizeof(float));

        if (ggml_cuda_should_fuse_rope_cpy(rope, cpy) && aligned) {
            // the cpy is allocated after the rope, it may reuse an input that only the rope reads (e.g. pos)
            int out_nodes[] = { node_idx + 1 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, nullptr, true);
        }
        return false;
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == scale_out->type &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    std::initializer_list<enum ggml_op> hc_post_gate_ops_3 = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops_3, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == scale_out->type &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if ((ssm_conv->type != GGML_TYPE_F32 && ssm_conv->type != GGML_TYPE_BF16) || silu->type != ssm_conv->type) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if ((ssm_conv->type != GGML_TYPE_F32 && ssm_conv->type != GGML_TYPE_BF16) || add->type != ssm_conv->type ||
            silu->type != ssm_conv->type) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// ggml_cast: a CPY that is its own src[1]
static bool ggml_cuda_is_cast(const ggml_tensor * t) {
    return t->op == GGML_OP_CPY && t->src[1] == t;
}

// fork: GGML_CUDA_CONV_TILES (--moe conv-tiles): 0: a pass of more than 32 tokens runs the conv state's nodes one by one, as before upstream #34386; 1: upstream's rule, the form
// a pass on one card builds; 2: also the form of a pass in token ranges on several cards (ggml_cuda_try_fuse_ssm_conv_range_fork)
static int ggml_cuda_conv_tiles_fork() {
    static const int v = getenv("GGML_CUDA_CONV_TILES") ? atoi(getenv("GGML_CUDA_CONV_TILES")) : 2;
    return v;
}

// conv history of a recurrent layer (build_conv_state_replay):
// GET_ROWS(hist, cols) -> CONCAT(win, x) -> the store (VIEW, RESHAPE, VIEW, CPY) -> TRANSPOSE -> CONT -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_hist(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * win   = nd[0];
    const ggml_tensor * cat   = nd[1];
    const ggml_tensor * tail  = nd[2];
    const ggml_tensor * store = nd[4];
    const ggml_tensor * conv  = nd[8];
    ggml_tensor *       silu  = nd[9];

    const ggml_tensor * hist = win->src[0];
    const ggml_tensor * cols = win->src[1];
    const ggml_tensor * x    = cat->src[1];
    const ggml_tensor * w    = conv->src[1];

    if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
        nd[5]->src[0] != tail || nd[5]->src[1] != store || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] ||
        conv->src[0] != nd[7] || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const int64_t C      = cat->ne[0];
    const int64_t n_conv = win->ne[1];
    const int64_t n_t    = x->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_dst  = tail->ne[1];

    for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || (n_t > 32 && !ggml_cuda_conv_tiles_fork()) || cat->ne[3] != 1 ||
        hist->ne[0] != C || hist->ne[2] != S || cols->ne[0] != n_conv || cols->ne[1] != S || cols->nb[0] != sizeof(int32_t) ||
        x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
        silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_dst columns; past 64 tokens tile 0 writes the store, so n_dst must not need window columns
    if (n_dst < 1 || n_dst > n_conv + n_t || (n_t > 64 && n_dst > n_t) || tail->ne[0] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] ||
        tail->nb[2] != cat->nb[2] || tail->view_offs != (size_t) (n_conv + n_t - n_dst)*cat->nb[1] || !ggml_are_same_shape(tail, store)) {
        return 0;
    }

    // the store views are views of the history outside the group
    const int     idxs[]    = { i, i + 1, i + 2, i + 5, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[5], ops[6], ops[7], ops[8], ops[9] };
    const int     outs[]    = { i + 5, i + 9 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 8, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the history itself
    if (hist->data != store->data || hist->nb[1] != store->nb[1] || hist->nb[2] != store->nb[2]) {
        return 0;
    }
    for (const ggml_tensor * src : { hist, cols, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != hist && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state<float> args = {};
    args.state    = (const float *) hist->data;
    args.state_sc = 1;
    args.state_sj = hist->nb[1]/sizeof(float);
    args.state_ss = hist->nb[2]/sizeof(float);
    args.cols     = (const int32_t *) cols->data;
    args.cols_ss  = cols->nb[1]/sizeof(int32_t);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = 1;
    args.store_sj = store->nb[1]/sizeof(float);
    args.store_ss = store->nb[2]/sizeof(float);
    args.n_dst    = n_dst;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

// conv state of a recurrent layer without rollback (build_conv_state):
// CONCAT(state, x^T) -> the store (VIEW, VIEW, CPY) -> SSM_CONV -> SILU
// if x is not F32, a cast of the state to the type of x comes first
static int ggml_cuda_try_fuse_ssm_conv_state(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    const int n_cast = ggml_cuda_is_cast(cgraph->nodes[i]) ? 1 : 0;
    const int j      = i + n_cast; // the CONCAT
    if (j + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[j + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + j;

    const ggml_tensor * cat   = nd[0];
    const ggml_tensor * tail  = nd[1];
    const ggml_tensor * store = nd[2];
    const ggml_tensor * conv  = nd[4];
    ggml_tensor *       silu  = nd[5];

    const ggml_tensor * state_x = cat->src[0]; // the state as the type of x
    const ggml_tensor * state   = n_cast ? state_x->src[0] : state_x;
    const ggml_tensor * xt      = cat->src[1];
    const ggml_tensor * w       = conv->src[1];

    if ((n_cast && state_x != cgraph->nodes[i]) || ggml_get_op_params_i32(cat, 0) != 0 || xt->op != GGML_OP_TRANSPOSE ||
        tail->src[0] != cat || tail->view_src != cat || nd[3]->src[0] != tail || nd[3]->src[1] != store || conv->src[0] != cat ||
        silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const ggml_tensor * x = xt->src[0];

    const int64_t n_conv = state->ne[0];
    const int64_t C      = cat->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_t    = x->ne[1];

    // the state and the store are F32, x and the conv F32 or BF16
    const ggml_type type_x = x->type;
    if (type_x != GGML_TYPE_F32 && type_x != GGML_TYPE_BF16) {
        return 0;
    }
    for (const ggml_tensor * t : { state, store, w }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { state_x, x, cat, tail, conv, (const ggml_tensor *) silu }) {
        if (t->type != type_x || t->nb[0] != ggml_type_size(type_x)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || (n_t > 32 && !ggml_cuda_conv_tiles_fork()) || cat->ne[3] != 1 ||
        state->ne[1] != C || state->ne[2] != S || x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) ||
        !ggml_is_contiguous(silu) || silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_conv columns of each channel, one row of the state per seq
    if (tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
        tail->view_offs != (size_t) n_t*ggml_type_size(type_x) || store->ne[0] != n_conv*C || store->ne[1] != S || store->ne[2] != 1 || store->ne[3] != 1) {
        return 0;
    }

    // the group: the cast if there is one, and the nodes above except the cell, a view of the state outside the group
    int     idxs[n];
    ggml_op ops_ext[n];
    int     n_sub = 0;
    if (n_cast) {
        idxs[n_sub]      = i;
        ops_ext[n_sub++] = GGML_OP_CPY;
    }
    for (const int k : { 0, 1, 3, 4, 5 }) {
        idxs[n_sub]      = j + k;
        ops_ext[n_sub++] = ops[k];
    }
    const int outs[] = { j + 3, j + 5 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the state itself; or the state is a copy of the cell
    // (qwen4exp reads it with GET_ROWS): then it must not overlap the store
    if (state->nb[1] != n_conv*sizeof(float) || (state->data == store->data ? state->nb[2] != store->nb[1] : ggml_cuda_tensors_overlap(state, store))) {
        return 0;
    }
    for (const ggml_tensor * src : { state, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != state && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    const auto launch = [&](auto type_tag) {
        using T = decltype(type_tag);
        ggml_cuda_ssm_conv_state<T> args = {};
        args.state    = (const float *) state->data;
        args.state_sc = n_conv;
        args.state_sj = 1;
        args.state_ss = state->nb[2]/sizeof(float);
        args.x        = (const T *) x->data;
        args.x_st     = x->nb[1]/sizeof(T);
        args.x_ss     = x->nb[2]/sizeof(T);
        args.store    = (float *) store->data;
        args.store_sc = n_conv;
        args.store_sj = 1;
        args.store_ss = store->nb[1]/sizeof(float);
        args.n_dst    = n_conv;
        ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    };
    switch (type_x) {
        case GGML_TYPE_F32:  launch(float{});       break;
        case GGML_TYPE_BF16: launch(nv_bfloat16{}); break;
        default: GGML_ABORT("unsupported type %s", ggml_type_name(type_x));
    }
    return n_cast + n - 1;
}

// fork: the conv of a token range on one of several cards: CONCAT(window, x^T) -> SSM_CONV -> SILU. The next range's window and what the memory keeps are taken from x by the graph
// (llama_ds_conv_tail_fork), so the conv alone reads the joined input and nothing is stored here
static int ggml_cuda_try_fuse_ssm_conv_range_fork(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    int c = i + 1;   // the kernel's weight can be a RESHAPE node in front of the conv
    while (c < cgraph->n_nodes && ggml_op_is_empty(cgraph->nodes[c]->op)) { ++c; }
    const int     idxs[] = { i, c, c + 1 };
    const ggml_op ops[]  = { GGML_OP_CONCAT, GGML_OP_SSM_CONV, GGML_OP_UNARY };
    const int     outs[] = { c + 1 };
    if (ggml_cuda_conv_tiles_fork() != 2 || c + 2 > cgraph->n_nodes || cgraph->nodes[c]->op != GGML_OP_SSM_CONV || !ggml_can_fuse_subgraph_ext(cgraph, idxs, 3, ops, outs, 1)) {
        return 0;
    }
    const ggml_tensor * cat  = cgraph->nodes[i];
    const ggml_tensor * conv = cgraph->nodes[c];
    ggml_tensor *       silu = cgraph->nodes[c + 1];
    if (ggml_get_op_params_i32(cat, 0) != 0 || cat->src[1]->op != GGML_OP_TRANSPOSE || conv->src[0] != cat || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }
    const ggml_tensor * win = cat->src[0];
    const ggml_tensor * x   = cat->src[1]->src[0];
    const ggml_tensor * w   = conv->src[1];
    const int64_t C = cat->ne[1], S = cat->ne[2], n_t = x->ne[1];
    for (const ggml_tensor * t : { win, x, cat, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) { return 0; }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (win->ne[0] != 3 || win->ne[1] != C || win->ne[2] != S || win->nb[1] != 3*sizeof(float) || w->ne[0] != 4 || w->ne[1] != C || C % 128 != 0 || cat->ne[3] != 1 ||
            x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(silu) || silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    for (const ggml_tensor * src : { win, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src)) { return 0; }
    }
    ggml_cuda_ssm_conv_state<float> args = {};   // n_dst 0: no store
    args.state    = (const float *) win->data;
    args.state_sc = 3;
    args.state_sj = 1;
    args.state_ss = win->nb[2]/sizeof(float);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return c + 1 - i;
}

static const ggml_tensor * ggml_cuda_view_root(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

// index of t in nodes [lo, hi), -1 if none
static int ggml_cuda_node_idx(const ggml_cgraph * cgraph, const ggml_tensor * t, int lo, int hi) {
    for (int j = std::max(lo, 0); j < std::min(hi, cgraph->n_nodes); ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}


// fork: put a fuser's members right before node `anchor`, in the order `want` gives, whatever order the model built them in (a member may sit before
// or after the anchor, within `win` nodes). The nodes in between keep their order: those that read a member (directly, through a view, or through
// another such node) go after the members, the others before. Refused (graph unchanged) when a member reads a node that must stay after it, or when
// the move would put a read and a write of `state` (written in place by a member) in the other order. Returns the anchor's new index, -1 if refused.
// Rule (user 2026-12-12): a fuser that misses because of the op order is made to accept any order; every gather goes through here.
static int ggml_cuda_gather_dataflow_fork(ggml_cgraph * cgraph, const std::vector<ggml_tensor *> & want, int anchor, const ggml_tensor * state, int win = 128) {
    // GGML_CUDA_FUSE_ANY_ORDER=0: no reordering (the fusers then fire only where the model built their order): the before arm of the time pair
    static const bool on = !getenv("GGML_CUDA_FUSE_ANY_ORDER") || atoi(getenv("GGML_CUDA_FUSE_ANY_ORDER")) != 0;
    const int n = cgraph->n_nodes;
    if (!on) {
        int j = 0;   // the old rule: the members already in order, ending right before the anchor
        for (size_t q = 0; q < want.size(); ++q) { j = anchor - (int) want.size() + (int) q; if (j < 0 || cgraph->nodes[j] != want[q]) { return -1; } }
        return anchor;
    }
    int lo = anchor, hi = anchor;
    std::vector<int> at;
    for (ggml_tensor * t : want) {
        const int idx = ggml_cuda_node_idx(cgraph, t, anchor - win, std::min(n, anchor + win + 1));
        if (idx < 0 || std::find(at.begin(), at.end(), idx) != at.end()) {
            return -1;
        }
        at.push_back(idx);
        lo = std::min(lo, idx);
        hi = std::max(hi, idx);
    }
    if (lo == 0) {   // a split's first node names the split for the scheduler (cstream upload wait, staged expert upload): never moved
        return -1;
    }
    std::set<const ggml_tensor *> mem(want.begin(), want.end());
    std::set<const ggml_tensor *> after;   // members and everything in [lo, hi] that reads them
    const auto reads = [](const ggml_tensor * t, const std::set<const ggml_tensor *> & s) {
        if (t->view_src && s.count(t->view_src)) { return true; }
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * src = t->src[k];
            if (src && (s.count(src) || (src->view_src && s.count(src->view_src)))) { return true; }
        }
        return false;
    };
    after = mem;
    std::vector<ggml_tensor *> before_v, after_v;
    for (int j = lo; j <= hi; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (mem.count(t)) { continue; }
        if (j == anchor || reads(t, after)) { after.insert(t); after_v.push_back(t); } else { before_v.push_back(t); }
    }
    // a member may read only nodes placed before it: the before group, earlier members, or nodes outside [lo, hi]
    std::set<const ggml_tensor *> placed(before_v.begin(), before_v.end());
    for (ggml_tensor * t : want) {
        std::set<const ggml_tensor *> bad(after.begin(), after.end());
        for (const ggml_tensor * p : placed) { bad.erase(p); }
        bad.erase(t);
        for (const ggml_tensor * m : want) { if (m == t) { break; } bad.erase(m); }
        if (reads(t, bad)) { return -1; }
        placed.insert(t);
    }
    // the in-place state: every other node that touches it keeps its side of the members' writes
    if (state) {
        int w = INT32_MAX;
        for (size_t q = 0; q < want.size(); ++q) { if (ggml_cuda_view_root(want[q]) == state) { w = std::min(w, at[q]); } }
        const auto touches = [&](const ggml_tensor * t) {
            if (ggml_cuda_view_root(t) == state) { return true; }
            for (int k = 0; k < GGML_MAX_SRC; ++k) { if (t->src[k] && ggml_cuda_view_root(t->src[k]) == state) { return true; } }
            return false;
        };
        for (int j = lo; j <= hi; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            if (!mem.count(t) && touches(t) && (j < w) != !after.count(t)) { return -1; }
        }
    }
    ggml_tensor * const anchor_node = cgraph->nodes[anchor];
    int o = lo;
    for (ggml_tensor * t : before_v) { cgraph->nodes[o++] = t; }
    for (ggml_tensor * t : want)     { cgraph->nodes[o++] = t; }
    for (ggml_tensor * t : after_v)  { cgraph->nodes[o++] = t; }
    GGML_ASSERT(o == hi + 1);
    return ggml_cuda_node_idx(cgraph, anchor_node, lo, hi + 1);
}

// gather the nodes of ggml_cuda_try_fuse_ssm_conv_hist or ggml_cuda_try_fuse_ssm_conv_state that end at the SILU at
// silu_idx, and keep x until the SILU
// no batch size checks here, graph_optimize must give the same node order for every ubatch size
static void ggml_cuda_gather_ssm_conv_state(ggml_cgraph * cgraph, int silu_idx, ggml_backend_graph_optimize_params * params) {
    if (silu_idx < 2) {
        return;
    }
    ggml_tensor *       silu = cgraph->nodes[silu_idx];
    const ggml_tensor * conv = cgraph->nodes[silu_idx - 1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || conv->op != GGML_OP_SSM_CONV) {
        return;
    }

    // with rollback the conv reads CONT(TRANSPOSE(cat)), without it the concat
    const ggml_tensor * cat = conv->src[0];
    int                 end = silu_idx - 1;
    if (silu_idx >= 5 && cat->op == GGML_OP_CONT && cat->src[0]->op == GGML_OP_TRANSPOSE && cgraph->nodes[silu_idx - 2] == cat &&
        cgraph->nodes[silu_idx - 3] == cat->src[0]) {
        cat = cat->src[0]->src[0];
        end = silu_idx - 3;
    }
    if (cat->op != GGML_OP_CONCAT) {
        return;
    }
    const bool          hist = end == silu_idx - 3;
    const ggml_tensor * win  = cat->src[0];
    const ggml_tensor * x    = hist ? cat->src[1] : cat->src[1]->src[0];
    // without rollback, an x that is not F32 has a cast of the state in front of the concat
    const ggml_tensor * cast = !hist && ggml_cuda_is_cast(win) ? win : nullptr;
    if (hist ? win->op != GGML_OP_GET_ROWS : cat->src[1]->op != GGML_OP_TRANSPOSE) {
        return;
    }

    const int lo      = end - 128;
    const int cat_idx = ggml_cuda_node_idx(cgraph, cat, lo, end);
    if (cat_idx < 0) {
        return;
    }

    // the store: CPY(VIEW(cat), VIEW(state)), before or after the conv (qwen4exp issues it at the end of the layer: CONCAT and CPY ran alone in all
    // 13 delta-net layers a card, Qwen4 decode fuse-why 2026-12-12)
    const ggml_tensor * cpy = nullptr;
    for (int j = cat_idx + 1; j < std::min(cgraph->n_nodes, silu_idx + 128) && cpy == nullptr; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == cat) {
            cpy = t;
        }
    }
    if (cpy == nullptr && !hist && ggml_cuda_conv_tiles_fork() == 2) {   // fork: a token range's conv (ggml_cuda_try_fuse_ssm_conv_range_fork): the join right before it
        // the window can be a view of the memory: the join must not move behind a write of it
        bool adjacent = true;
        for (int j = cat_idx + 1; j < end; ++j) {
            if (ggml_op_is_empty(cgraph->nodes[j]->op)) { continue; }
            if (ggml_cuda_view_root(cgraph->nodes[j]) == ggml_cuda_view_root(win)) { return; }
            adjacent = false;
        }
        if (adjacent || ggml_cuda_gather_dataflow_fork(cgraph, { const_cast<ggml_tensor *>(cat) }, end, nullptr) >= 0) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), silu);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(win), silu);
        }
        return;
    }
    if (cpy == nullptr || cpy->src[1]->op != GGML_OP_VIEW) {
        return;
    }

    // the gather checks only the state against the nodes in between, so the cast must read the state
    const ggml_tensor * state = ggml_cuda_view_root(cpy->src[1]);
    if (cast && ggml_cuda_view_root(cast->src[0]) != state) {
        return;
    }

    // the nodes of the run in graph order, the view of the state has a RESHAPE in front with rollback
    std::vector<const ggml_tensor *> run = { cat, cpy->src[0], cpy->src[1], cpy };
    if (cast) {
        run.insert(run.begin(), cast);
    }
    if (hist) {
        run.insert(run.begin(), win);
        run.insert(run.begin() + 3, cpy->src[1]->src[0]);
    }
    std::vector<ggml_tensor *> want;
    for (const ggml_tensor * t : run) { want.push_back(const_cast<ggml_tensor *>(t)); }
    if (ggml_cuda_gather_dataflow_fork(cgraph, want, end, state) >= 0) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), silu);
    }
}

// gated delta net with its inputs (single gate):
// RMS_NORM -> SCALE (q), RMS_NORM -> SCALE (k), ADD(alpha, dt) -> SOFTPLUS -> MUL(a) -> RESHAPE (gate), SIGMOID (beta),
// GATED_DELTA_NET -> the stores of ggml_cuda_try_gdn_cache_fusion
static int ggml_cuda_try_fuse_gdn_prologue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd  = cgraph->nodes + i;
    ggml_tensor *  gdn = nd[9];

    if (nd[1]->src[0] != nd[0] || nd[3]->src[0] != nd[2] || nd[5]->src[0] != nd[4] || nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(nd[8]) != GGML_UNARY_OP_SIGMOID ||
        gdn->src[0] != nd[1] || gdn->src[1] != nd[3] || gdn->src[3] != nd[7] || gdn->src[4] != nd[8]) {
        return 0;
    }

    const ggml_tensor * q     = nd[0]->src[0];
    const ggml_tensor * k     = nd[2]->src[0];
    const ggml_tensor * v     = gdn->src[2];
    const ggml_tensor * alpha = nd[4]->src[0];
    const ggml_tensor * dt    = nd[4]->src[1];
    const ggml_tensor * a     = nd[6]->src[1];
    const ggml_tensor * beta  = nd[8]->src[0];

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    // q, k and their norms are F32 or BF16, the rest is F32
    const ggml_type type_qk = q->type;
    if (type_qk != GGML_TYPE_F32 && type_qk != GGML_TYPE_BF16) {
        return 0;
    }
    for (int j = 0; j < n; ++j) {
        if (nd[j]->type != (j < 4 ? type_qk : GGML_TYPE_F32)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { q, k }) {
        if (t->type != type_qk || t->nb[0] != ggml_type_size(type_qk)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { alpha, dt, a, beta }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }

    // the kernel norms a row of 128 values per warp, as the rms_norm kernel does for aligned rows
    if (S_v != 128 || q->ne[0] != S_v ||
        !ggml_are_same_shape(q, nd[1]) || !ggml_are_same_shape(k, nd[3]) || !ggml_are_same_stride(q, k) ||
        !ggml_cuda_is_aligned(q, 16) || !ggml_cuda_is_aligned(k, 16) ||
        (uintptr_t) nd[1]->data % 16 != 0 || (uintptr_t) nd[3]->data % 16 != 0 ||
        ggml_get_op_params_f32(nd[0], 0) != ggml_get_op_params_f32(nd[2], 0) ||
        ggml_get_op_params_f32(nd[1], 0) != ggml_get_op_params_f32(nd[3], 0) ||
        ggml_get_op_params_f32(nd[1], 1) != 0.0f || ggml_get_op_params_f32(nd[3], 1) != 0.0f) {
        return 0;
    }

    // the gate and beta are one value per head, alpha is read with the strides of beta
    if (nd[7]->ne[0] != 1 || nd[7]->ne[1] != H || nd[7]->ne[2] != n_tokens || nd[7]->ne[3] != n_seqs || !ggml_are_same_shape(nd[7], beta) ||
        alpha->ne[0] != H || alpha->ne[1] != n_tokens || alpha->ne[2] != n_seqs || alpha->ne[3] != 1 ||
        !ggml_are_same_shape(alpha, nd[4]) || !ggml_are_same_shape(alpha, nd[6]) ||
        alpha->nb[0] != beta->nb[1] || alpha->nb[1] != beta->nb[2] || alpha->nb[2] != beta->nb[3] ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) || dt->ne[0] != H || ggml_nelements(dt) != H || a->ne[0] != H || ggml_nelements(a) != H) {
        return 0;
    }

    // only together with the stores, and only where the kernel with the prologue runs
    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i + n - 1, cache);
    if (skip == 0 || !ggml_cuda_gated_delta_net_prologue_supported(cuda_ctx->device, gdn, cache)) {
        return 0;
    }

    // the group: the nodes above, the stores and their views of the gdn output, k, the gate and beta
    int     idxs[31];
    ggml_op ops_ext[31];
    int     outs[8];
    int     n_sub = 0;
    int     n_out = 0;
    for (int j = 0; j < n; ++j) {
        idxs[n_sub]      = i + j;
        ops_ext[n_sub++] = ops[j];
    }
    outs[n_out++] = i + n - 1;
    for (int j = i + n; j <= i + n - 1 + skip; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        const bool is_store = t->op == GGML_OP_CPY;
        const bool is_view  = t->op == GGML_OP_VIEW && (t->view_src == gdn || t->view_src == nd[3] || t->view_src == nd[6] || t->view_src == nd[8]);
        if (!is_store && !is_view) {
            continue;
        }
        if (n_sub == 31 || n_out == 8) {
            return 0;
        }
        idxs[n_sub]      = j;
        ops_ext[n_sub++] = t->op;
        if (is_store) {
            outs[n_out++] = j;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, n_out)) {
        return 0;
    }

    for (const ggml_tensor * src : { q, k, alpha, dt, a, beta }) {
        if (ggml_cuda_tensors_overlap(gdn, src)) {
            return 0;
        }
    }

    ggml_cuda_gated_delta_net_prologue pro = {};
    pro.q        = q;
    pro.k        = k;
    pro.eps      = ggml_get_op_params_f32(nd[0], 0);
    pro.qk_scale = ggml_get_op_params_f32(nd[1], 0);
    pro.beta     = (const float *) beta->data;
    pro.sb1      = beta->nb[1]/sizeof(float);
    pro.sb2      = beta->nb[2]/sizeof(float);
    pro.sb3      = beta->nb[3]/sizeof(float);
    pro.alpha    = (const float *) alpha->data;
    pro.dt       = (const float *) dt->data;
    pro.a        = (const float *) a->data;

    ggml_cuda_op_gated_delta_net_prologue(*cuda_ctx, gdn, cache, pro);
    return n - 1 + skip;
}

// gather the nodes of ggml_cuda_try_fuse_gdn_prologue in front of the gdn at gdn_idx, and keep what the kernel reads
// in their place until the gdn. no batch size checks here (see ggml_cuda_gather_ssm_conv_state)
static void ggml_cuda_gather_gdn_prologue(ggml_cgraph * cgraph, int gdn_idx, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return;
    }

    const ggml_tensor * q    = gdn->src[0];
    const ggml_tensor * k    = gdn->src[1];
    const ggml_tensor * gate = gdn->src[3];
    const ggml_tensor * beta = gdn->src[4];
    if (q->op != GGML_OP_SCALE || q->src[0]->op != GGML_OP_RMS_NORM || k->op != GGML_OP_SCALE || k->src[0]->op != GGML_OP_RMS_NORM ||
        gate->op != GGML_OP_RESHAPE || gate->src[0]->op != GGML_OP_MUL || gate->src[0]->src[0]->op != GGML_OP_UNARY ||
        gate->src[0]->src[0]->src[0]->op != GGML_OP_ADD || beta->op != GGML_OP_UNARY) {
        return;
    }
    const ggml_tensor * mul = gate->src[0];
    const ggml_tensor * add = mul->src[0]->src[0];

    // any build order (qwen4exp builds beta and the gate before the q / k norms; the ordered search missed them and the prologue never fused there,
    // Qwen4 decode fuse-why 2026-12-12: SIGMOID ADD SOFTPLUS MUL alone in all 13 delta-net layers a card): the shared gather puts them in this order
    const std::vector<ggml_tensor *> want = { q->src[0], const_cast<ggml_tensor *>(q), k->src[0], const_cast<ggml_tensor *>(k), const_cast<ggml_tensor *>(add),
                                              mul->src[0], const_cast<ggml_tensor *>(mul), const_cast<ggml_tensor *>(gate), const_cast<ggml_tensor *>(beta) };
    if (ggml_cuda_gather_dataflow_fork(cgraph, want, gdn_idx, nullptr) >= 0) {
        for (ggml_tensor * t : { q->src[0]->src[0], k->src[0]->src[0], add->src[0], beta->src[0] }) {
            params->add_alloc_dep(params->user_data, t, gdn);
        }
    }
}

// MUL -> ADD -> SIGMOID -> SCALE of the hyper-connection pre/post weights (deepseek4, glm5-next)
static int ggml_cuda_try_fuse_hc_weights(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op ops[4] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
    int idxs[4];

    // the view of the base weights can be between the MUL and the ADD
    int j = i;
    for (int k = 0; k < 4; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &idxs[3], 1)) {
        return 0;
    }

    const ggml_tensor * mul      = cgraph->nodes[idxs[0]];
    const ggml_tensor * add      = cgraph->nodes[idxs[1]];
    const ggml_tensor * sigmoid  = cgraph->nodes[idxs[2]];
    ggml_tensor *       dst      = cgraph->nodes[idxs[3]];
    const ggml_tensor * x        = mul->src[0];
    const ggml_tensor * scale_in = mul->src[1];
    const ggml_tensor * base     = add->src[1];

    // the fused kernel does not write the MUL output, so it cannot be the base
    if (add->src[0] != mul || base == mul || sigmoid->src[0] != add || dst->src[0] != sigmoid ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    for (const ggml_tensor * t : { x, scale_in, base, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (!ggml_is_matrix(x) || !ggml_are_same_shape(x, dst) || !ggml_is_scalar(scale_in) ||
        !ggml_is_vector(base) || base->ne[0] != x->ne[0]) {
        return 0;
    }

    // if only HC_PRE uses the weights, it computes them
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_DSV4_HC_PRE && ggml_node_has_n_uses(cgraph, idxs[3], 1)) {
        ggml_tensor * pre   = cgraph->nodes[j];
        const bool    gated = ggml_get_op_params_i32(pre, 1) != 0;
        if (pre->src[1] == dst && pre->type == GGML_TYPE_F32 && !gated && (pre->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            !ggml_cuda_tensors_overlap(x, pre) && !ggml_cuda_tensors_overlap(scale_in, pre) && !ggml_cuda_tensors_overlap(base, pre)) {
            ggml_cuda_op_dsv4_hc_pre(*cuda_ctx, pre, dst);
            return j - i;
        }
    }

    const bool x_in_place = x->data == dst->data && x->nb[1] == dst->nb[1];
    if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || ggml_cuda_tensors_overlap(scale_in, dst) ||
        ggml_cuda_tensors_overlap(base, dst)) {
        return 0;
    }

    ggml_cuda_op_dsv4_hc_weights(*cuda_ctx, x, scale_in, base, dst);
    return idxs[3] - i;
}

// fork: whether t's output lies on the q8_1 copy that node's launch writes or reads ([TAG_CONVERT_SCRATCH]). The copy is no output and no source of any node, so a launch that runs t
// ahead of node must ask for it: the allocator gives the copy's memory away behind its last reader
bool ggml_cuda_hidden_copy_overlap_fork(const ggml_tensor * node, const ggml_tensor * t) {
    const ggml_tensor * w = ggml_cuda_convert_scratch(node), * r = ggml_cuda_convert_read_fork(node);
    return (w && w->data && ggml_cuda_tensors_overlap(w, t)) || (r && r->data && ggml_cuda_tensors_overlap(r, t));
}

// fork: GGML_CUDA_MMVQ_GROUPS (--moe matvec-groups): 0: each matvec in a launch of its own, 1: upstream's rule, all that read one input, 2: of those only the ones needed at the same time
static int ggml_cuda_matvec_groups_fork() {
    static const int v = getenv("GGML_CUDA_MMVQ_GROUPS") ? atoi(getenv("GGML_CUDA_MMVQ_GROUPS")) : 2;
    return v;
}

// NVIDIA Volta+ only and not cc 12.1, as device or device code (no decode gain there); the group kernel is a stub for the excluded device code and HIP/MUSA don't build it
static bool ggml_cuda_mul_mat_vec_q_group_supported(const int cc) {
    return ggml_cuda_matvec_groups_fork() != 0 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc != GGML_CUDA_CC_GB10 && ggml_cuda_highest_compiled_arch(cc) != GGML_CUDA_CC_GB10 &&
        ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA;
}

// a MUL_MAT that an MMVQ group may take, by checks that do not depend on the batch size or GGML_TENSOR_FLAG_COMPUTE
static bool ggml_cuda_mul_mat_vec_q_group_candidate(const ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32 || node->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    for (int s = 2; s < GGML_MAX_SRC; ++s) {
        if (node->src[s]) {
            return false;
        }
    }
    const ggml_tensor * src0 = node->src[0];
    // a view gets its buffer at allocation, so take the buffer of the tensor it views
    const ggml_backend_buffer_t buf = (src0->view_src ? src0->view_src : src0)->buffer;
    return ggml_cuda_mul_mat_vec_q_group_supports_type(src0->type) && ggml_is_matrix(src0) && buf &&
        ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
}

bool ggml_cuda_ew_epi_build_fork(const ggml_cgraph * cgraph, int i, ggml_cuda_ew_epi & E, int & end, bool planned = false);   // ew-chain-fork.cu

// fork: whether matvec i runs in one kernel with the elementwise nodes behind it (the epilogue in ggml_cuda_try_fuse_fork), by the checks that need no memory: this is asked before
// the graph has any. A gate whose sigmoid is multiplied by the attention's output does not: that operand is newer than the gate's input
static bool ggml_cuda_mul_mat_takes_chain_fork(const ggml_cgraph * cgraph, int i) {
    ggml_cuda_ew_epi epi;
    int end = 0;
    return cgraph->nodes[i]->ne[0] <= 65536 && ggml_cuda_ew_epi_build_fork(cgraph, i, epi, end, /*planned =*/ true) && !ggml_cuda_fuse_waits_fork(cgraph, i, end);
}

// whether an ADD or GLU in the next two nodes reads node i, a superset of the bias and gate/up fusions of ggml_cuda_try_fuse
static bool ggml_cuda_mul_mat_fused_with_next(const ggml_cgraph * cgraph, int i) {
    for (int k = i + 1; k < std::min(i + 3, cgraph->n_nodes); ++k) {
        const ggml_tensor * next = cgraph->nodes[k];
        if (next->op != GGML_OP_ADD && next->op != GGML_OP_GLU) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (next->src[s] == cgraph->nodes[i]) {
                return true;
            }
        }
    }
    return ggml_cuda_mul_mat_takes_chain_fork(cgraph, i);
}

// whether node j can run before nodes [first, j): it reads none of them and none of them may write memory that it reads
static bool ggml_cuda_can_move_before(const ggml_cgraph * cgraph, int first, int j) {
    const ggml_tensor * node = cgraph->nodes[j];
    for (int k = first; k < j; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        // these ops can write srcs that their result does not view (e.g. ggml_internal_cache_fill writes src[1], OPT_STEP_ADAMW writes m and v)
        if (t->op == GGML_OP_CUSTOM || t->op == GGML_OP_OPT_STEP_ADAMW) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = node->src[s];
            if (src && (t == src || (!ggml_op_is_empty(t->op) && t->view_src && t->view_src == (src->view_src ? src->view_src : src)))) {
                return false;
            }
        }
    }
    return true;
}

// whether node is a MUL_MAT on src1 that ggml_cuda_mul_mat runs with MMVQ, in the form the group takes (the caller checks that src1 is contiguous and 2D)
static bool ggml_cuda_mul_mat_vec_q_groupable(const ggml_tensor * node, const ggml_tensor * src1, const int cc) {
    if (node->src[1] != src1 || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(node) ||
            !ggml_cuda_mul_mat_vec_q_group_candidate(node)) {
        return false;
    }
    const ggml_tensor * src0 = node->src[0];
    // the shape checks matter for graphs not built by ggml_mul_mat (ggml-rpc); the row bound keeps a launch's summed row blocks and the kernel's int row indices within INT32_MAX
    if (!ggml_is_contiguous(node) || src0->nb[0] != ggml_type_size(src0->type) || src0->ne[0] != src1->ne[0] ||
            node->ne[0] != src0->ne[1] || node->ne[1] != src1->ne[1] || node->ne[0] > INT32_MAX / MMVQ_MAX_GROUP_SIZE) {
        return false;
    }
    // the order of ggml_cuda_mul_mat for a quantized weight: few-row MMQ, then MMVQ
    return ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !ggml_cuda_should_use_mmq_few(src0, src1, nullptr, node, cc);
}

// fork: whether what reads matvec a's result waits for a launch that needs matvec b's: a gate is multiplied with what the attention or the recurrence made of the other matrices' results. In a launch of its
// own the gate runs beside them on another stream; in one launch with them it holds them up (Qwen3.6 35B: 177.0 o/s with its gates alone, 175.2 with them in the group)
static bool ggml_cuda_matvec_waits_for_fork(const ggml_cgraph * cgraph, int a, const ggml_tensor * b) {
    const auto free_op = [](const ggml_tensor * t) { return ggml_op_is_empty(t->op) || t->op == GGML_OP_UNARY || t->op == GGML_OP_SCALE; };   // no launch, or one fused with what reads it
    const ggml_tensor * alias[8] = { cgraph->nodes[a] };
    int n_alias = 1;
    for (int k = a + 1; k < std::min(a + 160, cgraph->n_nodes); ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        const auto reads = [&](const ggml_tensor * s) { return s != nullptr && std::find(alias, alias + n_alias, s) != alias + n_alias; };
        if (std::none_of(t->src, t->src + GGML_MAX_SRC, reads)) { continue; }
        if (free_op(t) && n_alias < 8) { alias[n_alias++] = t; continue; }
        // the first launch that reads a: does a launch that makes one of its other operands need b
        const ggml_tensor * todo[64];
        int n_todo = 0;
        const auto add = [&](const ggml_tensor * s) {   // the way back to b is a few nodes; past 64 of them it is another layer
            if (s != nullptr && n_todo < 64 && std::find(todo, todo + n_todo, s) == todo + n_todo) { todo[n_todo++] = s; }
        };
        for (const ggml_tensor * s : t->src) {
            if (s == nullptr || reads(s)) { continue; }
            while (free_op(s) && s->src[0] != nullptr) { s = s->src[0]; }
            if (s != b) { for (const ggml_tensor * u : s->src) { add(u); } }   // b itself as the other operand: both are needed at the same step
        }
        for (int q = 0; q < n_todo; ++q) {
            if (todo[q] == b) { return true; }
            for (const ggml_tensor * s : todo[q]->src) { add(s); }
        }
        return false;
    }
    return false;
}

// fork: node j may join the group of the n matvecs from node i on
static bool ggml_cuda_matvec_joins_fork(const ggml_cgraph * cgraph, int i, int n, int j) {
    if (ggml_cuda_matvec_groups_fork() != 2) { return true; }
    for (int k = i; k < i + n; ++k) {
        if (ggml_cuda_matvec_waits_for_fork(cgraph, j, cgraph->nodes[k]) || ggml_cuda_matvec_waits_for_fork(cgraph, k, cgraph->nodes[j])) { return false; }
    }
    return true;
}

// consecutive MUL_MATs on one src1 in the MMVQ path: src1 is quantized once, the MUL_MATs of each weight type run in one launch
// fork: nodes_fused: a member that a fusion ran ahead of its turn ends the group, its result may be read and its memory in other use by now
static int ggml_cuda_try_fuse_mul_mat_vec_q_group(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, const std::vector<bool> & nodes_fused) {
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;

    ggml_tensor * const * nodes = cgraph->nodes + i;
    const ggml_tensor *   src1  = nodes[0]->src[1];
    // no group with concurrent events: their nodes run on other streams
    if (!ggml_cuda_mul_mat_vec_q_group_supported(cc) || !cuda_ctx->stream_context().concurrent_events.empty() ||
            !ggml_is_contiguous(src1) || src1->ne[1] > MMVQ_MAX_GROUP_BATCH_SIZE || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return 0;
    }

    int n = 0;
    while (n < MMVQ_MAX_GROUP_SIZE && i + n < cgraph->n_nodes && !nodes_fused[i + n] && ggml_cuda_mul_mat_vec_q_groupable(nodes[n], src1, cc) &&
            ggml_cuda_matvec_joins_fork(cgraph, i, n, i + n)) {
        ++n;
    }
    // the last members stay out when a bias or gate/up + GLU fusion after the group reads them
    while (n > 0 && ggml_cuda_mul_mat_fused_with_next(cgraph, i + n - 1)) {
        --n;
    }
    if (n < 2) {
        return 0;
    }

    int out_nodes[MMVQ_MAX_GROUP_SIZE];
    for (int k = 0; k < n; ++k) {
        out_nodes[k] = i + k;
    }
    // src0 can share memory with a member's output on an RPC server (no buffer is marked COMPUTE there); src1 is read only as q8_1 rows
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, out_nodes, n, src1, /*check_inputs =*/ true)) {
        return 0;
    }

    ggml_cuda_mul_mat_vec_q_group(*cuda_ctx, nodes, n);
    return n - 1;
}

// fork: the fork's Inkling 2 kernels (depth mix mix-fork.cu, loop controller ctrl-fork.cu, one-token conv step conv-step-fork.cu) and upstream's above match
// the same chains. GGML_CUDA_INK_FUSE=fork tries the fork's first, else upstream's go first; a chain one set refuses still goes to the other. For the A/B.
static bool ggml_cuda_ink_fuse_fork_first() {
    static const bool f = [] { const char * e = getenv("GGML_CUDA_INK_FUSE"); return e != nullptr && strcmp(e, "fork") == 0; }();
    return f;
}

// fork: nodes_fused marks a node a fusion ran ahead of its turn (the norm's q8 copy, GLU into MMQ); the evaluate loop reads it
int ggml_cuda_try_fuse_fork(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, std::vector<bool> & nodes_fused) {

    if (ggml_cuda_fusion_disabled()) {
        return 0;
    }

    const bool ink_fork_first = ggml_cuda_ink_fuse_fork_first();
    if (!ink_fork_first) {
        if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    ggml_tensor * node = cgraph->nodes[i];

    {   // fork: Inkling 2 depth mix (concat, rms_norm, matmuls, softmax) in one kernel (mix-fork.cu), before its rms_norm is fused elsewhere
        extern int ggml_cuda_try_fuse_mix_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
        if (const int n = ggml_cuda_try_fuse_mix_fork(*cuda_ctx, cgraph, i)) {
            return n;
        }
    }
    {   // fork, any model: a GLU also writes the q8_1 copy its matvec reads (glu-q8-fork.cu)
        extern int ggml_cuda_try_glu_q8_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
        if (ggml_cuda_try_glu_q8_fork(*cuda_ctx, cgraph, i) < 0) {
            nodes_fused[i] = true;
            return 0;
        }
        extern int ggml_cuda_try_pool_mean_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
        if (const int n = ggml_cuda_try_pool_mean_fork(*cuda_ctx, cgraph, i)) {   // fork: gathered rows averaged per pool (glu-q8-fork.cu)
            return n;
        }
        extern int ggml_cuda_try_get_rows_q8_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
        if (ggml_cuda_try_get_rows_q8_fork(*cuda_ctx, cgraph, i) < 0) {   // an embedding row read by a matvec
            nodes_fused[i] = true;
            return 0;
        }
    }
    {   // fork, any model: rms_norm (+ weight mul) also writes the q8_1 copy its matvecs read (norm-q8-fork.cu)
        if (const int n = ggml_cuda_try_fuse_norm_q8_fork(*cuda_ctx, cgraph, i)) {
            if (n < 0) {   // the norm alone ran: done, nothing skipped
                nodes_fused[i] = true;
                return 0;
            }
            return n;
        }
    }
    {   // fork: Inkling 2 loop controller (12 nodes) in two kernels (ctrl-fork.cu)
        extern int ggml_cuda_try_fuse_ctrl_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
        if (const int n = ggml_cuda_try_fuse_ctrl_fork(*cuda_ctx, cgraph, i)) {
            return n;
        }
    }
    if (const int n = ggml_cuda_try_fuse_media_block_fork(*cuda_ctx, cgraph, i, ggml_cuda_no_recording_fork(cuda_ctx))) {   // fork: the repeated chains of picture and video networks (media-blocks-fork.cu)
        return n;
    }
    {   // fork: one-token short conv step (concat, state store, ssm_conv) in one kernel (conv-step-fork.cu)
        extern int ggml_cuda_try_fuse_conv_step_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, std::vector<bool> & nodes_fused);
        if (const int n = ggml_cuda_try_fuse_conv_step_fork(*cuda_ctx, cgraph, i, nodes_fused)) {
            return n;
        }
    }
    if (ink_fork_first) {
        if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // fork, dev: GGML_CUDA_FUSE_DUMP=N prints the ops around the first N matmuls of a graph of one token, to see which fusion a pattern misses and why
    static const int fuse_dump = getenv("GGML_CUDA_FUSE_DUMP") ? atoi(getenv("GGML_CUDA_FUSE_DUMP")) : 0;
    if (fuse_dump > 0 && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[1] && node->src[1]->ne[1] == 1 && node->src[1]->ne[2] <= 1) {
        static int said = 0;
        if (said < fuse_dump) {
            ++said;
            std::string l;
            for (int k = i; k < std::min(cgraph->n_nodes, i + 7); ++k) {
                const ggml_tensor * t = cgraph->nodes[k];
                l += std::string(k == i ? "" : " | ") + ggml_op_desc(t) + "(" + t->name + " src0=" + (t->src[0] ? t->src[0]->name : "-") + " src1=" + (t->src[1] ? t->src[1]->name : "-") + ")";
            }
            GGML_LOG_WARN("fuse dump %d: %s\n", i, l.c_str());
        }
    }

    if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_RMS_NORM || (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID)) {   // fork: the hyper-connection mix in two kernels, from its stream norm (and the gated hc_post before it) when that feeds it (hcmix-fork.cu)
        extern int ggml_cuda_try_fuse_hc_mix_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
        if (const int n = ggml_cuda_try_fuse_hc_mix_fork(*cuda_ctx, cgraph, i)) {
            return n;
        }
    }
    if (node->op == GGML_OP_MUL) {   // fork: streams of a row mixed with each other (stream-mix-fork.cu)
        extern int ggml_cuda_try_fuse_stream_mix_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
        if (const int n = ggml_cuda_try_fuse_stream_mix_fork(*cuda_ctx, cgraph, i)) {
            return n;
        }
    }
    if (node->op == GGML_OP_CONT) {   // fork: clamped gate times its sigmoid times the clamped value (gated-act-fork.cu)
        extern int ggml_cuda_try_fuse_gated_act_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
        if (const int n = ggml_cuda_try_fuse_gated_act_fork(*cuda_ctx, cgraph, i)) {
            return n;
        }
    }
    if (node->op == GGML_OP_MUL_MAT) {   // fork: the shared expert's down matvec folded into the gated add kernel (gated-add-fork.cu)
        extern int ggml_cuda_try_fuse_gated_add_down_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, bool no_events);
        if (const int n = ggml_cuda_try_fuse_gated_add_down_fork(*cuda_ctx, cgraph, i, cuda_ctx->stream_context().concurrent_events.empty())) {
            return n;
        }
    }
    if (node->op == GGML_OP_MUL_MAT) {   // fork: gate matvec of one row, sigmoid, mul, add in one kernel (gated-add-fork.cu)
        extern int ggml_cuda_try_fuse_gated_add_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
        if (const int n = ggml_cuda_try_fuse_gated_add_fork(*cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // fuse a GLU into the Q8_1 activation quantization of the MMQ matmul consuming it (a few
    // nodes ahead after stream reordering); skip if any node between them overlaps its output.
    if (node->op == GGML_OP_GLU && cuda_ctx->stream_context().concurrent_events.empty()) {
        ggml_tensor * glu = cgraph->nodes[i];
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const int j_end = std::min(i + 8, cgraph->n_nodes);
        for (int j = i + 1; j < j_end; ++j) {
            ggml_tensor * dst = cgraph->nodes[j];
            if (dst->op != GGML_OP_MUL_MAT && dst->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            if (dst->src[1] != glu || ggml_is_empty(dst)) {
                continue;
            }
            if (ggml_get_src_scale(dst, 0)) {   // fork: the fused kernel runs the matmul itself, so the scale pass of ggml_cuda_compute_forward (ggml_cuda_op_mul_mat_scale: the weight scale of ggml_mul_mat_ext, upstream a38695013) would not run
                break;
            }
            int idxs[2] = { i, j };
            const ggml_op ops[2] = { GGML_OP_GLU, dst->op };
            int out_nodes[1] = { j };
            if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 2, ops, out_nodes, 1) ||
                !ggml_cuda_should_fuse_glu_mmq(glu, dst, cc)) {
                break;
            }

            bool output_safe = true;
            for (int k = i + 1; k < j && output_safe; ++k) {
                output_safe = !ggml_cuda_tensors_overlap(dst, cgraph->nodes[k]) && !ggml_cuda_hidden_copy_overlap_fork(cgraph->nodes[k], dst);
                for (int s = 0; s < GGML_MAX_SRC && output_safe; ++s) {
                    const ggml_tensor * src = cgraph->nodes[k]->src[s];
                    output_safe = src == nullptr || !ggml_cuda_tensors_overlap(dst, src);
                }
                // Do not read weight or ids before an intervening write, including aliases.
                if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                    for (const ggml_tensor * src : { dst->src[0], dst->src[2], dst->src[GGML_FORK_MMID_SRC_TABLE], dst->src[GGML_FORK_MMID_SRC_AUX] }) {
                        if (src && ggml_cuda_tensors_overlap(src, cgraph->nodes[k])) {
                            output_safe = false;
                        }
                    }
                }
            }
            if (output_safe) {
                // fork: as ggml_cuda_mul_mat_id: the heat count, the zeroed output, and an expert cache chain's expert ids and table (GGML_FORK_MMID_SRC_TABLE, GGML_FORK_MMID_SRC_AUX; src[2] holds its blocks).
                // The output is zeroed inside ggml_cuda_mul_mat_q, behind the quantize: the GLU was gate's and up's last reader, so the allocator may lay dst over them.
                const bool mmid = dst->op == GGML_OP_MUL_MAT_ID;
                if (mmid) { ggml_cuda_mul_mat_id_begin(*cuda_ctx, dst, false); }
                ggml_cuda_mul_mat_q(*cuda_ctx, dst->src[0], glu, mmid ? (dst->src[GGML_FORK_MMID_SRC_AUX] ? dst->src[GGML_FORK_MMID_SRC_TABLE] : dst->src[2]) : nullptr, dst, nullptr, mmid ? dst->src[GGML_FORK_MMID_SRC_AUX] : nullptr, true);
                nodes_fused[i] = true;
                nodes_fused[j] = true;
            }
            break;
        }
    }

    if (node->op == GGML_OP_GET_ROWS) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_hist(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_CONCAT || ggml_cuda_is_cast(node)) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_state(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_ssm_conv_range_fork(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        if (int n = ggml_cuda_try_fuse_gdn_prologue(cuda_ctx, cgraph, i)) {
            return n;
        }
    }
    // a scaled matmul only takes part in the gate/up/GLU fusion, which passes its weight scale on
    const bool scaled_mm = (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0);

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_moe_q8_tail_fork(*cuda_ctx, cgraph, i, i + 5, up, routed, fusion);
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        const bool summed = ggml_cuda_match_moe_weighted_reduction(cgraph, i, match);
        if (!summed && i + 2 < cgraph->n_nodes && node->ne[1] > 1 && node->ne[1] <= MOE_WEIGHTED_REDUCTION_MAX_EXPERTS && node->ne[2] >= 512 && ggml_node_get_use_count(cgraph, i) == node->ne[1]) {
            // the experts' weighted product of a prompt pass and no match: the slow way is four times the time, said once a card with what the matcher reads
            static std::atomic<uint32_t> said{0};
            if (const uint32_t bit = 1u << cuda_ctx->device; !(said.fetch_or(bit) & bit)) {
                const auto at = [](const ggml_tensor * t) {
                    char b[256];
                    if (!t) { return std::string("-"); }
                    snprintf(b, sizeof(b), "%s %s %s [%lld,%lld,%lld,%lld] nb %zu,%zu,%zu contiguous %d flags %d", t->name, ggml_op_name(t->op), ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1],
                            (long long) t->ne[2], (long long) t->ne[3], t->nb[0], t->nb[1], t->nb[2], (int) ggml_is_contiguous(t), (int) t->flags);
                    return std::string(b);
                };
                std::string l;
                for (int k = i; k < std::min(cgraph->n_nodes, i + 2 * (int) node->ne[1] + 2); ++k) { l += std::string(" ") + ggml_op_name(cgraph->nodes[k]->op) + ":" + std::to_string(ggml_node_get_use_count(cgraph, k)) + "/" + std::to_string(cgraph->nodes[k]->flags); }
                GGML_LOG_WARN("fusion: CUDA%d: the experts' weighted sum is not matched and runs op by op: product %s | src0 %s | src1 %s | nodes from it (%d of %d):%s\n",
                        cuda_ctx->device, at(node).c_str(), at(node->src[0]).c_str(), at(node->src[1]).c_str(), i, cgraph->n_nodes, l.c_str());
            }
        }
        if (summed) {
            const int output_idx = i + match.node_count - 1;
            const bool fits = ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1);
            if (!fits) {   // the slow way is four times the time: said once a card
                static std::atomic<uint32_t> said{0};
                if (const uint32_t bit = 1u << cuda_ctx->device; !(said.fetch_or(bit) & bit)) {
                    const auto at = [](const ggml_tensor * t) { return t ? (const char *) t->data : nullptr; };
                    GGML_LOG_WARN("fusion: CUDA%d: the experts' weighted sum %s of %lld tokens runs op by op: its result (%p, %zu bytes) lies over one of its inputs (experts %s %p, weights %s %p, scale %p, product %p)\n",
                            cuda_ctx->device, match.dst->name, (long long) match.dst->ne[1], (const void *) at(match.dst), ggml_nbytes(match.dst), match.experts->name, (const void *) at(match.experts),
                            match.weights->name, (const void *) at(match.weights), (const void *) at(match.expert_scale), (const void *) at(match.weighted));
                }
            }
            if (fits) {
                // fork: the shared expert's gated add reading this sum a few nodes on computes it in its own kernel (gated-add-fork.cu), when nothing between
                // writes over the experts' rows or weights and the sum has no other reader. GGML_CUDA_WR_GATED_ADD=0 turns it off
                static const bool wr_on = !getenv("GGML_CUDA_WR_GATED_ADD") || atoi(getenv("GGML_CUDA_WR_GATED_ADD")) != 0;
                extern int  ggml_cuda_gated_add_probe_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int k, const ggml_tensor * base);
                extern void ggml_cuda_gated_add_defer_wr_fork(const float * ex, const float * exs, const float * exw, int n_exp, const void * dst, std::vector<int> nodes);
                const ggml_tensor * wdst = match.dst;
                int add_at = -1;
                if (wr_on && cuda_ctx->stream_context().concurrent_events.empty() && ggml_node_get_use_count(cgraph, output_idx) == 1 &&
                        !(wdst->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_is_contiguous(match.experts) && ggml_is_contiguous(match.weights) &&
                        match.experts->ne[2] * match.experts->ne[3] == wdst->ne[1] && ggml_nrows(wdst) == wdst->ne[1]) {
                    for (int k = output_idx + 1; k < cgraph->n_nodes && k <= output_idx + 24 && add_at < 0; ++k) {
                        if (cgraph->nodes[k]->op == GGML_OP_MUL_MAT) { add_at = ggml_cuda_gated_add_probe_fork(*cuda_ctx, cgraph, k, wdst); }
                    }
                    const auto over = [](const ggml_tensor * a, const ggml_tensor * b) {
                        const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
                        return b && a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
                    };
                    for (int k = output_idx + 1; add_at >= 0 && k < add_at; ++k) {   // the rows the deferred sum reads stay as they are until the add
                        const ggml_tensor * t = cgraph->nodes[k];
                        if (ggml_cuda_is_view_or_noop(t)) { continue; }
                        if (over(t, match.experts) || over(t, match.weights) || (match.expert_scale && over(t, match.expert_scale)) || over(t, wdst)) { add_at = -1; }
                    }
                }
                if (add_at >= 0) {
                    std::vector<int> muls;
                    for (int k = i; k <= output_idx; ++k) {
                        if (cgraph->nodes[k]->op == GGML_OP_MUL) { muls.push_back(k); }
                    }
                    ggml_cuda_gated_add_defer_wr_fork((const float *) match.experts->data, match.expert_scale ? (const float *) match.expert_scale->data : nullptr,
                            (const float *) match.weights->data, (int) match.experts->ne[1], wdst->data, std::move(muls));
                    return match.node_count - 1;
                }
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * denom   = nullptr;
            const ggml_tensor * scale   = nullptr;

            // one block reads all logits before it writes, so logits may alias the out nodes
            const ggml_tensor * logits_may_alias = ggml_nrows(node) <= TOPK_MOE_ROWS_PER_BLOCK ? logits : nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    // fork: the count-only MoE bell after the router (CONT of the picks, MOE_BELL count-only) written by the router kernel.
                    // GGML_CUDA_TOPK_BELL=0 turns it off
                    static const bool bell_on = !getenv("GGML_CUDA_TOPK_BELL") || atoi(getenv("GGML_CUDA_TOPK_BELL")) != 0;
                    int ci = -1, bi = -1;
                    void * bdev = nullptr;
                    if (bell_on && cuda_ctx->stream_context().concurrent_events.empty()) {
                        const int end = i + (int) ops.size();
                        for (int j = end; j < cgraph->n_nodes && j < end + 16 && ci < 0; ++j) {
                            const ggml_tensor * t = cgraph->nodes[j];
                            if (t->op == GGML_OP_CONT && t->src[0] == ids && t->type == GGML_TYPE_I32 && ggml_is_contiguous(t) &&
                                    ggml_nelements(t) == ids->ne[0] * ids->ne[1] && ids->ne[2] == 1 && ids->ne[3] == 1) { ci = j; }
                        }
                        const auto reaches = [&](const ggml_tensor * t, const ggml_tensor * c) {
                            while (t && t != c && t->view_src && ggml_cuda_is_view_or_noop(t)) { t = t->src[0]; }
                            return t == c;
                        };
                        for (int j = ci + 1; ci >= 0 && j < cgraph->n_nodes && j <= ci + 8 && bi < 0; ++j) {
                            const ggml_tensor * t = cgraph->nodes[j];
                            if (t->op == GGML_OP_MOE_BELL && t->op_params[GGML_FORK_SLOT_BELL_COUNT_ONLY] == 1 && reaches(t->src[0], cgraph->nodes[ci]) &&
                                    t->src[1]->type == GGML_TYPE_I32 && ggml_is_contiguous(t) && ggml_nelements(t) == ggml_nelements(cgraph->nodes[ci]) &&
                                    ggml_nelements(t) <= GGML_BELL_MAX_PICKS) { bi = j; }
                        }
                        if (bi >= 0) {   // nothing between the router and the bell may touch the copy or the slots (written early now)
                            extern void * ggml_cuda_bell_dev_fork(const ggml_tensor * op);   // moe-bell.cu
                            bdev = ggml_cuda_bell_dev_fork(cgraph->nodes[bi]);
                            const ggml_tensor * c = cgraph->nodes[ci], * b = cgraph->nodes[bi];
                            for (int k = end; k < bi && bdev; ++k) {
                                const ggml_tensor * t = cgraph->nodes[k];
                                if (k == ci || ggml_cuda_is_view_or_noop(t) || nodes_fused[k]) { continue; }
                                bool hit = ggml_cuda_tensors_overlap(t, c) || ggml_cuda_tensors_overlap(t, b) || ggml_cuda_hidden_copy_overlap_fork(t, c) || ggml_cuda_hidden_copy_overlap_fork(t, b);
                                for (int s2 = 0; s2 < GGML_MAX_SRC && !hit; ++s2) {
                                    hit = t->src[s2] && (ggml_cuda_tensors_overlap(t->src[s2], c) || ggml_cuda_tensors_overlap(t->src[s2], b));
                                }
                                if (hit) { bdev = nullptr; }
                            }
                        }
                    }
                    if (bdev) {
                        extern void ggml_cuda_topk_moe_bell_set_fork(const int32_t * table, int32_t * cont, int32_t * slots, void * bell);   // topk-moe.cu
                        ggml_cuda_topk_moe_bell_set_fork((const int32_t *) cgraph->nodes[bi]->src[1]->data, (int32_t *) cgraph->nodes[ci]->data,
                                                         (int32_t *) cgraph->nodes[bi]->data, bdev);
                        static std::atomic<int> said{0};
                        if (said.fetch_add(1) < 2) {
                            GGML_LOG_WARN("CUDA%d topk bell: the count-only bell %s and its picks' copy run in the router kernel (%d nodes on)\n", cuda_ctx->device,
                                          cgraph->nodes[bi]->name, bi - i);
                        }
                    }
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    if (bdev) {
                        for (int k : { ci, bi }) {
                            nodes_fused[k] = true;
                            g_mm_multi_far.push_back(k);
                            ggml_cuda_q8_written_fork(cuda_ctx->device, cgraph->nodes[k]);
                        }
                    }
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    // fork: RoPE + Hadamard + view + set-rows into a quantized cache (ggml_cuda_fuse_rope_hdmd_n_rot)
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * const * n = cgraph->nodes + i;
        ggml_cuda_fuse_rope_hdmd_log_fork(n[5]);
        ggml_cuda_op_rope_fused(*cuda_ctx, n[0], n[5], ggml_cuda_fuse_rope_hdmd_n_rot(n[0], n[1], n[2], n[3], n[4], n[5]));
        return 5;
    }

    // fork: the query (rope + rotation, f32 out) and the value (rotation + store) of a quantized cache, the same rope kernel
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_RESHAPE }, {})) {
        ggml_tensor * const * n = cgraph->nodes + i;
        ggml_cuda_op_rope_hdmd_f32_fork(*cuda_ctx, n[0], n[2], ggml_cuda_fuse_rope_hdmd_q_fork(n[0], n[1], n[2], n[3]));
        return 3;
    }
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * const * n = cgraph->nodes + i;
        ggml_cuda_op_hdmd_set_rows_fork(*cuda_ctx, (const float *) n[0]->src[1]->data, n[1]->ne[0], n[1]->ne[1], n[1]->ne[2], n[3],
                                        ggml_cuda_fuse_hdmd_set_rows_v_fork(n[0], n[1], n[2], n[3]));
        return 3;
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // RoPE + cast
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_CPY }, {})) {
        ggml_cuda_op_rope_fused(*cuda_ctx, cgraph->nodes[i], cgraph->nodes[i + 1]);
        return 1;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // GGML_CUDA_NO_GATE_FUSE=1: the fork's own gate fusion (mul, add, sigmoid, scale of the shared expert gate) is skipped (experiment switch)
    static const bool no_gate_fuse = getenv("GGML_CUDA_NO_GATE_FUSE") != nullptr && std::atoi(getenv("GGML_CUDA_NO_GATE_FUSE"));
    if (node->op == GGML_OP_MUL && !no_gate_fuse) {
        if (const int n = ggml_cuda_try_fuse_mul_add_sigmoid_scale(*cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q_gate(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                ggml_cuda_moe_q8_tail_fork(*cuda_ctx, cgraph, i, i + 4, up_n, glu, fusion_data);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q_gate(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                ggml_cuda_moe_q8_tail_fork(*cuda_ctx, cgraph, i, i + 2, up, glu, fusion_data);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);

                // fork: the fused call skips ggml_cuda_mul_mat_id, where the gate tensor's experts are counted for the expert cache's heat
                if (up->op == GGML_OP_MUL_MAT_ID && (g_obs_on.load(std::memory_order_relaxed) || g_obs_prompt_on.load(std::memory_order_relaxed))) {
                    ggml_cuda_obs_count(*cuda_ctx, gate, ids);
                }
                if (up->src[GGML_FORK_MMID_SRC_AUX]) {   // fork: the expert cache chain, ids and table as in ggml_cuda_mul_mat_id
                    static bool fired_logged = false;   // once per process: this fusion fired
                    if (!fired_logged) {
                        fired_logged = true;
                        GGML_LOG_INFO("%s: fused gate/up MMQ on the expert cache chain fires: %s, %lld tokens\n", __func__, src0->name, (long long) src1->ne[2]);
                    }
                }
                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, up->src[GGML_FORK_MMID_SRC_AUX] ? up->src[GGML_FORK_MMID_SRC_TABLE] : ids, glu, &fusion_data, up->src[GGML_FORK_MMID_SRC_AUX]);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (scaled_mm) {
        return 0;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op }) || ggml_cuda_fuse_waits_fork(cgraph, i, i + 1)) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(bias_node->src[0], bias_node->src[1]) ||
                !ggml_cuda_bias_has_dst_strides(bias_tensor, bias_node))) {
            continue;
        }

        // the fused kernels read an F32 bias; MMVQ and MMVF also read a BF16 bias (e.g. the residual) of a BF16 result
        // the kernels read the bias from memory, so the bias cannot be the matmul result
        const bool bias_bf16 = bias_tensor->type == GGML_TYPE_BF16 && bias_op == GGML_OP_ADD &&
            mm_node->type == GGML_TYPE_BF16 && bias_node->type == GGML_TYPE_BF16;
        if ((bias_tensor->type != GGML_TYPE_F32 && !bias_bf16) || bias_tensor == mm_node) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        // MMVF reads all of src1 while it writes the result
        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node) && !ggml_cuda_tensors_overlap(bias_node, src1)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (!fused_mul_mat_vec && ggml_cuda_bias_reshape_fork(cgraph, i)) {   // fork: the kernel writes the sum in the matmul's shape
        const ggml_tensor * sum = cgraph->nodes[i + 2], * b = sum->src[sum->src[0] == cgraph->nodes[i + 1] ? 1 : 0];
        ggml_tensor out = *node, bias = *node;
        out.data = sum->data, bias.data = b->data;
        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = &bias;
        if (ggml_cuda_should_fuse_mul_mat_vec_f(node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, node->src[0], node->src[1], nullptr, &out, &fusion_data);
        } else {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, node->src[0], node->src[1], nullptr, &out, &fusion_data);
        }
        return 2;
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_VIEW,
                                        GGML_OP_SET_ROWS }, {})) {   // fork: with the Hadamard rotation of a quantized cache
        ggml_tensor * const * n = cgraph->nodes + i;
        ggml_cuda_fuse_rope_hdmd_log_fork(n[7]);
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, n[0], n[1], n[2], n[7], ggml_cuda_fuse_rope_hdmd_n_rot(n[2], n[3], n[4], n[5], n[6], n[7]));
        return 7;
    }

    if (node->op == GGML_OP_MUL_MAT) {
        if (int n = ggml_cuda_try_fuse_mul_mat_vec_q_group(cuda_ctx, cgraph, i, nodes_fused)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_CPY }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        extern int ggml_cuda_try_unary_mul_q8_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
        if (ggml_cuda_try_unary_mul_q8_fork(*cuda_ctx, cgraph, i)) {   // fork: the gate mul also writes its matvec's q8_1 (glu-q8-fork.cu)
            return 1;
        }
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_act_reshape_fork(cgraph, i, GGML_OP_UNARY, GGML_OP_MUL)) {   // fork: the kernel reads the gate in the shape of the product
        ggml_tensor view = *cgraph->nodes[i + 1], act = *node;
        ggml_tensor * mul = cgraph->nodes[i + 2];
        view.data = node->src[0]->data; view.type = node->src[0]->type;
        act.src[0] = &view;
        ggml_tensor prod = *mul;
        prod.src[mul->src[0] == cgraph->nodes[i + 1] ? 0 : 1] = &act;
        ggml_cuda_op_unary_mul(*cuda_ctx, &act, &prod);
        return 2;
    }

    if (ggml_cuda_norm_reshape_fork(cgraph, i)) {
        ggml_tensor prod = *cgraph->nodes[i + 2];
        const int at = prod.src[0] == cgraph->nodes[i + 1] ? 1 : 0;
        ggml_tensor w = *prod.src[at];
        w.ne[0] = node->ne[0]; w.ne[1] = prod.ne[0] / node->ne[0];
        w.nb[1] = w.ne[0]*w.nb[0]; w.nb[2] = w.nb[3] = w.ne[1]*w.nb[1];
        prod.src[at] = &w; prod.src[1 - at] = node;
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, &prod);
        return 2;
    }

    if (int add = 0, silu = ggml_cuda_conv_bias_silu_fork(cgraph, i, add); silu > 0) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[add], cgraph->nodes[silu]);
        return silu - i;
    }
    if (const int silu = ggml_cuda_conv_silu_fork(cgraph, i); silu > 0) {   // fork: the kernel writes the silu in the convolution's shape
        ggml_tensor out = *node;
        out.data = cgraph->nodes[silu]->data;
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, &out);
        return silu - i;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (node->op == GGML_OP_MUL) {
        if (int n = ggml_cuda_try_fuse_hc_weights(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    // fork: a decode matvec and the elementwise chain after it in one kernel: mmvq runs the chain on each row it writes (ew-chain-fork.cu builds it)
    // shortcut: rows <= 65536 keeps vocab-size heads out (each block's epilogue adds latency: Inkling 2 logits + softcap, 201024 rows, 442 -> 541 us),
    // upgrade to a per-shape cost estimate if a tall matvec with a long chain shows up
    if (node->op == GGML_OP_MUL_MAT && node->ne[2] == 1 && node->ne[3] == 1 && node->ne[0] <= 65536 && ggml_is_quantized(node->src[0]->type) && !node->src[2]) {
        static const bool epi_on = !getenv("GGML_CUDA_MM_EPI") || atoi(getenv("GGML_CUDA_MM_EPI")) != 0;
        ggml_cuda_ew_epi epi;
        int end = 0;
        if (epi_on && ggml_cuda_should_fuse_mul_mat_vec_q_gate(node) && ggml_cuda_ew_epi_build_fork(cgraph, i, epi, end) && !ggml_cuda_fuse_waits_fork(cgraph, i, end)) {   // up to the compiled columns
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.epi = &epi;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, node->src[0], node->src[1], nullptr, node, &fusion);
            return end - i;
        }
    }

    // fork: this move and the later independent moves of a window (GET_ROWS / CPY / CONT / FILL) in one launch (multimove-fork.cu): the recurrent state
    // block of a layer. Members past i are marked; the stream note takes them from g_mm_multi_far
    if ((node->op == GGML_OP_GET_ROWS || node->op == GGML_OP_CPY || node->op == GGML_OP_CONT || node->op == GGML_OP_FILL) &&
            cuda_ctx->stream_context().concurrent_events.empty()) {
        extern int ggml_cuda_try_fuse_multimove_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, std::vector<bool> & nodes_fused, std::vector<int> & far);
        const size_t far0 = g_mm_multi_far.size();
        if (ggml_cuda_try_fuse_multimove_fork(*cuda_ctx, cgraph, i, nodes_fused, g_mm_multi_far)) {
            for (size_t q = far0; q < g_mm_multi_far.size(); ++q) { ggml_cuda_q8_written_fork(cuda_ctx->device, cgraph->nodes[g_mm_multi_far[q]]); }
            nodes_fused[i] = true;   // ran here; the loop notes it and goes on
            return 0;
        }
    }

    {   // fork: any other run of elementwise nodes in one kernel (ew-chain-fork.cu), after every fusion above had its chance
        extern int ggml_cuda_try_fuse_ew_chain_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
        if (const int n = ggml_cuda_try_fuse_ew_chain_fork(*cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    return 0;
}

// fork: the weighted sum that begins at node i, if one does: the nodes behind i that belong to it
static int ggml_cuda_keep_sum_fork(const ggml_cgraph * cgraph, int i, void (*keep)(void *, ggml_tensor *, ggml_tensor *), void * ud) {
    ggml_cuda_moe_weighted_reduction_match match;
    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) { return 0; }
    // keep the weighted product alive, not the experts: the MUL then takes the experts' buffer in place (one reader), the
    // sum still cannot land on it, and the fused kernel reads the experts unchanged (1600 MiB less at a 16384-token prompt pass)
    for (const ggml_tensor * t : { match.weighted, match.weights, match.expert_scale }) { if (t) { keep(ud, const_cast<ggml_tensor *>(t), match.dst); } }
    return match.node_count - 1;
}

void ggml_cuda_keep_sums_fork(ggml_cgraph * cgraph, void (*keep)(void *, ggml_tensor *, ggml_tensor *), void * ud) {
    for (int i = 0; i < cgraph->n_nodes; i++) { i += ggml_cuda_keep_sum_fork(cgraph, i, keep, ud); }
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    ggml_cuda_set_device(cuda_ctx->device);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_ssm_conv_state(cgraph, i, params);
        ggml_cuda_gather_gdn_prologue(cgraph, i, params);
    }
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                continue;
            }
            // Group both outputs before allocation so the shared result cannot alias intervening nodes.
            std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
            ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
            params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
            i += 5;
            break;
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
        // The gate and up outputs are not kept: the fused kernel never writes them, so the GLU output may reuse them in place.
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                // fork: where the compute will run the fused kernel (it writes the GLU only), gate and up become views of the GLU and take no memory of their
                // own. Same check as ggml_cuda_try_fuse_fork, so batch dependent: a ubatch that does not fuse keeps them apart (the dep node behind the GLU
                // sets their data once the GLU has its own). GGML_GLU_INPLACE (--moe glu-inplace): 0: expert matmuls only, as before; 1: a dense GLU writes over
                // its gate (upstream #34944); 2: also a dense gate and up take no memory
                static const int inplace = getenv("GGML_GLU_INPLACE") ? atoi(getenv("GGML_GLU_INPLACE")) : 2;
                const ggml_op op = gate->op;
                const bool alias = (op == GGML_OP_MUL_MAT_ID || inplace == 2) && ggml_are_same_layout(gate, glu) && ggml_are_same_layout(up, glu) &&
                    ggml_can_fuse_subgraph(cgraph, i, { op, op, GGML_OP_GLU }, { i + 2 }) && ggml_cuda_should_fuse_mul_mat_q(up, gate, glu);
                if (alias || inplace == 0) {
                    add_alloc_deps(i, i + 2);
                } else {
                    for (const ggml_tensor * mm : { gate, up }) {
                        for (int j = 0; j < GGML_MAX_SRC; ++j) {
                            if (mm->src[j]) {
                                params->add_alloc_dep(params->user_data, mm->src[j], glu);
                            }
                        }
                    }
                }
                for (ggml_tensor * t : { gate, up }) {
                    if (alias) {
                        t->view_src  = glu;
                        t->view_offs = 0;
                    } else if (t->view_src == glu) {
                        t->view_src = nullptr;
                    }
                }
                i += 2;
                continue;
            }
        }

        // Keep the inputs of the fused depth mix alive until its output so that they cannot alias it.
        ggml_cuda_depth_mix_match depth_mix;
        if (const int n = ggml_cuda_match_depth_mix(cgraph, i, depth_mix)) {
            for (const ggml_tensor * t : { depth_mix.stack, depth_mix.cur, depth_mix.query }) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), depth_mix.dst);
            }
            i += n - 1;
            continue;
        }

        i += ggml_cuda_keep_sum_fork(cgraph, i, params->add_alloc_dep, params->user_data);

        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                                GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                        add_alloc_deps(i, i + ops.size());
                        i += ops.size() - 1;
                    }
                }
            }
        }
    }

    // fork: the fusions that read inputs of the nodes they skip (Inkling 2's depth mix and loop controller, the conv step): those inputs stay alive
    // until the group's last node, so the allocator never lays an output of the group over bytes its kernel still reads. In the unfused order they
    // die at the skipped node (the concat): with experts on the CPU the layer state is the scheduler's copy of the CPU split's output, whose only reader
    // in the split is that concat, and the mix's output sat on it (decode PPL 1.60-1.63, different every run, 2026-11-27; mix-match-fork.h)
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_mix_match_fork mm;
        if (ggml_cuda_mix_fuse_on_fork() && ggml_mix_match_fork_at(cgraph, i, mm)) {
            const ggml_tensor * keep[3];
            for (int k = 0, n = ggml_mix_keep_fork(mm, keep); k < n; ++k) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(keep[k]), cgraph->nodes[mm.last]);
            }
            i = mm.last;
            continue;
        }
        ggml_ctrl_match_fork cm;
        if (ggml_cuda_ctrl_fuse_on_fork() && ggml_ctrl_match_fork_at(cgraph, i, cm)) {
            const ggml_tensor * keep[2];
            for (int k = 0, n = ggml_ctrl_keep_fork(cm, keep); k < n; ++k) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(keep[k]), cgraph->nodes[cm.last]);
            }
            i = cm.last;
            continue;
        }
        extern int ggml_cuda_gated_act_keep_fork(const ggml_cgraph * cgraph, int i, const ggml_tensor ** keep);   // gated-act-fork.cu
        const ggml_tensor * act = nullptr;
        if (const int end = ggml_cuda_gated_act_keep_fork(cgraph, i, &act); end > 0) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(act), cgraph->nodes[end]);
            i = end;
            continue;
        }
        const ggml_tensor * keep[GGML_CUDA_MEDIA_BLOCK_KEEP_FORK];
        static_assert(GGML_CUDA_MEDIA_BLOCK_KEEP_FORK >= 4);
        int n_keep = 0;
        extern int ggml_cuda_stream_mix_keep_fork(const ggml_cgraph * cgraph, int i, const ggml_tensor ** keep, int * n_keep);   // stream-mix-fork.cu, 4 at most
        int last = ggml_cuda_stream_mix_keep_fork(cgraph, i, keep, &n_keep);
        if (last < 0) {
            last = ggml_cuda_conv_step_keep_fork(cgraph, i, keep, n_keep);
        }
        if (last < 0) {
            last = ggml_cuda_media_block_keep_fork(cgraph, i, keep, n_keep);
        }
        if (last >= 0) {
            for (int k = 0; k < n_keep; ++k) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(keep[k]), cgraph->nodes[last]);
            }
            i = last;
        }
    }
}

// try and fuse nodes and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    std::vector<bool> nodes_fused(cgraph->n_nodes, false);
    return ggml_cuda_try_fuse_fork(cuda_ctx, cgraph, i, nodes_fused);
}

// [TAG_CONVERT_SCRATCH]
// the producer of src1: src1 itself or the source of a view/reshape of all of it
static const ggml_tensor * ggml_cuda_convert_producer(const ggml_tensor * src1) {
    if ((src1->op == GGML_OP_VIEW || src1->op == GGML_OP_RESHAPE) && src1->view_src != nullptr && src1->view_offs == 0) {
        return src1->view_src;
    }
    return src1;
}

const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const ggml_type type) {
    if (ctx.curr_stream_no != 0 || !ggml_is_contiguous(src1)) {
        return nullptr;
    }

    const ggml_tensor * producer = ggml_cuda_convert_producer(src1);
    const ggml_tensor * scratch  = ggml_cuda_convert_scratch(producer);
    if (scratch == nullptr || producer->type != src1->type || producer->data != src1->data ||
            ggml_nelements(producer) != ggml_nelements(src1) || producer->ne[0] != src1->ne[0]) {
        return nullptr;
    }

    // written in the current graph_compute call, for all rows of src1
    if (ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS) != ggml_nrows(src1) ||
            ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE) != type) {
        return nullptr;
    }

    return scratch->data;
}

const ggml_tensor * ggml_cuda_convert_read_fork(const ggml_tensor * node) {
    if ((node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) || !ggml_is_quantized(node->src[0]->type)) {
        return nullptr;
    }
    return ggml_cuda_convert_scratch(ggml_cuda_convert_producer(node->src[1]));
}

// A fused kernel at node j can write the dst of later nodes (bias, GLU, shared expert) while it reads src1.
// Keep the scratch alive over the nodes that depend on j, so those dsts do not overlap it.
static int ggml_cuda_convert_chain_end(const ggml_cgraph * cgraph, int j) {
    constexpr int horizon = 8;

    const ggml_tensor * chain[horizon + 1] = { cgraph->nodes[j] };
    int n_chain = 1;
    int end     = j;

    for (int k = j + 1; k < cgraph->n_nodes && k <= j + horizon; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        bool depends = false;
        for (int s = 0; s < GGML_MAX_SRC && !depends; ++s) {
            for (int c = 0; c < n_chain && !depends; ++c) {
                depends = node->src[s] != nullptr && (node->src[s] == chain[c] || node->src[s]->view_src == chain[c]);
            }
        }
        if (depends) {
            chain[n_chain++] = node;
            end = k;
        }
    }

    return end;
}

void ggml_cuda_convert_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_CONVERT_SCRATCH");
        return env == nullptr || atoi(env) != 0;
    }();

    // producers: the MUL of a fused RMS_NORM -> MUL, it writes q8_1 rows for MMVQ
    struct producer_info {
        int norm; // the RMS_NORM, the MUL is norm + 1
        int last; // the last node that may read the converted rows, -1 if none
    };
    std::unordered_map<const ggml_tensor *, producer_info> producers;

    for (int i = 0; i + 1 < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        ggml_tensor * mul  = cgraph->nodes[i + 1];
        if (node->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || (mul->src[0] != node && mul->src[1] != node)) {
            continue;
        }
        // a link left from an earlier split of the same graph
        mul->extra = nullptr;

        // only checks that do not depend on the batch size, the norm kernel checks the rest
        const int64_t ne0 = mul->ne[0];
        if (!enabled || (mul->type != GGML_TYPE_F32 && mul->type != GGML_TYPE_BF16) || ne0 % QK8_1 != 0 || ne0 > 4*4096) {
            continue;
        }
        producers[mul] = { i, -1 };
    }

    if (producers.empty()) {
        return;
    }

    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_tensor * src0 = node->src[0];
        const ggml_tensor * src1 = node->src[1];
        if (!ggml_is_quantized(src0->type) || !ggml_is_contiguous(src1)) {
            continue;
        }
        auto it = producers.find(ggml_cuda_convert_producer(src1));
        if (it != producers.end() && j > it->second.norm + 1 && it->first->ne[0] == src1->ne[0]) {
            it->second.last = std::max(it->second.last, ggml_cuda_convert_chain_end(cgraph, j));
        }
    }

    for (auto & [producer, info] : producers) {
        if (info.last < 0) {
            continue;
        }
        // sized for the largest MMVQ batch, so the size does not depend on the batch size
        const int64_t ne0_padded = GGML_PAD(producer->ne[0], MATRIX_ROW_PADDING);
        const size_t  nbytes     = (size_t) MMVQ_MAX_BATCH_SIZE * ne0_padded/QK8_1 * sizeof(block_q8_1);
        ggml_tensor * scratch = params->add_scratch(params->user_data, nbytes, cgraph->nodes[info.norm], cgraph->nodes[info.last]);
        const_cast<ggml_tensor *>(producer)->extra = scratch;
        scratch->extra = const_cast<ggml_tensor *>(producer);
    }
}

// the reorder looks for group members in the MMVQ_GROUP_LOOKAHEAD - 1 nodes after the head (like NUM_TO_CHECK in the Vulkan reorder); the farthest member seen so far is 65 nodes away
static constexpr int MMVQ_GROUP_LOOKAHEAD = 80;

bool ggml_cuda_fusion_reorder_mul_mat_vec_q(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    if (!ggml_cuda_mul_mat_vec_q_group_supported(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        return false;
    }

    bool grouped = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!ggml_cuda_mul_mat_vec_q_group_candidate(node) || ggml_cuda_mul_mat_fused_with_next(cgraph, i)) {
            continue;
        }
        int n = 1;
        for (int j = i + 1; j < std::min(i + MMVQ_GROUP_LOOKAHEAD, cgraph->n_nodes) && n < MMVQ_MAX_GROUP_SIZE; ++j) {
            const ggml_tensor * cand = cgraph->nodes[j];
            // stop at a SOFT_MAX or MUL_MAT_ID, as moved outputs would stay allocated across their large intermediates
            // fork: and where the graph hands rows to the host or waits for it: what is behind may run after that only
            if (cand->op == GGML_OP_SOFT_MAX || cand->op == GGML_OP_MUL_MAT_ID || cand->op == GGML_OP_MOE_BELL || cand->op == GGML_OP_MOE_ROWS) {
                break;
            }
            if (cand->src[1] != node->src[1] || !ggml_cuda_mul_mat_vec_q_group_candidate(cand) ||
                    ggml_cuda_mul_mat_fused_with_next(cgraph, j) || !ggml_cuda_can_move_before(cgraph, i + n, j)) {
                continue;
            }
            if (!ggml_cuda_matvec_joins_fork(cgraph, i, n, j)) {
                if (ggml_cuda_matvec_waits_for_fork(cgraph, i, cand)) { break; }   // the gate comes first: it leads no group, the next matvec does
                continue;
            }
            std::rotate(cgraph->nodes + i + n, cgraph->nodes + j, cgraph->nodes + j + 1);
            ++n;
        }
        grouped = grouped || n > 1;
        i += n - 1;
    }

    return grouped;
}
