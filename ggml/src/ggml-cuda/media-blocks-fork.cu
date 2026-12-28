// fork: the longest operation chains that picture and video networks repeat, each as one kernel (runs of lone nodes in the fuse-why log, 2026-12-27):
//   channel norm, before every convolution of a decoder:
//     cont(permute) -> rms_norm -> mul(weight) -> cont(permute back) [-> silu] [-> scale]        7 passes over memory become 2 reads and 1 write
//   rotation by the place in a clip or picture, before every attention:
//     rope(view) -> rope(view) -> concat [-> rope(view) -> concat ...] [-> cast to f16]           one rope for each axis on its own part of a head
//     rope -> rope [-> rope ...] [-> cast to f16]                                                 the same, each axis turned at its place in the head (ggml_rope_set_offset)
//   queries and keys, on backends of picture and video networks only:
//     [add(bias) ->] rms_norm -> mul(weight) [-> the rotation] [-> cast to f16]                    up to 9 passes over memory become 2 reads and 1 write
//   what follows a matmul in a transformer, on backends of picture and video networks only (their graphs are not recorded):
//     [add bias] [gelu or silu] [mul gate] [add residual] [cast to f16], two or more of them
// What follows a convolution (sums, scale, bias) runs inside it: conv2d.cu. GGML_CUDA_MEDIA_BLOCKS=0 turns all of them off.
// Only the blocks with a rotation keep their input until their end. The others write where the graph's last node lies, mostly exactly on their input, and a node whose
// output lies half over an input runs as before: keeping the inputs would cost a decoder one more buffer at its peak.
#include "common.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "unary.cuh"
#include "../ggml-det-math.h"
#include "ggml-impl.h"
#include "media-blocks-fork.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <numeric>

bool ggml_cuda_media_blocks_on_fork() {
    static const bool on = !getenv("GGML_CUDA_MEDIA_BLOCKS") || atoi(getenv("GGML_CUDA_MEDIA_BLOCKS")) != 0;
    return on;
}

namespace {

bool is_view(const ggml_tensor * t) {
    return t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

// only the next step of the chain reads node i
bool one_reader(const ggml_cgraph * g, int i) {
    return ggml_node_get_use_count(g, i) == 1 && !(g->nodes[i]->flags & GGML_TENSOR_FLAG_OUTPUT);
}

int next_node(const ggml_cgraph * g, int i) {
    for (++i; i < g->n_nodes && is_view(g->nodes[i]); ++i) {}
    return i < g->n_nodes ? i : -1;
}

//
// channel norm, x: [width, height, channels, frames]
//

struct chan_norm {
    const ggml_tensor * x      = nullptr; // permuted view of the input, channels first
    const ggml_tensor * weight = nullptr;
    float eps   = 0.0f;
    bool  silu  = false;
    float scale = 1.0f;
    float bias  = 0.0f;
    int   last  = -1;
};

bool match_chan_norm(const ggml_cgraph * g, int i, chan_norm & m) {
    const ggml_tensor * to = g->nodes[i];
    if (to->op != GGML_OP_CONT || to->type != GGML_TYPE_F32 || to->src[0]->type != GGML_TYPE_F32 || to->src[0]->op != GGML_OP_PERMUTE || !one_reader(g, i)) {
        return false;
    }
    m.x = to->src[0];
    // the input lies as [width, height, channels, frames] without gaps
    const int64_t C = to->ne[0], W = to->ne[1], H = to->ne[2];
    if (m.x->nb[1] != sizeof(float) || m.x->nb[2] != W * sizeof(float) || m.x->nb[0] != W * H * sizeof(float) || m.x->nb[3] != W * H * C * sizeof(float) ||
            ggml_nelements(to) > INT32_MAX) {
        return false;
    }
    const int i_norm = next_node(g, i);
    const int i_mul  = i_norm < 0 ? -1 : next_node(g, i_norm);
    if (i_mul < 0 || i_mul + 2 >= g->n_nodes || i_norm != i + 1 || i_mul != i_norm + 1) {
        return false;
    }
    const ggml_tensor * norm = g->nodes[i_norm], * mul = g->nodes[i_mul], * back = g->nodes[i_mul + 1], * from = g->nodes[i_mul + 2];
    if (norm->op != GGML_OP_RMS_NORM || norm->src[0] != to || !one_reader(g, i_norm) || mul->op != GGML_OP_MUL || mul->src[0] != norm || !one_reader(g, i_mul)) {
        return false;
    }
    m.eps    = ggml_get_op_params_f32(norm, 0);
    m.weight = mul->src[1];
    if (m.weight->type != GGML_TYPE_F32 || m.weight->ne[0] != C || ggml_nelements(m.weight) != C || !ggml_is_contiguous(m.weight)) {
        return false;
    }
    if (back->op != GGML_OP_PERMUTE || back->src[0] != mul || !one_reader(g, i_mul + 1) || back->nb[2] != sizeof(float) || back->ne[0] != W || back->ne[1] != H ||
            back->ne[2] != C || back->nb[0] != C * sizeof(float) || from->op != GGML_OP_CONT || from->src[0] != back || from->type != GGML_TYPE_F32) {
        return false;
    }
    m.last = i_mul + 2;
    if (m.last + 1 < g->n_nodes && one_reader(g, m.last)) {
        const ggml_tensor * t = g->nodes[m.last + 1];
        if (t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SILU && t->src[0] == from && ggml_is_contiguous(t)) {
            m.silu = true;
            m.last++;
        }
    }
    if (m.last + 1 < g->n_nodes && one_reader(g, m.last)) {
        const ggml_tensor * t = g->nodes[m.last + 1];
        if (t->op == GGML_OP_SCALE && t->src[0] == g->nodes[m.last] && ggml_is_contiguous(t)) {
            m.scale = ggml_get_op_params_f32(t, 0);
            m.bias  = ggml_get_op_params_f32(t, 1);
            m.last++;
        }
    }
    return true;
}

// one thread a pixel: neighbours read neighbours, for each channel
template <bool silu>
static __global__ void chan_norm_kernel(const float * __restrict__ x, const float * __restrict__ weight, float * out, const int n_pixel, const int n_channel, const float eps,
        const float scale, const float bias) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pixel) {
        return;
    }
    const int64_t frame = (int64_t) blockIdx.y * n_channel * n_pixel;
    x   += frame + p;
    out += frame + p;
    float sum = 0.0f;
#pragma unroll 8
    for (int c = 0; c < n_channel; ++c) {
        const float v = x[(int64_t) c * n_pixel];
        sum += v * v;
    }
    const float f = rsqrtf(sum / n_channel + eps);
#pragma unroll 4
    for (int c = 0; c < n_channel; ++c) {
        float v = x[(int64_t) c * n_pixel] * f * weight[c];
        if constexpr (silu) {
            v = ggml_cuda_op_silu_single(v);
        }
        out[(int64_t) c * n_pixel] = v * scale + bias;
    }
}

//
// rotation by axis, x: [head size, heads, tokens]
//

struct rope_axes {
    const ggml_tensor * x = nullptr; // where a head starts: the heads, or the part of the first axis cut out of them
    const ggml_tensor * pos[GGML_CUDA_ROPE_AXES_FORK] = {}; // nullptr: these values are not turned
    int   dims[GGML_CUDA_ROPE_AXES_FORK] = {};
    float base[GGML_CUDA_ROPE_AXES_FORK] = {};
    float scale[GGML_CUDA_ROPE_AXES_FORK] = {}; // of the positions
    int   n    = 0;
    int   last = -1;
    bool  in_place = false; // x are the heads

    void add(const ggml_tensor * p, int d, float b, float f) {
        pos[n]    = p;
        dims[n]   = d;
        scale[n]  = f;
        base[n++] = b;
    }
};

const ggml_tensor * root(const ggml_tensor * t) {
    return t->view_src ? t->view_src : t;
}

// a rotation that the kernels here know
bool is_turn(const ggml_tensor * r) {
    const ggml_tensor * x = r->src[0];
    return r->op == GGML_OP_ROPE && r->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && !r->src[2] && ggml_get_op_params_i32(r, 2) == GGML_ROPE_TYPE_NORMAL &&
        ggml_get_op_params_i32(r, 1) % 2 == 0 && ggml_get_op_params_i32(r, 15) % 2 == 0 && x->ne[0] % 2 == 0 && x->nb[0] == sizeof(float) && x->ne[3] == 1 &&
        ggml_get_op_params_f32(r, 7) == 0.0f && ggml_get_op_params_f32(r, 8) == 1.0f;
}

// each axis turned at its place in the head
bool match_rope_in_place(const ggml_cgraph * g, int i, rope_axes & m) {
    m.x        = g->nodes[i]->src[0];
    m.in_place = true;
    const int d = (int) m.x->ne[0];
    int at = 0, n_turned = 0;
    for (int j = i; j >= 0 && is_turn(g->nodes[j]); j = next_node(g, j)) {
        const ggml_tensor * r = g->nodes[j];
        const int offs = ggml_get_op_params_i32(r, 15), n = ggml_get_op_params_i32(r, 1);
        if ((j > i && (r->src[0] != g->nodes[m.last] || !one_reader(g, m.last))) || offs < at || offs + n > d || m.n + (offs > at) >= GGML_CUDA_ROPE_AXES_FORK) {
            break;
        }
        if (offs > at) {
            m.add(nullptr, offs - at, 1.0f, 1.0f);
        }
        m.add(r->src[1], n, ggml_get_op_params_f32(r, 5), ggml_get_op_params_f32(r, 6));
        at     = offs + n;
        m.last = j;
        n_turned++;
    }
    if (n_turned < 2 || (at < d && m.n == GGML_CUDA_ROPE_AXES_FORK)) {
        return false;
    }
    if (at < d) {
        m.add(nullptr, d - at, 1.0f, 1.0f);
    }
    return true;
}

// each axis cut out of the head, turned and put together again
bool match_rope_parts(const ggml_cgraph * g, int i, rope_axes & m) {
    size_t offs = 0;
    int    j = i, i_joined = -1; // node with the axes so far
    while (m.n < GGML_CUDA_ROPE_AXES_FORK) {
        const ggml_tensor * r = g->nodes[j];
        if (!is_turn(r) || !one_reader(g, j)) {
            break;
        }
        const ggml_tensor * x = r->src[0];
        if (ggml_get_op_params_i32(r, 1) != x->ne[0] || ggml_get_op_params_i32(r, 15) != 0) {
            break;
        }
        if (m.n == 0) {
            m.x = x;
        } else if (root(x) != root(m.x) || x->view_offs != m.x->view_offs + offs || x->ne[1] != m.x->ne[1] || x->ne[2] != m.x->ne[2] ||
                x->nb[1] != m.x->nb[1] || x->nb[2] != m.x->nb[2]) {
            break;
        }
        int i_end = j;
        if (m.n > 0) {
            i_end = next_node(g, j);
            const ggml_tensor * c = i_end < 0 ? nullptr : g->nodes[i_end];
            if (!c || c->op != GGML_OP_CONCAT || ggml_get_op_params_i32(c, 0) != 0 || c->src[0] != g->nodes[i_joined] || c->src[1] != r || !ggml_is_contiguous(c)) {
                break;
            }
            m.last = i_end;
        }
        i_joined = i_end;
        m.add(r->src[1], (int) x->ne[0], ggml_get_op_params_f32(r, 5), ggml_get_op_params_f32(r, 6));
        offs += x->ne[0] * sizeof(float);
        j = next_node(g, i_end);
        if (j < 0 || !one_reader(g, i_end)) {
            break;
        }
    }
    return m.last >= 0;
}

bool match_rope_axes(const ggml_cgraph * g, int i, rope_axes & m) {
    const int i_next = next_node(g, i);
    if (i_next < 0 || !(g->nodes[i_next]->src[0] == g->nodes[i] ? match_rope_in_place(g, i, m) : match_rope_parts(g, i, m))) {
        return false;
    }
    const int i_cast = next_node(g, m.last);
    if (i_cast >= 0 && one_reader(g, m.last)) {
        const ggml_tensor * t = g->nodes[i_cast];
        if (t->op == GGML_OP_CPY && t->src[0] == g->nodes[m.last] && t->type == GGML_TYPE_F16 && ggml_is_contiguous(t)) {
            m.last = i_cast;
        }
    }
    return ggml_nelements(g->nodes[m.last]) <= INT32_MAX;
}

struct rope_axes_args {
    const int32_t * pos[GGML_CUDA_ROPE_AXES_FORK];
    int             end[GGML_CUDA_ROPE_AXES_FORK]; // first value behind the axis
    float           theta[GGML_CUDA_ROPE_AXES_FORK];
    float           scale[GGML_CUDA_ROPE_AXES_FORK];
};

// sine and cosine for the pair of values from place i0 of a head on, computed as rope.cu does it: the values are the same bit for bit
struct turn {
    float s, c;
    bool  still;

    __device__ turn(const rope_axes_args & A, const int i0, const int token) : s(0.0f), c(1.0f) {
        int axis = 0;
        while (i0 >= A.end[axis]) {
            ++axis;
        }
        still = !A.pos[axis];
        if (!still) {
            const int iw = i0 - (axis ? A.end[axis - 1] : 0);
            ggml_det_sincosf(A.scale[axis] * (A.pos[axis][token] * ggml_det_powf(A.theta[axis], iw / 2.0f)), &s, &c);
        }
    }

    __device__ float2 operator()(const float2 v) const {
        return still ? v : make_float2(v.x * c - v.y * s, v.x * s + v.y * c);
    }
};

static __device__ __forceinline__ void store_pair(float * out, const float2 v) {
    *(float2 *) out = v;
}

static __device__ __forceinline__ void store_pair(half * out, const float2 v) {
    *(half2 *) out = make_half2(ggml_cuda_cast<half>(v.x), ggml_cuda_cast<half>(v.y));
}

// the kernels here read and write a pair of values at once
bool in_pairs(const ggml_tensor * t) {
    return !t || ((uintptr_t) t->data % (2 * ggml_type_size(t->type)) == 0 && t->nb[1] % (2 * ggml_type_size(t->type)) == 0 && t->nb[2] % (2 * ggml_type_size(t->type)) == 0);
}

// a thread for each pair of values in the head of a token: all its heads turn by the same angle, which costs more than the turns
template <typename D>
static __global__ void rope_axes_kernel(const float * x, D * out, const rope_axes_args A, const int n_half, const int n_head, const int n_token, const int s1, const int s2) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x, token = e / n_half, i0 = 2 * (e - token * n_half);
    if (token >= n_token) {
        return;
    }
    const turn t(A, i0, token);
    x   += (int64_t) token * s2 + i0;
    out += (int64_t) token * n_head * 2 * n_half + i0;
    for (int head = 0; head < n_head; ++head) {
        store_pair(out + head * 2 * n_half, t(*(const float2 *) (x + head * s1)));
    }
}

bool overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

//
// queries and keys, x: [values, rows], no gaps, or [head size, heads, tokens] with a norm for each head
//

struct head_norm {
    const ggml_tensor * x = nullptr, * bias = nullptr, * weight = nullptr;
    float eps = 0.0f;
    bool  by_head = false;
    rope_axes rope; // rope.n 0: none
    int last = -1;
};

bool match_head_norm(const ggml_cgraph * g, int i, head_norm & m) {
    const ggml_tensor * add = g->nodes[i]->op == GGML_OP_ADD ? g->nodes[i] : nullptr;
    const int i_norm = !add ? i : one_reader(g, i) ? next_node(g, i) : -1;
    if (i_norm < 0 || g->nodes[i_norm]->op != GGML_OP_RMS_NORM || (add && g->nodes[i_norm]->src[0] != add) || !one_reader(g, i_norm)) {
        return false;
    }
    const ggml_tensor * norm = g->nodes[i_norm];
    const int i_mul = next_node(g, i_norm);
    const ggml_tensor * mul = i_mul < 0 ? nullptr : g->nodes[i_mul];
    if (!mul || mul->op != GGML_OP_MUL || mul->src[0] != norm || (mul->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const auto row = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == mul->ne[0] && ggml_nelements(t) == t->ne[0] && t->nb[0] == sizeof(float);
    };
    m.x      = add ? add->src[0] : norm->src[0];
    m.bias   = add ? add->src[1] : nullptr;
    m.weight = mul->src[1];
    if (m.x->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(m.x, mul) || m.x->nb[0] != sizeof(float) || !ggml_is_contiguous(mul) ||
            (m.bias && !row(m.bias)) || !row(m.weight) || mul->ne[0] % 2 != 0 || ggml_nelements(mul) > INT32_MAX) {
        return false;
    }
    memcpy(&m.eps, norm->op_params, sizeof(float));
    m.last = i_mul;
    const bool whole = ggml_is_contiguous(m.x);
    if (!one_reader(g, i_mul)) {
        return add && whole;
    }
    const int i_next = next_node(g, i_mul);
    const ggml_tensor * t = i_next < 0 ? nullptr : g->nodes[i_next];
    rope_axes r;
    if (t && t->op == GGML_OP_ROPE && match_rope_axes(g, i_next, r) && root(r.x) == root(mul) && r.x->data == mul->data) {
        // the heads of a row, all of them, and nobody else reads them
        const ggml_tensor * heads = r.in_place ? r.x : r.x->src[0];
        int d = 0;
        for (int k = 0; k < r.n; ++k) {
            d += r.dims[k];
        }
        int i_heads = i_mul;
        while (i_heads < i_next && g->nodes[i_heads] != heads) {
            ++i_heads;
        }
        const bool fits   = std::lcm(32, d / 2) <= 256; // whole warps and half a head: head_norm_kernel
        const bool of_row = whole && heads->op == GGML_OP_RESHAPE && heads->src[0] == mul && heads->ne[0] * heads->ne[1] == mul->ne[0];
        if (fits && i_heads < i_next && heads->ne[0] == d && (of_row || (heads == mul && r.in_place)) &&
                r.x->ne[1] == heads->ne[1] && r.x->ne[2] == heads->ne[2] && r.x->nb[1] == heads->nb[1] && r.x->nb[2] == heads->nb[2] &&
                ggml_node_get_use_count(g, i_heads) == (r.in_place ? 1 : r.n)) {
            m.rope    = r;
            m.last    = r.last;
            m.by_head = heads == mul;
        }
    } else if (t && t->op == GGML_OP_CPY && t->type == GGML_TYPE_F16 && ggml_is_contiguous(t) && t->src[0]->op == GGML_OP_RESHAPE && t->src[0]->src[0] == mul &&
            ggml_nelements(t) == ggml_nelements(mul)) {
        for (int j = i_mul + 1; j < i_next; ++j) {
            if (g->nodes[j] == t->src[0] && one_reader(g, j)) {
                m.last = i_next;
            }
        }
    }
    return m.rope.n > 0 || (add && whole); // a norm and its weight alone have a kernel elsewhere
}

// a block for each token, whose row is normed whole (n_norm 1) or each of its n_norm heads. With a rotation the block is a multiple of half a head wide:
// a thread has the same place in every head, and one angle
template <bool rotate, typename D>
static __global__ void head_norm_kernel(const float * x, const float * bias, const float * weight, D * out, const int n_value, const float eps, const rope_axes_args A, const int n_half,
        const int n_norm, const int s_norm, const int s_token) {
    __shared__ float s_sum[2][16];
    const int token = blockIdx.x;
    x   += (int64_t) token * s_token;
    out += (int64_t) token * n_norm * n_value;
    const turn t(A, rotate ? 2 * (threadIdx.x % n_half) : 0, token);
    const auto in = [&](const int k) {
        const float2 v = *(const float2 *) (x + k), b = bias ? *(const float2 *) (bias + k) : make_float2(0.0f, 0.0f);
        return bias ? make_float2(v.x + b.x, v.y + b.y) : v;
    };
    for (int r = 0; r < n_norm; ++r, x += s_norm, out += n_value) {
        float sum = 0.0f;
        for (int k = 2 * threadIdx.x; k < n_value; k += 2 * blockDim.x) {
            const float2 v = in(k);
            sum += v.x * v.x + v.y * v.y;
        }
        sum = block_reduce<block_reduce_method::SUM>(sum, s_sum[r % 2]); // all threads have read one before the next but one is written
        const float scale = rsqrtf(sum / n_value + eps);
        for (int k = 2 * threadIdx.x; k < n_value; k += 2 * blockDim.x) {
            const float2 v = in(k), w = *(const float2 *) (weight + k), u = make_float2(v.x * scale * w.x, v.y * scale * w.y);
            store_pair(out + k, rotate ? t(u) : u);
        }
    }
}

rope_axes_args rope_args(const rope_axes & m, int & d) {
    rope_axes_args A = {};
    A.end[0] = 1; // without a rotation: one axis that stays
    d = 0;
    for (int k = 0; k < m.n; ++k) {
        A.pos[k]   = m.pos[k] ? (const int32_t *) m.pos[k]->data : nullptr;
        A.end[k]   = d += m.dims[k];
        A.theta[k] = powf(m.base[k], -2.0f / m.dims[k]);
        A.scale[k] = m.scale[k];
    }
    return A;
}

//
// row tail, x: [values, rows], no gaps
//

struct row_tail {
    const ggml_tensor * x = nullptr, * bias = nullptr, * gate = nullptr, * rest = nullptr;
    int act  = 0; // 1: gelu, 2: silu
    int last = -1;
};

bool match_row_tail(const ggml_cgraph * g, int i, row_tail & m) {
    const ggml_tensor * first = g->nodes[i];
    if ((first->op != GGML_OP_ADD && first->op != GGML_OP_MUL) || !ggml_is_contiguous(first) || ggml_nelements(first) > INT32_MAX) {
        return false;
    }
    const auto row = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == first->ne[0] && ggml_nelements(t) == t->ne[0] && t->nb[0] == sizeof(float);
    };
    const ggml_tensor * cur = first->src[0];
    m.x = cur;
    if (cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || !ggml_are_same_shape(cur, first) || !row(first->src[1]) || ggml_nrows(first) < 2) {
        return false;
    }
    int step = 0, n = 0;
    for (int j = i; j < g->n_nodes; ++j) {
        const ggml_tensor * t = g->nodes[j];
        if (t->op == GGML_OP_RESHAPE && t->src[0] == cur && j > i) { // the heads of a row, on the way to the cast
            if (!one_reader(g, m.last) || j + 1 >= g->n_nodes || g->nodes[j + 1]->op != GGML_OP_CPY || g->nodes[j + 1]->src[0] != t || !one_reader(g, j)) {
                break;
            }
            cur = t;
            continue;
        }
        if (is_view(t)) {
            continue;
        }
        if (j > i && !one_reader(g, m.last)) {
            break;
        }
        if (t->op == GGML_OP_CPY && t->src[0] == cur && t->type == GGML_TYPE_F16 && ggml_is_contiguous(t)) {
            m.last = j;
            n++;
            break;
        }
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_are_same_shape(t, first)) {
            break;
        }
        if (t->op == GGML_OP_ADD && t->src[0] == cur && row(t->src[1]) && step < 1) {
            m.bias = t->src[1];
            step   = 1;
        } else if (t->op == GGML_OP_UNARY && t->src[0] == cur && step < 2 && (ggml_get_unary_op(t) == GGML_UNARY_OP_GELU || ggml_get_unary_op(t) == GGML_UNARY_OP_SILU)) {
            m.act = ggml_get_unary_op(t) == GGML_UNARY_OP_GELU ? 1 : 2;
            step  = 2;
        } else if (t->op == GGML_OP_MUL && t->src[0] == cur && row(t->src[1]) && step < 3) {
            m.gate = t->src[1];
            step   = 3;
        } else if (t->op == GGML_OP_ADD && (t->src[0] == cur) != (t->src[1] == cur) && step < 4) {
            const ggml_tensor * o = t->src[0] == cur ? t->src[1] : t->src[0];
            if (o->type != GGML_TYPE_F32 || !ggml_is_contiguous(o) || !ggml_are_same_shape(o, first)) {
                break;
            }
            m.rest = o;
            step   = 4;
        } else {
            break;
        }
        cur    = t;
        m.last = j;
        n++;
    }
    return n >= 2;
}

template <int act, typename D>
static __global__ void row_tail_kernel(const float * x, const float * bias, const float * gate, const float * rest, D * out, const int n_value, const int n) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) {
        return;
    }
    const int k = e % n_value;
    float     v = x[e];
    if (bias) {
        v += bias[k];
    }
    if constexpr (act == 1) {
        v = ggml_cuda_op_gelu_single(v);
    } else if constexpr (act == 2) {
        v = ggml_cuda_op_silu_single(v);
    }
    if (gate) {
        v *= gate[k];
    }
    if (rest) {
        v += rest[e];
    }
    out[e] = ggml_cuda_cast<D>(v);
}

} // namespace

int ggml_cuda_media_block_keep_fork(const ggml_cgraph * cgraph, int i, const ggml_tensor ** keep, int & n_keep) {
    n_keep = 0;
    const auto kept = [&](const ggml_tensor * x, const rope_axes & r, int last) {
        keep[n_keep++] = x;
        for (int k = 0; k < r.n; ++k) {
            if (r.pos[k]) {
                keep[n_keep++] = r.pos[k];
            }
        }
        return last;
    };
    const ggml_op op = cgraph->nodes[i]->op;
    head_norm h;
    if (ggml_cuda_media_blocks_on_fork() && (op == GGML_OP_ADD || op == GGML_OP_RMS_NORM) && match_head_norm(cgraph, i, h) && h.rope.n > 0) {
        return kept(h.x, h.rope, h.last);
    }
    rope_axes m;
    return ggml_cuda_media_blocks_on_fork() && op == GGML_OP_ROPE && match_rope_axes(cgraph, i, m) ? kept(m.x, m, m.last) : -1;
}

int ggml_cuda_try_fuse_media_block_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, bool media) {
    if (!ggml_cuda_media_blocks_on_fork()) {
        return 0;
    }
    const ggml_op op = cgraph->nodes[i]->op;
    if (op == GGML_OP_CONV_2D) {
        return ggml_cuda_try_fuse_conv2d_tail_fork(ctx, cgraph, i);
    }
    static const bool every = getenv("GGML_CUDA_MEDIA_BLOCKS") && atoi(getenv("GGML_CUDA_MEDIA_BLOCKS")) == 2; // for the operation tests, which run no such network
    media = media || every;
    head_norm h;
    if (media && (op == GGML_OP_ADD || op == GGML_OP_RMS_NORM) && match_head_norm(cgraph, i, h)) {
        const ggml_tensor * out = cgraph->nodes[h.last];
        bool free = (!h.bias || !overlap(h.bias, out)) && !overlap(h.weight, out) && (!overlap(h.x, out) || (h.rope.n == 0 && h.x->data == out->data && out->type == GGML_TYPE_F32));
        for (int k = 0; k < h.rope.n; ++k) {
            free = free && (!h.rope.pos[k] || !overlap(h.rope.pos[k], out));
        }
        if (free && in_pairs(h.x) && in_pairs(h.bias) && in_pairs(h.weight) && in_pairs(out)) {
            int d = 0;
            const rope_axes_args A = rope_args(h.rope, d);
            const int n_value = (int) h.x->ne[0], n_norm = h.by_head ? (int) h.x->ne[1] : 1, n_token = (int) (ggml_nrows(h.x) / n_norm);
            const int s_norm = (int) (h.x->nb[1] / sizeof(float)), s_token = h.by_head ? (int) (h.x->nb[2] / sizeof(float)) : s_norm;
            const int n_thread = h.rope.n ? std::lcm(32, d / 2) : 64; // narrow: many rows at once, and a wider block computes each angle several times
            const auto run = [&](auto kernel, auto * data) {
                kernel<<<n_token, n_thread, 0, ctx.stream()>>>((const float *) h.x->data, h.bias ? (const float *) h.bias->data : nullptr, (const float *) h.weight->data, data,
                    n_value, h.eps, A, d / 2, n_norm, s_norm, s_token);
            };
            if (out->type == GGML_TYPE_F16) {
                h.rope.n ? run(head_norm_kernel<true, half>, (half *) out->data) : run(head_norm_kernel<false, half>, (half *) out->data);
            } else {
                h.rope.n ? run(head_norm_kernel<true, float>, (float *) out->data) : run(head_norm_kernel<false, float>, (float *) out->data);
            }
            return h.last - i;
        }
    }
    if (media && (op == GGML_OP_ADD || op == GGML_OP_MUL)) {
        row_tail m;
        if (!match_row_tail(cgraph, i, m)) {
            return 0;
        }
        const ggml_tensor * out = cgraph->nodes[m.last];
        for (const ggml_tensor * t : { m.x, m.bias, m.gate, m.rest }) {
            const bool on_place = t && (t == m.x || t == m.rest) && t->data == out->data && out->type == GGML_TYPE_F32;
            if (t && overlap(t, out) && !on_place) {
                return 0;
            }
        }
        const int n = (int) ggml_nelements(m.x), blocks = (n + 255) / 256;
        const auto at  = [](const ggml_tensor * t) { return t ? (const float *) t->data : nullptr; };
        const auto run = [&](auto kernel, auto * data) {
            kernel<<<blocks, 256, 0, ctx.stream()>>>(at(m.x), at(m.bias), at(m.gate), at(m.rest), data, (int) m.x->ne[0], n);
        };
        if (out->type == GGML_TYPE_F16) {
            half * d = (half *) out->data;
            m.act == 0 ? run(row_tail_kernel<0, half>, d) : m.act == 1 ? run(row_tail_kernel<1, half>, d) : run(row_tail_kernel<2, half>, d);
        } else {
            float * d = (float *) out->data;
            m.act == 0 ? run(row_tail_kernel<0, float>, d) : m.act == 1 ? run(row_tail_kernel<1, float>, d) : run(row_tail_kernel<2, float>, d);
        }
        return m.last - i;
    }
    if (op == GGML_OP_CONT) {
        chan_norm m;
        if (!match_chan_norm(cgraph, i, m)) {
            return 0;
        }
        const ggml_tensor * out = cgraph->nodes[m.last];
        // a pixel is read whole before it is written: the output may lie exactly on the input
        if ((overlap(m.x, out) && m.x->data != out->data) || overlap(m.weight, out)) {
            return 0;
        }
        const int n_channel = (int) m.x->ne[0], n_pixel = (int) (m.x->ne[1] * m.x->ne[2]);
        const dim3 grid((n_pixel + 255) / 256, (unsigned) m.x->ne[3]);
        const auto run = [&](auto kernel) {
            kernel<<<grid, 256, 0, ctx.stream()>>>((const float *) m.x->data, (const float *) m.weight->data, (float *) out->data, n_pixel, n_channel, m.eps, m.scale, m.bias);
        };
        if (m.x->ne[3] > 65535) {
            return 0;
        }
        m.silu ? run(chan_norm_kernel<true>) : run(chan_norm_kernel<false>);
        return m.last - i;
    }
    if (op == GGML_OP_ROPE) {
        rope_axes m;
        if (!match_rope_axes(cgraph, i, m)) {
            return 0;
        }
        const ggml_tensor * out = cgraph->nodes[m.last];
        int d = 0;
        const rope_axes_args A = rope_args(m, d);
        for (int k = 0; k < m.n; ++k) {
            if (m.pos[k] && overlap(m.pos[k], out)) {
                return 0;
            }
        }
        const int s1 = (int) (m.x->nb[1] / sizeof(float)), s2 = (int) (m.x->nb[2] / sizeof(float));
        const int n_head = (int) m.x->ne[1], n_token = (int) m.x->ne[2];
        // the whole input, from its first head to its last
        const char * x0 = (const char *) m.x->data, * x1 = x0 + ((int64_t) (n_token - 1) * s2 + (int64_t) (n_head - 1) * s1 + d) * sizeof(float);
        const char * o0 = (const char *) out->data, * o1 = o0 + ggml_nbytes(out);
        const bool   on_place = x0 == o0 && out->type == GGML_TYPE_F32 && s1 == d && s2 == d * n_head;
        if ((x0 < o1 && o0 < x1 && !on_place) || !in_pairs(m.x) || !in_pairs(out)) {
            return 0;
        }
        const int blocks = (int) (((int64_t) n_token * (d / 2) + 255) / 256);
        if (out->type == GGML_TYPE_F16) {
            rope_axes_kernel<half><<<blocks, 256, 0, ctx.stream()>>>((const float *) x0, (half *) out->data, A, d / 2, n_head, n_token, s1, s2);
        } else {
            rope_axes_kernel<float><<<blocks, 256, 0, ctx.stream()>>>((const float *) x0, (float *) out->data, A, d / 2, n_head, n_token, s1, s2);
        }
        return m.last - i;
    }
    return 0;
}
