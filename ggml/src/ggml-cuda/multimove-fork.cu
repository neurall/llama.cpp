// fork: data movement in one launch. A decode graph moves state in many small nodes: the recurrent state block of each GDN layer (build_rs: a gather of
// every state, the copy of the extra states back, the conv state's concat and store) is 10-20 GET_ROWS / CPY / FILL launches a layer, 300-600 a round
// on Qwen4 MTP. Here the node at i and the later moves of a window that do not depend on anything between run as one kernel: each one a 2D move
// dst row r = src row (idx ? idx[r] : r), or a fill. A move that reads what an earlier member writes (the copy of a gathered state) is left for the
// next group, so the members never touch each other's memory and one kernel keeps the graph's order.
#include "common.cuh"
#include "internal-ops.cuh"

#include <atomic>
#include <vector>

bool ggml_cuda_hidden_copy_overlap_fork(const ggml_tensor * node, const ggml_tensor * t);   // fusion.cu: t's output on the q8_1 copy that node's launch writes or reads

constexpr int MMOVE_MAX = 16;

struct mmove_op {
    const char *    src;      // nullptr: fill
    const int32_t * idx;      // nullptr: row r
    char *          dst;
    int64_t         ne0;      // floats a row
    int64_t         nrows;
    int64_t         src_nb1;
    int64_t         dst_nb1;
    float           fill;
};

struct mmove_args {
    mmove_op op[MMOVE_MAX];
    int      start[MMOVE_MAX + 1];   // first block of each op
    int      n;
};

constexpr int MMOVE_THREADS = 256, MMOVE_PER_BLOCK = MMOVE_THREADS * 4;

static __global__ void mmove_kernel(const mmove_args a) {
    int o = 0;
    while (o + 1 < a.n && (int) blockIdx.x >= a.start[o + 1]) { ++o; }
    const mmove_op & p = a.op[o];
    const int64_t n  = p.ne0 * p.nrows;
    const int64_t e0 = (int64_t) (blockIdx.x - a.start[o]) * MMOVE_PER_BLOCK;
    for (int64_t e = e0 + threadIdx.x; e < n && e < e0 + MMOVE_PER_BLOCK; e += MMOVE_THREADS) {
        const int64_t r = e / p.ne0, c = e - r * p.ne0;
        float v = p.fill;
        if (p.src) {
            const int64_t rs = p.idx ? p.idx[r] : r;
            v = ((const float *) (p.src + rs * p.src_nb1))[c];
        }
        ((float *) (p.dst + r * p.dst_nb1))[c] = v;
    }
}

// the bytes a tensor's elements span (a strided view spans more than ggml_nbytes)
static void mmove_span(const ggml_tensor * t, uintptr_t & lo, uintptr_t & hi) {
    lo = (uintptr_t) t->data;
    size_t s = ggml_type_size(t->type);
    for (int k = 0; k < GGML_MAX_DIMS; ++k) { s += (size_t) (t->ne[k] - 1) * t->nb[k]; }
    hi = lo + (ggml_nelements(t) > 0 ? s : 0);
}

static bool mmove_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) { return false; }
    uintptr_t a0, a1, b0, b1;
    mmove_span(a, a0, a1);
    mmove_span(b, b0, b1);
    return a0 < b1 && b0 < a1;
}

// node t as one 2D move: F32 rows of unit stride, at most 2 dims used
static bool mmove_of(const ggml_tensor * t, mmove_op & m) {
    const auto rows2d = [](const ggml_tensor * x) {
        return x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && x->ne[2] == 1 && x->ne[3] == 1 && x->nb[1] % sizeof(float) == 0;
    };
    if (ggml_nelements(t) == 0 || !rows2d(t) || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    m = {};
    m.dst = (char *) t->data; m.ne0 = t->ne[0]; m.nrows = t->ne[1]; m.dst_nb1 = t->nb[1];
    switch (t->op) {
        case GGML_OP_GET_ROWS: {
            const ggml_tensor * s = t->src[0], * ix = t->src[1];
            if (!rows2d(s) || ix->type != GGML_TYPE_I32 || !ggml_is_contiguous(ix) || ix->ne[0] != t->ne[1] || ix->ne[1] != 1 || s->ne[0] != t->ne[0]) { return false; }
            m.src = (const char *) s->data; m.idx = (const int32_t *) ix->data; m.src_nb1 = s->nb[1];
            return true;
        }
        case GGML_OP_CPY:
        case GGML_OP_CONT: {
            const ggml_tensor * s = t->src[0];
            if (!rows2d(s) || s->ne[0] != t->ne[0] || s->ne[1] != t->ne[1]) { return false; }
            m.src = (const char *) s->data; m.src_nb1 = s->nb[1];
            return true;
        }
        case GGML_OP_FILL:
            m.fill = ggml_get_op_params_f32(t, 0);
            return true;
        default:
            return false;
    }
}

// what node t reads (its sources' memory)
static bool mmove_reads_overlap(const ggml_tensor * t, const ggml_tensor * x) {
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (t->src[s] && (t->op != GGML_OP_FILL) && mmove_overlap(t->src[s], x)) { return true; }
    }
    return false;
}

// GGML_CUDA_MULTI_MOVE=0 turns it off. Marks the later members in nodes_fused and returns -1 when it ran (node i included), 0 otherwise.
// far: the members past i, for the stream note (g_mm_multi_far).
int ggml_cuda_try_fuse_multimove_fork(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, std::vector<bool> & nodes_fused, std::vector<int> & far) {
    static const bool on = !getenv("GGML_CUDA_MULTI_MOVE") || atoi(getenv("GGML_CUDA_MULTI_MOVE")) != 0;
    static const int  win = [] { const char * e = getenv("GGML_CUDA_MULTI_MOVE_WIN"); return e ? atoi(e) : 64; }();
    mmove_args a = {};
    int idx[MMOVE_MAX];
    if (!on || !mmove_of(cgraph->nodes[i], a.op[0])) {
        return 0;
    }
    idx[0] = i;
    a.n = 1;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + win && a.n < MMOVE_MAX; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        // a member past i runs before the loop comes to it: it must not wait for an asynchronous input (the join is node i's only)
        if (nodes_fused[j] || ggml_cuda_internal_async_reads(ctx, t) || !mmove_of(t, a.op[a.n])) { continue; }
        bool safe = true;
        // the members: t neither reads nor writes what one of them writes, and writes nothing one of them reads
        for (int q = 0; q < a.n && safe; ++q) {
            const ggml_tensor * m = cgraph->nodes[idx[q]];
            safe = !mmove_overlap(t, m) && !mmove_reads_overlap(t, m) && !mmove_reads_overlap(m, t);
        }
        // the nodes it moves ahead of: t reads nothing they write and writes nothing they read or write
        for (int k = i + 1; k < j && safe; ++k) {
            const ggml_tensor * b = cgraph->nodes[k];
            bool member = false;
            for (int q = 1; q < a.n; ++q) { member |= idx[q] == k; }
            // a node marked fused already ran (an earlier group, a fusion that runs nodes ahead): its writes are done, it reads nothing later
            if (member || nodes_fused[k] || ggml_cuda_is_view_or_noop(b) || ggml_nelements(b) == 0) { continue; }
            safe = !mmove_overlap(t, b) && !mmove_reads_overlap(t, b) && !mmove_reads_overlap(b, t) && !ggml_cuda_hidden_copy_overlap_fork(b, t);
        }
        if (safe) { idx[a.n++] = j; }
    }
    if (a.n < 2) {
        return 0;
    }
    int blocks = 0;
    for (int q = 0; q < a.n; ++q) {
        a.start[q] = blocks;
        blocks += (int) ((a.op[q].ne0 * a.op[q].nrows + MMOVE_PER_BLOCK - 1) / MMOVE_PER_BLOCK);
    }
    a.start[a.n] = blocks;
    static std::atomic<int> said{0};
    if (said.fetch_add(1) < 4) {
        GGML_LOG_WARN("CUDA%d multi-move: %s and %d later moves in one launch (last %d nodes on)\n", ctx.device, cgraph->nodes[i]->name, a.n - 1, idx[a.n - 1] - i);
    }
    mmove_kernel<<<blocks, MMOVE_THREADS, 0, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
    for (int q = 1; q < a.n; ++q) {
        nodes_fused[idx[q]] = true;
        far.push_back(idx[q]);
    }
    return -1;
}
