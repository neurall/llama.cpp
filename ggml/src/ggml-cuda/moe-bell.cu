#include "moe-bell.cuh"
#include "../ggml-bell-fork.h"

#include <mutex>
#include <unordered_map>

// The bells this process allocated: host pointer -> the card's pointer to the same memory, and the card's own copy of seq. An op whose bell is not here
// stays off the cards (supports_op).
struct bell_entry {
    void     * dev  = nullptr;   // the bell, as the card addresses the host memory
    uint32_t * dseq = nullptr;   // device memory: the card's copy of seq (only the card counts seq up), so no kernel reads seq back over the link
};
static std::mutex g_bell_mu;
static std::unordered_map<void *, bell_entry> g_bells;

// The memory is mapped for the card that is current when it is allocated: a bell made with another card current gave that card's kernels an address out of
// their range (Xid 13 on the second card, the first layer there never rang: OLMoE, build bell_token_one_graph, 2026-11-18). So the layer's own card is set first.
cudaError_t ggml_cuda_host_alloc_mapped_fork(void ** p, size_t bytes, size_t * pool_gave);   // ggml-cuda.cu: mapped pinned memory, asked of the RAM pool first
void * ggml_cuda_bell_alloc(int device, size_t size) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(device); GGML_UNUSED(size);
    return nullptr;   // no host-mapped pinned memory there (as allreduce.cu)
#else
    ggml_cuda_set_device(device);
    void * host = nullptr, * dev = nullptr;
    if (ggml_cuda_host_alloc_mapped_fork(&host, size, nullptr) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
    if (cudaHostGetDevicePointer(&dev, host, 0) != cudaSuccess) { (void) cudaGetLastError(); cudaFreeHost(host); return nullptr; }
    uint32_t * dseq = nullptr;
    if (cudaMalloc((void **) &dseq, 64) != cudaSuccess || cudaMemset(dseq, 0, 64) != cudaSuccess) {
        (void) cudaGetLastError(); if (dseq) { cudaFree(dseq); } cudaFreeHost(host); return nullptr;
    }
    memset(host, 0, size);   // seq 0 on both sides (ggml_bell_init zeroes it again)
    std::lock_guard<std::mutex> lk(g_bell_mu);
    g_bells[host] = { dev, dseq };
    return host;
#endif
}

void ggml_cuda_bell_free(void * ptr) {
    if (!ptr) { return; }
    bell_entry e;
    {
        std::lock_guard<std::mutex> lk(g_bell_mu);
        const auto it = g_bells.find(ptr);
        if (it == g_bells.end()) { return; }
        e = it->second;
        g_bells.erase(it);
    }
    if (e.dseq) { cudaFree(e.dseq); }
    cudaFreeHost(ptr);
}

static bell_entry bell_find(const ggml_tensor * op) {
    void * host; memcpy(&host, op->op_params, sizeof(host));
    std::lock_guard<std::mutex> lk(g_bell_mu);
    const auto it = g_bells.find(host);
    return it == g_bells.end() ? bell_entry() : it->second;
}
static ggml_bell * bell_dev(const ggml_tensor * op) { return (ggml_bell *) bell_find(op).dev; }
void * ggml_cuda_bell_dev_fork(const ggml_tensor * op) { return bell_find(op).dev; }   // fork: the top-k router kernel writes a count-only bell (fusion.cu)

bool ggml_cuda_moe_bell_supported(const ggml_tensor * op) {
    const ggml_tensor * ids = op->op == GGML_OP_MOE_BELL ? op->src[0] : op->src[1];
    return bell_dev(op) != nullptr && ids->ne[0] <= GGML_BELL_MAX_PICKS;   // the picks of every token of the call, flat
}

// one block; as ggml_bell_publish: the picks and their blocks into the bell, the layer input when a pick has no block, then seq counts up.
// One system fence per thread (its own writes: picks, blocks, input, count) and then seq: the old form fenced three times in a row and read seq back
// over the link (10 us a layer, 2026-11-19 trace). seq is counted on the card's copy (dseq), the host's is only written.
static __global__ void k_moe_bell(const int32_t * __restrict__ ids, const int32_t * __restrict__ table, const float * __restrict__ x,
                                  int32_t * __restrict__ slots, ggml_bell * b, uint32_t * __restrict__ dseq, const int n_used, const int n_embd, const int n_tok,
                                  const int count_only) {
    const int i = threadIdx.x;
    if (count_only) {   // a layer with every expert in its slots: the slots, and the picks for the host's counts (read after the token, no fence, no seq, no rows step)
        if (i < n_used) { const int32_t id = ids[i]; const int32_t s = id >= 0 ? table[id] : -1; slots[i] = s; b->ids[i] = id; }
        if (i == 0) { b->n_tok = n_tok; }
        return;
    }
    int miss = 0;
    if (i < n_used) {
        const int32_t id = ids[i];
        int32_t s = id >= 0 ? table[id] : -1;
        s = s < 0 ? -1 : s;
        slots[i]    = s;
        b->ids[i]   = id;
        b->slots[i] = s;
        miss = id >= 0 && s < 0;
    }
    const int n_miss = __syncthreads_count(miss);
    if (i == 0) { b->n_miss = n_miss; b->n_tok = n_tok; }
    if (n_miss > 0) {   // n_used: the picks of all n_tok tokens; x: the input of each token, one after the other
        float * bx = (float *) (b + 1);
        const int n_x = n_embd * n_tok;
        if ((n_x & 3) == 0 && ((uintptr_t) x & 15) == 0 && ((uintptr_t) bx & 15) == 0) {
            for (int j = i; j < n_x / 4; j += blockDim.x) { ((float4 *) bx)[j] = ((const float4 *) x)[j]; }
        } else {
            for (int j = i; j < n_x; j += blockDim.x) { bx[j] = x[j]; }
        }
    }
    __threadfence_system();   // every thread's writes are in host memory before seq moves
    __syncthreads();
    if (i == 0) {
        const uint32_t s = *dseq + 1u;
        *dseq  = s;
        b->seq = s;   // no fence after it: the host sees it when it lands, the kernel does not wait for that
    }
}

// as ggml_bell_rows_take, one block per pick and K_ROWS_CHUNK values of its row: the rows come over the link, and one block of 4-byte loads took
// ~55 us after the host's flag for 4 missing picks (40 KB, a link round trip per 1 KB; CUPTI + host timeline, Qwen3.8 MTP depth 2, 2026-11-29). The
// picks and their blocks are read from the card's own tensors: a pick on the card touches no host memory
#define K_ROWS_THREADS 256
#define K_ROWS_UNROLL  4
#define K_ROWS_CHUNK   (K_ROWS_THREADS * K_ROWS_UNROLL)
static __global__ void k_moe_rows(float * __restrict__ down, const int32_t * __restrict__ ids, const int32_t * __restrict__ slots, ggml_bell * b,
                                  const uint32_t * __restrict__ dseq, const int n_embd) {
    const int i = threadIdx.x, e = blockIdx.x;
    const uint32_t seq = *dseq;   // this token's seq, from the card's copy: the spin reads only the host's flag over the link
    if (ids[e] >= 0 && slots[e] < 0) {
        if (i == 0) {
            while (b->flag != seq) {
#if defined(GGML_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700)   // the sleep instruction came with sm70
                for (volatile int w = 0; w < 64; ++w) { }
#else
                __nanosleep(100);
#endif
            }
        }
        __syncthreads();
        const float * rows = (const float *) (b + 1) + (size_t) b->n_xrows * n_embd + (size_t) e * n_embd;   // behind the x area of the most tokens an exchange takes
        float * out = down + (size_t) e * n_embd;
        const int j0 = blockIdx.y * K_ROWS_CHUNK + i;
        float v[K_ROWS_UNROLL];
#pragma unroll
        for (int k = 0; k < K_ROWS_UNROLL; ++k) { const int j = j0 + k * K_ROWS_THREADS; v[k] = j < n_embd ? rows[j] : 0.0f; }   // all loads in flight first
#pragma unroll
        for (int k = 0; k < K_ROWS_UNROLL; ++k) { const int j = j0 + k * K_ROWS_THREADS; if (j < n_embd) { out[j] = v[k]; } }
    }
    // shortcut: every block marks the step over when its own part is done (rows_seq is a debugging mark), not the last block
    if (i == 0) { b->rows_seq = (int32_t) seq; }
}

void ggml_cuda_op_moe_bell(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids = dst->src[0], * table = dst->src[1], * x = dst->src[2];
    const bell_entry e = bell_find(dst);
    GGML_ASSERT(e.dev != nullptr && e.dseq != nullptr);
    // fork: a thread per pick. 256 fixed until 2026-12-24: a call of 17 tokens of 16 picks has 272 (GGML_BELL_MAX_PICKS, supported above), and the picks behind
    // the 256th got no block, no published pick and no miss count. Their rows step then spun on a flag the host sets only for a counted miss (Hy4, two cards,
    // copies drafted: the first layer with every counted pick on the card never ended, "a layer never rang"); with a counted miss they took unwritten rows.
    static_assert(GGML_BELL_MAX_PICKS <= 1024, "k_moe_bell runs as one block with a thread per pick");
    const unsigned n_thr = ids->ne[0] > 256 ? ((unsigned) ids->ne[0] + 31u) & ~31u : 256u;
    k_moe_bell<<<1, n_thr, 0, ctx.stream()>>>((const int32_t *) ids->data, (const int32_t *) table->data, (const float *) x->data, (int32_t *) dst->data,
                                             (ggml_bell *) e.dev, e.dseq, (int) ids->ne[0], (int) x->ne[0], (int) (ggml_nelements(x) / x->ne[0]),
                                             dst->op_params[2]);
}

void ggml_cuda_op_moe_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * down = dst->src[0], * ids = dst->src[1], * slots = dst->src[2];
    const bell_entry e = bell_find(dst);
    GGML_ASSERT(e.dev != nullptr && e.dseq != nullptr && dst->data == down->data);
    GGML_ASSERT(ggml_is_contiguous(ids) && ggml_is_contiguous(slots) && ggml_nelements(slots) == ggml_nelements(ids));
    const int n_embd = (int) down->ne[0];
    const dim3 grid((unsigned) ggml_nelements(ids), (unsigned) ((n_embd + K_ROWS_CHUNK - 1) / K_ROWS_CHUNK));
    k_moe_rows<<<grid, K_ROWS_THREADS, 0, ctx.stream()>>>((float *) dst->data, (const int32_t *) ids->data, (const int32_t *) slots->data, (ggml_bell *) e.dev, e.dseq,
                                                          n_embd);
}
