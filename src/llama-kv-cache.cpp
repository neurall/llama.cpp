#include "llama-liveopt-fork.h"
#include "ggml-fork-api.h"   // fork: GGML_FORK_API
#include "llama-kv-cache.h"
#include "llama-fork.h"   // fork API
#include "llama-kvzone-fork.h"   // KVZ_LEAST_PASS
#include "ggml-backend-fork.h"   // fork API
#include "llama-moecache-fork.h"
#include "../ggml/src/ggml-op-slots-fork.h"   // fork: the cache tags its layer tensors (GGML_FORK_SLOT_KV_ROT)
#include "llama-kvrot-fork.h"   // fork: who rotates a KV row and who turns it back (tests/test-kvrot-fork.cpp)
#include <algorithm>
#include <cstdint>

// fork: set by the DeepSeek 4 cache (llama-kv-cache-dsv4.cpp) while it builds its compressed caches: their readers ignore the cache's rotation tensors (the graph
// rotates after the read, deepseek41.cpp comp_k), so the readers do not honor the tier rotation (kvrot_tier_on)
thread_local bool g_kv_no_tier_rot_fork = false;
thread_local bool g_kv_plain_fork = false;   // set by llama_context while it makes the memory of a context beside the growing one (kvz_beside)
static const char * kv_tail_opt() { return g_kv_plain_fork ? nullptr : llama_moe_get_opt("kv-tail"); }

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_map>

size_t llama_moe_cache_kv_tail_cap_n_fork(void * owner, uint32_t n_tokens);   // fork: the KV limit for a prompt ubatch (llama-moecache-fork.cpp; declared here, no header edit)
// fork: a state restore (state_read_meta) asks find_slot for all its cells at once: it runs no prompt pass, so the pass cap above is not its limit. With it, the server's
// prompt cache refused a 15486-token state on an 8 GB card ("a 15486-token pass ... is refused: its graph is sized 4388.6 MiB") and processed the prompt again
static thread_local bool g_kv_restoring = false;
bool llama_moe_cache_kv_tail_grow_fork(ggml_backend_sched_t sched, uint32_t n);   // llama-moecache-fork.cpp: the zone holds n more cells (declared here, no header edit)

#include "llama-kvpad-fork.h"
uint64_t llama_moe_cache_kv_backed_fork(void);
uint64_t llama_moe_cache_kv_backed_of_fork(const void * owner);   // fork: the same for one cache: a sliding-window ring backs only the rows laid out for it   // fork: llama-moecache-fork.cpp: the cells every growing KV record backs with finite rows now (declared here, no header edit)
// fork: the pad of a one-token pass (llama-kvpad-fork.h): 1024 until the context measured what a rebuild of its decode graph costs against a token
// (llama_kv_decode_pad_next_fork); LLAMA_KV_DECODE_PAD=0: 256 like every other pass
static std::atomic<uint32_t> g_kv_decode_pad_fork { [] { const char * e = getenv("LLAMA_KV_DECODE_PAD"); return e && atoi(e) == 0 ? 256u : 1024u; }() };
void     llama_kv_decode_pad_set_fork(uint32_t pad) { g_kv_decode_pad_fork.store(pad); }
uint32_t llama_kv_decode_pad_get_fork(void) { return g_kv_decode_pad_fork.load(std::memory_order_relaxed); }
// --moe kv-whole-pads=0 (default 1): an answer call's zone and its read follow the zone's history, as before (kvz_answer_cells, llama-kvzone-fork.h)
bool llama_kv_whole_pads_fork(void) { static const bool on = [] { const char * e = llama_moe_get_opt("kv-whole-pads"); return !e || atoi(e) != 0; }(); return on; }
GGML_FORK_API void ggml_backend_sched_inputs_settle_fork(ggml_backend_sched_t sched);   // ggml-backend.cpp (bug-log 29)

// fork: the token-major record's row (kv-token-major, fork/docs/kv-grow.md): K and V of each layer of the record, in layer order, each at a multiple of the
// unit of its type. A float row starts on 256 bytes (the attention kernels load rows with wide vector reads). A quantized row starts on a multiple of 16
// bytes and of its block bytes (q8_0: 272, q4_0: 144), and the record's row is a whole number of those units: the attention converts quantized K/V to f16
// with strides counted in blocks (fattn-common.cuh: s02 = cell stride / block bytes), so every cell stride must be whole blocks (a 256-byte row was not:
// 4352 B / 34 B truncates). The same layers are laid out again with other types when the KV changes tier in the pool (qkv-ram-fallback, in place).
struct tm_desc_fork {
    std::vector<std::array<int64_t, 4>> lay;   // per layer of the record: K elements, V elements (0: no V, MLA), elements per K head, per V head
    ggml_type tk = GGML_TYPE_F16, tv = GGML_TYPE_F16;
    size_t    row = 0;
    // qkv-ram-fallback, RAM part: layers whose K/V left the record for host memory (out), and where (host[2*layer + is_v]: cell 0 and the cell stride)
    std::vector<char> out;
    std::vector<std::pair<uint8_t *, size_t>> host;
    std::vector<std::tuple<ggml_tensor *, int32_t, bool>> views;   // every view of the record: (tensor, layer, is V)
};
static size_t tm_unit_fork(ggml_type t) { return ggml_is_quantized(t) ? std::lcm<size_t>(16, ggml_type_size(t)) : 256; }
// layers marked in `mask` (in host memory) take no room in the row; 0: the types cannot hold a layer's rows. All layers out: one unit (the record keeps a row)
bool llama_moe_cache_kv_any_host_fork();   // llama-moecache-fork.cpp: a layer's KV lies in host memory (the RAM tier): its attention may run off the card, on kernels with whole masks
void llama_moe_cache_mask_tail_fork();     // llama-moecache-fork.cpp: masks cover the pass's own cells: a pass's lend no longer grows with the cells (need_at_cells)
const char * moe_opt(const char * key);     // llama-moestate-fork.cpp
// fork: --moe ring-low=0: the ring as before (a pass's cells in order from cell 0, cells out of the window kept until they are taken again); --fork off: the stock ring
static bool kv_ring_low_fork() {
    const bool on = llama_live_opt([]() -> bool { const char * e = moe_opt("ring-low"), * fo = moe_opt("fork-off"); return (!e || atoi(e) != 0) && !(fo && atoi(fo) != 0); });
    return on;
}
// fork: --moe attn-split: the attention of some layer runs on several cards now (the dense split stays out, llm_graph_context::ds_plan)
static std::atomic<bool> g_kv_parts_on_fork { false };
void llama_kv_parts_on_set_fork(bool on) { g_kv_parts_on_fork.store(on); }
bool llama_kv_parts_on_fork() { return g_kv_parts_on_fork.load(); }

static size_t tm_layout_fork(const std::vector<std::array<int64_t, 4>> & lay, ggml_type tk, ggml_type tv, const std::vector<char> * mask, std::vector<llama_kv_tail_fork::seg> * out) {
    const size_t uk = tm_unit_fork(tk), uv = tm_unit_fork(tv);
    size_t off = 0;
    for (size_t i = 0; i < lay.size(); ++i) {
        const auto & l = lay[i];
        if (l[0] % ggml_blck_size(tk) != 0 || (l[1] > 0 && l[1] % ggml_blck_size(tv) != 0)) { return 0; }
        if (mask && i < mask->size() && (*mask)[i]) { continue; }
        off = (off + uk - 1) / uk * uk;
        if (out) { out->push_back({ tk, l[0], off, false, l[2], (int32_t) i }); }
        off += ggml_row_size(tk, l[0]);
        if (l[1] > 0) {
            off = (off + uv - 1) / uv * uv;
            if (out) { out->push_back({ tv, l[1], off, true, l[3], (int32_t) i }); }
            off += ggml_row_size(tv, l[1]);
        }
    }
    const size_t u = std::lcm(uk, uv);
    // the stride between two cells: an odd number of units (llama_kv_row_stride_fork; --moe kv-row-odd=0: whole units only, as before)
    const bool odd = llama_live_opt([]() -> bool { const char * e = moe_opt("kv-row-odd"); return !e || atoi(e) != 0; });
    return llama_kv_row_stride_fork(off, u, odd);
}
#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

static bool ggml_is_power_of_2(int n) {
    return (n & (n - 1)) == 0;
}

// orthonormal Walsh-Hadamard rotation matrix
// note: res^2 == I
static void ggml_gen_hadamard(ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);

    const int n = tensor->ne[0];

    assert(ggml_is_power_of_2(n));
    assert(tensor->ne[1] == n);
    assert(tensor->ne[2] == 1);
    assert(tensor->ne[3] == 1);

    std::vector<float> data_f32;

    float * data = (float *) tensor->data;

    if (tensor->type != GGML_TYPE_F32) {
        data_f32.resize(n*n);
        data = data_f32.data();
    }

    data[0*n + 0] = 1.0 / sqrtf(n);

    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i*n + j];

                data[(i + s)*n + (j    )] =  val;
                data[(i    )*n + (j + s)] =  val;
                data[(i + s)*n + (j + s)] = -val;
            }
        }
    }

    if (tensor->type != GGML_TYPE_F32) {
        ggml_quantize_chunk(tensor->type, data, tensor->data, 0, 1, n*n, nullptr);
    }
}

//
// llama_kv_cache
//

std::string llama_moe_cache_kv_tail_why_fork(void * owner, size_t max_cell);   // llama-moecache-fork.cpp

// fork: the rows in use of a kv-tail record whose cells are never marked used. The DSV4 compressed caches (llama-kv-cache-dsv4.cpp) are written by the graph
// at row pos / ratio (set_rows with the indices of the compressor plan), not through find_slot / apply, so used_max_p1() stays 0. The pool sizes, moves and
// pads the KV zone by the rows in use: with 0 it moved none of their rows when the zone moved (the rows written before stayed in blocks that went back to the
// experts) and never zeroed the pad rows that their attention reads past the last row. DeepSeek 4.1 without -c, where its per-token compressed cache is the only
// record that grows, read expert bytes as K (NaN) and produced token 0 for every token. Such a cache's owner registers how many rows are in use;
// the entry goes with the cache (tail_guard).
// The owner also gives the tokens one row covers (ratio, 1 for a cache with a row per token). A compressed cache covers the whole context with fewer rows; a
// sliding-window ring has fewer rows because it forgets. Only the ratio tells them apart: the pool lays a ring out at full size and grows a compressed cache with
// the zone (llama_kv_cache_tail_ratio_fork, read by llama-moecache-fork.cpp).
struct tail_rows_ent { std::function<size_t()> fn; size_t ratio = 1, tokens = 0; };   // tokens: the context the record covers (its cells x ratio pass it by the 256-cell pad)
static std::mutex g_tail_rows_mu;
static std::unordered_map<const void *, tail_rows_ent> g_tail_rows;
void llama_kv_cache_tail_rows_fork(const void * kv, std::function<size_t()> fn, size_t ratio, size_t tokens) {   // declared where it is used (llama-kv-cache-dsv4.cpp), no header edit
    std::lock_guard<std::mutex> lk(g_tail_rows_mu);
    if (fn) { g_tail_rows[kv] = { std::move(fn), std::max<size_t>(1, ratio), tokens }; } else { g_tail_rows.erase(kv); }
}
// fork: the tokens a record covers: its cells x ratio, at most the context it was made for. The compressed caches are padded to 256 cells, so cells x ratio
// overshoots: ERNIE 5.5's ratio-128 cache at -c 4096 has 256 cells, "32768 tokens", and every plain record shorter than that was laid out as a fixed
// sliding-window ring: no cell could grow, every request "Context size has been exceeded".
size_t llama_kv_cache_tail_tokens_fork(const void * kv, size_t cells) {   // declared where it is used (llama-moecache-fork.cpp), no header edit
    std::lock_guard<std::mutex> lk(g_tail_rows_mu);
    const auto it = g_tail_rows.find(kv);
    if (it == g_tail_rows.end()) { return cells; }
    const size_t t = cells * it->second.ratio;
    return it->second.tokens > 0 ? std::min(t, it->second.tokens) : t;
}
static std::function<size_t()> tail_rows_get(const void * kv) {
    std::lock_guard<std::mutex> lk(g_tail_rows_mu);
    const auto it = g_tail_rows.find(kv);
    return it != g_tail_rows.end() ? it->second.fn : std::function<size_t()>();
}
size_t llama_kv_cache_tail_ratio_fork(const void * kv) {   // declared where it is used (llama-moecache-fork.cpp), no header edit
    std::lock_guard<std::mutex> lk(g_tail_rows_mu);
    const auto it = g_tail_rows.find(kv);
    return it != g_tail_rows.end() ? it->second.ratio : 1;
}
uint32_t llama_kv_cache_users_fork(const void * kv) { return ((const llama_kv_cache *) kv)->get_n_seq_max(); }   // the same: a record's owner is its cache

llama_kv_cache::llama_kv_cache(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share,
               const char * name_tag,
                     bool   is_indexer,
               const char * mmap_dir,
    const layer_filter_cb & filter_mmap) :
    model(model), hparams(hparams), v_trans(v_trans),
    n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max), n_swa(n_swa), is_indexer(is_indexer),
    attn_rot_bufs(no_alloc), swa_type(swa_type), ctxs_bufs(no_alloc),
    other(static_cast<llama_kv_cache *>(mem_other)),
    v_cells_impl(other ? other->v_cells_impl : std::make_shared<llama_kv_cells_vec>()),
    v_cells(*v_cells_impl) {

    // shared cells view the source cache's K/V tensors, so the cell count
    // follows the source allocation: a fitted target can be smaller than the
    // draft default and oversized views would overflow the source tensors
    if (other) {
        const uint32_t size_other = other->get_size();
        if (kv_size != size_other) {
            LLAMA_LOG_WARN("%s: kv_size = %u overridden to %u to match the shared source cache\n", __func__, kv_size, size_other);
            kv_size = size_other;
        }
    }

    {   // --moe kv-tail=1 made the context the model's trained maximum (llama_context); a cache that cannot take the record layout goes back to the context the user asked for
        const char * kt = kv_tail_opt();
        const char * uc = llama_moe_get_opt("kv-user-ctx");
        const char * tm = (g_kv_plain_fork ? nullptr : llama_moe_get_opt("kv-token-major"));
        bool gpu_kv = false;   // the tail record lives on a GPU: a model whose KV layers all sit on the CPU (-ngl 0) keeps a normal buffer, of the full size asked for
        bool any_kv = false;   // no layer at all (DeepSeek 4.1's full-attention half of the sliding-window pair): nothing to lay out, nothing to report
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            if (!hparams.has_kv(il) || (filter && !filter(il))) { continue; }
            any_kv = true;
            if (offload && ggml_backend_dev_is_gpu(model.dev_layer(il))) { gpu_kv = true; break; }
        }
        const char * mt = llama_moe_get_opt("kv-msa-tail");   // MiniMax's block-sparse cache takes the growing record too (its gathers read cells by their own stride); --moe kv-msa-tail=0: the old fixed layout
        const bool msa_ok = hparams.indexer_block_size == 0 || !(mt && atoi(mt) == 0);   // on by default now (bug 56: prompt 77.8 -> 115.6 i/s, decode equal)
        const bool can = tm && atoi(tm) != 0 && !other && n_stream == 1 && !v_trans && type_k == type_v && !share && offload && gpu_kv && msa_ok;
        if (kt && atoi(kt) != 0 && uc && !can) {
            const uint32_t user = (uint32_t) atoi(uc);
            if (user < kv_size) {
                if (any_kv) {   // the conditions that failed, by name: a cache that silently keeps a fixed size was bug 56's class
                    std::string why;
                    const auto add = [&](bool bad, const char * w) { if (bad) { why += why.empty() ? w : std::string(", ") + w; } };
                    add(!(tm && atoi(tm) != 0), "no token-major layout"); add(other != nullptr, "shares another cache's cells"); add(n_stream != 1, "several streams");
                    add(v_trans, "transposed V"); add(type_k != type_v, "K and V types differ"); add(share != nullptr, "shared layers"); add(!offload || !gpu_kv, "no GPU layer");
                    add(!msa_ok, "block-sparse (MSA) cache with --moe kv-msa-tail=0");
                    LLAMA_LOG_WARN("%s: kv-tail is not possible for this cache (%s): the normal layout with %u cells\n", __func__, why.c_str(), user);
                }
                kv_size = user;
            }
        }
    }

    const uint32_t n_layer = hparams.n_layer_all;

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(3u*2u*(1 + n_stream)*n_layer*ggml_tensor_overhead() + 4u*ggml_tensor_overhead()),   // fork: 3: --moe attn-split: a whole entry, its part, a visitor's part
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);

    v_heads.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_heads[s] = 0;
    }

    v_cells.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize(kv_size);
    }

    // by default, all sequence ids are mapped to the 0th stream
    seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

    if (n_stream > 1) {
        seq_to_stream.resize(n_stream, 0);
        for (uint32_t s = 0; s < n_stream; ++s) {
            seq_to_stream[s] = s;
        }
    }

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    const bool is_mla = hparams.is_mla();

    // keep the K/V of the sparse attention layers in a file in mmap_dir, mapped to host memory
    // a no-alloc load picks the same layers, so --fit sees them in host memory and reserves the same graphs
    const char * file_dir = (other || mmap_dir == nullptr || mmap_dir[0] == '\0') ? nullptr : mmap_dir;
    ggml_context_ptr ctx_file;
    const auto layer_to_file = [&](uint32_t il) {
        return file_dir != nullptr && !is_indexer && name_tag[0] == '\0' && (filter_mmap == nullptr || filter_mmap(il));
    };

    // fork: --moe kv-token-major=1: K and V of all the layers on one device are rows of ONE record per cell (token), and each layer's K / V is a strided view
    // into it. The cache then has one growing dimension, the cell count: its capacity is the end of a single range, not a stride shared by every layer's
    // tensor, which is what lets the KV cache sit in the per-GPU arena and grow and shrink at the end of it (branch dynkv; the arena part is not written yet).
    // Needs equal K and V types of plain floats (rows of whole elements), one stream, flash attention (V not transposed) and no shared cells.
    const char * o_tm = (g_kv_plain_fork ? nullptr : llama_moe_get_opt("kv-token-major"));
    const char * o_kt_rev = kv_tail_opt();
    const bool   tail_req = o_kt_rev && atoi(o_kt_rev) != 0;
    const bool   tm_base = o_tm && atoi(o_tm) != 0 && !other && n_stream == 1 && !v_trans && type_k == type_v &&
                           (type_k == GGML_TYPE_F16 || type_k == GGML_TYPE_BF16 || type_k == GGML_TYPE_F32 || type_k == GGML_TYPE_F8_E4M3 || ggml_is_quantized(type_k)) && !share;   // f8_e4m3: whole 1-byte elements (the 8 GB laptop Inkling -ctk/-ctv f8_e4m3 fell back to a KV buffer of its own, 16 GiB cudaMalloc on an 8 GB card)
    // kv-token-major=2 without the tail: cell c in row kv_size-1-c (reversed). The tail keeps forward rows (cell c is row c): its record sits in front of the
    // experts and grows toward them (fork/docs/kv-grow.md). A sparse-attention indexer (GLM5-Next, DeepSeek 3.2, Qwen4Exp) addresses its K rows by CELL number
    // (k-pool gathers and scatters, mask columns): with reversed rows those reads were wrong and GLM answered '!!!!', so reversed rows are refused there.
    const bool   rev_req = tm_base && atoi(o_tm) == 2 && !tail_req;
    // MiniMax block-sparse attention (MSA, indexer_block_size > 0) reads K/V and its indexer keys through its own position<->cell maps: the token-major record's
    // strided rows gave garbage from the first token (MiniMax M3.1 Flash): the decode gather viewed several groups' heads of a cell as one row. The gather
    // now takes whole cells and then each group's head (llama-msa-gather-fork.h, test-msa-gather-fork), so MSA takes the record too; --moe kv-msa-tail=0: the old layout
    const char * o_mt    = llama_moe_get_opt("kv-msa-tail");
    const bool   tm_on   = tm_base && !(rev_req && hparams.indexer_top_k > 0) && (hparams.indexer_block_size == 0 || !(o_mt && atoi(o_mt) == 0));
    kv_rev = tm_on && rev_req;
    if (o_tm && atoi(o_tm) != 0 && !tm_on) {
        LLAMA_LOG_WARN("%s: kv-token-major needs K and V of the same float type, one stream, flash attention, no shared cells, no reversed rows with a sparse-attention indexer, no block-sparse attention (MSA): old layout\n", __func__);
    }
    // the record's row: tm_layout_fork (K and V of each layer at a multiple of its type's unit; quantized rows whole blocks). The descriptor stays with the
    // pool's callbacks below: a tier change lays the same layers out again with other types (qkv-ram-fallback, in place).
    struct tm_rec { ggml_tensor * rec = nullptr; size_t row = 0; size_t nseg = 0; std::shared_ptr<tm_desc_fork> d = std::make_shared<tm_desc_fork>(); std::vector<llama_kv_tail_fork::seg> segs; std::vector<uint32_t> ents;
                    std::vector<int8_t> kind; std::vector<int32_t> l_il, l_part; };   // per layer of the record: 0 plain, 1 whole, 2 a part (--moe attn-split); its model layer; which part
    std::map<ggml_backend_buffer_type_t, tm_rec, ggml_backend_buft_comparator> tm_map;
    // fork: --moe attn-split (0 off): the KV heads of an attention layer lie on several cards, and each card runs the attention of its heads at the same time. Attention over a long
    // context is most of a prompt pass (Qwen3.6 at 137k cells: 300 of 424 us per token). The heads are independent, so nothing but the concat of their outputs joins them; the
    // cards hold the same KV bytes as before (half of twice the layers). Any number of cards: as many parts as divide the layer's KV heads and query heads, from the layer's home card on.
    // 1: from the start. 2: from a request past a threshold of cells (the copies between the cards cost more than they save below it: -5% decode on a short context); under
    // it the layer's whole entry holds the rows, the graph is the plain one (llama_moe_cache_kv_parts_fork moves them).
    std::vector<ggml_backend_dev_t> gpu_devs;
    for (const auto & d : model.devices) { if (ggml_backend_dev_is_gpu(d.dev)) { gpu_devs.push_back(d.dev); } }
    const auto parts_of = [&](uint32_t il) -> uint32_t {
        const bool on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("attn-split"); return e && atoi(e) != 0; });
        if (!on || !tm_on || !tail_req || !offload || is_mla || layer_to_file(il) || gpu_devs.size() < 2 || hparams.indexer_head_size > 0 || hparams.indexer_top_k > 0 || hparams.is_swa(il)) { return 1; }
        if (!ggml_backend_dev_is_gpu(model.dev_layer(il))) { return 1; }
        uint32_t p = std::min<uint32_t>((uint32_t) gpu_devs.size(), hparams.n_head_kv(il));
        while (p > 1 && (hparams.n_head_kv(il) % p != 0 || hparams.n_head(il) % p != 0)) { --p; }
        return std::max<uint32_t>(1, p);
    };
    const auto dev_of_part = [&](uint32_t il, uint32_t part) -> ggml_backend_dev_t {
        ggml_backend_dev_t home = model.dev_layer(il);
        if (part == 0) { return home; }
        const size_t h = std::find(gpu_devs.begin(), gpu_devs.end(), home) - gpu_devs.begin();
        return gpu_devs[(h + part) % gpu_devs.size()];
    };
    // a layer whose KV lies in RAM keeps plain K and V tensors (unless the rows are reversed, which every layer of the cache must share): only the pool of a card needs rows side by
    // side. In RAM they cost cache: 8 layers of 4096 B are a stride of 32768 B, so all cells of a layer fall into the same few cache sets and every head reads them from RAM again
    // (Bonsai 27B, 14k cells: 8.5 instead of 3.8 GB of RAM a token, attention 48 instead of 16 ms, 7.4 instead of 9.6 o/s)
    const auto in_record = [&](ggml_backend_buffer_type_t buft) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        return tm_on && (kv_rev || (dev && ggml_backend_dev_is_gpu(dev)));
    };
    if (tm_on) {
        uint32_t ent = 0;
        for (uint32_t il = 0; il < n_layer; il++) {
            if (!hparams.has_kv(il) || (filter && !filter(il))) { continue; }
            const uint32_t n_parts = parts_of(il);
            for (int32_t e = n_parts > 1 ? -1 : 0; e < (int32_t) n_parts; ++e) {   // e -1: the whole layer on its home card (it has parts); 0..: the parts (no parts: the layer, as 0)
                const bool is_part = n_parts > 1 && e >= 0;
                ggml_backend_buffer_type_t buft = offload ? ggml_backend_dev_buffer_type(dev_of_part(il, e < 0 ? 0 : (uint32_t) e)) : ggml_backend_cpu_buffer_type();
                if (layer_to_file(il) || !in_record(buft)) { ent++; continue; }
                tm_map[buft].ents.push_back(ent++);
                tm_map[buft].kind.push_back(n_parts == 1 ? 0 : is_part ? 2 : 1);
                tm_map[buft].l_il.push_back((int32_t) il);
                tm_map[buft].l_part.push_back(e < 0 ? 0 : e);
                tm_map[buft].d->lay.push_back({ is_part ? (int64_t) hparams.n_embd_head_k(il) * (hparams.n_head_kv(il) / n_parts) : (int64_t) hparams.n_embd_k_gqa(il),
                                                is_mla ? 0 : is_part ? (int64_t) hparams.n_embd_head_v(il) * (hparams.n_head_kv(il) / n_parts) : (int64_t) hparams.n_embd_v_gqa(il),
                                                (int64_t) hparams.n_embd_head_k(il), is_mla ? 0 : (int64_t) hparams.n_embd_head_v(il) });
            }
        }
        for (auto & [buft, r] : tm_map) {
            r.row = tm_layout_fork(r.d->lay, type_k, type_v, nullptr, &r.segs);
            r.d->out.assign(r.d->lay.size(), 0); r.d->host.assign(2 * r.d->lay.size(), { nullptr, 0 });
            if (r.row == 0) { throw std::runtime_error("kv-token-major: a K/V row is not a whole number of blocks of the cache type"); }
            r.d->tk = type_k; r.d->tv = type_v; r.d->row = r.row;
            ggml_context * ctx = ctx_for_buft(buft);
            if (!ctx) { throw std::runtime_error("failed to create ggml context for kv cache"); }
            r.rec = ggml_new_tensor_2d(ctx, type_k, (int64_t) (r.row / ggml_type_size(type_k)) * ggml_blck_size(type_k), kv_size);
            ggml_format_name(r.rec, "cache_%skv_record", name_tag);
        }
    }

    for (uint32_t il = 0; il < n_layer; il++) {
        if (!hparams.has_kv(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        if (share && other) {
            const int32_t il_share = share(il);

            if (il_share >= 0) {
                const auto & layer_share = other->layers[other->map_layer_ids[il_share]];

                LLAMA_LOG_WARN("%s: layer %3d: sharing with layer %d. k = %p, v = %p\n", __func__, il, il_share,
                        layer_share.k->data, layer_share.v->data);

                map_layer_ids[il] = layers.size();

                layers.push_back(layer_share);
                layers.back().il = il;

                continue;
            }
        }

        if (n_embd_head_k_all == 0) {
            n_embd_head_k_all = (int32_t) hparams.n_embd_head_k(il);
        } else if (n_embd_head_k_all > 0 && n_embd_head_k_all != (int32_t) hparams.n_embd_head_k(il)) {
            n_embd_head_k_all = -1;
        }

        if (!is_mla) {
            if (n_embd_head_v_all == 0) {
                n_embd_head_v_all = (int32_t) hparams.n_embd_head_v(il);
            } else if (n_embd_head_v_all > 0 && n_embd_head_v_all != (int32_t) hparams.n_embd_head_v(il)) {
                n_embd_head_v_all = -1;
            }
        }

        const uint32_t n_parts = parts_of(il);   // fork: --moe attn-split
        for (int32_t e = n_parts > 1 ? -1 : 0; e < (int32_t) n_parts; ++e) {
        const bool     is_part = n_parts > 1 && e >= 0;
        const uint32_t part    = e < 0 ? 0 : (uint32_t) e;
        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_embd_k_gqa = is_part ? hparams.n_embd_head_k(il) * (hparams.n_head_kv(il) / n_parts) :            hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = is_part ? hparams.n_embd_head_v(il) * (hparams.n_head_kv(il) / n_parts) : !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max();

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = dev_of_part(il, part);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);

        const bool in_file = layer_to_file(il);

        ggml_context * ctx = nullptr;
        if (in_file) {
            if (!ctx_file) {
                ggml_init_params params = {
                    /*.mem_size   =*/ size_t(2u*(1 + n_stream)*n_layer*ggml_tensor_overhead()),
                    /*.mem_buffer =*/ NULL,
                    /*.no_alloc   =*/ true,
                };
                ctx_file.reset(ggml_init(params));
            }
            ctx = ctx_file.get();
            kv_file_layers.insert(il);
        } else {
            ctx = ctx_for_buft(buft);
        }
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for kv cache");
        }

        const bool has_k = true;
        const bool has_v = !is_mla;

        ggml_tensor * k = nullptr;
        ggml_tensor * v = nullptr;
        if (!in_file && in_record(buft)) {
            tm_rec & r = tm_map.at(buft);
            if (has_k) {
                k = ggml_view_3d(ctx, r.rec, n_embd_k_gqa, kv_size, n_stream, r.row, r.row*kv_size, r.segs.at(r.nseg++).off);
            }
            if (has_v) {
                v = ggml_view_3d(ctx, r.rec, n_embd_v_gqa, kv_size, n_stream, r.row, r.row*kv_size, r.segs.at(r.nseg++).off);
            }
        } else {
            k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream) : nullptr;
            v = has_v ? ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream) : nullptr;
        }

        has_k && ggml_format_name(k, "cache_%sk_l%d%s", name_tag, il, is_part ? "_p" : "");
        has_v && ggml_format_name(v, "cache_%sv_l%d%s", name_tag, il, is_part ? "_p" : "");

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        for (uint32_t s = 0; s < n_stream; ++s) {
            k_stream.push_back(has_k ? ggml_view_2d(ctx, k, n_embd_k_gqa, kv_size, k->nb[1], s*k->nb[2]) : nullptr);
            v_stream.push_back(has_v ? ggml_view_2d(ctx, v, n_embd_v_gqa, kv_size, v->nb[1], s*v->nb[2]) : nullptr);
        }

        if (e == (n_parts > 1 ? -1 : 0)) { map_layer_ids[il] = layers.size(); }

        layers.push_back({ il, k, v, model.layers[il].k_cache_s, model.layers[il].v_cache_s, k_stream, v_stream, });
        layers.back().part    = part;
        layers.back().n_parts = n_parts;
        layers.back().whole   = n_parts > 1 && e < 0;
        }
    }

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < n_layer; il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            if (filter && !filter(il)) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: filtered\n", __func__, il);
                continue;
            }

            GGML_ASSERT(map_layer_ids.find(il_reuse) != map_layer_ids.end());

            map_layer_ids[il] = map_layer_ids[il_reuse];

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    // allocate tensors and initialize the buffers to avoid NaNs in the padding
    // fork: --moe kv-tail=1 (needs kv-token-major=2): on a GPU the record starts in a small buffer that only backs its LAST rows (the record's address range is
    // virtual: nothing below the backed part is ever read or written); when the expert pool is created it takes the memory back, the record is placed at the
    // tail of the pool and the blocks under the used rows are claimed per graph (llama_moe_cache_kv_tail_*, fork/docs/kv-tail.md)
    const char * o_kt = kv_tail_opt();
    const bool   kv_tail = tm_on && !kv_rev && o_kt && atoi(o_kt) != 0;
    if (o_kt && atoi(o_kt) != 0 && !kv_tail) { LLAMA_LOG_WARN("%s: kv-tail needs the token-major record (kv-token-major=1 or 2): the KV stays in its own buffer\n", __func__); }
    if (kv_tail) {   // growth step of the pool's horizon from the layer pattern: more than half of the layers keep a full-length KV -> quadratic, small steps
        uint32_t n_full = 0, n_all = 0;
        for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
            n_all++;
            if (hparams.has_kv(il) && !hparams.is_swa(il) && !hparams.is_recr(il)) { n_full++; }
        }
        kv_tail_step = 2 * n_full > n_all ? 2048 : 10240;
        LLAMA_LOG_INFO("%s: kv-tail: %u of %u layers keep a full-length KV: the pool grows the KV by %u cells\n", __func__, n_full, n_all, kv_tail_step);
    }
    const bool idx_cache = hparams.indexer_head_size > 0 && (hparams.n_embd_head_k_full == hparams.indexer_head_size || (name_tag && strcmp(name_tag, "idx_") == 0));
    if (ctx_file && no_alloc) {
        // no file: an empty buffer of the file's type, so the breakdown counts host memory and the graphs gather as in a real load
        ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(nullptr, 0);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file.get()); t; t = ggml_get_next_tensor(ctx_file.get(), t)) {
            t->buffer = buf;
        }
        ctxs_bufs.bufs.emplace_back(std::move(ctx_file), ggml_backend_buffer_ptr(buf));
    } else if (ctx_file) {
#if !defined(__linux__) && !defined(__APPLE__)
        throw std::runtime_error("kv_offload_dir is only supported on Linux and macOS");
#else
        const size_t page = 4096;

        size_t size = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file.get()); t; t = ggml_get_next_tensor(ctx_file.get(), t)) {
            if (t->view_src == nullptr) {
                size += GGML_PAD(ggml_nbytes(t), page);
            }
        }

        std::string path = std::string(file_dir) + "/llama-kv-XXXXXX";
        kv_file = std::make_unique<kv_file_map>();
        kv_file->fd = mkstemp(path.data());
        if (kv_file->fd < 0) {
            throw std::runtime_error("kv_offload_dir: cannot create " + path);
        }
        unlink(path.c_str());

        // sparse file: reads as zeros, uses no disk space until written
        if (ftruncate(kv_file->fd, size) != 0) {
            throw std::runtime_error("kv_offload_dir: ftruncate failed");
        }
        kv_file->addr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, kv_file->fd, 0);
        if (kv_file->addr == MAP_FAILED) {
            kv_file->addr = nullptr;
            throw std::runtime_error("kv_offload_dir: mmap failed");
        }
        kv_file->size = size;

        // decode reads few rows per layer: no readahead
        madvise(kv_file->addr, size, MADV_RANDOM);

        ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(kv_file->addr, size);

        size_t offs = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file.get()); t; t = ggml_get_next_tensor(ctx_file.get(), t)) {
            if (t->view_src == nullptr) {
                ggml_backend_tensor_alloc(buf, t, (char *) kv_file->addr + offs);
                offs += GGML_PAD(ggml_nbytes(t), page);
            }
        }
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file.get()); t; t = ggml_get_next_tensor(ctx_file.get(), t)) {
            if (t->view_src != nullptr) {
                ggml_backend_view_init(t);
            }
        }

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB (%zu layers, file-backed in %s)\n", __func__,
                "mmap", size/1024.0/1024.0, kv_file_layers.size(), file_dir);

        ctxs_bufs.bufs.emplace_back(std::move(ctx_file), ggml_backend_buffer_ptr(buf));
#endif
    }

    // allocate the tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf;
        auto tm_it = tm_map.find(buft);
        ggml_backend_dev_t tdev = ggml_backend_buft_get_device(buft);
        const bool tail_here = kv_tail && !ctxs_bufs.no_alloc && tm_it != tm_map.end() && tm_it->second.rec && tdev && ggml_backend_dev_is_gpu(tdev);
        if (tail_here) {
            // no memory of its own: a zero-size buffer so the scheduler sees the tensors as allocated; the pool places the record at its tail (attach below).
            // Nothing runs on the KV before that (no warm-up decode with kv-tail, the pool starts at the first real decode), and nothing is allocated or freed.
            tm_rec & r = tm_it->second;
            const size_t R = r.row * (size_t) kv_size;
            buf = ggml_backend_buft_alloc_buffer(buft, 0);
            for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) { t->buffer = buf; }
            LLAMA_LOG_WARN("%s: kv-tail: record of %.1f MiB (%zu B per cell, %u cells) on %s has no memory of its own\n", __func__, R / 1048576.0, r.row, kv_size, ggml_backend_dev_name(tdev));
            ctxs_bufs.bufs.emplace_back(std::move(ctx), ggml_backend_buffer_ptr(buf));
        } else {
            buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");   // real buffer, or a dummy one with no_alloc; cleared against NaNs in the padding
        }
        if (!buf) {
            throw std::runtime_error("failed to allocate buffer for kv cache");
        }

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);

        if (tail_here) {
            tm_rec & r = tm_it->second;
            const size_t idx = ctxs_bufs.bufs.size() - 1;
            ggml_tensor * rec = r.rec;
            ggml_context * cx = ctxs_bufs.bufs[idx].first.get();
            llama_kv_tail_fork reg;
            reg.owner = this;
            reg.dev   = tdev;
            reg.bytes = r.row * (size_t) kv_size;
            reg.row   = r.row;
            reg.step  = kv_tail_step;
            reg.bpv   = (float) ggml_row_size(type_k, 256) / 256.0f;   // equal K and V types here (tail_possible)
            reg.pad   = 256u;   // the attention reads the cells rounded up as get_n_kv does (at least 256): those rows must be claimed and finite
            reg.rows  = [this]() -> size_t {
                if (const auto fn = tail_rows_get(this)) { return fn(); }   // a cache the graph writes by row (DSV4 compressed): its owner counts the rows
                return v_cells.empty() ? 0 : (size_t) v_cells[0].used_max_p1();
            };
            if (n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE && !tail_rows_get(this)) {
                // a call of n tokens, its cells from cell 0 on (find_slot above): only the cells inside a window are not taken again (at most n_swa + 1 per
                // sequence), so it reaches no row past those plus its n; never fewer than the rows in use (the attention reads them)
                reg.need = [this, nsm = (size_t) n_seq_max, nsw = (size_t) n_swa](size_t n) -> size_t {
                    const size_t used = v_cells.empty() ? 0 : (size_t) v_cells[0].used_max_p1();
                    const size_t live = nsm * (nsw + 1) + n;
                    return std::min<size_t>((size_t) get_size(), std::max(used, live));
                };
            }
            else if (n_seq_max > 1 && !tail_rows_get(this)) {   // several users: a call fills the free cells of those who left first; a saved prompt comes back in one piece, behind them
                reg.need = [this](size_t n) -> size_t {
                    if (v_cells.empty()) { return n; }
                    const size_t end = v_cells[0].used_max_p1();
                    return std::min<size_t>((size_t) get_size(), g_kv_restoring ? end + n : kvz_call_end(end, v_cells[0].get_used(), n));
                };
            }
            reg.detach = [this]() {
                GGML_ASSERT((v_cells.empty() || v_cells[0].used_max_p1() == 0) && "kv-tail: the pool starts while the cache holds cells");
            };
            // the pool interleaves the records of a card into one combined row per cell (this record's bytes at `at`, the next cell `stride` bytes on): a horizon step
            // then only appends rows. The record and its views keep their shapes; their row strides (nb[1..3], all multiples of the record's own row, one stream)
            // are scaled to the combined row. Graphs built afterwards take the new strides from these tensors.
            std::shared_ptr<tm_desc_fork> d = r.d;
            // qkv-ram-fallback in place: the pool may convert this record's rows to other K/V types (f16 -> q8_0 -> q4_0 and back) and lay the zone out again; the
            // record tensor and its views then take the new types, offsets and row (retype), and the next attach their place. An indexer's key cache keeps its type
            // (DSA lightning indexer: one head of indexer_head_size; k-pool indexers: the "idx_" cache): its reads are the indexer's own kernels, not the attention.
            reg.type_k      = type_k;
            reg.type_v      = type_v;
            reg.convertible = !idx_cache && model.arch != LLM_ARCH_ERNIE5_5;   // ERNIE 5.5's MLA layers read their K rows unquantized (build_mla_out asserts it)
            reg.gather      = hparams.indexer_top_k > 0;
            reg.rot = [this, ents = r.ents](int32_t lay, bool is_v) -> ggml_tensor * {   // (made by init_rotation, after this)
                if (!(is_v ? n_rot_v_tier : n_rot_k_tier)) { return nullptr; }
                const auto & l = layers[ents.at(lay)];
                return is_v ? l.v_rot : l.k_rot;
            };
            for (ggml_tensor * t = ggml_get_first_tensor(cx); t != nullptr; t = ggml_get_next_tensor(cx, t)) {   // every view of the record: its layer and K or V
                if (t == rec || t->view_src != rec) { continue; }
                for (const auto & sg : r.segs) { if (sg.off == t->view_offs) { d->views.emplace_back(t, sg.lay, sg.v); break; } }
            }
            reg.layout = [d](ggml_type tk, ggml_type tv, const std::vector<char> * mask, std::vector<llama_kv_tail_fork::seg> * out) { return tm_layout_fork(d->lay, tk, tv, mask, out); };
            // retype(tk, tv, mask, host, hbuf): the views take types tk / tv; layers in the row get their new offsets (their data: the next attach); layers in `mask` point at
            // host memory (host[2*layer + is_v]: cell 0 and the cell stride) in buffer hbuf, as plain tensors (no longer views of the record: their place is not the record's)
            reg.retype = [rec, d](ggml_type tk, ggml_type tv, const std::vector<char> * mask, const std::vector<std::pair<uint8_t *, size_t>> * host, ggml_backend_buffer_t hbuf) {
                if (mask) { d->out = *mask; }
                if (host) { d->host = *host; }
                std::vector<llama_kv_tail_fork::seg> sn;
                const size_t row2 = tm_layout_fork(d->lay, tk, tv, &d->out, &sn);
                GGML_ASSERT(row2 > 0 && "kv-tail: a record retyped to types that cannot hold its rows");
                for (auto & [t, l, v] : d->views) {
                    const ggml_type ty = v ? tv : tk;
                    t->type = ty; t->nb[0] = ggml_type_size(ty);
                    size_t st = row2;
                    if (d->out[l]) {
                        const auto & h = d->host[2 * l + (v ? 1 : 0)];
                        GGML_ASSERT(h.first && "kv-tail: a layer out of the record without host memory");
                        t->view_src = nullptr; t->view_offs = 0; t->data = h.first; t->buffer = hbuf; st = h.second;
                    } else {
                        const llama_kv_tail_fork::seg * s = nullptr;
                        for (const auto & q : sn) { if (q.lay == l && q.v == v) { s = &q; break; } }
                        GGML_ASSERT(s);
                        t->view_src = rec; t->view_offs = s->off;
                    }
                    t->nb[1] = st; t->nb[2] = st * (size_t) t->ne[1]; t->nb[3] = t->nb[2] * (size_t) t->ne[2];
                }
                rec->type  = tk;
                rec->ne[0] = (int64_t) (row2 / ggml_type_size(tk)) * ggml_blck_size(tk);
                rec->nb[0] = ggml_type_size(tk);
                rec->nb[1] = row2; rec->nb[2] = row2 * (size_t) rec->ne[1]; rec->nb[3] = rec->nb[2] * (size_t) rec->ne[2];
                d->tk = tk; d->tv = tv; d->row = row2;
            };
            reg.attach = [rec, cx, d](ggml_backend_buffer_t pb, uint8_t * at, size_t stride) {
                const size_t own_row = d->row;
                if (stride == 0) { stride = own_row; }
                auto restride = [&](ggml_tensor * t) {
                    const size_t cur = t->nb[1];   // the row stride this tensor has now (its own row, or the combined row of an earlier attach)
                    for (int j = 1; j < GGML_MAX_DIMS; ++j) {
                        GGML_ASSERT(cur > 0 && t->nb[j] % cur == 0 && "kv-tail: a view of the record whose stride is not a whole number of rows");
                        t->nb[j] = t->nb[j] / cur * stride;
                    }
                };
                rec->buffer = pb;
                rec->data   = at;
                restride(rec);
                for (ggml_tensor * t = ggml_get_first_tensor(cx); t != nullptr; t = ggml_get_next_tensor(cx, t)) {
                    if (t != rec && t->view_src == rec) {
                        GGML_ASSERT(t->view_offs < own_row && "kv-tail: a view of the record that starts beyond its first row (one stream only)");
                        t->buffer = pb; t->data = at + t->view_offs;
                        restride(t);
                    }
                }
            };
            {   // --moe attn-split: the rows lie in the whole entries or in the parts; the others are out of the row (see the layers in host memory, retype). The mode is read here too
                const int split_mode = llama_live_opt([]() -> int { const char * e = llama_moe_get_opt("attn-split"); return e ? atoi(e) : 0; });
                bool any_parts = false;
                for (const int8_t k : r.kind) { any_parts = any_parts || k != 0; }
                if (any_parts) {
                    attn_parts_on = split_mode == 1;
                    static uint8_t no_place[8];   // an entry out of the row has no rows yet, and no graph reads it
                    std::vector<char> m0(r.kind.size(), 0);
                    for (size_t i = 0; i < r.kind.size(); ++i) { m0[i] = r.kind[i] == 1 ? (attn_parts_on ? 1 : 0) : r.kind[i] == 2 ? (attn_parts_on ? 0 : 1) : 0; }
                    std::vector<std::pair<uint8_t *, size_t>> h0(2 * r.kind.size(), { no_place, r.row });
                    reg.retype(type_k, type_v, &m0, &h0, buf);
                    reg.row = d->row; reg.bytes = d->row * (size_t) kv_size;
                    reg.mask0 = m0; reg.kind = r.kind; reg.l_il = r.l_il; reg.l_part = r.l_part;
                    reg.parts_set = [this](bool on) { attn_parts_on = on; llama_kv_parts_on_set_fork(on); };
                    llama_kv_parts_on_set_fork(attn_parts_on);
                }
            }
            llama_moe_cache_kv_tail_add_fork(reg);
            kv_tail_on = true;
        }
    }

    {
        const size_t memory_size_k = size_k_bytes();
        const size_t memory_size_v = size_v_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f), kv_size, (int) layers.size(), n_seq_max, n_stream,
                ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
    }

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        n_embd_head_k_all = other->n_embd_head_k_all;
        n_embd_head_v_all = other->n_embd_head_v_all;

        n_rot_k = other->n_rot_k;
        n_rot_v = other->n_rot_v;
        // fork: the tier rotation too: shared cells read the source's rows, rotated while the source's type is quantized (kvrot_stored_rotated); without it
        // a draft over the target's cache (Gemma4 assistant) read tier-rotated rows plain after a conversion (tests/test-kvrot-fork.cpp, kind "shared cells")
        n_rot_k_tier = other->n_rot_k_tier;
        n_rot_v_tier = other->n_rot_v_tier;
    } else {
        // two knobs turn the same thing off: the environment variable, for the whole process, and
        //   the model setting, for the contexts of one model - see llama_model_set_attn_rot
        const char * env_rot_disable = getenv("LLAMA_ATTN_ROT_DISABLE");

        const bool attn_rot_disable = !model.attn_rot || (env_rot_disable != nullptr && atoi(env_rot_disable) != 0);
        if (attn_rot_disable) {
            LLAMA_LOG_INFO("%s: attention rotation force disabled (%s)\n", __func__,
                    model.attn_rot ? "LLAMA_ATTN_ROT_DISABLE" : "llama_model_set_attn_rot");
        }

        // the sparse attention of Ling 3.3 writes and reads its cache without the rotation for quantized types
        const bool ling_sparse = model.arch == LLM_ARCH_BAILINGMOE3 && hparams.indexer_kpool > 0;
        bool attn_rot_k =
            !ling_sparse &&
            !attn_rot_disable &&
            !g_kv_no_tier_rot_fork &&   // fork: rows its graph keeps plain in every type (DSV4.1 compressed rows) are stored plain: no base rotation either
            n_embd_head_k_all > 0 &&
            ggml_is_quantized(type_k) &&
            hparams.n_embd_head_k() % 64 == 0;

        // always create Hadamard rotation tensors for lightning indexer keys
        if (model.lid_k_hdmd() && hparams.n_embd_head_k_full == hparams.indexer_head_size) {
            attn_rot_k = true;
        }

        const bool attn_rot_v =
            !ling_sparse &&
            !attn_rot_disable &&
            n_embd_head_v_all > 0 &&
            ggml_is_quantized(type_v) &&
            hparams.n_embd_head_v() % 64 == 0;

        if (attn_rot_k) {
            n_rot_k = 64;

            // TODO: investigate if using the smallest rotation matrix is beneficial also for K (similar as for V)
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4141323088
            while (n_embd_head_k_all > 0 && n_embd_head_k_all % (2*n_rot_k) == 0) {   // fork: 0 (a cache with no layers, ERNIE 5.5's dsv4 halves) never ended
                n_rot_k *= 2;
            }
        }
        if (attn_rot_v) {
            n_rot_v = 64;
            // using smaller rotation matrices for V seems beneficial
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4146397570
            //while (hparams.n_embd_head_v() % (2*n_rot_v) == 0) {
            //    n_rot_v *= 2;
            //}
        }

        // fork: rows the pool can quantize in place (qkv-ram-fallback). While they are float nothing rotates, so a request that stays in the first tier pays nothing.
        // The conversion rotates the rows it quantizes (kv_convert_run), and the graphs rotate while the type is quantized (get_k_rot, get_v_rot), so a tier keeps the
        // quality of a cache built quantized. --moe kv-tier-rot=0 leaves the rows plain.
        const bool tier_rot = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("kv-tier-rot"); return !e || atoi(e) != 0; });
        // a DeepSeek 4 compressed cache (CSA, HCA) keeps its rows plain in every type: the graph rotates them after the read with the window's rotation
        // (deepseek41.cpp comp_k). A tier rotation turned them in the conversion while new rows came in plain: q8_0 -> f16 at request 2 NaN (row 43100).
        if (kvrot_tier_on(kv_tail_on, tier_rot, attn_rot_disable, idx_cache, /*readers_honor_rot =*/ !g_kv_no_tier_rot_fork)) {
            if (!n_rot_k && n_embd_head_k_all > 0 && hparams.n_embd_head_k() % 64 == 0) {
                n_rot_k_tier = 64;
                while (n_embd_head_k_all % (2*n_rot_k_tier) == 0) {
                    n_rot_k_tier *= 2;
                }
            }
            if (!n_rot_v && n_embd_head_v_all > 0 && hparams.n_embd_head_v() % 64 == 0) {
                n_rot_v_tier = 64;
            }
        }
    }

    LLAMA_LOG_INFO("%s: n_rot_k = %u, n_embd_head_k_all = %d\n", __func__, n_rot_k, n_embd_head_k_all);
    LLAMA_LOG_INFO("%s: n_rot_v = %u, n_embd_head_k_all = %d\n", __func__, n_rot_v, n_embd_head_v_all);
    // fork: trace at warning level (the server log keeps warnings only), so a run shows whether its K/V rows are stored rotated
    LLAMA_LOG_WARN("%s: kv rotation: K %s head %u rotation %u tier %u, V %s head %u rotation %u tier %u\n", __func__,
            ggml_type_name(type_k), hparams.n_embd_head_k(), n_rot_k, n_rot_k_tier, ggml_type_name(type_v), hparams.n_embd_head_v(), n_rot_v, n_rot_v_tier);

    // fork: a tbq3_0 block (64 values, ggml-tbq-fork.h) must not span two heads, and its codebook assumes rotated rows (attn_rot needs head % 64 too)
    for (const auto & [tq, head, rot] : { std::tuple<ggml_type, uint32_t, uint32_t>{ type_k, hparams.n_embd_head_k(), n_rot_k },
                                          std::tuple<ggml_type, uint32_t, uint32_t>{ type_v, hparams.n_embd_head_v(), n_rot_v } }) {
        if (tq != GGML_TYPE_TBQ3_0) {
            continue;
        }
        if (head % ggml_blck_size(GGML_TYPE_TBQ3_0) != 0) {
            throw std::runtime_error(format("tbq3_0 KV cache: head size %u is not a multiple of %d (the tbq3_0 block)", head, (int) ggml_blck_size(GGML_TYPE_TBQ3_0)));
        }
        if (rot == 0) {
            LLAMA_LOG_WARN("%s: tbq3_0 KV cache without the rotation: its codebook expects rotated (near Gaussian) rows, expect a larger error\n", __func__);
        }
    }

    // pre-compute the haramard matrices and keep them in host memory
    if (n_rot_k || n_rot_v || n_rot_k_tier || n_rot_v_tier) {
        for (int64_t n = 64; n <= std::max(n_embd_head_k_all, n_embd_head_v_all); n *= 2) {
            attn_rot_hadamard[n] = std::vector<float>(n*n);

            ggml_init_params params = {
                /* .mem_size   = */ 1*ggml_tensor_overhead(),
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ true,
            };

            ggml_context_ptr ctx { ggml_init(params) };

            ggml_tensor * tmp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
            tmp->data = attn_rot_hadamard[n].data();

            ggml_gen_hadamard(tmp);
        }
    }

    init_rotation(name_tag);

    const char * LLAMA_KV_CACHE_DEBUG = getenv("LLAMA_KV_CACHE_DEBUG");
    debug = LLAMA_KV_CACHE_DEBUG ? atoi(LLAMA_KV_CACHE_DEBUG) : 0;
}

void llama_kv_cache::init_rotation(const char * name_tag) {
    if (!(n_rot_k || n_rot_v || n_rot_k_tier || n_rot_v_tier) || layers.empty()) {
        return;
    }

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
    std::map<std::pair<ggml_backend_buffer_type_t, uint32_t>, ggml_tensor *> rot_of;   // fork: one constant per card and size, the layers share it (GLM: 1 MiB, not 78)
    for (auto & layer : layers) {
        for (bool is_k : { true, false }) {
            const uint32_t n_rot = is_k ? std::max(n_rot_k, n_rot_k_tier) : std::max(n_rot_v, n_rot_v_tier);
            auto * cache = is_k ? layer.k : layer.v;
            if (!n_rot || !cache) {
                continue;
            }

            // the rotation runs with q/k/v on the device, not with a file-backed cache
            const auto buft = layer_in_file(layer.il) ? ggml_backend_dev_buffer_type(model.dev_layer(layer.il))
                                                      : ggml_backend_buffer_get_type(cache->buffer);
            auto & ctx = ctx_map[buft];
            if (!ctx) {
                ggml_init_params params = { 2*layers.size()*ggml_tensor_overhead(), nullptr, true };
                ctx.reset(ggml_init(params));
                if (!ctx) {
                    throw std::runtime_error("failed to create ggml context for rotation matrices");
                }
            }

            auto & rot = rot_of[{ buft, n_rot }];
            if (!rot) {
                rot = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_rot, n_rot);
                ggml_format_name(rot, "cache_%srot_%u", name_tag, n_rot);
            }
            (is_k ? layer.k_rot : layer.v_rot) = rot;
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        auto * buf = attn_rot_bufs.emplace(std::move(ctx), buft, "rotation matrices");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        LLAMA_LOG_INFO("%s: %10s rotation buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (!attn_rot_bufs.no_alloc) {
        for (const auto & [key, t] : rot_of) {
            ggml_backend_tensor_set(t, attn_rot_hadamard.at(t->ne[0]).data(), 0, ggml_nbytes(t));
        }
    }
}

void llama_kv_cache::clear(bool data) {
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;
    }

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
#if defined(__linux__) || defined(__APPLE__)
            if (kv_file && ggml_backend_buffer_get_base(buf.get()) == kv_file->addr) {
                // drop the pages: the file reads as zeros again and stays sparse, the mapping stays valid
                const bool ok = ftruncate(kv_file->fd, 0) == 0 && ftruncate(kv_file->fd, kv_file->size) == 0;
                GGML_ASSERT(ok && "kv_offload_dir: ftruncate failed");
                continue;
            }
#endif
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }
}

uint32_t llama_kv_cache::n_layers_in_file() const {
    return kv_file_layers.size();
}

// the file is a CPU_Mapped buffer, which a KV cache uses for nothing else
static ggml_backend_buffer_type_t kv_file_buft() {
    static ggml_backend_buffer_type_t buft = [] {
        ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(nullptr, 0);
        ggml_backend_buffer_type_t res = ggml_backend_buffer_get_type(buf);
        ggml_backend_buffer_free(buf);
        return res;
    }();
    return buft;
}

bool llama_kv_cache::tensor_in_file(const ggml_tensor * t) {
    const ggml_tensor * base = t->view_src ? t->view_src : t;
    return base->buffer != nullptr && ggml_backend_buffer_get_type(base->buffer) == kv_file_buft();
}

llama_kv_cache::kv_file_map::~kv_file_map() {
#if defined(__linux__) || defined(__APPLE__)
    if (addr) {
        munmap(addr, size);
    }
    if (fd >= 0) {
        close(fd);
    }
#endif
}

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        const uint32_t new_head = cells.seq_rm(seq_id, p0, p1);

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        // match any sequence
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            uint32_t new_head = cells.size();

            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                cells.rm(i);

                if (new_head == cells.size()) {
                    new_head = i;
                }
            }

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }
        }
    }

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id_src)) {
                cells.seq_add(i, seq_id_dst);
            }
        }

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    for (uint32_t i = 0; i < v_cells[s0].size(); ++i) {
        if (v_cells[s0].seq_has(i, seq_id_src)) {
            llama_pos pos   = v_cells[s0].pos_get(i);
            llama_pos shift = v_cells[s0].get_shift(i);

            llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

            if (shift != 0) {
                pos -= shift;
                assert(pos >= 0);
            }

            v_cells[s1].pos_set(i, pos);
            v_cells[s1].seq_add(i, seq_id_dst);

            if (shift != 0) {
                v_cells[s1].pos_add(i, shift);
            }

            v_cells[s1].ext_set(i, ext);
        }
    }

    v_heads[s1] = v_heads[s0];

    //for (uint32_t s = 0; s < n_stream; ++s) {
    //    LLAMA_LOG_WARN("%s: seq %d: min = %d, max = %d\n", __func__, s, v_cells[s].seq_pos_min(s), v_cells[s].seq_pos_max(s));
    //}
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    uint32_t new_head = cells.size();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_keep(i, seq_id)) {
            if (new_head == cells.size()) {
                new_head = i;
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            if (cells.pos_add(i, shift)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            cells.pos_div(i, d);
        }
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_min(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_max(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    auto ret = ctxs_bufs.memory_breakdown();

    for (const auto & [buft, size] : attn_rot_bufs.memory_breakdown()) {
        ret[buft] += size;
    }

    return ret;
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos = prepare(ubatches);
        if (sinfos.empty()) {
            break;
        }

        return std::make_unique<llama_kv_cache_context>(
                this, std::move(sinfos), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    bool do_shift = get_has_shift();

    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, std::move(sc_info));
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    llama_kv_cache::slot_info_vec_t res;

    struct state_t {
        slot_info sinfo; // slot info for the ubatch

        std::vector<uint32_t> v_heads_old; // old positions of the heads, before placing the ubatch

        std::vector<llama_kv_cells> v_cells; // copy of the old cells, before placing the ubatch
    };

    // remember the old state of the cells so we can restore it in the end
    std::vector<state_t> states;

    // fork: a later pass of the call clears the positions below the ones it overwrites (apply_ubatch), cells of earlier calls too that no pass of this call takes: the
    // copies above do not hold them. Low placement of the ring (ring-low) met it with a first message shorter than the window and a long second one: the second did not
    // see the first (Gemma 4, Inkling 2, MiMo V2, DeepSeek V4). The ring as a whole goes back
    std::vector<llama_kv_cells> ring_old;
    if (n_swa > 0 && ubatches.size() > 1) { ring_old = v_cells; }

    bool success = true;

    for (const auto & ubatch : ubatches) {
        // only find a suitable slot for the ubatch. don't modify the cells yet
        const auto sinfo_new = find_slot(ubatch, false);
        if (sinfo_new.empty()) {
            success = false;
            break;
        }

        // remember the position that we found
        res.push_back(sinfo_new);

        // store the old state of the cells in the recovery stack
        {
            state_t state = { sinfo_new, v_heads, {} };

            for (uint32_t s = 0; s < sinfo_new.n_stream(); ++s) {
                auto & cells = v_cells[sinfo_new.strm[s]];

                state.v_cells.push_back(cells.cp(sinfo_new.idxs[s]));
            }

            states.push_back(std::move(state));
        }

        // now emplace the ubatch
        apply_ubatch(sinfo_new, ubatch);
    }

    GGML_ASSERT(!states.empty() || !success);

    // iterate backwards and restore the cells to their original state
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        const auto & sinfo = it->sinfo;

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            auto & cells = v_cells[sinfo.strm[s]];
            auto & head  = v_heads[sinfo.strm[s]];

            cells.set(sinfo.idxs[s], it->v_cells[s]);
            head = it->v_heads_old[s];
        }
    }
    if (!ring_old.empty()) { v_cells = std::move(ring_old); }

    if (!success) {
        return {};
    }

    return res;
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    bool updated = false;

    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        llama_synchronize(lctx);

        const size_t n_copy = sc_info.ssrc.size();

        for (size_t i = 0; i < n_copy; ++i) {
            const auto ssrc = sc_info.ssrc[i];
            const auto sdst = sc_info.sdst[i];

            assert(ssrc < n_stream);
            assert(sdst < n_stream);

            LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

            assert(ssrc != sdst);

            for (uint32_t il = 0; il < layers.size(); ++il) {
                const auto & layer = layers[il];

                ggml_backend_tensor_copy(layer.k_stream[ssrc], layer.k_stream[sdst]);

                if (layer.v_stream[ssrc]) {
                    ggml_backend_tensor_copy(layer.v_stream[ssrc], layer.v_stream[sdst]);
                }
            }
        }
    }

    if (do_shift) {
        if (!get_can_shift()) {
            GGML_ABORT("The current KV cache / model configuration does not support K-shift");
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        // apply K-shift if needed
        if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE &&
                std::any_of(layers.begin(), layers.end(), [&](const auto & layer) {
                    return hparams.has_rope(layer.il);
                })) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return updated;
            }
            // fork: --moe alias: this context's graphs live in the expert pool, the K-shift's too. The pool lends it the blocks it reaches before anything writes
            // them, as process_ubatch does; without the lend the shift's tensors (an F32 copy of a layer's K when K is quantized) overwrote cached experts (audit)
            if (!lctx->moe_alias_bufs.empty()) {
                llama_moe_cache_alias_fork(sched, 1);
                if (const char * why = llama_moe_cache_alias_err_fork()) {
                    LLAMA_LOG_ERROR("%s: the K-shift graph does not fit the expert pool: %s\n", __func__, why);
                    return updated;
                }
            }

            ggml_backend_sched_inputs_settle_fork(sched);   // the uploads of an earlier graph from this host memory ran (bug-log 29)
            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return updated;
            }

            updated = true;
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
    }

    return updated;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {

    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_pos_min(s) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, s, cells.seq_pos_min(s), s, cells.seq_pos_max(s));
            }
        }
    }

    uint32_t n_tokens = ubatch.n_tokens;
    uint32_t n_seqs   = 1;

    if (n_stream > 1) {
        GGML_ASSERT(n_tokens % ubatch.n_seqs_unq == 0);

        n_seqs   = ubatch.n_seqs_unq;
        n_tokens = n_tokens / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];
        uint32_t csize = kv_tail_cap(cells.size());   // kv-tail: the cells the expert pool can hold (with a floor of experts kept), else all
        if (kv_tail_on && n_tokens >= KVZ_LEAST_PASS && !g_kv_restoring) {   // a prompt ubatch (the least prompt pass, llama-kvzone-fork.h): its pass also needs a prompt graph's lend in front of the KV (llama_moe_cache_kv_tail_cap_n_fork)
            csize = (uint32_t) std::min<size_t>(csize, llama_moe_cache_kv_tail_cap_n_fork((void *) this, n_tokens));
        }

        uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }
        // fork, kv-tail: a sliding-window ring in the expert pool searches from cell 0, so the cells the window masked are taken again before the ring reaches
        // new rows: it stays near the window plus a ubatch instead of filling all its cells (the space is the experts' hit rate). need() below.
        // Without the pool too (ring_low_fork): the answer reads fewer cells
        if ((kv_tail_on || ring_low_fork()) && n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE) {
            head_cur = 0;
        }
        // several users in one growing record: the free cells of a user who left are taken before new rows (the zone is sized for that, kvz_call_end)
        else if (kv_tail_on && n_seq_max > 1) {
            head_cur = kvz_search_from(cells.used_max_p1(), cells.get_used());
        }

        if (n_tokens > csize) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, csize);
            return { };
        }

        // fork: a pass longer than the window puts its last window in the ring's lowest free cells (llama_kv_ring_place_fork)
        if (!cont && n_stream == 1 && n_seqs == 1 && n_swa > 0 && swa_type == LLAMA_SWA_TYPE_STANDARD && n_tokens > n_swa && !g_kv_restoring && kv_ring_low_fork()) {
            std::vector<bool> usable(csize);
            for (uint32_t idx = 0; idx < csize; ++idx) {
                usable[idx] = cells.is_empty(idx) || kvz_behind_windows(cells, idx, LLAMA_MAX_SEQ, 0,
                        [this](llama_pos p0, llama_pos p1) { return llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1); });
            }
            uint32_t h_body = 0, h_tail = 0;
            if (llama_kv_ring_place_fork(usable, n_tokens, n_swa, h_body, h_tail)) {
                for (uint32_t i = 0; i < n_tokens - n_swa; ++i) { res.idxs[s].push_back(h_body + i); }
                for (uint32_t i = 0; i < n_swa; ++i)            { res.idxs[s].push_back(h_tail + i); }
                continue;
            }
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > csize) {
                n_tested += csize - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                //  - the cell is shared by several sequences (e.g. after llama_memory_seq_cp in a unified cache):
                //    - mask SWA, the cell must be masked for all of its sequences
                bool can_use = cells.is_empty(idx);

                if (!can_use && cells.seq_count(idx) == 1) {
                    const llama_pos pos_cell = cells.pos_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    if (!can_use) {
                        const llama_seq_id seq_id_cell = cells.seq_get(idx);

                        // SWA mask
                        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = true;
                        }
                    }
                } else if (!can_use && n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE) {
                    const llama_pos pos_cell = cells.pos_get(idx);
                    const auto &    seq_set  = cells.seq_get_all(idx);

                    // SWA mask
                    can_use = true;

                    for (uint32_t seq_id_cell = 0; seq_id_cell < LLAMA_MAX_SEQ; ++seq_id_cell) {
                        if (seq_set.test(seq_id_cell) &&
                            !llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = false;
                            break;
                        }
                    }
                }

                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= csize) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
    }

    assert(res.s1 >= res.s0);

    if (kv_tail_on) {   // the zone the pool laid out for this call must hold every cell it writes AND the padded rows the attention reads after them: refuse the slot here (the server retries with a smaller ubatch or answers with the reason), never write and abort in set_input_k_idxs (OLMoE 3500-token prompt, 1.0 GiB free: cell 2949, zone of 2962 cells, padded read 3072)
        size_t mx = 0;
        for (uint32_t s = 0; s < res.n_stream(); ++s) { for (uint32_t i = 0; i < res.size(); ++i) { mx = std::max<size_t>(mx, res.idxs[s][i]); } }
        if (!llama_moe_cache_kv_tail_covers_fork((void *) this, mx)) {
            LLAMA_LOG_WARN("%s: kv-tail: the zone does not cover cell %zu of a %u-token ubatch (%s): no slot\n", __func__, mx, n_tokens, llama_moe_cache_kv_tail_why_fork((void *) this, mx).c_str());
            return { };
        }
    }

    return res;
}

bool llama_kv_cache::ring_low_fork() const {
    return n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE && v_cells.size() == 1 && kv_ring_low_fork();
}

void llama_kv_cache::ring_trim_fork() {
    if (other || !ring_low_fork()) {
        return;
    }
    const llama_pos back = (llama_pos) llama_kv_take_back_fork(n_last_call);   // a rejected draft takes its positions back (seq_rm) and moves the window with them: those cells stay
    auto & cells = v_cells[0];
    for (uint32_t idx = 0, e = cells.used_max_p1(); idx < e; ++idx) {
        if (kvz_behind_windows(cells, idx, LLAMA_MAX_SEQ, back, [this](llama_pos p0, llama_pos p1) { return llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1); })) {
            cells.rm(idx);
        }
    }
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());
    n_last_call = ubatch.n_tokens;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                // the cell can be shared by several sequences (see find_slot)
                const auto &    seq_set = cells.seq_get_all(idx);
                const llama_pos pos     = cells.pos_get(idx);

                for (uint32_t seq_id = 0; seq_id < LLAMA_MAX_SEQ; ++seq_id) {
                    if (seq_set.test(seq_id)) {
                        seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);
                    }
                }

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (ubatch.is_pos_2d() || ubatch.token || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (ubatch.is_pos_2d()) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);

                if (!is_embd) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // embd batch (multimodal input) has no token ids, need to pad it with the correct ID for PLE layers
                    // TODO @ngxson : check if we can do the same as gemma 3n / gemma 4
                    ext.tok = hparams.ple_embd_token;
                }

                cells.ext_set(idx, ext);
            }

            for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
                cells.seq_add(idx, ubatch.seq_id[i][s]);
            }
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_pos_max_rm[s] == -1) {
            continue;
        }

        GGML_ASSERT(s < seq_to_stream.size());

        auto & cells = v_cells[seq_to_stream[s]];

        if (cells.seq_pos_min(s) <= seq_pos_max_rm[s]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                    __func__, cells.seq_pos_min(s), seq_pos_max_rm[s], s);

            seq_rm(s, cells.seq_pos_min(s), seq_pos_max_rm[s] + 1);
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }
}

bool llama_kv_cache::get_can_shift() const {
    for (const auto & l : layers) { if (l.n_parts > 1 && attn_parts_on) { return false; } }   // fork: --moe attn-split: the shift graph reads one K per layer
    // Step35 uses per-layer RoPE dims; K-shift assumes a single global n_rot.
    if (model.arch == LLM_ARCH_STEP35) {
        return false;
    }
    if (hparams.n_pos_per_embd() > 1) {
        return false;
    }
    return true;
}

uint32_t llama_kv_cache::get_size() const {
    const auto & cells = v_cells[seq_to_stream[0]];

    return cells.size();
}

uint32_t llama_kv_cache::get_n_seq_max() const {
    return n_seq_max;
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

bool llama_kv_cache::get_has_shift() const {
    bool result = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        result |= v_cells[s].get_has_shift();
    }

    return result;
}

ggml_type llama_kv_cache::type_k() const {
    return layers[0].k->type;
}

ggml_type llama_kv_cache::type_v() const {
    return layers[0].v->type;
}

std::vector<uint32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<uint32_t> res;
    res.reserve(layers.size());

    for (const auto & layer : layers) {
        if (!layer_active(layer)) { continue; }
        res.push_back(layer.il);
    }

    return res;
}

ggml_tensor * llama_kv_cache::get_k_storage(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k;
}

const llama_kv_cells & llama_kv_cache::get_cells(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return v_cells[seq_to_stream[seq_id]];
}

uint32_t llama_kv_cache::get_stream(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return seq_to_stream[seq_id];
}

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    uint32_t result = 0;

    // pad the n_kv value so that the graph remains constant across batches and can be reused
    // note: this also helps some backends with performance (f.ex https://github.com/ggml-org/llama.cpp/pull/16812#issuecomment-3455112220)
    const uint32_t n_pad = n_pad_cells;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];

        result = std::max(std::min(cells.size(), std::max(n_pad, GGML_PAD(cells.used_max_p1(), n_pad))), result);
    }

    return result;
}

uint32_t llama_kv_cache::get_n_parts(int32_t il) const {
    const auto & l = layers[map_layer_ids.at(il)];
    return l.n_parts > 1 && attn_parts_on ? l.n_parts : 1;
}

int32_t llama_kv_cache::entry_of(int32_t il, uint32_t part) const {
    const int32_t i = map_layer_ids.at(il);
    return layers[i].n_parts > 1 && attn_parts_on ? i + 1 + (int32_t) part : i;
}

ggml_backend_dev_t llama_kv_cache::get_part_dev(int32_t il, uint32_t part) const {
    return ggml_backend_buft_get_device(ggml_backend_buffer_get_type(layers[entry_of(il, part)].k->buffer));
}

uint32_t llama_kv_cache::get_n_kv_slices(const llama_ubatch & ubatch) {
    if (ubatch.n_seqs_unq == 1) {
        return 1;
    }

    // each sequence set of an equal split is a single sequence
    if (ubatch.equal_seqs() && ubatch.n_seqs == ubatch.n_seqs_unq) {
        return ubatch.n_seqs;
    }

    // runs of equal length with a single sequence each, f.ex. one token per sequence or the drafts of several slots
    // there are n_seqs_unq runs, so each run has a different sequence
    if (ubatch.n_tokens % ubatch.n_seqs_unq == 0) {
        const uint32_t n_tps = ubatch.n_tokens/ubatch.n_seqs_unq;

        bool is_runs = true;
        for (uint32_t i = 0; i < ubatch.n_tokens && is_runs; ++i) {
            is_runs = ubatch.n_seq_id[i] == 1 && ubatch.seq_id[i][0] == ubatch.seq_id[i - i%n_tps][0];
        }

        if (is_runs) {
            return ubatch.n_seqs_unq;
        }
    }

    // cannot split into per-sequence slices - a single slice over the cells of all the sequences of the ubatch
    return 1;
}

// per slice: the sequences whose cells form the list of the slice and the min position of the cells that are not masked by the SWA
static std::vector<llama_kv_rows_slice> get_kv_rows_slices(const llama_ubatch & ubatch, uint32_t n_slices, uint32_t n_swa, llama_swa_type swa_type) {
    std::vector<llama_kv_rows_slice> res(n_slices);

    if (n_slices == 1) {
        res[0].seq_ids.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq);
    } else {
        const uint32_t n_tps = ubatch.n_tokens/n_slices;

        for (uint32_t s = 0; s < n_slices; ++s) {
            res[s].seq_ids = { ubatch.seq_id[s*n_tps][0] };
        }
    }

    // the cells below these positions are masked by the SWA for all tokens of the slice
    // only for SWA types that mask more cells as the token position grows
    if (n_swa == 0 || (swa_type != LLAMA_SWA_TYPE_STANDARD && swa_type != LLAMA_SWA_TYPE_CHUNKED)) {
        return res;
    }

    const uint32_t n_tps = ubatch.n_tokens/n_slices;

    for (uint32_t s = 0; s < n_slices; ++s) {
        llama_pos p = ubatch.pos[s*n_tps];
        for (uint32_t i = 1; i < n_tps; ++i) {
            p = std::min(p, ubatch.pos[s*n_tps + i]);
        }

        res[s].p_min = swa_type == LLAMA_SWA_TYPE_STANDARD ? p - (llama_pos) n_swa + 1 : (p/(llama_pos) n_swa)*(llama_pos) n_swa;
    }

    return res;
}

uint32_t llama_kv_cache::get_n_kv_rows(const llama_ubatch & ubatch) const {
    if (n_stream != 1) {
        return 0;
    }

    const uint32_t n_slices = get_n_kv_slices(ubatch);

    const auto & cells = v_cells[0];

    const uint32_t n_pad_cur = 256;

    uint32_t n_max = 0;

    const auto slices = get_kv_rows_slices(ubatch, n_slices, n_swa, swa_type);

    for (uint32_t s = 0; s < n_slices; ++s) {
        // a cell shared by several sequences of the slice is counted once per sequence, an upper bound is enough
        uint32_t n = 0;
        for (const llama_seq_id seq_id : slices[s].seq_ids) {
            n += slices[s].p_min < 0 ? cells.seq_n_cells(seq_id) : cells.seq_n_cells(seq_id, slices[s].p_min);
        }

        n_max = std::max(n_max, std::min(n, cells.used_max_p1()));
    }

    // pad like n_kv so that the graph can be reused
    // never 0, it means that kv_rows are not used (f.ex. the sequences have no cells yet in a cache that shares the cells of another one)
    return std::min(std::max(n_pad_cur, GGML_PAD(n_max, n_pad_cur)), get_size());
}

// fork: tag a layer tensor with how its rows are stored (the scheduler's rotation trace checks every read and write against it)
static void kv_tag_rot_fork(ggml_tensor * t, bool base, bool tier, bool is_v) {
    if (t) { t->op_params[GGML_FORK_SLOT_KV_ROT] = (is_v ? 2 : 0) + (kvrot_stored_rotated(base, tier, ggml_is_quantized(t->type)) ? 2 : 1); }   // op-slot: NONE (a layer tensor; kv-tail: VIEW)
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo, uint32_t part) const {
    const int32_t ikv = entry_of(il, part);

    auto * k = layers[ikv].k;

    kv_tag_rot_fork(k, n_rot_k != 0, n_rot_k_tier != 0, false);

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_k_gqa = k->ne[0];

    assert(attn_parts_on || n_embd_k_gqa == hparams.n_embd_k_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    return ggml_view_4d(ctx, k,
            hparams.n_embd_head_k(il), (int64_t) n_embd_k_gqa / hparams.n_embd_head_k(il), n_kv, ns,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)),
            k->nb[1],                    // one cell (the tensor's own stride: wider than the row in the token-major layout)
            k->nb[2],
            k->nb[2]*sinfo.s0 + (kv_rev ? (size_t) (get_size() - n_kv)*k->nb[1] : 0));   // reversed record: the used cells are its last n_kv rows (cell n_kv-1 first)
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo, uint32_t part) const {
    const int32_t ikv = entry_of(il, part);

    auto * v = layers[ikv].v;

    kv_tag_rot_fork(v, n_rot_v != 0, n_rot_v_tier != 0, true);

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_v_gqa = v->ne[0];

    // [TAG_V_CACHE_VARIABLE]
    assert(attn_parts_on || n_embd_v_gqa >= hparams.n_embd_v_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    if (!v_trans) {
        // note: v->nb[1] <= v->nb[2]
        return ggml_view_4d(ctx, v,
                hparams.n_embd_head_v(il), (int64_t) n_embd_v_gqa / hparams.n_embd_head_v(il), n_kv, ns,
                ggml_row_size(v->type, hparams.n_embd_head_v(il)),          // v->nb[1]
                v->nb[1],                                               // one cell
                v->nb[2],                                               // one stream
                v->nb[2]*sinfo.s0 + (kv_rev ? (size_t) (get_size() - n_kv)*v->nb[1] : 0));
    }

    // note: v->nb[1] > v->nb[2]
    return ggml_view_4d(ctx, v,
            n_kv, hparams.n_head_kv(il), hparams.n_embd_head_v(il), ns,
            ggml_row_size(v->type, kv_size*hparams.n_embd_head_v(il)),  // v->nb[1]
            ggml_row_size(v->type, kv_size),                        // v->nb[2]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa),           // v->nb[3]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_k_scale(int32_t il) const {
    if (!ggml_needs_scale(type_k())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k_scale;
}

ggml_tensor * llama_kv_cache::get_v_scale(int32_t il) const {
    if (!ggml_needs_scale(type_v())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].v_scale;
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo, uint32_t part) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = entry_of(il, part);

    ggml_tensor * k = layers[ikv].k;

    kv_tag_rot_fork(k, n_rot_k != 0, n_rot_k_tier != 0, false);

    const int64_t n_embd_head = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    // TODO: add ggml helper function for this?
    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    const int64_t n_stream = k->ne[2];

    if (n_stream > 1) {
        const int64_t kv_size = get_size();

        assert(n_embd_gqa == k->ne[0]);
        assert(kv_size    == k->ne[1]);

        // merge the buffer across all streams because the idxs are global
        k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
    }

    // store the current K values into the cache
    return ggml_set_rows(ctx, k, k_cur, k_idxs);
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo, uint32_t part) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = entry_of(il, part);

    auto * v = layers[ikv].v;

    kv_tag_rot_fork(v, n_rot_v != 0, n_rot_v_tier != 0, true);

    const int64_t n_embd_head = v_cur->ne[0];
    const int64_t n_head      = v_cur->ne[1];
    const int64_t n_tokens    = v_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    GGML_ASSERT(ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]);

    const int64_t n_stream = v->ne[2];

    // take this branch when FA is enabled (the V cache is not transposed)
    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (n_stream > 1) {
            const int64_t kv_size = get_size();

            assert(n_embd_gqa == v->ne[0]);
            assert(kv_size    == v->ne[1]);

            // merge the buffer across all streams because the idxs are global
            v = ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size*n_stream);
        }

        return ggml_set_rows(ctx, v, v_cur, v_idxs);
    }

    if (ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]) {
        // we can merge dims 0, 1 and 2
        v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
    } else {
        // otherwise -> make a copy to get contiguous data
        v_cur = ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);
    }

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // in this branch the v_idxs are constructed in such a way that each row is a single head element
    ggml_tensor * v_view = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));

    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    return ggml_set_rows(ctx, v_view, v_cur, v_idxs);
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);

    ggml_set_input(k_idxs);
    ggml_set_name(k_idxs, "attn_inp_k_idxs");

    return k_idxs;
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * v_idxs;

    if (!v_trans) {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    } else {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens*hparams.n_embd_v_gqa_max());
    }

    ggml_set_input(v_idxs);
    ggml_set_name(v_idxs, "attn_inp_v_idxs");

    return v_idxs;
}

std::vector<ggml_tensor *> llama_kv_cache::get_k_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = kvrot_stored_rotated(n_rot_k != 0, n_rot_k_tier != 0, ggml_is_quantized(layers[idx].k->type)) ? layers[idx].k_rot : nullptr;
    }
    return res;
}

std::vector<ggml_tensor *> llama_kv_cache::get_v_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = kvrot_stored_rotated(n_rot_v != 0, n_rot_v_tier != 0, layers[idx].v && ggml_is_quantized(layers[idx].v->type)) ? layers[idx].v_rot : nullptr;
    }
    return res;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());
    if (kv_tail_on) {   // the end pointer of this write must lie inside the blocks the pool claimed for it (never over experts it did not free)
        size_t mx = 0;
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) { for (uint32_t i = 0; i < sinfo.size(); ++i) { mx = std::max<size_t>(mx, sinfo.idxs[s][i]); } }
        const bool covered = llama_moe_cache_kv_tail_covers_fork((void *) this, mx);
        if (!covered) {
            LLAMA_LOG_ERROR("%s: kv-tail: the cache writes a cell the pool has not claimed: %s (ubatch of %u tokens)\n", __func__, llama_moe_cache_kv_tail_why_fork((void *) this, mx).c_str(), n_tokens);
        }
        GGML_ASSERT(covered && "kv-tail: the cache writes a cell the pool has not claimed");
    }

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = sinfo.strm[s]*get_size();

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            data[s*sinfo.size() + i] = offs + kv_row(sinfo.idxs[s][i]);
        }
    }
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    if (!v_trans) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*get_size();

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                data[s*sinfo.size() + i] = offs + kv_row(sinfo.idxs[s][i]);
            }
        }
    } else {
        // note: the V cache is transposed when not using flash attention
        const int64_t kv_size = get_size();

        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*kv_size*n_embd_v_gqa;

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    data[s*sinfo.size()*n_embd_v_gqa + i*n_embd_v_gqa + j] = offs + j*kv_size + sinfo.idxs[s][i];
                }
            }
        }
    }
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < cells.size(); ++i) {
            const uint32_t c = kv_rev ? (uint32_t) (cells.size() - 1 - i) : i;   // row i holds cell c
            data[s*cells.size() + i] = cells.is_empty(c) ? 0 : cells.get_shift(c);
        }
    }
}

struct args_set_input_attn_mask {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    llama_swa_type swa_type;

    int64_t n_kv;      // the mask's columns: the cells from k0 on
    int64_t n_stream;
    int64_t n_tps;
    uint32_t k0;       // fork: llama_kv_cache::kq_mask_k0

    // cell of each mask column per stream, nullptr if the columns are the cells
    const int32_t * rows;

    // every token of a sequence reuses the mask row of the first one (dspark draft blocks)
    bool block_uniform;

    llama_pos pos_hidden = INT32_MAX;   // fork: llama_kv_hide_from_fork, INT32_MAX: none
};

// fork: tokens from this position on are padding behind a prompt: they see the prompt, nobody sees them, themselves included. FLUX.2 was made with prompts filled up that way and
// reads the rows of the padding too. For one decode call of one cache: set before it and back to -1 behind it, from its thread
static std::pair<const void *, llama_pos> g_kv_hidden = { nullptr, INT32_MAX };
// turned_as: the rotation of their queries is that of this place, -1: of their own (FLUX.3 puts all padding at one)
std::pair<llama_pos, llama_pos> g_kv_hidden_turned = { INT32_MAX, -1 }; // from which place on, as which: read where the places go into the graph, llama-graph.cpp
LLAMA_API void llama_kv_hide_from_fork(llama_memory_t mem, llama_pos from, llama_pos turned_as = -1);
void llama_kv_hide_from_fork(llama_memory_t mem, llama_pos from, llama_pos turned_as) {
    g_kv_hidden_turned = from < 0 || turned_as < 0 ? std::pair<llama_pos, llama_pos>{ INT32_MAX, -1 } : std::pair<llama_pos, llama_pos>{ from, turned_as };
    g_kv_hidden = from < 0 ? std::pair<const void *, llama_pos>{ nullptr, INT32_MAX } : std::pair<const void *, llama_pos>{ mem, from };
}

// fork: persistent workers that fill the rows of a big ubatch's attention mask in parallel (--moe maskt=N). The caller takes chunks too; the workers
// sleep between batches, so a mask fill pays no thread spawn (about 20 to 50 us per thread per batch with std::thread, more than a small fill is worth).
struct kq_mask_pool {
    std::mutex              m;
    std::condition_variable cv_work, cv_done;
    std::vector<std::thread> th;
    const std::function<void(int)> * fn = nullptr;
    int      next = 0, n_chunks = 0, pending = 0;
    uint64_t gen = 0;
    bool     stop = false;

    explicit kq_mask_pool(int n_workers) {
        for (int i = 0; i < n_workers; ++i) {
            th.emplace_back([this] { loop(); });
        }
    }
    ~kq_mask_pool() {
        {
            std::lock_guard<std::mutex> lk(m);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : th) {
            t.join();
        }
    }
    // take chunks of the current job until none is left; called with the lock held, returns with it held
    void work(std::unique_lock<std::mutex> & lk) {
        while (next < n_chunks) {
            const int c = next++;
            const auto * f = fn;
            lk.unlock();
            (*f)(c);
            lk.lock();
            if (--pending == 0) {
                cv_done.notify_one();
            }
        }
    }
    void loop() {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(m);
        for (;;) {
            cv_work.wait(lk, [&] { return stop || gen != seen; });
            if (stop) {
                return;
            }
            seen = gen;
            work(lk);
        }
    }
    // fn(0 .. n-1) on the workers and the caller; returns when all are done
    void run(int n, const std::function<void(int)> & f) {
        std::unique_lock<std::mutex> lk(m);
        fn = &f; next = 0; n_chunks = n; pending = n; gen++;
        lk.unlock();
        cv_work.notify_all();
        lk.lock();
        work(lk);
        cv_done.wait(lk, [&] { return pending == 0; });
    }
};

// threads that fill a mask (the caller plus workers): the same count the batch compute uses (the context sets it before each ubatch, so the
// tuner's choice of batch threads is followed); --moe maskt=N fixes it, 1 = off
static std::atomic<int> g_kq_mask_threads { 1 };

void llama_kv_cache_set_mask_threads_fork(int n) {
    g_kq_mask_threads.store(std::max(1, n), std::memory_order_relaxed);
}

static int kq_mask_threads() {
    const int fixed = llama_live_opt([]() -> int { const char * e = llama_moe_get_opt("maskt"); return e ? std::max(1, atoi(e)) : 0; });
    return fixed > 0 ? fixed : g_kq_mask_threads.load(std::memory_order_relaxed);
}

// one pool for every template instance of the fill: a worker per physical core, a job uses as many chunks as threads are wanted
static kq_mask_pool & kq_mask_workers() {
    static kq_mask_pool pool(std::max(0, (int) std::thread::hardware_concurrency() / 2 - 1));
    return pool;
}

template<typename T, bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
  //const auto & hparams = args.hparams;
    const auto & ubatch  = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;
    const uint32_t k0      = args.k0;

    const int32_t * rows_all = args.rows;

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    // the min position in the batch for each sequence
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

    // first token of each sequence, used when the mask rows are shared within a sequence
    uint32_t seq_first[LLAMA_MAX_SEQ];
    std::fill(seq_first, seq_first + LLAMA_MAX_SEQ, ubatch->n_tokens);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
        seq_first[seq_id]   = std::min(seq_first[seq_id],   i);
    }

    // rows [ii0, ii1) of stream s
    const auto fill_rows = [&](uint32_t s, uint32_t ii0, uint32_t ii1) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence
        std::unordered_map<llama_seq_id, uint32_t>              seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;

        const int32_t * rows = rows_all ? rows_all + s*n_kv : nullptr;

        for (uint32_t ii = ii0; ii < ii1; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            // shared mask rows: every query of the sequence uses the row of its first token
            const uint32_t iq = args.block_uniform ? seq_first[seq_id] : i;

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[iq];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[iq + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[iq + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            auto & idxs = seq_idxs[seq_id];

            if (!alibi) {
                if (seq_srct.find(seq_id) != seq_srct.end()) {
                    const uint32_t srct = seq_srct[seq_id];

                    const uint64_t idst_prev = n_kv*srct;

                    std::copy(data + idst_prev, data + idst_prev + n_kv, data + idst);

                    prev = true;
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                // column of the mask
                uint32_t c = jj;

                // we have an exiting mask for this sequence -> update just seq_idxs
                if (!alibi) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }

                        c = idxs[jj];
                    }
                }

                // cell of the column, negative for padding
                const int32_t j = rows ? rows[c] : (int32_t) (c + k0);   // fork: dense columns start at cell k0 (kq_mask_k0; 0 with rows)

                if (j < 0 || cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (!alibi) {
                    if (!prev) {
                        // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                        if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                            idxs.push_back(c);
                        }
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1 || p0 >= args.pos_hidden) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    // see llama_non_causal_type
                    const bool in_span = !causal && args.hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL && p0 >= seq_pos_min[seq_id];
                    if (!in_span && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + c] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    data[idst + c] = mask_keep;
                }

                continue;
skip:
                data[idst + c] = mask_drop;
            }
        }
    };

    // --moe maskt=N: the rows of a big ubatch in up to N chunks, filled in parallel by a persistent worker pool (N-1 workers plus the caller).
    // A chunk starts its sequences over (their first row in it is filled cell by cell, the next ones copy it and update the cells near the batch
    // positions), so the mask is the same as with one thread. Default: the batch thread count of the compute (measured on 8 cores: 4 threads
    // +6.7%, 8 +7.3%, 16 +7.4%); maskt=1 turns it off. Only when the fill is worth it: tokens x cached positions >= 1M entries and >= 256 rows per chunk
    // (GLM12, 12k prompt: 38-46 ms per 4096-token ubatch and 337 ms for one 12412-token ubatch on one thread; 8 threads: +6.5% prompt speed).
    const int n_thr = kq_mask_threads();
    kq_mask_pool & pool = kq_mask_workers();
    const int n_chunks = (n_thr > 1 && (int64_t) n_tps * n_kv >= (1 << 20)) ? std::min<int>(n_thr, (int) (n_tps / 256)) : 1;
    for (uint32_t s = 0; s < n_stream; ++s) {
        if (n_chunks <= 1) {
            fill_rows(s, 0, (uint32_t) n_tps);
            continue;
        }
        const std::function<void(int)> job = [&](int c) {
            fill_rows(s, (uint32_t) (n_tps*c/n_chunks), (uint32_t) (n_tps*(c + 1)/n_chunks));
        };
        pool.run(n_chunks, job);
    }
}

template<typename T, bool causal, bool swa, bool is_2d>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool alibi = args.hparams.use_alibi;
    if (alibi) {
        set_input_attn_mask_impl<T, causal, swa, is_2d, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, is_2d, false>(args, data);
    }
}

template<typename T, bool causal, bool swa>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool is_2d = args.ubatch->is_pos_2d();
    if (is_2d) {
        set_input_attn_mask_impl<T, causal, swa, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, false>(args, data);
    }
}

template<typename T, bool causal>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool swa = args.swa_type != LLAMA_SWA_TYPE_NONE;
    if (swa) {
        set_input_attn_mask_impl<T, causal, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, false>(args, data);
    }
}

template<typename T>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data, bool causal_attn) {
    if (causal_attn) {
        set_input_attn_mask_impl<T, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, false>(args, data);
    }
}

// fork: --moe mask-tail=0 turns it off. With one sequence and no hole, every cell before this ubatch's first cell is visible to all its tokens, so the mask covers only the cells from
// there on: tokens x (tokens + padding) entries instead of tokens x cells, on the host and on every card with an attention layer (Qwen3.6, 3808-token pass at 137k cells: 28 MiB per
// card instead of 995). The kernels read cells before it as visible; they find k0 as K's cells less the mask's columns. On a multiple of the attention's K stride (256).
uint32_t llama_kv_cache::kq_mask_k0(const slot_info & sinfo, uint32_t n_kv) const {
    const bool on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("mask-tail"); return !e || atoi(e) != 0; });
    if (!on || !kv_tail_on || kv_rev || v_cells.size() != 1 || n_seq_max != 1 || swa_type != LLAMA_SWA_TYPE_NONE ||
            hparams.f_max_alibi_bias != 0.0f || hparams.indexer_top_k > 0 || hparams.indexer_head_size > 0 || llama_moe_cache_kv_any_host_fork() ||
            !llama_kq_mask_trim_ok_fork(hparams.n_relative_extent > 0, true /* kv-tail runs with flash attention only, so a relative bias is the indexed one */)) {
        return 0;
    }
    if (sinfo.idxs.empty() || sinfo.idxs[0].empty()) {
        return 0;
    }
    const auto & cells = v_cells[0];
    if (cells.get_used() != cells.used_max_p1()) {
        return 0;
    }
    uint32_t first = sinfo.idxs[0][0];
    llama_pos p_min = cells.pos_get(first);
    for (const auto idx : sinfo.idxs[0]) { first = std::min(first, (uint32_t) idx); p_min = std::min(p_min, cells.pos_get(idx)); }
    // with several positions per token (M-RoPE) the tokens of one image share a position, and the mask of a tie depends on the token: the mask starts before them
    while (first > 0 && cells.pos_get(first - 1) >= p_min) { --first; }
    uint32_t k0 = first / 256 * 256;
    // one start for as long as the decode graph keeps its cells (a one-token pass, and the few tokens of a draft window's verify call)
    if (llama_kv_decode_sized_fork((uint32_t) sinfo.idxs[0].size())) { k0 = llama_kv_decode_k0_n_fork(k0, n_kv, llama_kv_decode_pad_get_fork(), (uint32_t) sinfo.idxs[0].size()); }
    if (k0 == 0 || k0 >= n_kv) {
        return 0;
    }
    llama_moe_cache_mask_tail_fork();
    return k0;
}

// fork: host-memory KV is excluded: its attention may run off the card on kernels that take whole masks, and each block's view would be a copy of its own
bool llama_kv_cache::ubatch_run_fork(const slot_info & sinfo, const llama_ubatch & ubatch, llama_kv_run_fork & run) const {
    run = llama_kv_run_fork();
    if (v_cells.size() != 1 || kv_rev || llama_moe_cache_kv_any_host_fork() || ubatch.n_tokens == 0 || sinfo.n_stream() != 1 || sinfo.idxs[0].size() != ubatch.n_tokens) {
        return false;
    }
    const auto & cells = v_cells[0];
    const auto & idxs  = sinfo.idxs[0];
    const uint32_t n = ubatch.n_tokens;
    uint32_t n1 = n;   // the first token of the second run
    // a token with several positions (text and image axes) has the one the mask compares first; an image's tokens share it and end the run below
    for (uint32_t i = 1; i < n; ++i) {
        if (ubatch.pos[i] != ubatch.pos[0] + (llama_pos) i) {
            return false;
        }
        if (idxs[i] != idxs[i - 1] + 1) {
            if (n1 != n) {
                return false;   // a third run
            }
            n1 = i;
        }
    }
    const uint32_t h = idxs[0], h2 = n1 < n ? idxs[n1] : 0;
    const auto own = [&](uint32_t c) { return (c >= h && c < h + n1) || (n1 < n && c >= h2 && c < h2 + (n - n1)); };
    bool older = true;
    uint32_t out_max_p1 = 0;
    for (uint32_t c = 0, e = cells.used_max_p1(); c < e; ++c) {
        if (own(c) || cells.is_empty(c)) {
            continue;
        }
        out_max_p1 = c + 1;
        older = older && cells.pos_get(c) < ubatch.pos[0];
    }
    run.h = h; run.n1 = n1; run.h2 = h2; run.out_max_p1 = out_max_p1; run.older = older;
    return true;
}

void llama_kv_cache::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn, uint32_t k0) const {
    // fill the cell rows of each slice
    if (attn_mask.rows && attn_mask.rows->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(attn_mask.rows->buffer));
        GGML_ASSERT(n_stream == 1);
        GGML_ASSERT(!kv_rev && "fork: kv_rows list cells, the reversed record keeps cell c in row size-1-c");

        const int64_t n_rows   = attn_mask.rows->ne[0];
        const int64_t n_slices = attn_mask.rows->ne[1];

        const auto & cells = v_cells[0];
        int32_t * data = (int32_t *) attn_mask.rows->data;

        cells.get_seq_cells(get_kv_rows_slices(*ubatch, n_slices, n_swa, swa_type), data, n_rows);
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    if (attn_mask.raw && attn_mask.raw->buffer) {
        ggml_tensor * dst = attn_mask.raw;
        const int32_t * rows = attn_mask.rows && attn_mask.rows->buffer ? (const int32_t *) attn_mask.rows->data : nullptr;

        const uint32_t n_tokens = ubatch->n_tokens;

        const int64_t n_kv     = dst->ne[0];
        const int64_t n_stream = dst->ne[3]; // num streams in the current ubatch

        GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

        if (rows) {
            GGML_ASSERT(attn_mask.rows->ne[0] == n_kv && attn_mask.rows->ne[1] == n_stream);
        }

        GGML_ASSERT(n_tokens%n_stream == 0);

        // n_tps == n_tokens_per_stream
        const int64_t n_tps = n_tokens/n_stream;

        // see llama_non_causal_type
        // only the SWA cache (or the SWA layers of a single cache) become non-causal
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
            causal_attn = swa_type == LLAMA_SWA_TYPE_NONE;
        }
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY) {
            causal_attn = swa_type != LLAMA_SWA_TYPE_NONE;
        }

        // fork (layer-major): the attention half of every layer runs the same chunks over the same cells, so a chunk's mask is the same for all layers:
        // filled once a chunk, copied for the other layers (the 8 GB laptop Qwen3.8 14k: 144 attention graphs spent 23.9 s before their compute, the mask 126 MB each)
        int llama_lm_phase_fork();
        struct mask_memo { const void * kv; int64_t ne0, ne1, ne3; llama_pos p0, p1; uint32_t nt, k0; int type, causal; std::vector<int32_t> rows; std::vector<uint8_t> data; llama_pos hidden; };
        static std::vector<mask_memo> memo;
        const llama_pos pos_hidden = g_kv_hidden.first == (const void *) static_cast<const llama_memory_i *>(this) ? g_kv_hidden.second : INT32_MAX;
        const bool lm = llama_lm_phase_fork() == 1;
        if (!lm) { memo.clear(); }
        const size_t nb = ggml_nbytes(dst);
        mask_memo key { this, dst->ne[0], dst->ne[1], dst->ne[3], ubatch->pos ? ubatch->pos[0] : -1, ubatch->pos ? ubatch->pos[n_tokens - 1] : -1, n_tokens, k0, (int) dst->type, (int) causal_attn, {}, {}, pos_hidden };
        if (rows) { key.rows.assign(rows, rows + attn_mask.rows->ne[0] * attn_mask.rows->ne[1]); }
        auto same = [&](const mask_memo & m) {
            return m.kv == key.kv && m.ne0 == key.ne0 && m.ne1 == key.ne1 && m.ne3 == key.ne3 && m.p0 == key.p0 && m.p1 == key.p1 && m.nt == key.nt && m.k0 == key.k0 &&
                   m.type == key.type && m.causal == key.causal && m.hidden == key.hidden && m.rows == key.rows && m.data.size() == nb;
        };
        if (lm) {
            for (const auto & m : memo) { if (same(m)) { memcpy(dst->data, m.data.data(), nb); return; } }
        }

        const args_set_input_attn_mask args = {
            /*.hparams          =*/ hparams,
            /*.ubatch           =*/ ubatch,
            /*.v_cells          =*/ v_cells,
            /*.seq_to_stream    =*/ seq_to_stream,
            /*.n_swa            =*/ n_swa,
            /*.swa_type         =*/ swa_type,
            /*.n_kv             =*/ n_kv,
            /*.n_stream         =*/ n_stream,
            /*.n_tps            =*/ n_tps,
            /*.k0               =*/ rows ? 0 : k0,
            /*.rows             =*/ rows,
            /*.block_uniform    =*/ attn_mask.block_uniform,
            /*.pos_hidden       =*/ pos_hidden,
        };

        if (dst->type == GGML_TYPE_F16) {
            set_input_attn_mask_impl<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
        } else {
            set_input_attn_mask_impl<float>(args, (float *) dst->data, causal_attn);
        }

        if (kv_rev) {   // fork: the view of a reversed record lists the cells from n_kv-1 down to 0: the columns of every mask row too
            const int64_t n_rows = (int64_t) (ggml_nelements(dst)/n_kv);
            for (int64_t r = 0; r < n_rows; ++r) {
                if (dst->type == GGML_TYPE_F16) { ggml_fp16_t * d = (ggml_fp16_t *) dst->data + r*n_kv; std::reverse(d, d + n_kv); }
                else                            { float * d = (float *) dst->data + r*n_kv;           std::reverse(d, d + n_kv); }
            }
        }

        if (lm) {   // shortcut: kept for the call (a few chunks, 126 MB each on the 8 GB laptop); a call of many chunks keeps the last 8
            if (memo.size() >= 8) { memo.erase(memo.begin()); }
            key.data.assign((const uint8_t *) dst->data, (const uint8_t *) dst->data + nb);
            memo.push_back(std::move(key));
        }
    }
}

void llama_kv_cache::set_input_attn_mask_f32(float * data, int64_t n_kv, int64_t n_stream, const llama_ubatch * ubatch,
        uint32_t n_swa, llama_swa_type swa_type) const {
    GGML_ASSERT(ubatch->n_tokens % n_stream == 0);

    const args_set_input_attn_mask args = {
        /*.hparams          =*/ hparams,
        /*.ubatch           =*/ ubatch,
        /*.v_cells          =*/ v_cells,
        /*.seq_to_stream    =*/ seq_to_stream,
        /*.n_swa            =*/ n_swa,
        /*.swa_type         =*/ swa_type,
        /*.n_kv             =*/ n_kv,
        /*.n_stream         =*/ n_stream,
        /*.n_tps            =*/ ubatch->n_tokens/n_stream,
        /*.k0               =*/ 0,   // fork: this mask's columns are the cells from 0
        /*.rows             =*/ nullptr,
        /*.block_uniform    =*/ false,
    };

    set_input_attn_mask_impl<float>(args, data, true);
}

void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    const auto & cells = v_cells[0];

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (int h = 0; h < 1; ++h) {
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                // the position when the cells is empty is irrelevant - it will be masked out later in the attention
                const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

                data[h*(n_kv*n_tokens) + i*n_kv + j] = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
            }
        }
    }
}

void llama_kv_cache::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const {
    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    GGML_ASSERT(pool_idxs->ne[0] == kpool && tail_idxs->ne[0] == kpool);
    GGML_ASSERT(pool_mask->type == GGML_TYPE_F16);
    GGML_ASSERT(sinfo.idxs.size() == 1 && sinfo.idxs[0].size() == ubatch->n_tokens);

    const auto & cells = v_cells[0];

    const int64_t  n_tokens = ubatch->n_tokens;
    const int64_t  n_pool   = pool_idxs->ne[1];
    const uint32_t n_planes = hparams.n_pos_per_embd();
    GGML_ASSERT(pool_mask->ne[0] == n_pool && pool_pos->ne[0] == n_pool*n_planes && n_kv <= cells.size());

    // one pool per kpool consecutive tokens of each sequence of the ubatch, in sequence order
    // the order is the position, then the cell: the tokens of an image share their position with M-RoPE
    // sequences that share a prefix share its pools, a lone sequence has nothing to share
    std::vector<int32_t> idxs;
    std::vector<int32_t> first;
    std::map<std::vector<int32_t>, int32_t> pool_of;
    const bool dedup = ubatch->n_seqs_unq > 1;

    // the pool of each group of each sequence
    std::vector<std::vector<int32_t>> seq_pools(ubatch->n_seqs_unq);

    // the cells of each sequence in order, and the rank of each cell in its sequence
    std::vector<std::vector<int32_t>> order(ubatch->n_seqs_unq);
    std::vector<std::vector<int32_t>> rank (ubatch->n_seqs_unq);

    std::vector<std::pair<llama_pos, int32_t>> seq_cells;
    std::vector<int32_t> members(kpool);
    for (uint32_t s = 0; s < ubatch->n_seqs_unq; ++s) {
        const llama_seq_id seq_id = ubatch->seq_id_unq[s];

        seq_cells.clear();
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (!cells.is_empty(j) && cells.seq_has(j, seq_id)) {
                seq_cells.emplace_back(cells.pos_get(j), (int32_t) j);
            }
        }
        if (!std::is_sorted(seq_cells.begin(), seq_cells.end())) {
            std::sort(seq_cells.begin(), seq_cells.end());
        }

        auto & ord = order[s];
        auto & rnk = rank[s];
        ord.resize(seq_cells.size());
        rnk.assign(n_kv, -1);
        for (size_t r = 0; r < seq_cells.size(); ++r) {
            ord[r] = seq_cells[r].second;
            rnk[ord[r]] = (int32_t) r;
        }

        for (int32_t g = 0; (size_t) (g + 1)*kpool <= ord.size(); ++g) {
            const auto beg = ord.begin() + g*kpool;
            const auto end = beg + kpool;
            int32_t k = (int32_t) first.size();
            if (dedup) {
                members.assign(beg, end);
                k = pool_of.try_emplace(members, k).first->second;
            }
            if (k == (int32_t) first.size()) {
                idxs.insert(idxs.end(), beg, end);
                first.push_back(*beg);
            }
            seq_pools[s].push_back(k);
        }
    }

    if ((int64_t) first.size() > n_pool) {
        GGML_ABORT("the ubatch has %zu pools, the graph has room for %lld", first.size(), (long long) n_pool);
    }

    // an unused pool is never picked, its score is -inf, but its members are still gathered: any cell does
    std::vector<int32_t> pool_idxs_data(kpool*n_pool, 0);
    std::copy(idxs.begin(), idxs.end(), pool_idxs_data.begin());

    // the pooled key is rotated at the position of its first member, the M-RoPE planes are t, y, x, t
    std::vector<int32_t> pool_pos_data(n_pool*n_planes, 0);
    for (size_t k = 0; k < first.size(); ++k) {
        const llama_pos t = cells.pos_get(first[k]);
        pool_pos_data[k] = t;
        if (n_planes == 4) {
            const auto & e = cells.ext_get(first[k]);
            pool_pos_data[1*n_pool + k] = e.y;
            pool_pos_data[2*n_pool + k] = e.x;
            pool_pos_data[3*n_pool + k] = t;
        }
    }

    std::vector<ggml_fp16_t> pool_mask_data(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
    std::vector<int32_t>     tail_idxs_data(kpool*n_tokens, 0);

    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    for (int64_t i = 0; i < n_tokens; ++i) {
        // a token shared by several sequences has the same history in each, so its first one stands for all
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        const uint32_t     s      = ubatch->seq_idx[seq_id];
        const int32_t      r      = rank[s][sinfo.idxs[0][i]];
        GGML_ASSERT(r >= 0);
        const int32_t      group  = r/kpool;

        // the token sees the full pools of its sequence before its own
        for (int32_t g = 0; g < group; ++g) {
            pool_mask_data[i*n_pool + seq_pools[s][g]] = zero;
        }

        // the token's own pool, up to the token itself, the token's cell again for the members it does not have yet
        for (int32_t m = 0; m < (int32_t) kpool; ++m) {
            const int32_t rm = group*(int32_t) kpool + m;
            tail_idxs_data[i*kpool + m] = rm <= r ? order[s][rm] : (int32_t) sinfo.idxs[0][i];
        }
    }

    ggml_backend_tensor_set(pool_idxs, pool_idxs_data.data(), 0, ggml_nbytes(pool_idxs));
    ggml_backend_tensor_set(pool_pos,  pool_pos_data.data(),  0, ggml_nbytes(pool_pos));
    ggml_backend_tensor_set(pool_mask, pool_mask_data.data(), 0, ggml_nbytes(pool_mask));
    ggml_backend_tensor_set(tail_idxs, tail_idxs_data.data(), 0, ggml_nbytes(tail_idxs));
}

bool llama_kv_cache::has_cell_ext() const {
    // M-RoPE needs the 2D position, the PLE / Engram n-gram hashes need the token id
    return hparams.n_pos_per_embd() > 1 || hparams.ple_n_heads > 0;
}

void llama_kv_cache::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    const int64_t n_kv = dst->ne[0];
    std::vector<int32_t> data(n_kv * ubatch->n_tokens);
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[i][0]));
        for (int64_t j = 0; j < n_kv; ++j) {
            const int64_t distance = cells.is_empty(j) ? -1 : int64_t(ubatch->pos[i]) - cells.pos_get(j);
            data[i*n_kv + j] = distance >= 0 && distance < extent ? distance : extent;
        }
    }
    ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
}

void llama_kv_cache::set_input_kv_pos(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32 && ggml_backend_buffer_is_host(dst->buffer));
    const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[0][0]));
    int32_t * data = (int32_t *) dst->data;
    for (int64_t j = 0; j < dst->ne[0]; ++j) {
        data[j] = cells.is_empty(j) ? INT32_MAX : (int32_t) cells.pos_get(j);
    }
}

void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.clear();
    res.resize(n_tokens*n, LLAMA_TOKEN_NULL);

    if (n == 0) {
        return;
    }

    // note: apply_ubatch() has already stored the current ubatch, so the cells cover the tokens
    //       of this very ubatch as well, which is what we want
    // the nearest cell at or before a position also resolves M-RoPE gaps, where multiple tokens
    // share the same temporal pos

    // an embd (multimodal) ubatch can repeat one position for a whole image, so positions
    // do not encode the token order; resolve its predecessors by ubatch order instead
    // same for a mixed ubatch
    const bool by_order = !ubatch.token || ubatch.is_mixed();

    std::vector<uint32_t> ord; // index among the ubatch tokens of the same seq
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idx;

    if (by_order) {
        ord.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            auto & v = seq_idx[ubatch.seq_id[i][0]];
            ord[i] = v.size();
            v.push_back(i);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: a token that belongs to more than one sequence has an ambiguous history.
        //       the n-gram architectures have to reject such batches
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = (llama_pos) (n - j);

            llama_pos p;
            if (by_order) {
                const auto & v = seq_idx[seq_id];
                const int64_t k = (int64_t) ord[i] - d;
                // k >= 0: an earlier token of this very ubatch; k < 0: before the chunk
                p = k >= 0 ? ubatch.pos[v[k]] : ubatch.pos[v[0]] + (llama_pos) k;
            } else {
                p = ubatch.pos[i] - d;
            }

            if (p < 0) {
                continue;
            }

            res[i*n + j] = v_cells[seq_to_stream[seq_id]].seq_pos_tok_le(seq_id, p);
        }
    }
}

void llama_kv_cache::get_cells_in_pos_range(
        llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const {
    res.clear();
    if (p0 >= p1) {
        return;
    }

    const auto & cells = v_cells.at(seq_to_stream[seq_id]);
    const uint32_t lim = std::min<uint32_t>(n_kv, cells.size());

    for (uint32_t c = 0; c < lim; ++c) {
        if (cells.is_empty(c) || !cells.seq_has(c, seq_id)) {
            continue;
        }
        const llama_pos p = cells.pos_get(c);
        if (p >= p0 && p < p1) {
            res.push_back(c);
        }
    }
}

size_t llama_kv_cache::total_size() const {
    size_t size = 0;

    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_kv_cache::size_k_bytes() const {
    size_t size_k_bytes = 0;

    for (const auto & layer : layers) {
        if (!layer_active(layer)) { continue; }
        size_k_bytes += ggml_row_size(layer.k->type, layer.k->ne[0])*layer.k->ne[1]*layer.k->ne[2];   // logical bytes (a strided view spans more)
    }

    return size_k_bytes;
}

size_t llama_kv_cache::size_v_bytes() const {
    size_t size_v_bytes = 0;

    for (const auto & layer : layers) {
        if (!layer_active(layer)) { continue; }
        size_v_bytes += layer.v ? ggml_row_size(layer.v->type, layer.v->ne[0])*layer.v->ne[1]*layer.v->ne[2] : 0;
    }

    return size_v_bytes;
}

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * k,
                ggml_tensor * shift,
                ggml_tensor * rot,
                   uint32_t   il) const {
    const llama_rope_params rp = is_indexer ? model.get_rope_params_indexer(cparams, il) : model.get_rope_params(cparams, il);

    const auto rope_type = rp.type == LLAMA_ROPE_TYPE_MROPE || rp.type == LLAMA_ROPE_TYPE_IMROPE
                                // @ngxson : this is a workaround
                                // for M-RoPE, we want to rotate the whole vector when doing KV shift
                                // a normal RoPE should work, we just need to use the correct ordering
                                // ref: https://github.com/ggml-org/llama.cpp/pull/13870
                                ? LLAMA_ROPE_TYPE_NEOX
                                : rp.type;

    const int64_t n_head_kv     = hparams.n_head_kv(il);
    const int64_t n_embd_k_gqa  = hparams.n_embd_k_gqa(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    const int64_t n_cells       = ggml_nelements(k)/n_embd_k_gqa;

    if (!ggml_is_quantized(k->type) && !ggml_needs_scale(k->type) && !rot && !rp.k_norm) {
        // we rotate only the n_rot dimensions
        ggml_tensor * k_rope =
            ggml_view_3d(ctx, k,
                rp.n_rot, n_head_kv, n_cells,
                ggml_row_size(k->type, n_embd_head_k),
                ggml_row_size(k->type, n_embd_k_gqa),
                ggml_row_size(k->type, rp.n_offs));

        return ggml_rope_ext_inplace(ctx, k_rope,
                shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    // convert to f32 -> RoPE -> convert back, on whole rows as a head is not always a multiple of the block size
    ggml_tensor * tmp = ggml_reshape_3d(ctx, ggml_cast(ctx, k, GGML_TYPE_F32), n_embd_head_k, n_head_kv, n_cells);

    // rotate back
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    // the RMS norm commutes with RoPE, but the weight does not
    if (rp.k_norm) {
        tmp = ggml_div(ctx, tmp, rp.k_norm);
    }

    tmp = ggml_rope_ext(ctx, tmp,
            shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    if (rp.n_offs > 0) {
        tmp = ggml_rope_set_offset(tmp, rp.n_offs);
    }

    if (rp.k_norm) {
        tmp = ggml_mul(ctx, tmp, rp.k_norm);
    }

    // rotate fwd
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    return ggml_cpy(ctx, tmp, k);
}

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}
    virtual ~llm_graph_input_k_shift() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * k_shift; // I32 [kv_size*n_stream]

    const llama_kv_cache * kv_self;
};

void llm_graph_input_k_shift::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (k_shift && k_shift->buffer) {
        kv_self->set_input_k_shift(k_shift);
    }
}

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    GGML_ASSERT(!other);

    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) get_size()*n_stream);
    ggml_set_input(inp->k_shift);

    const auto & cparams = lctx->get_cparams();

    for (const auto & layer : layers) {
        if (!layer_active(layer)) { continue; }
        const uint32_t il = layer.il;

        if (!hparams.has_rope(il)) {
            continue;
        }

        const int64_t n_head_kv    = hparams.n_head_kv(il);

        const auto n_rot         = hparams.n_rot(il);
        const auto n_embd_head_k = hparams.n_embd_head_k(il);
        const auto n_embd_nope   = hparams.n_lora_kv > 0 ? n_embd_head_k - n_rot : 0;

        ggml_tensor * k =
            ggml_view_3d(ctx, layer.k,
                n_rot, n_head_kv, get_size()*n_stream,
                ggml_row_size(layer.k->type, n_embd_head_k),
                layer.k->nb[1],   // one cell (a record apart in the token-major layout)
                ggml_row_size(layer.k->type, n_embd_nope));

        ggml_tensor * cur = build_rope_shift(cparams, ctx, k, inp->k_shift, kvrot_stored_rotated(n_rot_k != 0, n_rot_k_tier != 0, ggml_is_quantized(layer.k->type)) ? layer.k_rot : nullptr, il);

        ggml_build_forward_expand(gf, cur);
    }

    res->add_input(std::move(inp));

    return gf;
}

// fork: a user's state in parts by position (the server's stored prompts, server-parts-fork.h). While a range is set on this thread, a write of one sequence
// holds only the cells at positions [p0, p1), and a read adds its cells to the sequence; only the part that starts at 0 empties it first
static thread_local llama_pos t_part_p0 = -1, t_part_p1 = -1;   // -1: no range, the whole state
// What keeps no old positions (a sliding window, a recurrent state) is not in a part: the server's saved points (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) hold it
LLAMA_API void llama_state_seq_part_fork(llama_pos p0, llama_pos p1) { t_part_p0 = p0; t_part_p1 = p1; }
bool llama_state_seq_part_on_fork() { return t_part_p0 >= 0; }

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    if (t_part_p0 >= 0 && swa_type != LLAMA_SWA_TYPE_NONE) {
        return;
    }

    io.write(&n_stream, sizeof(n_stream));

    if (io.layout_only()) {
        io.write(&n_swa, sizeof(n_swa));
        io.write(&swa_type, sizeof(swa_type));
        state_write_data(io, { 0, {} });
        return;
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        cell_ranges_t cr { s, {} };

        uint32_t cell_count = 0;

        const auto & cells = v_cells[s];

        // Count the number of cells with the specified seq_id
        // Find all the ranges of cells with this seq id (or all, when -1)
        uint32_t cell_range_begin = cells.size();
        const uint32_t n_used = cells.used_max_p1();   // fork: no cell is in use behind it (a store in parts walks here once a part, over up to 1M cells)

        for (uint32_t i = 0; i < n_used; ++i) {
            bool add_cell = true;

            add_cell = add_cell && !cells.is_empty(i);
            add_cell = add_cell && (seq_id == -1 || cells.seq_has(i, seq_id));
            if (add_cell && seq_id != -1 && t_part_p0 >= 0) { add_cell = cells.pos_get(i) >= t_part_p0 && cells.pos_get(i) < t_part_p1; }

            // check the cell is not SWA-masked
            if (add_cell && seq_id != -1) {
                const bool is_masked = llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), cells.seq_pos_max(seq_id));

                add_cell = !is_masked;
            }

            if (add_cell) {
                ++cell_count;
                if (cell_range_begin == cells.size()) {
                    cell_range_begin = i;
                }
            } else {
                if (cell_range_begin != cells.size()) {
                    cr.data.emplace_back(cell_range_begin, i);
                    cell_range_begin = cells.size();
                }
            }
        }

        if (cell_range_begin != cells.size()) {
            cr.data.emplace_back(cell_range_begin, n_used);
        }

        // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
        uint32_t cell_count_check = 0;
        for (const auto & range : cr.data) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        io.write(&cell_count, sizeof(cell_count));

        // skip empty streams
        if (cell_count == 0) {
            continue;
        }

        state_write_meta(io, cr, seq_id);
        state_write_data(io, cr);
    }
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
      slot_info_vec_t *   sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    if (t_part_p0 >= 0 && swa_type != LLAMA_SWA_TYPE_NONE) {
        return;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    uint32_t n_stream_cur;
    io.read(&n_stream_cur, sizeof(n_stream_cur));
    if (n_stream_cur != n_stream) {
        throw std::runtime_error("n_stream mismatch");
    }

    // a whole-context restore replaces every stream, so the cache is emptied once here
    // clear() resets all streams at once, so doing it per stream below would keep only the last one
    if (seq_id == -1) {
        clear(true);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        uint32_t cell_count;
        io.read(&cell_count, sizeof(cell_count));

        if (cell_count == 0) {
            // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
            if (sinfos_in && !(*sinfos_in)[s].empty()) {
                throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
            }
            continue;
        }

        const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

        slot_info sinfo;

        bool res = true;
        res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfos_in ? &(*sinfos_in)[s] : nullptr);

        try {
            res = res && state_read_data(io, strm, cell_count, sinfo);
        } catch (...) {
            res = false;
        }

        if (!res) {
            state_clear(seq_id, strm, sinfo);
            throw std::runtime_error("failed to restore kv cache");
        }

        if (sinfos_out) {
            (*sinfos_out)[s] = sinfo;
        }
    }
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            std::vector<llama_seq_id> seq_ids;

            for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                if (cur == seq_id || seq_id == -1) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
            }

            const llama_pos pos     = cells.pos_get(i);
            const uint32_t n_seq_id = seq_ids.size();

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (has_cell_ext()) {
                const llama_kv_cell_ext ext = cells.ext_get(i);
                io.write(&ext, sizeof(ext));
            }

            for (const auto & seq_id : seq_ids) {
                io.write(&seq_id, sizeof(seq_id));
            }
        }
    }
}

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const {
    const auto & cells = v_cells[cr.strm];

    const uint32_t v_trans = this->v_trans ? 1 : 0;
    uint32_t n_layer = 0;
    for (const auto & l : layers) { n_layer += layer_active(l) ? 1 : 0; }   // fork: --moe attn-split: a state written in the other layout does not load

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));
    io.write(&n_rot_k, sizeof(n_rot_k));
    io.write(&n_rot_v, sizeof(n_rot_v));

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (const auto & layer : layers) {
        if (!layer_active(layer)) { continue; }
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = layer.n_parts > 1 ? (uint32_t) layer.k->ne[0] : hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[cr.strm];

        // Write key type
        const int32_t k_type_i = (int32_t) k->type;
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        io.write(&k_size_row, sizeof(k_size_row));

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            const size_t range_size = range.second - range.first;
            if (k->nb[1] == k_size_row && !kv_rev) {
                io.write_tensor(k, range.first * k_size_row, range_size * k_size_row);
            } else {   // token-major layout: the cells are one record apart
                for (size_t c = range.first; c < range.second; ++c) { io.write_tensor(k, kv_row(c) * k->nb[1], k_size_row); }
            }
        }
    }

    if (!v_trans) {
        for (const auto & layer : layers) {
            if (!layer_active(layer)) { continue; }
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = layer.n_parts > 1 ? (uint32_t) layer.v->ne[0] : hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                const size_t range_size = range.second - range.first;
                if (v->nb[1] == v_size_row && !kv_rev) {
                    io.write_tensor(v, range.first * v_size_row, range_size * v_size_row);
                } else {
                    for (size_t c = range.first; c < range.second; ++c) { io.write_tensor(v, kv_row(c) * v->nb[1], v_size_row); }
                }
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = cells.size();

        for (const auto & layer : layers) {
            if (!layer_active(layer)) { continue; }
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = layer.n_parts > 1 ? (uint32_t) layer.v->ne[0] : hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in) {
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // single sequence
        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        if (t_part_p0 <= 0) { seq_rm(dest_seq_id, -1, -1); }   // a later part joins the ones before it

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        // the ext as it was saved, to put back after apply_ubatch()
        std::vector<llama_kv_cell_ext> exts;
        if (has_cell_ext()) {
            exts.resize(cell_count);
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 1) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));

                if (hparams.n_pos_per_embd() > 1) {
                    ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                    ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
                }

                // apply_ubatch() below restores ext.tok from the ubatch tokens
                ubatch.token[i] = ext.tok;

                exts[i] = ext;
            }

            // read the sequence id, but directly discard it - we will use dest_seq_id instead
            {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));
            }

            ubatch.pos[i]      = pos;
            ubatch.n_seq_id[i] = n_seq_id;
            ubatch.seq_id[i]   = &dest_seq_id;
        }

        if (sinfo_in) {
            // this cache mirrors another one, so it takes that cache's layout instead of searching for its own cells
            if (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count) {
                LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                        sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
                return false;
            }

            sinfo = *sinfo_in;

            // the layout is cell indices, so it means the same in both caches only while their streams line up
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.strm[0] = strm;

            // seq_rm above freed exactly the cells this sequence held
            // anything else in the way is a cache that had already drifted, which this restore must not hide
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t idx = sinfo.idxs[0][i];

                if (idx >= cells.size() || !cells.is_empty(idx)) {
                    LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                    return false;
                }
            }
        } else {
            g_kv_restoring = true;
            // fork: the zone holds the restored cells before find_slot asks for them, as decode grows it before a call (a 15493-cell prompt cache met a zone of
            // 4096 cells: "the zone does not cover cell 15492", the restore failed and the prompt ran again)
            if (kv_tail_on) { llama_moe_cache_kv_tail_grow_fork(nullptr, cell_count); }
            sinfo = find_slot(ubatch, false);
            g_kv_restoring = false;
            if (sinfo.empty()) {
                LLAMA_LOG_ERROR("%s: failed to find %d available cells in kv cache\n", __func__,  cell_count);
                return false;
            }
        }

        // note: apply_ubatch() rebuilds llama_kv_cell_ext from the ubatch
        //       only ext.tok and the M-RoPE 2D position round-trip through it
        //       see: https://github.com/ggml-org/llama.cpp/pull/16825#issuecomment-3460868350
        apply_ubatch(sinfo, ubatch);

        // apply_ubatch() takes the 2D position from the ubatch, and that ubatch is built with this
        // cache's own n_pos_per_embd. a cache that does not use M-RoPE itself but mirrors one that
        // does (the qwen4exp QSA indexer) would drop x and y. put the saved ext back instead, which
        // is what the whole-context path below already does.
        for (uint32_t i = 0; i < (uint32_t) exts.size(); ++i) {
            cells.ext_set(sinfo.idxs[0][i], exts[i]);
        }

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        // the cells go in from 0, so a mirrored cache lands on the same ones as long as it restores the same count. the layout itself carries no more information here
        if (sinfo_in && (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count)) {
            LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                    sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
            return false;
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cells.pos_set(i, pos);

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));
                cells.ext_set(i, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        // Create contiguous slot_info for whole cache restore
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        head = 0;
    }

    return true;
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {
    auto & cells = v_cells[strm];

    // batch the scatter reads per contiguous run of destination indices
    // from inclusive, to exclusive - same convention as cell_ranges_t
    // contiguous cells yield a single run covering the whole block
    struct cell_run { uint32_t from; uint32_t to; };
    std::vector<cell_run> runs;
    if (cell_count > 0) {
        const auto & idxs = sinfo.idxs[0];
        uint32_t i0 = 0;
        while (i0 < cell_count) {
            uint32_t i1 = i0 + 1;
            while (i1 < cell_count && idxs[i1] == idxs[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({idxs[i0], idxs[i1 - 1] + 1});
            i0 = i1;
        }
    }

    uint32_t v_trans;
    uint32_t n_layer;
    uint32_t n_rot_k_ref;
    uint32_t n_rot_v_ref;

    io.read(&v_trans, sizeof(v_trans));
    io.read(&n_layer, sizeof(n_layer));
    io.read(&n_rot_k_ref, sizeof(n_rot_k_ref));
    io.read(&n_rot_v_ref, sizeof(n_rot_v_ref));

    uint32_t n_layer_active = 0;
    for (const auto & l : layers) { n_layer_active += layer_active(l) ? 1 : 0; }
    if (n_layer != n_layer_active) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, cells.size());
        return false;
    }

    if (this->v_trans != (bool) v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

    if (n_rot_k_ref != n_rot_k) {
        LLAMA_LOG_ERROR("%s: incompatible key rotation (%u instead of %u)\n", __func__, n_rot_k_ref, n_rot_k);
        return false;
    }

    if (n_rot_v_ref != n_rot_v) {
        LLAMA_LOG_ERROR("%s: incompatible value rotation (%u instead of %u)\n", __func__, n_rot_v_ref, n_rot_v);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    // fork: rows saved in another type than the record has now (the KV changed its tier between the save and the restore: a 15k-token prompt saved with
    // Q4_0 keys, restored when the record was F16 again, "mismatched key type", the prompt ran again): read, through f32, into the record's type
    auto read_conv = [&](ggml_tensor * t, ggml_type src, int64_t n_per_row, uint64_t size_row_ref) -> bool {
        const size_t srow = ggml_row_size(src, n_per_row), drow = ggml_row_size(t->type, n_per_row);
        const auto * tt = ggml_get_type_traits(src);
        if (srow != size_row_ref || !tt->to_float || n_per_row % ggml_blck_size(t->type) != 0) { return false; }
        std::vector<uint8_t> sb, db; std::vector<float> f((size_t) n_per_row);
        for (const auto & r : runs) {
            const size_t n = r.to - r.from;
            sb.resize(n * srow); db.resize(n * drow);
            io.read(sb.data(), sb.size());
            for (size_t c = 0; c < n; ++c) {
                tt->to_float(sb.data() + c * srow, f.data(), n_per_row);
                if (t->type == GGML_TYPE_F32) { memcpy(db.data() + c * drow, f.data(), drow); }
                else { ggml_quantize_chunk(t->type, f.data(), db.data() + c * drow, 0, 1, n_per_row, nullptr); }
            }
            if (t->nb[1] == drow && !kv_rev) { ggml_backend_tensor_set(t, db.data(), (size_t) r.from * drow, db.size()); }
            else { for (size_t c = 0; c < n; ++c) { ggml_backend_tensor_set(t, db.data() + c * drow, kv_row(r.from + c) * t->nb[1], drow); } }
        }
        LLAMA_LOG_WARN("%s: kv restore: %s rows converted from %s (the KV changed its type since the save)\n", __func__, ggml_type_name(t->type), ggml_type_name(src));
        return true;
    };

    for (const auto & layer : layers) {
        if (!layer_active(layer)) { continue; }
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = layer.n_parts > 1 ? (uint32_t) layer.k->ne[0] : hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        // Read type of key
        int32_t k_type_i_ref;
        io.read(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        // Read row size of key
        uint64_t k_size_row_ref;
        io.read(&k_size_row_ref, sizeof(k_size_row_ref));
        if (k_type_i != k_type_i_ref) {
            if (k_type_i_ref >= 0 && k_type_i_ref < GGML_TYPE_COUNT && read_conv(k, (ggml_type) k_type_i_ref, n_embd_k_gqa, k_size_row_ref)) { continue; }
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            return false;
        }
        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        if (k_size_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

        for (const auto & r : runs) {
            if (k->nb[1] == k_size_row && !kv_rev) {
                io.read_tensor(k, (size_t) r.from * k_size_row, (size_t) (r.to - r.from) * k_size_row);
            } else {
                for (size_t c = r.from; c < r.to; ++c) { io.read_tensor(k, kv_row(c) * k->nb[1], k_size_row); }
            }
        }
    }

    if (!this->v_trans) {
        for (const auto & layer : layers) {
            if (!layer_active(layer)) { continue; }
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = layer.n_parts > 1 ? (uint32_t) layer.v->ne[0] : hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            // Read row size of value
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            if (v_type_i != v_type_i_ref) {
                if (v_type_i_ref >= 0 && v_type_i_ref < GGML_TYPE_COUNT && read_conv(v, (ggml_type) v_type_i_ref, n_embd_v_gqa, v_size_row_ref)) { continue; }
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

            for (const auto & r : runs) {
                if (v->nb[1] == v_size_row && !kv_rev) {
                    io.read_tensor(v, (size_t) r.from * v_size_row, (size_t) (r.to - r.from) * v_size_row);
                } else {
                    for (size_t c = r.from; c < r.to; ++c) { io.read_tensor(v, kv_row(c) * v->nb[1], v_size_row); }
                }
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            if (!layer_active(layer)) { continue; }
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = layer.n_parts > 1 ? (uint32_t) layer.v->ne[0] : hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                for (const auto & r : runs) {
                    const size_t dst_offset = ((size_t) r.from + j * cells.size()) * v_size_el;
                    io.read_tensor(v, dst_offset, (size_t) (r.to - r.from) * v_size_el);
                }
            }
        }
    }

    return true;
}

void llama_kv_cache::state_clear(llama_seq_id seq_id) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const uint32_t strm = seq_to_stream[seq_id];

    const auto & cells = v_cells[strm];

    slot_info sinfo;
    sinfo.s0 = strm;
    sinfo.s1 = strm;
    sinfo.resize(1);
    sinfo.strm[0] = strm;

    // a cell that another sequence still uses keeps its data
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_has(i, seq_id) && cells.seq_count(i) == 1) {
            sinfo.idxs[0].push_back(i);
        }
    }

    state_clear(seq_id, strm, sinfo);
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
void llama_kv_cache::state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    seq_rm(seq_id, -1, -1);

    // zero the K/V data of the failed restore attempt - the attention can still read the data of free cells
    if (sinfo.empty() || sinfo.size() == 0) {
        return;
    }

    const auto & cells = v_cells[strm];

    const uint32_t cell_count = sinfo.size();

    const bool is_contiguous = sinfo.is_contiguous();

    for (const auto & layer : layers) {
        if (!layer_active(layer)) { continue; }
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = layer.n_parts > 1 ? (uint32_t) layer.k->ne[0] : hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);

        if (is_contiguous && k->nb[1] == k_size_row && !kv_rev) {
            ggml_backend_tensor_memset(k, 0, sinfo.head() * k_size_row, cell_count * k_size_row);
        } else {   // scattered cells, or the token-major layout where the cells of one layer are a record apart
            for (uint32_t i = 0; i < cell_count; ++i) {
                ggml_backend_tensor_memset(k, 0, kv_row(is_contiguous ? sinfo.head() + i : sinfo.idxs[0][i]) * k->nb[1], k_size_row);
            }
        }
    }

    for (const auto & layer : layers) {
        if (!layer_active(layer)) { continue; }
        const uint32_t il = layer.il;

        const uint32_t n_embd_v_gqa = layer.n_parts > 1 ? (uint32_t) layer.v->ne[0] : hparams.n_embd_v_gqa(il);

        auto * v = layer.v_stream[strm];
        if (!v) {
            continue;
        }

        if (!v_trans) {
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);

            if (is_contiguous && v->nb[1] == v_size_row && !kv_rev) {
                ggml_backend_tensor_memset(v, 0, sinfo.head() * v_size_row, cell_count * v_size_row);
            } else {
                for (uint32_t i = 0; i < cell_count; ++i) {
                    ggml_backend_tensor_memset(v, 0, kv_row(is_contiguous ? sinfo.head() + i : sinfo.idxs[0][i]) * v->nb[1], v_size_row);
                }
            }
        } else {
            const size_t v_size_el = ggml_type_size(v->type);

            if (is_contiguous) {
                const uint32_t h = sinfo.head();

                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    ggml_backend_tensor_memset(v, 0, (h + j * cells.size()) * v_size_el, cell_count * v_size_el);
                }
            } else {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    for (uint32_t i = 0; i < cell_count; ++i) {
                        ggml_backend_tensor_memset(v, 0, (sinfo.idxs[0][i] + j * cells.size()) * v_size_el, v_size_el);
                    }
                }
            }
        }
    }
}

//
// llama_kv_cache_context
//

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    n_kv = kv->get_size_reserve();

    // worst case for graph reservation, only a unified cache splits into per-sequence lists
    n_kv_rows = kv->get_n_stream() == 1 ? n_kv : 0;

    const uint32_t n_stream = kv->get_n_stream();

    // create a dummy slot info - the actual data is irrelevant. we just need to build the graph
    sinfos.resize(1);
    sinfos[0].s0 = 0;
    sinfos[0].s1 = n_stream - 1;
    sinfos[0].idxs.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfos[0].strm.push_back(s);
        sinfos[0].idxs[s].resize(1, 0);
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
    if (!do_shift && this->sc_info.empty()) {
        status = LLAMA_MEMORY_STATUS_NO_UPDATE;
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_kv_cache::slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() = default;

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

// fork: this thread's decode call runs layer-major (several layer groups): its memory replays ubatches, so their first apply keeps the window cache's cells
void llama_kv_replay_call_set_fork(bool on);
bool llama_kv_replay_call_fork();
static thread_local bool t_kv_replay_call_fork = false;
void llama_kv_replay_call_set_fork(bool on) { t_kv_replay_call_fork = on; }
bool llama_kv_replay_call_fork() { return t_kv_replay_call_fork; }

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is a KV cache update
    if (ubatches.empty()) {
        kv->update(lctx, do_shift, sc_info);

        return true;
    }

    // fork (layer-major prompt): a ubatch applied before (replay_fork) gets its first view back, its cells hold it already
    const auto view = lm_view_apply(views_fork, i_cur, [&] {
        kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
        return std::make_pair(kv->get_n_kv(sinfos[i_cur]), kv->get_n_kv_rows(ubatches[i_cur]));
    });
    n_kv      = view.first;
    n_kv_rows = view.second;
    // the first apply stores the layout; a replay puts it back (the mask is built from the cells). Only a layer-major call of several ubatches replays: any other
    // call keeps no copy (the copy of every cell, both sets included, was 30M+ allocations a 1k-token answer on Inkling, one a decoded token; one a ubatch of a prompt)
    if (kv->swa_fork() && ubatches.size() > 1 && llama_kv_replay_call_fork()) {
        if (const auto * c = cells_fork.at(i_cur)) { kv->cells_set_fork(*c); } else { cells_fork.put(i_cur, kv->cells_get_fork()); }
    }

    return true;
}

bool llama_kv_cache_context::replay_fork(uint32_t i) {
    if (status != LLAMA_MEMORY_STATUS_SUCCESS || views_fork.at(i) == nullptr || (kv->swa_fork() && ubatches.size() > 1 && cells_fork.at(i) == nullptr)) {   // no layout stored: the call was not marked (llama_kv_replay_call_set_fork)
        return false;
    }
    i_cur = i;
    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}

uint32_t llama_kv_cache_context::get_n_kv() const {
    // fork: a one-token pass reads further cells while the cache backs them, so its graph lasts for more tokens (llama-kvpad-fork.h). Worked out at every
    // use, not kept from apply(): the pass's lend may move the zone before its graph is built, and the graph must read what the zone backs then.
    // (a decode-sized call: one token, or the few of a draft window's verify call, llama_kv_decode_sized_fork). The call's tokens decide, as they do for the
    // rows the zone backs: a prompt whose last pass is short had those rows only when an earlier request had left them
    if (i_cur >= ubatches.size()) { return n_kv; }
    const bool whole = llama_kv_whole_pads_fork();
    uint32_t   n_call = 0;
    for (const auto & u : ubatches) { n_call += u.n_tokens; }
    if (!llama_kv_decode_sized_fork(whole ? n_call : ubatches[i_cur].n_tokens)) { return n_kv; }
    // a ring that stays near its window reads no further (the cache whose rows these are decides: a draft reads its target's ring)
    return llama_kv_n_kv_decode_fork(n_kv, kv->get_size(), llama_kv_decode_pad_get_fork(), llama_moe_cache_kv_backed_of_fork((const void *) kv->rows_owner_fork()),
                                     kv->rows_owner_fork()->ring_low_fork(), whole);
}

uint32_t llama_kv_cache_context::get_n_kv_rows() const {
    return n_kv_rows;
}

ggml_type llama_kv_cache_context::type_k() const {
    return kv->type_k();
}

ggml_type llama_kv_cache_context::type_v() const {
    return kv->type_v();
}

uint32_t llama_kv_cache_context::get_n_parts(int32_t il) const {
    return kv->get_n_parts(il);
}

ggml_backend_dev_t llama_kv_cache_context::get_part_dev(int32_t il, uint32_t part) const {
    return kv->get_part_dev(il, part);
}

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il, uint32_t part) const {
    return kv->get_k(ctx, il, get_n_kv(), sinfos[i_cur], part);
}

ggml_tensor * llama_kv_cache_context::get_k_scale(int32_t il) const {
    return kv->get_k_scale(il);
}

ggml_tensor * llama_kv_cache_context::get_v_scale(int32_t il) const {
    return kv->get_v_scale(il);
}

ggml_tensor * llama_kv_cache_context::get_k_storage(int32_t il) const {
    return kv->get_k_storage(il);
}

ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il, uint32_t part) const {
    return kv->get_v(ctx, il, get_n_kv(), sinfos[i_cur], part);
}

ggml_tensor * llama_kv_cache_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, uint32_t part) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur], part);
}

ggml_tensor * llama_kv_cache_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, uint32_t part) const {
    return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur], part);
}

ggml_tensor * llama_kv_cache_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_k_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_v_idxs(ctx, ubatch);
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_k_rot() const {
    return kv->get_k_rot();
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_v_rot() const {
    return kv->get_v_rot();
}

void llama_kv_cache_context::set_input_k_shift(ggml_tensor * dst) const {
    kv->set_input_k_shift(dst);
}

void llama_kv_cache_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    // fork: a dense mask with fewer columns than K's cells starts at cell k0 = the difference (kq_mask_k0), a reused graph's mask too; never with kv_rows
    const ggml_tensor * dst = attn_mask.raw;
    const uint32_t n_kv = get_n_kv();   // the cells the graph reads (a one-token pass: past the stored count)
    const uint32_t k0 = !attn_mask.rows && dst && dst->ne[0] < (int64_t) n_kv ? (uint32_t) (n_kv - dst->ne[0]) : 0;
    kv->set_input_attn_mask(attn_mask, ubatch, causal_attn, k0);
}

uint32_t llama_kv_cache_context::get_kq_mask_k0() const {
    return sinfos.empty() ? 0 : kv->kq_mask_k0(sinfos[i_cur], get_n_kv());
}

bool llama_kv_cache_context::get_ubatch_run_fork(const llama_ubatch & ubatch, llama_kv_run_fork & run) const {
    run = llama_kv_run_fork();
    return !sinfos.empty() && kv->ubatch_run_fork(sinfos[i_cur], ubatch, run);
}

void llama_kv_cache_context::set_input_attn_mask_f32(float * data, int64_t n_kv, int64_t n_stream, const llama_ubatch * ubatch,
        uint32_t n_swa, llama_swa_type swa_type) const {
    kv->set_input_attn_mask_f32(data, n_kv, n_stream, ubatch, n_swa, swa_type);
}

void llama_kv_cache_context::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_pos_bucket(dst, ubatch);
}

void llama_kv_cache_context::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, uint32_t kpool) const {
    kv->set_input_kpool(pool_idxs, pool_pos, pool_mask, tail_idxs, ubatch, sinfos[i_cur], kpool, n_kv);
}

void llama_kv_cache_context::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    kv->set_input_relative_pos(dst, ubatch, extent);
}

void llama_kv_cache_context::set_input_kv_pos(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_kv_pos(dst, ubatch);
}

void llama_kv_cache_context::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    kv->get_prev_tokens(ubatch, n, res);
}

void llama_moe_cache_kv_tail_remove_fork(void * owner);
llama_kv_cache::tail_guard::~tail_guard() { llama_moe_cache_kv_tail_remove_fork(o); llama_kv_cache_tail_rows_fork(o, nullptr, 1, 0); }

size_t llama_moe_cache_kv_tail_cap_fork(void * owner);
// the context calibrates the host buffer of a pass with three small reserves at different cell counts (llama_context, host_calibrate): while one runs, the reserve graph sees this many cells
static std::atomic<uint32_t> g_kv_reserve_override { 0 };
void llama_kv_reserve_override_fork(uint32_t n) { g_kv_reserve_override.store(n); }
uint32_t llama_kv_reserve_override_get_fork() { return g_kv_reserve_override.load(); }   // the k-pool sizes follow it (llama-memory-hybrid-idx.cpp)

bool llama_moe_cache_kv_pool_bound_fork(const void * owner);
uint32_t llama_kv_cache::get_size_reserve() const {
    if (const uint32_t o = g_kv_reserve_override.load()) { return std::min<uint32_t>(get_size(), o); }
    // whether THIS cache's context expects the pool (captured when the record was added), not the last context created: a DSpark draft created after the target
    // turned the global flag off and the target's reserves took its full 1M-cell context (micro-batch 16384 -> 640)
    return kv_tail_on && kv_tail_step > 0 && llama_moe_cache_kv_pool_bound_fork(this) ? std::min<uint32_t>(get_size(), kv_tail_step) : get_size();
}
uint32_t llama_kv_cache::kv_tail_cap(uint32_t n) const {
    if (!kv_tail_on) { return n; }
    const size_t c = llama_moe_cache_kv_tail_cap_fork((void *) this);
    return (uint32_t) std::min<size_t>(n, c);
}
