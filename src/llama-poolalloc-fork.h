// The pure part of the expert pool buffer, as templates over the pool types (anything with the fields named below) so that tests/test-pool-fork.cpp can drive them with
// random pools, many threads and a shadow memory, with no GPU and no model. llama-moecache-fork.cpp includes this and calls these (it keeps no second copy of any rule).
//   block sizing        poolx_block_class     : bytes of one expert block, slice offsets, the read-past guard
//   lend granularity    poolx_lend_round      : where a lend of n bytes really ends (whole blocks of every class it overlaps)
//                       poolx_lend_blocks     : blocks of one class a lend takes (never more than the class has)
//   owner ledger        poolx_lend / poolx_release / poolx_zone_take / poolx_zone_give / poolx_claim_free: the block owner table + free stack
//                       owner: >= 0 layer, -1 free, -2 lent to a graph, -3 under the KV zone, -4 another class's bytes (outside [home_lo, home_hi)),
//                       POOLX_ROOM (-5) CUDA's room (the tail area's blocks handed to CUDA's own memory, poolx_room_*), POOLX_DENSE (-6) the dense set's region
//                       (--moe lm-dense-stream, poolx_dense_take/give), <= POOLX_SHADOW0 (-7) a stream shadow's
//   region map          poolx_regions / poolx_gate_kind : where each region lies now, and the gate every expert write passes
//   range use counts    poolx_ranges          : who touches which bytes (DMA, graph, zone move), movers wait for users, entrants wait for movers
// Bugs these rules came from: fork/docs/bug-log.md (the tests name the entry they guard).
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

// The place a card keeps in front of its layers for `copies` bytes of another card's weights (the two-card split of a prompt): all of them when they fit beside `front` and the
// card's own layers, else nothing: they are laid whole or not at all, and a card must not send its own layers to RAM for copies that then find no room (27B on two 8 GB
// cards kept 13.6 GB for them, all 357 weights of the second card's layers waited in RAM and the card was idle)
static inline size_t poolx_copies_place(size_t pool, size_t front, size_t layers, size_t copies) {
    return front + layers + copies <= pool ? copies : 0;
}

static inline size_t poolx_up(size_t x, size_t a) { return (x + a - 1) / a * a; }
// Owner tags below -4 (bug: the room took -5, the first stream shadow's tag too, and the shadows' reset swept unmapped room blocks back to free):
static constexpr int32_t POOLX_ROOM    = -5;   // CUDA's room: a tail-area block whose memory CUDA holds (unmapped), never a cache, ring, lend or KV block
static constexpr int32_t POOLX_DENSE   = -6;   // --moe lm-dense-stream: bytes of the card's dense weights (llama-lmdense-fork.h), or a layer of a model without experts (dense_layers_fit); never a cache, ring, lend or KV block
static constexpr int32_t POOLX_SHADOW0 = -7;   // the first stream shadow's tag; shadow k owns its blocks as POOLX_SHADOW0 - k
// The entry index space (li) of a cache: [0, L) the expert layers, [L, L + T) the weight tensors of a model without experts, [L + T, ...) the stream shadows.
// A layer's or a tensor's owner code is its li, shadow k's is POOLX_SHADOW0 - k whatever L and T are; back: -1 for an owner that is no entry's (free and the tags)
static inline int32_t poolx_entry_owner(size_t n_layers, size_t n_tensors, size_t li) { return li < n_layers + n_tensors ? (int32_t) li : POOLX_SHADOW0 - (int32_t) (li - n_layers - n_tensors); }
static inline int64_t poolx_entry_li(size_t n_layers, size_t n_tensors, int32_t owner) { return owner >= 0 ? (int64_t) owner : owner <= POOLX_SHADOW0 ? (int64_t) (n_layers + n_tensors) + (POOLX_SHADOW0 - owner) : -1; }
static inline int poolx_entry_kind(size_t n_layers, size_t n_tensors, size_t li) { return li < n_layers ? 0 : li < n_layers + n_tensors ? 1 : 2; }   // 0 layer, 1 tensor, 2 shadow
// The size classes of a dense model's weight tensors on one card. One class per tensor size rounded up to `align`;
// a block holds one tensor. The blocks come from a walk over the tensors in the order given, the most wanted first: each takes a block of its class until `room`
// bytes are taken, and the first tensor that does not fit ends the walk (a later one that did fit would split a layer between the card and the CPU once more).
// in: bytes[i]. out: cls_of[i] the tensor's class; n_res: the first n_res tensors have a block; cls: the classes in the order the walk meets them, with the block
// bytes B, the blocks n (the tensors of that size with a block) and the members (all tensors of that size). Returns the bytes the blocks take (<= room).
struct poolx_tclass { size_t B = 0; int32_t n = 0, members = 0; };
static inline size_t poolx_tensor_classes(const std::vector<size_t> & bytes, size_t align, size_t room, std::vector<poolx_tclass> & cls, std::vector<int32_t> & cls_of, size_t & n_res) {
    cls.clear();
    cls_of.assign(bytes.size(), -1);
    n_res = 0;
    size_t used = 0;
    bool open = true;
    const size_t a = align > 0 ? align : 1;
    for (size_t i = 0; i < bytes.size(); ++i) {
        const size_t B = (std::max<size_t>(bytes[i], 1) + a - 1) / a * a;
        int32_t c = -1;
        for (size_t k = 0; k < cls.size() && c < 0; ++k) { if (cls[k].B == B) { c = (int32_t) k; } }
        if (c < 0) { c = (int32_t) cls.size(); cls.push_back({ B, 0, 0 }); }
        cls_of[i] = c;
        cls[(size_t) c].members++;
        if (open && used + B <= room) { cls[(size_t) c].n++; used += B; n_res++; } else { open = false; }
    }
    return used;
}

// Which dense weights of an expert model come to the card for an answer. K = the layers whose dense weights fit there: their bytes are the room. The weights that
// have no place in RAM come first, whatever their layer: off the card each is read from its file for every token (MiMo V2.6 on 6 GB / 16 GB RAM: 11
// weights, 0.56 GB, 211 of 857 ms a token), on it once an answer. The rest of the room goes to whole layers from the first on. Returns the candidates' indices in that order
struct poolx_dense_cand { int il; size_t bytes; bool file; };
static inline std::vector<size_t> poolx_dense_pick(const std::vector<poolx_dense_cand> & c, int K) {
    std::vector<size_t> out;
    size_t room = 0;
    for (const auto & x : c) { room += x.il < K ? x.bytes : 0; }
    for (size_t i = 0; i < c.size(); ++i) { if (c[i].file && c[i].bytes <= room) { out.push_back(i); room -= c[i].bytes; } }
    for (int il = 0; il < K; ++il) {
        size_t b = 0;
        for (const auto & x : c) { b += x.il == il && !x.file ? x.bytes : 0; }
        if (b > room) { break; }
        room -= b;
        for (size_t i = 0; i < c.size(); ++i) { if (c[i].il == il && !c[i].file) { out.push_back(i); } }
    }
    return out;
}

// The bytes of one KV record that the layer fit kept free beside the card's layers (common_fit_apply: a context of 4096 tokens in passes of 512). A growing record
// (as many rows as the model's context, `cells`) counts at 4096 rows. A sliding-window ring (fewer rows: its window and one pass) counts with the fit's pass in
// place of the pool's largest one, `pass` (Gemma 4 31B on a simulated 8 GiB card: its rings counted at a 4096-token pass, 1200 MiB where the fit kept
// 360, left 4 of 249 weight tensors without a block for good). A figure under the fit's own costs nothing: the KV zone takes the blocks it needs by itself
static inline size_t poolx_kv_fit_bytes(size_t bytes, size_t row, size_t cells, size_t pass) {
    if (row == 0) { return 0; }
    const size_t rows = bytes / row, over = pass > 512 ? pass - 512 : 0;
    if (rows >= cells) { return row * std::min<size_t>(4096, cells); }
    return row * (rows > over ? rows - over : rows);
}

// ---- block sizing ----------------------------------------------------------------------------------------------------------------------------
// One slice of an expert: one of its layer's expert tensors, whatever its role (the cache stores bytes):
// its bytes (nb2), the type's block bytes (ts) and values per block (blck), values per row (ne0). An expert has 1..POOLX_MAXS slices
// (Ergo: up and down; most models: up, gate and down).
static constexpr int POOLX_MAXS = 4;
struct poolx_slice { size_t nb2, ts, blck, ne0; };
struct poolx_block { int n = 0; size_t B = 0, off[POOLX_MAXS] = {}, len[POOLX_MAXS] = {}, past[POOLX_MAXS] = {};
                     size_t end() const { return n > 0 ? off[n - 1] + len[n - 1] + past[n - 1] : 0; } };   // the last slice's end and its read past
// A block holds the three slices one after the other, each at a multiple of 128 (the CUDA buffer alignment); a quantized matmul reads whole 512-wide tiles of a row, so for rows
// that are not a multiple of 512 values it reads past the slice end: the block keeps that read behind each slice, before the next one starts. B is a multiple of the least common
// multiple of the type sizes (the kernels take the expert stride as nb[2] / type size).
static inline poolx_block poolx_block_class(const poolx_slice * s, int n = 3) {
    poolx_block c;
    c.n = n < 1 ? 1 : n > POOLX_MAXS ? POOLX_MAXS : n;
    size_t off = 0, q = 128;
    for (int k = 0; k < c.n; ++k) {
        c.off[k] = off;
        c.len[k] = s[k].nb2;
        q = q / std::gcd(q, s[k].ts) * s[k].ts;
        if (s[k].ne0 % 512 != 0) {
            c.past[k] = (512 - s[k].ne0 % 512) / s[k].blck * s[k].ts;   // ggml_row_size(type, 512 - ne0 % 512)
        }
        // the read past each slice stays behind that slice: writers put the bytes there (expert_past), so the next slice starts after them. Behind the down
        // slice only earlier: Inkling 2's up and gate rows (2304 values) read 144 bytes past, and an up past write landed on gate's first quant block
        off += poolx_up(s[k].nb2 + c.past[k], 128);
    }
    c.B = poolx_up(off, q);
    return c;
}

// ---- lend granularity -------------------------------------------------------------------------------------------------------------------------
// where a lend of `bytes` from the start of the buffer really ends: at the end of the block it ends in, in the class that block belongs to (the classes lie back to
// back, each with its own block size; the ones before it are covered whole); a lend that ends on a block edge or past the blocks ends where it ends. Every edge of
// the pool layout (the lend's end, the KV zone's start) uses this rule. Rounding by the LARGEST block size is wrong when a smaller-block class sits at the start
// (MiMo: class 0 has 9.2 MB blocks, the largest class 12.6 MB sits at the end: a 10.8 MB lend ended at 18.3 MB, not 12.6 MB)
// A run of n experts e..e+n-1 of a tensor with ne2 experts, copied into consecutive blocks: the bytes past each slice are the next expert's first bytes, so the rows whose
// next expert exists go up as one strided copy (source pitch the slice, destination pitch the block); the tensor's last expert, when in the run, reads zeros past it.
static inline size_t poolx_past_rows(int64_t e, size_t n, int64_t ne2) { return n == 0 ? 0 : e + (int64_t) n < ne2 ? n : n - 1; }

// staging=0 ring: the first block i, searched from the cursor `from` on and wrapping to the class start, that begins n usable blocks in a row (ok[i..i+n-1]); a run
// never wraps the class end (one copy per tensor needs one run of addresses). -1: no run that long, the caller picks blocks one by one.
static inline int32_t poolx_first_window(const std::vector<uint8_t> & ok, int32_t from, int32_t n) {
    const int32_t N = (int32_t) ok.size();
    if (n <= 0 || n > N) { return -1; }
    std::vector<int32_t> run(N + 1, 0);
    for (int32_t i = N - 1; i >= 0; --i) { run[i] = ok[i] ? run[i + 1] + 1 : 0; }
    for (int32_t k = 0; k < N; ++k) { const int32_t i = (from + k) % N; if (run[i] >= n) { return i; } }
    return -1;
}

// The pool before its caches run (made before the load): the block a request of n blocks starts at (owner -1: free). What stays (a card's weights, its KV) goes to the
// end, what comes and goes (graphs, merges, probes) to the start, the sides the KV zone and the lend have once the caches run: what is free is one run between them.
// -1: no free run that long
static inline int32_t poolx_run_at(const std::vector<int32_t> & owner, int32_t n, bool stays) {
    std::vector<uint8_t> ok(owner.size());
    for (size_t b = 0; b < ok.size(); ++b) { ok[stays ? ok.size() - 1 - b : b] = owner[b] == -1; }
    const int32_t i = poolx_first_window(ok, 0, n);
    return i < 0 || !stays ? i : (int32_t) ok.size() - n - i;
}
static inline int32_t poolx_run_longest(const std::vector<int32_t> & owner) {
    int32_t best = 0, run = 0;
    for (const int32_t o : owner) { run = o == -1 ? run + 1 : 0; best = std::max(best, run); }
    return best;
}
// Room for a request of n blocks when no free run is that long: the window of neighbouring blocks that costs least to bring back later. who[b]: -1 free, -2 stays
// (in use, or not ours to move), else the set of blocks b belongs to; a set leaves whole, cost[set] is counted once however much of it the window covers. Equal costs: the
// window nearest the side it is for, as poolx_run_at. -1: every window holds a block that stays
static inline int32_t poolx_cheapest_window(const std::vector<int32_t> & who, const std::vector<double> & cost, int32_t n, bool stays) {
    const int32_t N = (int32_t) who.size();
    if (n <= 0 || n > N) { return -1; }
    std::vector<int32_t> in(cost.size(), 0);   // blocks of each set inside the window
    int32_t fixed = 0, sets = 0, best = -1;
    double sum = 0.0, least = 0.0;
    for (int32_t k = 0; k < N; ++k) {   // from the side it is for
        auto at = [&](int32_t i) { return who[(size_t) (stays ? N - 1 - i : i)]; };
        const int32_t x = at(k);
        if (x == -2) { fixed++; } else if (x >= 0 && in[(size_t) x]++ == 0) { sum += cost[(size_t) x]; sets++; }
        if (k >= n) {
            const int32_t o = at(k - n);
            if (o == -2) { fixed--; } else if (o >= 0 && --in[(size_t) o] == 0) { sum -= cost[(size_t) o]; sets--; }
        }
        if (sets == 0) { sum = 0.0; }   // no rounding left of the sets that went out
        if (k >= n - 1 && fixed == 0 && (best < 0 || sum < least)) { best = stays ? N - 1 - k : k - n + 1; least = sum; }
    }
    return best;
}
// the longest run when the blocks for which `goes` is true were free too
template <class F> static int32_t poolx_run_longest_if(const std::vector<int32_t> & owner, F goes) {
    int32_t best = 0, run = 0;
    for (size_t b = 0; b < owner.size(); ++b) { run = owner[b] == -1 || goes(b) ? run + 1 : 0; best = std::max(best, run); }
    return best;
}

// staging=0 ring: where a stream entry's n experts go, given each block's rank (-1 unusable: in flight, pinned, lent; else cs_plan's tier rank, 6 = a layer still to
// come). The best ranks first (free, empty, own computed, other class), then cached experts already computed, then a layer to come: at a pass's start every block
// holds one, and the window must still form there (Qwen3.8 12k: gated on "the tiered pick would take them too", 0 of 123 entries found a run, the
// scattered picks kept the class scattered). -1: no run that long, the caller picks blocks one by one.
// cold (--moe ring-cold=1): a run takes only blocks that displace no cached expert (free, empty, the stream's own computed writes); the rest go one by one, coldest first
static inline int32_t poolx_ring_window(const std::vector<int8_t> & rank, int32_t from, int32_t n, bool cold = false) {
    static const int lims[] = { 3, 5, 6 }, lims_cold[] = { 2 };
    const int * L = cold ? lims_cold : lims;
    const size_t nl = cold ? 1 : 3;
    for (size_t li = 0; li < nl; ++li) {
        const int lim = L[li];
        std::vector<uint8_t> ok(rank.size());
        for (size_t j = 0; j < rank.size(); ++j) { ok[j] = rank[j] >= 0 && rank[j] <= lim; }
        const int32_t j0 = poolx_first_window(ok, from, n);
        if (j0 >= 0) { return j0; }
    }
    return -1;
}

// The order of one layer's copies (fields e, b, at): by the computed entries each needs, `at`. Up to `waited` the stream has waited already, so those need nothing; one
// without its own figure (SIZE_MAX) and none above it take the job's, `most`. Equal ones keep their order: runs of experts into runs of blocks stay one copy.
template <class C> static inline void poolx_ring_copy_order(std::vector<C> & cps, size_t waited, size_t most) {
    for (auto & c : cps) { c.at = std::min(c.at, most); if (c.at <= waited) { c.at = 0; } }
    std::stable_sort(cps.begin(), cps.end(), [](const C & x, const C & y) { return x.at < y.at; });
}
// staging=0 ring on a card's upload worker: how many of its oldest queued jobs must land before one more is queued, with depth jobs allowed in flight (0: no bound).
// Depth 2 is double buffering: one job on the link, the next queued behind it, so the link never idles; a deeper queue only fills the driver's, whose blocked
// submissions then hold everyone's calls (Qwen3.8 12k: 14 GB queued on one ring, the scheduler thread's launches sat 343 ms behind it).
static inline size_t poolx_ring_retire(size_t in_flight, size_t depth) { return depth > 0 && in_flight >= depth ? in_flight - depth + 1 : 0; }

// staging=0 ring: what a block a stream entry may take holds (cs_plan's tiers): 0 free, 1 a layer's empty block, 2 an expert streamed this pass whose layer is computed,
// 3 an expert cached before the pass whose layer is computed, 4 a cached expert of a layer still to come in this pass, 5 another class's bytes over nothing of a layer
// to come, 6 another class's bytes over an expert of a layer to come, 7 a prediction giving way (the k arm's late fix), 8 an expert of the card's last queued entry
// (it may still compute: its copy waits for that compute). Costly (4, 6): that expert goes up
// again when its layer comes (Qwen3.8 IQ4_XS 12k staging=0: 2825 of pass 1's 23013 blocks were layers ahead and 4510 were claims ranked before computed
// experts; 55.9 GB uploaded against staged's 47.9). Rank: the order taken, cheap before costly, the layer still computing after every other cheap block; a costly
// block only for an entry needed now (poolx_ring_cheap).
// 9 a decode-hot cached expert of a computed layer, 10 another class's bytes over one (--moe ring-keep-hot=1, default off): the stream takes them after every
// other cheap block and only for the entry needed now, so a prompt leaves decode its hot experts (Qwen3.8 IQ4_XS 12k: staging=0 refilled 24-26 GB
// after the prompt against staged's 14-15 GB, decode 45.8 against 49.95 t/s)
// 12 (layer-major, the FFN half of a layer held on its card, --moe lm-hold-fit): an expert of the held layer itself whose entry computed in this pass (tiers 2, 3
// and 8 of its own blocks): its next super-chunks read it again, so it goes last of all and only to the entry needed now (costly). Of a layer of several
// entries it kept entry 0 only (the layer itself): entries 1.. are stream shadows that poolx_shadow_drop frees at every graph whatever their tier (k31hold,
// lmk31b: 0.25 + 0.75 x k uploads a held layer of 4 entries). A held layer now streams as one entry (cs_chunks), which takes none of its own blocks
static inline bool poolx_ring_costly(int tier) { return tier == 4 || tier == 6 || tier == 9 || tier == 10 || tier == 12; }
// 11 (layer-major prompt, fork/docs/layer-major-prompt.md): a cached expert of a group the call has finished (outside this graph, never read again in the call):
// taken right after free and empty blocks, before the current group's own computed blocks, which its next pass reads again ("evict processed only")
enum { POOLX_TIER_LM_DONE = 11, POOLX_TIER_LM_HELD = 12 };
// a pass's stream shadows give their blocks back (cs_shadow_drop, at every graph's lend): a shadow's block (owner <= POOLX_SHADOW0) is free again in the class's
// home (-1, on the free list) and another class's bytes outside it (-4, as cls_home leaves them); every other owner stays: an expert of a layer, and a streamed
// layer's entry 0, which is the layer itself. ps: { owner, free, home_lo, home_hi }. Returns the blocks given back
// keep(k): shadow k keeps its blocks (layer-major with an expert split: the walked layer's part on the other card, read again by the group's next chunk)
template <class PS> static int32_t poolx_shadow_drop(PS & ps) { return poolx_shadow_drop(ps, [](int32_t) { return false; }); }
template <class PS, class K> static int32_t poolx_shadow_drop(PS & ps, K && keep) {
    int32_t n = 0;
    for (int32_t b = 0; b < (int32_t) ps.owner.size(); ++b) {
        if (ps.owner[b] > POOLX_SHADOW0) { continue; }   // CUDA's room (POOLX_ROOM) and everything else stays
        if (keep(POOLX_SHADOW0 - ps.owner[b])) { continue; }
        const bool home = b >= ps.home_lo && b < ps.home_hi;
        ps.owner[b] = home ? -1 : -4;
        if (home) { ps.free.push_back(b); }
        n++;
    }
    return n;
}
static inline int  poolx_ring_rank(int tier) { static const int r[12] = { 0, 1, 3, 5, 9, 4, 10, 11, 6, 7, 8, 2 }; return tier >= 0 && tier < 12 ? r[tier] : 12; }
// The refill after a prompt in two parts: part 1 = the experts the next tokens most likely use, the ones the cache misses among a layer's
// top k by decode score (k: the model's experts per token), at normal priority, so the step after waits for them; part 2 = every other missed expert with a
// score, in the background behind decode's own misses. All at normal priority made a 121-token answer wait 0.9 s for 24 GB (Qwen3.8 IQ4_XS 11k: 34.0
// against 45.8 t/s). score: the layer's experts' decode scores; cached: held, queued or adopting already. part[e]: 0 none, 1 first, 2 rest.
template <class S, class C> static std::vector<int8_t> poolx_refill_parts(const S & score, const C & cached, int32_t k) {
    const size_t n = score.size();
    std::vector<int32_t> ord(n);
    for (size_t i = 0; i < n; ++i) { ord[i] = (int32_t) i; }
    std::stable_sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) { return score[(size_t) a] > score[(size_t) b]; });
    std::vector<int8_t> part(n, 0);
    for (size_t r = 0; r < n; ++r) {
        const size_t e = (size_t) ord[r];
        if (cached[e] || !(score[e] > 0)) { continue; }
        part[e] = (int64_t) r < (int64_t) k ? 1 : 2;
    }
    return part;
}
// decode-hot: decode visits at or above the layer's mean over all its experts
template <class V> static double poolx_hot_cut(const V & cnt) { double s = 0; for (const auto v : cnt) { s += (double) v; } return cnt.empty() ? 0.0 : s / (double) cnt.size(); }
static inline bool poolx_is_hot(double visits, double cut) { return visits > 0 && visits >= cut; }
// what taking a block of a tier does to what lies there: nothing (free, empty), its cached expert leaves the table (cs_evict: 2, 3, 4, 8), the other classes'
// experts over its bytes leave (cls_claim: 5, 6), a prediction gives way (7). Never by comparing tiers: tier 8 once went down the claim branch and its expert stayed
// in the table over the new expert's bytes (vf-qni3 on ring_cover_all, 1830 slices bad)
enum poolx_take_kind { POOLX_TAKE_NONE, POOLX_TAKE_EVICT, POOLX_TAKE_CLAIM, POOLX_TAKE_YIELD };
static inline poolx_take_kind poolx_ring_take(int tier) {
    switch (tier) {
        case 0: case 1:         return POOLX_TAKE_NONE;
        case 5: case 6: case 10: return POOLX_TAKE_CLAIM;
        case 7:                 return POOLX_TAKE_YIELD;
        default:                return POOLX_TAKE_EVICT;
    }
}
// an entry planned beyond the one needed now (must) and the card's next (lead) takes cheap blocks only: it waits for computed layers' blocks or its own turn
// (SIZE_MAX: none needed now, as at a pass edge)
static inline bool poolx_ring_cheap(size_t must, size_t nx, size_t lead) { return must == SIZE_MAX || (nx > must && nx != lead); }
// The k arm's entries a card may plan ahead of the one it computes now. Its lists upload only predicted experts, and each planned entry keeps up to its range of
// the class's blocks until its kernels ran; the entry being computed and its late fix (what its real ids use beyond the list) need up to two ranges more.
// Kimi K3.1, the first build with its prompt rankings: the plans ahead held 716 of a class's 831 blocks (340 in flight, 376 uploaded and not
// computed, 115 lent), layer 11's late fix found no block and the server aborted. held: the blocks lent to graphs and under KV rows.
static inline int poolx_k_ahead_max(int32_t class_blocks, int32_t held, int32_t entry_max) {
    if (entry_max <= 0) { return 1; }
    return std::max<int32_t>(1, (class_blocks - held - 2 * entry_max) / entry_max);
}
// The k arm's late fix: does an upload in flight over a block give way to the entry at pass position p? Only a prediction of an entry after it (position q: its
// kernels are not queued), never the stream's own slot; the upload may be another class's (the grids share bytes: a claim over it).
static inline bool poolx_late_yields(bool is_stream, int32_t q, size_t p) { return !is_stream && q >= 0 && (size_t) q > p; }
// the tier of a cached expert's block for the entry at pass position p, -1 when the entry may not take it. q: the position of the layer (or shadow) holding it;
// done: the card's entries queued; up_now: streamed in this pass; mix_home: a mix home's (its shadow left those out); cheap: poolx_ring_cheap
// spare: the entry's own layer holds it, but for another chunk of the layer: this entry's kernels do not read it (GLM 5.3 on 8 GB: a layer in 2 chunks
// of 144 experts, 155 blocks for them, the layer's cached experts of the other chunk kept theirs, the server aborted). Taken last, like a layer's still to come
static inline int poolx_ring_tier(size_t q, size_t done, size_t p, bool up_now, bool mix_home, bool cheap, bool spare = false) {
    if (q < done) { return q + 1 == done ? 8 : up_now ? 2 : 3; }
    if ((q > p || spare) && !mix_home) { return cheap ? -1 : 4; }
    return -1;   // uploaded for in this pass and not queued yet, or the entry's own
}
// The prompt mix: does a home that is still to come keep its cached experts from an entry that needs blocks? Its shadow, on another card, uploads what the home does
// not hold when the shadow is planned: before that an expert may go (the shadow then uploads it too), after it neither card would compute the expert.
// shadow: the shadow's pass position (-1 none), next: the first position its card has not planned. Kept always, a pass aborted: GLM 5.4, 256 blocks wanted of 817
static inline bool poolx_home_keeps(int32_t shadow, size_t next) { return shadow < 0 || (size_t) shadow < next; }
// The parts a cached expert's victim rank is built from, shared by the decode cache's prompt misses (prompt_victim_rank) and the staging=0 ring (cs_plan), each
// weighing them by its own load. A prompt's passes walk the layers in order: a layer's experts are used again at its turn, later in this pass or in the next one.
// layer steps until layer (or pass position) o is used again, the pass being at jli of n
static inline size_t poolx_next_use(size_t o, size_t jli, size_t n) { return o > jli ? o - jli : n - jli + o; }
// by next use: the furthest first, one layer's coldest first (s: the decode cache's score, bounded under 9e5); the next `soon` layers last of all
static inline double poolx_rank_next_use(size_t o, size_t jli, size_t n, double s, size_t soon) {
    const size_t d = poolx_next_use(o, jli, n);
    return (d <= soon ? 2e12 : 1e12) - (double) d * 1e6 + s;
}
// The decode cache's prompt victim rank (prompt_victim_rank), lowest taken first; jli: the layer the pass is at. off (default): the layers done coldest first
// wherever they lie, then the layers to come, the furthest first and the coldest within. on (--moe prompt-victim=1), all (the pass visits nearly every expert): by
// next use, the next two layers last; on, a smaller pass: the coldest wherever (equal: the later layer), the next two layers last.
static inline double poolx_victim_rank(bool on, bool all, size_t o, size_t jli, size_t n_layers, double s) {
    if (!on) { return o > jli ? 1e12 - (double) o * 1e6 + s : s; }
    if (all) { return poolx_rank_next_use(o, jli, n_layers, s, 2); }
    if (o > jli && o <= jli + 2) { return 1e12 - (double) o * 1e6 + s; }
    return s + 1e-3 * (1.0 - (double) o / (double) n_layers);
}
// The staging=0 ring's rank (prefill: every expert of every layer streams each pass, so when a block's expert is used again decides, not how hot it is):
// by next use over pass positions (n: the
// pass's entries), the next two entries last; a block streamed in this pass ranks by its layer alone (s ignored: one layer's blocks go in the cursor's order, so an
// entry's copies stay in runs), a cached one coldest first within its layer.
static inline double poolx_ring_victim(size_t o, size_t jli, size_t n, double s, bool streamed) { return poolx_rank_next_use(o, jli, n, streamed ? 0.0 : s, 2); }
// the order taken: by tier rank, then the lower rank (poolx_ring_victim; a claim over a pending expert by its nearest pending layer, the furthest first); equal
// ranks keep the cursor's order (stable sort). cold (--moe ring-cold=1): a cached expert of a computed layer
// (tier 3) and a claim over computed or empty bytes of another class (tier 5) share one rank and go by the decode score of what they displace, the coldest
// first (rank_x: victim_score of the expert, of a claim the hottest expert under its bytes), not by next use or by the cursor
static inline int poolx_ring_rank_of(int tier, bool cold) { return cold && tier == 3 ? poolx_ring_rank(5) : poolx_ring_rank(tier); }
// ring-cold: the decode value taking a block loses, the score s of the expert the cache held there before this pass; free and empty blocks and the stream's own
// writes of this pass (tier 2, and tier 8 when streamed this pass) lose nothing
static inline double poolx_ring_lost(int tier, bool up_now, double s) { return tier <= 2 || (tier == 8 && up_now) ? 0.0 : s; }
// --moe ring-cold=2: an entry planned beyond the one needed now and the card's next (poolx_ring_cheap) takes only blocks that lose nothing; those two take the
// coldest. Qwen3.8 IQ3_S one card, 4k prompt: the entries planned ahead took computed layers' cached experts as cheap blocks (7770 claims, 1442
// cached experts a pass) and the prompt left 3732 experts (7.1 GB, 248 of the layers' top 10) to refill in decode
static inline bool poolx_ring_cold_ok(int level, bool cheap, double lost) { return !(level >= 2 && cheap && lost > 0.0); }
// --moe cs-tail=1:
// the blocks behind the floor (one entry
// of the largest class, cs_ring_floor) are the stream's upload area, taken before every other block; and every expert of the pass's layers in a block the stream
// takes moves card to card first, into a block of its class outside the tail, the hottest into the coldest (free and empty first), while it scores higher than what
// lies there. The entry after a tail entry takes gaps or the coldest outside the tail (ring-cold).
// A tail block taken first: free, empty, an expert of a queued layer (it moves out first), another class's bytes over nothing of a layer to come; never the last
// queued entry's own (tier 8: its compute may still read it, the entry would wait for it) nor a layer's to come (4, 6)
static inline bool poolx_tail_first(int tier) { return tier <= 3 || tier == 5 || tier == 9; }
// The moves out of the blocks the stream takes (cs-tail), one class: the movers' scores hottest first into the destinations' scores (free and empty: -1) coldest
// first, while the mover scores higher. Returns (mover, destination) index pairs.
static inline std::vector<std::pair<size_t, size_t>> poolx_tail_moves(const std::vector<double> & mover, const std::vector<double> & dest) {
    std::vector<size_t> a(mover.size()), b(dest.size());
    std::iota(a.begin(), a.end(), (size_t) 0);
    std::iota(b.begin(), b.end(), (size_t) 0);
    std::stable_sort(a.begin(), a.end(), [&](size_t x, size_t y) { return mover[x] > mover[y]; });
    std::stable_sort(b.begin(), b.end(), [&](size_t x, size_t y) { return dest[x] < dest[y]; });
    std::vector<std::pair<size_t, size_t>> out;
    for (size_t i = 0; i < a.size() && i < b.size() && mover[a[i]] > dest[b[i]]; ++i) { out.push_back({ a[i], b[i] }); }
    return out;
}
static inline bool poolx_ring_before(int tier_x, double rank_x, int tier_y, double rank_y, bool cold = false) {
    const int rx = poolx_ring_rank_of(tier_x, cold), ry = poolx_ring_rank_of(tier_y, cold);
    if (rx != ry) { return rx < ry; }
    return rank_x < rank_y;
}
// --moe cs-tail: the upload area's blocks (poolx_tail_first) before every other block, the rest as poolx_ring_before
static inline bool poolx_ring_before_tail(bool tail_x, int tier_x, double rank_x, bool tail_y, int tier_y, double rank_y, bool cold) {
    if (tail_x != tail_y) { return tail_x; }
    return poolx_ring_before(tier_x, rank_x, tier_y, rank_y, cold);
}

template <class P> static size_t poolx_lend_round(const P & ap, size_t bytes) {
    for (const auto & sg : ap.segs) {
        const size_t end = sg.base + (size_t) sg.n * sg.B;
        if (sg.B > 0 && bytes > sg.base && bytes < end) { return sg.base + (bytes - sg.base + sg.B - 1) / sg.B * sg.B; }
    }
    return bytes;
}
// the blocks of one class a lend of need_b bytes covers (never more than the class's n blocks: past them lies the next class)
template <class S> static int32_t poolx_lend_blocks(const S & sg, size_t need_b) {
    const size_t cov = need_b > sg.base ? need_b - sg.base : 0;
    return sg.B == 0 ? 0 : (int32_t) std::min<size_t>((size_t) sg.n, (cov + sg.B - 1) / sg.B);
}

// ---- the speculative draft's compute area ----------------------------------------------------------------------------------------------------
// The draft lives in the pool, no VRAM beside it. A draft context's compute graphs (its own scheduler) get [0, draft_c) of its
// card's pool. The size is what a measure-only reserve of the draft's worst-case graphs needs, on whole blocks (a lend's own rounding), never smaller than before
// (a graph planned for the old size still fits). 0: the area would take more than half of what the pool lends (the target's graphs and the KV need the rest).
// Qwen3.8 + its MTP draft: the draft's buffer came after the pool and took 349 MiB on CUDA0 (1265 MiB on CUDA1 with two cards) beside it.
// fixed: the draft's weights at the area's start (llama_moe_cache_draft_fixed_fork). They were beside the pool before, so the half counts what is left without them.
static inline size_t poolx_draft_most(size_t lendable, size_t fixed) { return fixed < lendable ? fixed + (lendable - fixed) / 2 : 0; }   // the biggest area
// alone: a picture's or sound's encode (llama_media_lend_fork). It runs between the target's calls and gives the area back before the next one, so it may take all the pool lends
template <class P> static size_t poolx_draft_area(const P & ap, size_t need, size_t lendable, size_t fixed = 0, bool alone = false) {
    if (need == 0) { return ap.draft_c; }
    const size_t c = std::max(ap.draft_c, poolx_lend_round(ap, need));
    return c <= (alone ? lendable : poolx_draft_most(lendable, fixed)) ? c : 0;
}
// what is left of the `room` a network can have in memory of the driver, where no pool counts blocks, with the buffers that stand there. Each takes whole blocks of 2 MiB.
// Without it every set of weights asked the driver, and those that did not fit were refused one by one (8 refusals of 1 GiB with 484 MiB free)
static inline size_t poolx_driver_left(size_t room, const std::vector<size_t> & stand) {
    static constexpr size_t B = (size_t) 2 << 20;
    for (const size_t n : stand) { room -= std::min(room, (n + B - 1) / B * B); }
    return room;
}
// which of the sets that stand there have to go so that `need` fits: those of the lowest rank first, the last first; rank 2 (the stage's own) stays
struct poolx_stand { size_t bytes; int rank; };
static inline std::vector<size_t> poolx_driver_go(size_t room, const std::vector<size_t> & need, const std::vector<poolx_stand> & stand) {
    const size_t want = room - poolx_driver_left(room, need);
    std::vector<size_t> stay, go;
    for (const auto & g : stand) { stay.push_back(g.bytes); }
    for (int rank = 0; rank < 2; ++rank) {
        for (size_t i = stand.size(); i-- > 0;) {
            if (stand[i].rank != rank || poolx_driver_left(room, stay) >= want) { continue; }
            stay[i] = 0;
            go.push_back(i);
        }
    }
    return go;
}
// what a draft's area holds: for every shape the draft runs, the graph and the CUDA scratch behind it. The biggest graph and the biggest scratch belong to different shapes:
// NemoChonk Nano: 3.3 + 1.7 MiB at 1 row, 2.0 + 5.5 at 4; an area of the graphs alone (4.8) sent the scratch to CUDA's own memory: out of it, HTTP 500
static inline size_t poolx_draft_need(size_t have, size_t graph, size_t scratch) { return std::max(have, (graph + 255) / 256 * 256 + scratch); }
// the share of a refused draft pass that does fit: `front` of the area is taken (weights, the target's rows), the pass wants `want` bytes behind it. GLM 5.3 with half of its
// draft on 8 GB: 868 MiB wanted, 550 left: the catch-up of 2048 rows was given up and the draft never saw the prompt
static inline double poolx_draft_share(size_t most, size_t front, size_t want) { return want == 0 || most <= front ? 0.0 : std::min(1.0, (double) (most - front) / (double) want); }
// where the lend ends once the draft's area is c: the target's last graph keeps its length and moves behind the area. want_b is the old end, the old area in it:
// c + want_b counted that area twice, and with 7.5 GB of weights in it a card with room was refused (NemoChonk Flash on one card)
template <class P> static size_t poolx_lend_end_behind(const P & ap, size_t c) { return c + (ap.want_b > ap.draft_c ? ap.want_b - ap.draft_c : 0); }
// the most a token's graph needed is an end too, the draft's area in it: it moves with the area (was -> c). Kept as it was when a draft of 1784 MiB left, the KV zone stayed
// behind 1840 MiB, the layers of a dense model came back up to there and the KV had 0 cells: HTTP 500 (Glimmer 30B + DFlash on 8 GB)
static inline size_t poolx_dec_need_moved(size_t dec_need, size_t was, size_t c) { return dec_need > was ? dec_need - was + c : dec_need; }
// is it expected that the CPU runs a matmul of a card's layer: none of its rows are asked for (the last layer of a prompt pass without an output), or its weight waits in
// RAM and a few rows cost less there than sending the matrix, or an override put it there. Counted by the rows, not the pass: 48 of 48 lines on small cards were false alarms
static inline bool poolx_cpu_matmul_expected(int64_t rows, bool host, bool movable) { return rows == 0 || (host && (rows < 64 || !movable)); }
// the lend's end when the area shrinks from `was` to c: the target's graph keeps its length and the left part no longer counts. It did count: a speech model's second area
// of 2208 MiB was asked for behind the 2216 MiB the first one had left, a pool of 3856 MiB refused it, and the speech network of the first sentence ran from RAM
static inline size_t poolx_want_shrunk(size_t want_b, size_t was, size_t c) { return want_b > was ? want_b - was + c : std::min(want_b, c); }
// the one place that changes the draft's area: every end kept behind it moves along, and a refusal measured at the old place no longer holds
template <class P> static void poolx_draft_area_moved(P & ap, size_t c) {
    ap.dec_need  = poolx_dec_need_moved(ap.dec_need, ap.draft_c, c);
    ap.refused_b = 0;
    ap.draft_c   = c;
}
// where the target's graph starts in the pool buffer: behind the draft's area, and behind the dense split's copies too when the graph splits (they sit behind the area)
static inline size_t poolx_graph_start(size_t draft_c, size_t copies) { return draft_c + copies; }
// the blocks of a class the lend keeps at a release: what the last graph needed, and never fewer than the draft's area covers (it stays lent while the draft lives)
template <class S> static int32_t poolx_release_keep(const S & sg, size_t want_b, size_t draft_c) { return poolx_lend_blocks(sg, std::max(want_b, draft_c)); }

// ---- owner ledger -----------------------------------------------------------------------------------------------------------------------------
// ps: { std::vector<int32_t> owner, free; int32_t home_lo, home_hi; }. The caller holds the cache's mutex. evict(layer, block) takes an expert out of a block it owned (the caller's bookkeeping).
// Lend blocks [from, to) of a class to a graph. Returns the blocks that were under the KV zone (-3): they are NOT taken (a lend never goes over the zone; the caller reports).
template <class PS, class F, class G> static int poolx_lend(PS & ps, int32_t from, int32_t to, F evict, G take_bytes) {
    int bad = 0;
    for (int32_t b = from; b < to; ++b) {
        const int32_t o = ps.owner[b];
        if (o == -3) { bad++; continue; }
        if (o == -4) { take_bytes(b); }   // another class's grid holds these bytes (staging=0): its block goes first (poolx_take_bytes)
        if (o >= 0 || o <= POOLX_SHADOW0) { evict(o, b); }   // a shadow kept over a walked group's chunks (lm + expert split) too: its table entry goes, or it reads the graph's bytes (NaN, k31ds4 32k)
        else if (o == -1) {
            auto it = std::find(ps.free.begin(), ps.free.end(), b);
            if (it != ps.free.end()) { ps.free.erase(it); }
        }
        ps.owner[b] = -2;
    }
    return bad;
}
// A block a lend or the zone gives back: free in the class's home, another class's bytes (-4) outside it (a grid over a neighbour's bytes, --moe staging=0:
// freed there, two classes would own the same bytes and place two experts on them). Returns true when it went on the free list.
template <class PS> static bool poolx_give_back(PS & ps, int32_t b) {
    if (b >= ps.home_lo && b < ps.home_hi) { ps.owner[b] = -1; ps.free.push_back(b); return true; }
    ps.owner[b] = -4;
    return false;
}
// Blocks [keep, blocked) go back to the experts (only the lent ones). Returns how many went on the free list.
template <class PS> static size_t poolx_release(PS & ps, int32_t keep, int32_t blocked) {
    size_t n = 0;
    for (int32_t b = keep; b < blocked; ++b) {
        if (ps.owner[b] == -2) { n += poolx_give_back(ps, b); }
    }
    return n;
}
// The KV zone takes `take` (ascending block numbers): experts out, free blocks off the free list, lent blocks marked (*blocked drops to the lowest: the lend of this graph starts
// over below the KV). The owner becomes `tag` (-3 the KV zone, -5 CUDA's room).
template <class PS, class F, class G> static void poolx_zone_take(PS & ps, const std::vector<int32_t> & take, int32_t * blocked, F evict, G take_bytes, int32_t tag = -3) {
    std::vector<char> free_mark;
    for (int32_t b : take) {
        const int32_t o = ps.owner[b];
        if (o == -4) { take_bytes(b); }   // another class's grid holds these bytes (staging=0): its block goes first (poolx_take_bytes)
        if (o >= 0 || o <= POOLX_SHADOW0) { evict(o, b); }   // a kept shadow's too (as poolx_lend)
        else if (o == -1) {
            if (free_mark.empty()) { free_mark.assign(ps.owner.size(), 0); }
            free_mark[b] = 1;
        } else if (o == -2 && blocked) { *blocked = std::min(*blocked, b); }
        ps.owner[b] = tag;
    }
    // a lend from the start (the draft's area): the release walks up to *blocked, what lies past it never came back. A draft's prompt pass grew the area on a
    // released pool: 457 blocks (1.05 GiB) stayed lent for the whole answer (NemoChonk Nano at 8 GB, draft-area=0)
    if (tag == -2 && blocked && !take.empty()) { *blocked = std::max(*blocked, take.back() + 1); }
    if (!free_mark.empty()) {
        ps.free.erase(std::remove_if(ps.free.begin(), ps.free.end(), [&](int32_t b) { return free_mark[b] != 0; }), ps.free.end());
    }
}
// Which blocks of one class a region [lo, hi) with owner tag `tag` (-3 the KV zone, -2 the draft area) takes and gives back: a block it overlaps and that is
// not yet the region's is taken, a block of the region it no longer overlaps is given back. The one rule kv_blocks_apply and the tests use (after it, the
// owners agree with the map: kvz_owners_bad).
template <class S, class O> static void poolx_zone_diff(const S & sg, const O & owner, size_t lo, size_t hi, int32_t tag, bool do_take, bool do_give,
                                                         std::vector<int32_t> & take, std::vector<int32_t> & give) {
    for (int32_t b = 0; b < sg.n; ++b) {
        const size_t b0 = sg.base + (size_t) b * sg.B, b1 = b0 + sg.B;
        const bool want = lo < hi && lo < b1 && hi > b0;
        const int32_t o = owner[(size_t) b];
        if (want) { if (o != tag && do_take) { take.push_back(b); } }
        else if (o == tag && do_give) { give.push_back(b); }
    }
}
// Blocks the zone (or CUDA's room, tag -5) left go back to the free list.
template <class PS> static size_t poolx_zone_give(PS & ps, const std::vector<int32_t> & give, int32_t tag = -3) {
    size_t n = 0;
    for (int32_t b : give) { if (ps.owner[b] != tag) { continue; } n += poolx_give_back(ps, b); }   // only a block under the zone goes back: a lent or owned one is not free
    return n;
}

// ---- CUDA's room at the pool's tail ------------------------------------------------------------------------------------------------------------
// ("give them to cuda as needed and reclaim when not", no gap kept free.) The tail of the pool holds cached experts only (no
// stream, lend or KV there); CUDA's own memory (kernels loaded on first use, cuBLAS, CUDA graphs, page tables of pinned RAM) takes whole blocks from its top
// when it runs out and gives them back as soon as its use drops. A call of a shape class not seen yet may load new kernels (mmq, mmvq and flash attention
// variants are picked by the token count): tokens up to 8 alone, then steps of 8 up to 128, then powers of two.
static inline int64_t poolx_room_class(int64_t n_tokens) {
    if (n_tokens <= 8) { return n_tokens; }
    if (n_tokens <= 128) { return (n_tokens + 7) / 8 * 8; }
    int64_t c = 256;
    while (c < n_tokens) { c *= 2; }
    return c;
}
// the room after CUDA ran out of its own memory: one block more, twice what it had or `hint` (the most its use grew between two looks), whichever is
// largest, in whole blocks of `step`, never past the tail area (room_max)
// The tail area at the pool's creation (CUDA's room from the start), in whole blocks of the last class: the kernels the probe measured and the pins still
// to come, plus at least one whole block. The probe measures the kernels' code; their first use takes a little more (Inkling-2-Mini CUDA1: probe 270 MiB,
// 80 blocks of 3.39 MiB = 271 MiB, the first 205-token mul_mat_q failed with 1 MiB free and the request failed). At most half the class.
static inline size_t poolx_tail_area_bytes(size_t need, size_t block, size_t class_blocks) {
    if (need == 0 || block == 0) { return 0; }
    return std::min<size_t>(class_blocks / 2, need / block + 2) * block;
}
static inline size_t poolx_room_grow(size_t room, size_t room_max, size_t step, size_t hint) {
    if (step == 0) { return room; }
    const size_t r = poolx_up(std::max({ room + step, 2 * room, hint }), step);
    return std::min(r, room_max);
}
// the room after a call: whole blocks of the card's free bytes go back to the cache at once; `keep` is free VRAM that is not the room's (left outside the pool
// for others when it was sized)
static inline size_t poolx_room_give_back(size_t room, size_t free_b, size_t keep, size_t step) {
    if (step == 0 || free_b <= keep) { return room; }
    const size_t give = (free_b - keep) / step * step;
    return room - std::min(room, give);
}
// the block edge (base + k * step) at or below `at`, inside the tail area [vol_lo, tail_real]
static inline size_t poolx_room_edge_down(size_t at, size_t vol_lo, size_t tail_real, size_t base, size_t step) {
    at = std::min(std::max(at, vol_lo), tail_real);
    return step ? base + (at - base) / step * step : at;
}
// The pool's buffers on one buffer type. get_max_size is the largest buffer the graph allocator should ask for; on Vulkan that is its 1 GiB suballocation
// block, not the device's limit. A backend may report its real limits (hook ggml_backend_fork_buft_limits_fork, llama-backend-fork.h): max_alloc, one
// allocation; max_span, the bytes one tensor view may cover (Vulkan shaders without 64-bit indexing reach 4 GiB). One buffer when the pool is one allocation
// and every class run fits a view, else one buffer per class of at most class_cap. The ring's grids (staging=0) run from a class to the pool's tail, so the
// ring needs the whole pool inside one view.
struct poolx_buf_plan { bool split; bool ring_ok; size_t class_cap; };
static inline poolx_buf_plan poolx_buffer_plan(size_t total, size_t longest_run, size_t max_alloc, size_t max_span) {
    poolx_buf_plan p;
    p.split     = total > max_alloc || longest_run > max_span;
    p.ring_ok   = !p.split && total <= max_span;
    p.class_cap = std::min(max_alloc, max_span);
    return p;
}
// The experts a layer's share of a card holds (slots_for): what fits, at most all of them. The per-layer layout (--moe pool=0) keeps a dummy slot per layer and
// stops at n_expert - 1; the block pool has none (an uncached expert is -1 in its tables). Its blocks past the shares are only the first class's: a class short
// of whole layers never got the rest (OLMoE on one card: 63 of 64, the 3.92 MiB class 504 blocks for 512 experts).
static inline int32_t poolx_slots_cap(int64_t fit, int64_t n_expert, bool pool) {
    return (int32_t) std::max<int64_t>(0, std::min<int64_t>(fit, pool ? n_expert : n_expert - 1));
}
// Blocks the tail class (the pool's last, under CUDA's room) gets on top of its share when the share is every expert: its tail area's, which the room takes
// when it grows (a class without them loses that many experts at every grow). No more than `left`, the bytes past every class's share; the rest goes to the first class.
static inline int32_t poolx_tail_topup(int32_t slots, int32_t n_expert, size_t area_bytes, size_t B, size_t left) {
    if (slots < n_expert || B == 0) { return 0; }
    return (int32_t) std::min((area_bytes + B - 1) / B, left / B);
}
// --moe lm-hold-class=1 (layer-major with the layer ring): the ring's class (`last`, the most layers) gets at least `need` blocks (a layer's experts, slack and the
// tail area), so the FFN half of a layer can keep all its experts on the card (llama_moe_cache_lm_hold_room_fork). The bytes the sizing rounds left (`left`) go to
// it (the plain rule gives them to the first class, under the ring the one with the FEWEST layers), and what it still lacks comes from the other classes' homes,
// one block at a time from the class with the most blocks a layer, each keeping a block a layer: their grids reach over the last class, so their streams land as
// before and only their decode cache shrinks. Kimi K3.1 on the two-card machine, CUDA1: 6.85 MiB x 115 (2 layers), 7.55 x 168 (8), 6.15 x 756 (36) against 896 + 2 + 35.
// False, nblk unchanged: even that cannot make it up.
static inline bool poolx_hold_class(std::vector<int32_t> & nblk, const std::vector<size_t> & B, const std::vector<size_t> & layers, size_t last, size_t left, int32_t need) {
    if (last >= nblk.size() || B.size() != nblk.size() || layers.size() != nblk.size() || B[last] == 0) { return false; }
    const std::vector<int32_t> was = nblk;
    size_t have = left;
    while (nblk[last] + (int32_t) (have / B[last]) < need) {
        size_t c = nblk.size();
        for (size_t x = 0; x < nblk.size(); ++x) {
            if (x == last || (size_t) nblk[x] <= std::max<size_t>(1, layers[x])) { continue; }
            if (c == nblk.size() || (double) nblk[x] / (double) std::max<size_t>(1, layers[x]) > (double) nblk[c] / (double) std::max<size_t>(1, layers[c])) { c = x; }
        }
        if (c == nblk.size()) { nblk = was; return false; }
        nblk[c]--;
        have += B[c];
    }
    nblk[last] += (int32_t) (have / B[last]);
    return true;
}
// The room's first byte after a give-back: the blocks [room_lo, E) leave the room when every chunk they touch can be mapped again. The driver backs whole
// chunks (the VMM granularity `gran`, 2 MiB) and a block need not end on a chunk edge (Qwen3.8 IQ4_XS: 2.24 MiB blocks): a give-back counted in bytes
// handed back a block whose second chunk the driver could not back with 3 MiB free (build room_graphs_clear: a refill copy into it, abort).
// first_unmapped: the room's first unmapped byte, a chunk edge >= room_lo (chunk edges are first_unmapped + k * gran). Returns the largest block edge E
// whose chunks fit in the card's free whole chunks less `keep`.
static inline size_t poolx_room_give_back_chunks(size_t room_lo, size_t first_unmapped, size_t tail_real, size_t free_b, size_t keep, size_t step, size_t gran) {
    if (step == 0 || gran == 0) { return room_lo; }
    const size_t can = free_b > keep ? (free_b - keep) / gran * gran : 0;   // blocks below the first unmapped byte need none: they go back at no cost
    size_t e = room_lo;
    while (e + step <= tail_real) {
        const size_t end = e + step, need = end > first_unmapped ? (end - first_unmapped + gran - 1) / gran * gran : 0;
        if (need > can) { break; }
        e = end;
    }
    return e;
}
// Whether CUDA's room gives its unused blocks back after a call: only while the card's cache has fewer free bytes than the whole tail area (room_max). A cache with
// that much free gains nothing from them, and the next call of a shape still pending would take them again (Qwen3.6 on two cards, every expert in VRAM, 43644 of
// 53884 blocks free: 84 -> 220 -> 84 MiB around every call, about 30 ms of a 460 ms prompt). A cache that fills (KV, a bigger model) gets them back.
static inline bool poolx_room_give_back_wanted(size_t cache_free_b, size_t room_max) { return cache_free_b < room_max; }
// After a call: a shape class lent the whole tail area (not seen yet) counts its own passes (`ran`: the class of every pass the call ran) and is seen after
// its second, when its CUDA graphs exist too (ggml instantiates a graph's CUDA graph at the graph's second call). Until it is seen, each of its passes gets
// the whole tail area again at its lend (room_lend), before anything of it runs, so the room may give back after any call. GLM 3.0 (build room_tag_fix:
// all 42 decode graphs ran out of VRAM at the second token) had its shape seen after its FIRST call; earlier every call counted for
// every pending class and the room gave back only with nothing pending: a prompt's shapes were seen two decode tokens later, their second calls (the next
// request) got no room at the lend and found 15 MiB free, the kernel-load guard tripped in the middle of a prompt, and a recurrent model cannot take that
// call back (Qwen3.8 on two cards, verify list, HTTP 500 on every second request). Returns true when no class is pending.
struct poolx_room_lent { int64_t cls; int calls; };
static inline bool poolx_room_after_call(std::vector<poolx_room_lent> & pending, std::vector<int64_t> & seen, const std::vector<int64_t> & ran) {
    size_t k = 0;
    for (poolx_room_lent p : pending) {
        p.calls += (int) std::count(ran.begin(), ran.end(), p.cls);
        if (p.calls >= 2) { seen.push_back(p.cls); } else { pending[k++] = p; }
    }
    pending.resize(k);
    return pending.empty();
}
// CUDA's room and recorded graphs. A graph is recorded at its second run with the same tensors, and asks for its recording at every run after that. A
// give-back between the two runs leaves only the bytes the recording rule keeps for kernels and scratch (ggml_cuda_graph_may_record), so every later run is
// refused: ERNIE 5.5, GLM 5.3 and DeepSeek V4 Flash on 8 GB recorded no decode graph after their first prompt (131072 graph runs unrecorded, answers 11 to
// 24 % slower than the release).
// The give-back waits while the last call left graphs in their warmup, for the runs a recording takes at most: a graph that is never the same twice must
// not keep the tail area from the cache. held: the give-backs held in a row so far.
static constexpr int POOLX_ROOM_GRAPH_RUNS = 2;   // ggml records a graph at its second run
static inline bool poolx_room_graphs_hold(bool warming, int held) { return warming && held < POOLX_ROOM_GRAPH_RUNS; }
// The holds in a row after a look at the room: a look that held nothing ends the row. (Its first rule ended the row only at a call without a graph in its
// warmup: the two warmup calls of a server's start used both holds, the prompt's calls left graphs in their warmup too, and the first answer token found no
// hold left. ERNIE 5.5 and DeepSeek V4 Flash on 8 GB gave the room back between the two runs as before, 65536 graph runs unrecorded.)
static inline int poolx_room_graphs_held(int held, bool held_now) { return held_now ? held + 1 : 0; }
// Refused recordings ask for room (a context with no recorded graph to take the place of, ggml_cuda_graph_asks_room): the whole tail area is lent once
// more, as for a shape class not seen yet. Once: `lent` stays set until a graph was recorded, so a card that is short with the whole area lent, or a graph
// that never comes to its recording, is not lent the area again at every call.
static inline bool poolx_room_graphs_lend(bool asked, bool lent) { return asked && !lent; }
// The room a pool starts with when the driver could not back all of its chunked tail at creation (VRAM taken between the sizing and the allocation): the
// block edge (base + k * step) at or below the first unmapped byte, tail_real when only the slack past the last block is unmapped, SIZE_MAX when it reaches
// below the tail area (vol_lo): the stream, the lend and the KV live there, such a pool cannot be used.
static inline size_t poolx_room_start(size_t vsz, size_t unmapped, size_t vol_lo, size_t tail_real, size_t base, size_t step) {
    const size_t first = vsz - std::min(vsz, unmapped);   // the first unmapped byte
    if (first >= tail_real) { return tail_real; }
    if (first < vol_lo || step == 0 || first < base) { return SIZE_MAX; }
    return base + (first - base) / step * step;
}
// The page tables the loader's pins still to come take on every card (it reads into pinned buffers while the context is made): one 8 B GPU page table entry
// per 4 KiB page (the two-card machine measured 1.4-2 MiB per GiB) and one 2 MiB step of the driver's page-table allocation; 0 when nothing is left to pin.
static inline size_t poolx_pins_vram(size_t pin_total, size_t pinned) {
    return pin_total > pinned ? (pin_total - pinned) / 4096 * 8 + ((size_t) 2 << 20) : 0;
}
// An expert takes a free block for layer li: the block popped off the free stack, or -1. A block that is not free (stale entry) is dropped, never handed out.
// a class has n blocks from now on, the new ones behind the others: free ones of its own (home), or another class's bytes. The free list gives the lowest new block first
template <class PS> static void poolx_class_grow(PS & ps, int32_t n, bool home) {
    const int32_t was = (int32_t) ps.owner.size();
    ps.owner.resize((size_t) n, home ? -1 : -4);
    for (int32_t b = n - 1; home && b >= was; --b) { ps.free.push_back(b); }
    ps.home_hi = home ? n : 0;
}
template <class PS> static int32_t poolx_claim_free(PS & ps, int32_t li) {
    while (!ps.free.empty()) {
        const int32_t b = ps.free.back(); ps.free.pop_back();
        if (ps.owner[b] == -1) { ps.owner[b] = li; return b; }
    }
    return -1;
}

// ---- grids (--moe staging=0): a class's blocks over other classes' bytes ----------------------------------------------------------------------
// Every class's block grid runs on from its home over the pool's other bytes (the layer ring). A block past a class's home is -4 (another class's bytes) until
// it claims them; a home block whose bytes another class claimed is -4 too. A byte has one owner at a time: an expert or a free block of one class, a lent
// block, or the KV zone. tests/test-pool-fork.cpp (test_grid_claims) checks that byte by byte under random lends, zones, claims, evictions and returns home.
//
// every block of another class over the bytes of class pc's block b: f(class, block), false from f stops it (and the call returns false). segs: one per
// class with its pcls, base and block size B; grid_n(class): the blocks of that class's grid (its home and the blocks past it).
template <class SEGS, class GN, class F> static bool poolx_over(const SEGS & segs, GN grid_n, int32_t pc, int32_t b, F f) {
    const typename SEGS::value_type * me = nullptr;
    for (const auto & sg : segs) { if (sg.pcls == pc) { me = &sg; } }
    if (!me) { return false; }
    const size_t lo = me->base + (size_t) b * me->B, hi = lo + me->B;
    for (const auto & sg : segs) {
        if (sg.pcls == pc || sg.B == 0) { continue; }
        const size_t gnb = (size_t) grid_n(sg.pcls);
        const size_t end = sg.base + gnb * sg.B;
        if (hi <= sg.base || lo >= end) { continue; }
        const int32_t x0 = lo > sg.base ? (int32_t) ((lo - sg.base) / sg.B) : 0;
        const int32_t x1 = (int32_t) std::min<size_t>(gnb, (hi - sg.base + sg.B - 1) / sg.B);
        for (int32_t x = x0; x < x1; ++x) { if (!f(sg.pcls, x)) { return false; } }
    }
    return true;
}
// The bytes of class pc's block b back from every other class: an expert there is evicted (evict(class, block); the caller drops it from its layer's table),
// a free block leaves its free list; each becomes -4. Lent or zone blocks of another class are left (a lend or zone of its own over the same bytes). Called
// before a claim (pc's block then free), a lend (-2) or the KV zone (-3) takes block b: without it a lend or zone over bytes another class's grid held an
// expert in wrote over that expert while its table still pointed there (found reading the code; latent in the ring's calls).
template <class SEGS, class PSV, class F> static void poolx_take_bytes(const SEGS & segs, PSV & ps, int32_t pc, int32_t b, F evict) {
    poolx_over(segs, [&](int32_t q) { return (int32_t) ps[q].owner.size(); }, pc, b, [&](int32_t q, int32_t x) {
        auto & qs = ps[q];
        const int32_t o = qs.owner[x];
        if (o == -4 || o == -2 || o == -3 || o == POOLX_ROOM) { return true; }   // CUDA's room: no claim reaches it (they stop at the tail area)
        if (o == POOLX_DENSE) { return true; }   // a block across the dense region's edge: the claim writes only its own bytes, in front of the edge; the tag stays
        if (o == -1) { auto it = std::find(qs.free.begin(), qs.free.end(), x); if (it != qs.free.end()) { qs.free.erase(it); } }
        else { evict(q, x); }   // an expert (o >= 0) or a one-pass shadow's (o <= POOLX_SHADOW0)
        qs.owner[x] = -4;
        return true;
    });
}
// Class pc's block b gave its bytes up (the caller made it -4 again: a weight tensor left its grid block for a prompt). Every home block of another class over
// those bytes is free again, unless another class's block still lies over it (a neighbour tensor that stays, a ring's claim). The inverse of poolx_take_bytes
// for one block; poolx_home_pass does the same for every class at once, and only at a prompt call's end.
template <class SEGS, class PSV> static void poolx_give_bytes(const SEGS & segs, PSV & ps, int32_t pc, int32_t b) {
    const auto gn = [&](int32_t q) { return (int32_t) ps[q].owner.size(); };
    poolx_over(segs, gn, pc, b, [&](int32_t q, int32_t x) {
        auto & qs = ps[q];
        if (qs.owner[x] != -4 || x < qs.home_lo || x >= qs.home_hi) { return true; }
        if (poolx_over(segs, gn, q, x, [&](int32_t r, int32_t y) { return ps[r].owner[y] == -4; })) { poolx_give_back(qs, x); }
        return true;
    });
}
// The end of a prompt call: every class back to its home. Pass 0 (over every class first): a block outside its home that holds bytes goes (an expert evicted:
// evict(block, owner), a free one off the list) and is -4 again; lent or zone blocks are never outside a home. Pass 1: a home block another class held is free.
template <class PS, class F> static void poolx_home_pass(PS & ps, int pass, F evict) {
    for (int32_t b = 0; b < (int32_t) ps.owner.size(); ++b) {
        const bool home = b >= ps.home_lo && b < ps.home_hi;
        const int32_t o = ps.owner[b];
        if (pass == 0 && !home && o != -4) {
            if (o < -1) { continue; }
            if (o >= 0) { evict(b, o); }
            else { auto it = std::find(ps.free.begin(), ps.free.end(), b); if (it != ps.free.end()) { ps.free.erase(it); } }
            ps.owner[b] = -4;
        } else if (pass == 1 && home && o == -4) {
            ps.owner[b] = -1;
            ps.free.push_back(b);
        }
    }
}

// --moe lm-dense-stream (llama-lmdense-fork.h): the dense set's region [lo, hi) of the pool in a class's blocks (block b: [base + b * B, base + (b + 1) * B)).
// take (RESIDENT, the set uploaded next): every block of the class that meets the bytes becomes POOLX_DENSE; an expert there goes first (evict(block, owner)),
// a free one leaves the free list. Lent, zone and room blocks are never there (the lend and the KV stop in front of the region, the room behind it): they are
// counted and left. give (STREAMING): every POOLX_DENSE block wholly inside [lo, hi) is the ring's again: free in its home (on the free list), else -4; a block
// across an edge stays the set's (the slots, or the part of the pool in front). poolx_take_bytes and poolx_home_pass leave the tag alone.
template <class PS, class F> static int32_t poolx_dense_take(PS & ps, size_t base, size_t B, size_t lo, size_t hi, F && evict, int32_t * odd = nullptr) {
    int32_t n = 0;
    if (B == 0 || hi <= lo || hi <= base) { return 0; }
    const int32_t b0 = lo > base ? (int32_t) ((lo - base) / B) : 0;
    const int32_t b1 = (int32_t) std::min<size_t>(ps.owner.size(), (hi - base + B - 1) / B);
    for (int32_t b = b0; b < b1; ++b) {
        const int32_t o = ps.owner[(size_t) b];
        if (o == POOLX_DENSE) { continue; }
        if (o == -2 || o == -3 || o == POOLX_ROOM) { if (odd) { (*odd)++; } continue; }
        if (o == -1) { auto it = std::find(ps.free.begin(), ps.free.end(), b); if (it != ps.free.end()) { ps.free.erase(it); } }
        else if (o != -4) { evict(b, o); }   // an expert (o >= 0) or a shadow's (o <= POOLX_SHADOW0)
        ps.owner[(size_t) b] = POOLX_DENSE;
        n++;
    }
    return n;
}
template <class PS> static int32_t poolx_dense_give(PS & ps, size_t base, size_t B, size_t lo, size_t hi) {
    int32_t n = 0;
    if (B == 0 || hi <= lo || hi <= base) { return 0; }
    const int32_t b0 = lo > base ? (int32_t) ((lo - base + B - 1) / B) : 0;   // the first block wholly inside
    const int32_t b1 = (int32_t) std::min<size_t>(ps.owner.size(), (hi - base) / B);
    for (int32_t b = b0; b < b1; ++b) {
        if (ps.owner[(size_t) b] != POOLX_DENSE) { continue; }
        const bool home = b >= ps.home_lo && b < ps.home_hi;
        ps.owner[(size_t) b] = home ? -1 : -4;
        if (home) { ps.free.push_back(b); }
        n++;
    }
    return n;
}
// the ring's end in a class for a pool that stops at byte `end` (the dense region's start, or its slots' when streaming): its blocks wholly in front of it
static inline int32_t poolx_ring_end(size_t base, size_t B, size_t end, int32_t n) { return B == 0 || end <= base ? 0 : (int32_t) std::min<size_t>((size_t) n, (end - base) / B); }

// ---- region map and gate ----------------------------------------------------------------------------------------------------------------------
// the zone holds bytes: growing rows (kv_h) or the sliding-window rings alone (kv_fixed, laid before the first growing cell): the map, the gate and the owner
// check all ask this one question (a zone of rings only was absent from the map while its blocks were the zone's)
template <class P> static bool poolx_kv_on(const P & ap) { return ap.kv_h > 0 || ap.kv_fixed > 0; }
template <class P> static size_t poolx_kv_end(const P & ap) { return poolx_kv_on(ap) ? ap.kv_start + ap.kv_fixed + ap.kv_h * ap.kv_row : ap.kv_start; }
struct poolx_region { const char * kind; int32_t pcls; size_t lo, hi; };
template <class P> static std::vector<poolx_region> poolx_regions(const P & ap) {
    std::vector<poolx_region> m;
    if (ap.want_b > 0) { m.push_back({ "lend", -1, 0, ap.want_b }); }
    if (poolx_kv_on(ap)) { m.push_back({ "zone", -1, ap.kv_start, poolx_kv_end(ap) }); }
    for (const auto & sg : ap.segs) {
        m.push_back({ "blocks", sg.pcls, sg.base, sg.base + (size_t) sg.n * sg.B });
    }
    if (ap.floor_end < ap.tail_end) { m.push_back({ "ring", -1, ap.floor_end, ap.tail_end }); }
    if (ap.vol_lo < ap.room_lo)     { m.push_back({ "tail", -1, ap.vol_lo, ap.room_lo }); }
    if (ap.room_lo < ap.tail_real)  { m.push_back({ "room", -1, ap.room_lo, ap.tail_real }); }
    return m;
}
// A trial of ring floors (pricing a chunk count before it is picked: the caps, the lend potential and the slot fit read the floor): seen only by the thread that
// runs it, through poolx_floor; every other thread reads the map's floor (the trial wrote floor_end itself, unlocked, while upload workers planned their passes
// from it). At most one entry per card.
struct poolx_floor_trial { const void * ap[8] = {}; size_t floor[8] = {}; int n = 0; };
inline thread_local poolx_floor_trial t_poolx_trial;
// every reader of a ring floor: the trial's on its own thread, else the map's
template <class P> static size_t poolx_floor(const P & ap) {
    const poolx_floor_trial & t = t_poolx_trial;
    for (int i = 0; i < t.n; ++i) { if (t.ap[i] == (const void *) &ap) { return t.floor[i]; } }
    return ap.floor_end;
}
// The card's region bounds behind the lend and the KV zone, the map's one record of them
// (they were loose fields written by the tail-area shrink, the ring's chunk count, the rest ring and the build's
// driver shortfall, each by hand, and a consumer then failed silently: qni4 12k after the shrink ran every pass on the resting ring, MoE x3):
//   [floor_end, tail_end)   the ring reserve: the lend and the KV zone stop at floor_end; the stream writes a layer's chunk behind it (ring_n chunks a layer)
//   [vol_lo, tail_real)     the tail area: cached experts only, no stream, lend or KV; CUDA's own memory takes [room_lo, tail_real) of it
// tail_end == vol_lo (the ring ends where the tail area starts). One writer applies them (pool_map_set); everyone else reads.
struct poolx_bounds { int32_t ring_n = 0; size_t floor_end = 0, tail_end = 0, vol_lo = 0, room_lo = 0, tail_real = 0, room_max = 0; };   // room_max: the most CUDA can get, 0: as it was
// the reason a bounds record cannot be applied, nullptr when it can. R: E, gn, B, gbase (a class under the ring); S: base, n, B (a home). ring_n 0: no ring
// (staging), the floor is only checked for order and block edge. The KV zone is not checked against the floor: a call's chunk count lowers the floor before
// the call's layout moves the zone in front of it (kv_layout places it in [lo, floor_end)), and until then the gate (poolx_gate_kind) refuses every expert
// write into the zone; refusing the floor there sent request 2 after a long request 1 to the resting ring
template <class R, class S> static const char * poolx_bounds_check(const std::vector<R> & rcls, const std::vector<S> & segs, const poolx_bounds & b) {
    if (b.floor_end > b.tail_end)                          { return "the ring's floor lies behind its end"; }
    if (b.tail_end != b.vol_lo)                            { return "the ring does not end where the tail area starts"; }
    if (b.vol_lo > b.room_lo || b.room_lo > b.tail_real)   { return "the tail area's start, CUDA's room and the pool's end are out of order"; }
    for (const auto & sg : segs) {
        if (sg.B > 0 && b.floor_end > sg.base && b.floor_end < sg.base + (size_t) sg.n * sg.B && (b.floor_end - sg.base) % sg.B != 0) { return "the floor is not on a block edge of its home"; }
    }
    if (b.ring_n <= 0) { return nullptr; }
    for (const auto & rc : rcls) {
        const int32_t lo = b.floor_end > rc.gbase ? (int32_t) ((b.floor_end - rc.gbase + rc.B - 1) / rc.B) : 0;
        if (poolx_ring_end(rc.gbase, rc.B, b.tail_end, rc.gn) - lo < (rc.E + b.ring_n - 1) / b.ring_n) { return "a class holds less than one chunk of a layer between the floor and the tail area"; }
    }
    return nullptr;
}
// what follows from a bounds record for one class (the only place these are derived): the ring's last block (in front of the tail area) and the stream's upload
// area start behind the floor (cs_tail_lo; none for a class without a layer on the card)
template <class R> static int32_t poolx_bounds_ring_hi(const R & rc, const poolx_bounds & b) { return poolx_ring_end(rc.gbase, rc.B, b.tail_end, rc.gn); }
template <class R> static int32_t poolx_bounds_tail_lo(const R & rc, const poolx_bounds & b) {
    return rc.members == 0 ? INT32_MAX : b.floor_end > rc.gbase ? (int32_t) std::min<size_t>((size_t) rc.gn, (b.floor_end - rc.gbase + rc.B - 1) / rc.B) : 0;
}
// Layers of a model without experts in the pool: layer j's weights end where layer j-1's start, the first one at the pool's end. dense_layers_border: where
// the first k of them start, on a block edge (the lend and the KV zone stop there); dense_layers_fit: the most that fit behind the front (a token's graph, the KV in use).
static inline size_t dense_layers_border(const std::vector<size_t> & bytes, size_t k, size_t pool_b, size_t B) {
    size_t sum = 0;
    for (size_t j = 0; j < k && j < bytes.size(); ++j) { sum += bytes[j]; }
    return sum > pool_b ? 0 : (pool_b - sum) / B * B;
}
// dense_front_b: that front. The sliding-window rings count at their full size, as the KV's slot limit counts them: counted as laid out (24 of 62 MiB) a layer took the
// room and the slot limit left 0 cells (Glimmer 30B on 8 GB)
static inline size_t dense_front_b(size_t lend, size_t rings_laid, size_t rings_full, size_t rows, size_t row_b, size_t block_b) {
    return lend + std::max(rings_laid, rings_full) + rows * row_b + block_b;
}
// dense_entry_floor: the floor behind which a weight tensor that is a cache entry may take a block when an answer starts: the answer's front with the rings as its
// layout left them. Their full size is the pool's largest pass (a ring holds its window and one pass), which an answer never runs. Gemma 4 31B on a simulated 8 GiB
// card: rings 720 MiB laid and 1200 full kept the first 90 MiB block under the floor and one tensor in RAM for the whole answer (148 ms a token against
// 143). The KV zone takes the blocks it needs later by itself: a floor that is too low costs one tensor's way back, one that is too high a tensor for the whole answer
static inline size_t dense_entry_floor(size_t lend, size_t rings_laid, size_t rows, size_t row_b, size_t block_b) { return dense_front_b(lend, rings_laid, rings_laid, rows, row_b, block_b); }
static inline size_t dense_layers_fit(const std::vector<size_t> & bytes, size_t want, size_t front_b, size_t pool_b, size_t B) {
    size_t k = 0;
    while (k < want && k < bytes.size()) {
        const size_t at = dense_layers_border(bytes, k + 1, pool_b, B);
        if (at == 0 || at < front_b) { break; }
        ++k;
    }
    return k;
}
// The gate every write into an expert block consults first: nullptr when [lo, hi) is clear, else "zone" (and the region in *rlo / *rhi). No allocation.
template <class P> static const char * poolx_gate_kind(const P & ap, size_t lo, size_t hi, size_t * rlo, size_t * rhi) {
    if (poolx_kv_on(ap) && lo < poolx_kv_end(ap) && hi > ap.kv_start) { *rlo = ap.kv_start; *rhi = poolx_kv_end(ap); return "zone"; }
    // CUDA's room, a growth asked for included: its chunks are unmapped, and a copy there is no GPU fault but a CPU write inside libcuda (the driver takes an
    // unknown address for host memory: segfault, glm-i and mimo-i)
    const size_t r0 = std::min(ap.room_lo, ap.room_lo_want);
    if (ap.room_max > 0 && r0 < ap.tail_real && lo < ap.tail_real && hi > r0) { *rlo = r0; *rhi = ap.tail_real; return "room"; }
    return nullptr;
}

// The gate's inputs as the upload workers read them, without a lock (ThreadSanitizer, tsan_preheat: pool_gate read kv_start, room_lo and tail_real
// while the decode thread's kv_zone_commit and room_lend wrote them). The map's writers, all on the decode thread (pool_map_write_locked, kv_zone_commit,
// room_ask, room_apply, room_shrink, the build), publish after each change; a reader takes a consistent copy (a sequence lock: an odd count is a write under
// way, a count that moved while it read means read again). An upload pays a few loads; a write, two stores more.
struct poolx_gate_snap { size_t kv_start = 0, kv_fixed = 0, kv_h = 0, kv_row = 0, room_lo = 0, room_lo_want = 0, room_max = 0, tail_real = 0; };
struct poolx_gate_view {
    std::atomic<uint32_t> seq{0};
    std::atomic<size_t>   v[8] = {};
    poolx_gate_view() = default;
    poolx_gate_view(const poolx_gate_view & o) { copy_from(o); }   // the pools' vector grows only while it is built, before any upload
    poolx_gate_view & operator=(const poolx_gate_view & o) { copy_from(o); return *this; }
    void copy_from(const poolx_gate_view & o) {
        seq.store(o.seq.load(std::memory_order_relaxed) & ~1u, std::memory_order_relaxed);
        for (int i = 0; i < 8; ++i) { v[i].store(o.v[i].load(std::memory_order_relaxed), std::memory_order_relaxed); }
    }
};
template <class P> static void poolx_gate_publish(poolx_gate_view & g, const P & ap) {
    const size_t x[8] = { ap.kv_start, ap.kv_fixed, ap.kv_h, ap.kv_row, ap.room_lo, ap.room_lo_want, ap.room_max, ap.tail_real };
    const uint32_t s = g.seq.load(std::memory_order_relaxed);
    g.seq.store(s + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    for (int i = 0; i < 8; ++i) { g.v[i].store(x[i], std::memory_order_relaxed); }
    g.seq.store(s + 2, std::memory_order_release);
}
static inline poolx_gate_snap poolx_gate_read(const poolx_gate_view & g) {
    for (;;) {
        const uint32_t s0 = g.seq.load(std::memory_order_acquire);
        size_t x[8];
        for (int i = 0; i < 8; ++i) { x[i] = g.v[i].load(std::memory_order_relaxed); }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (!(s0 & 1u) && g.seq.load(std::memory_order_relaxed) == s0) {
            poolx_gate_snap r;
            r.kv_start = x[0]; r.kv_fixed = x[1]; r.kv_h = x[2]; r.kv_row = x[3]; r.room_lo = x[4]; r.room_lo_want = x[5]; r.room_max = x[6]; r.tail_real = x[7];
            return r;
        }
    }
}

// ---- range use counts -------------------------------------------------------------------------------------------------------------------------
// Use counts per byte range (replaces a lock per buffer): everyone who touches a range of a card's pool - an upload DMA (w), a keep-hot copy (w), a graph reading the lend -
// enters it first and leaves it when its DMA has finished. A mover (zone resize + row move) first announces its range, which holds new entrants back, then waits until no
// entered user overlaps it, moves, and ends the move. So a move never starts under a running DMA and no write starts under a running move. K identifies the pool (its address).
// Fixed tables, no heap at run time: at most one entry per upload worker plus the decode thread (use), one per mover (moving).
template <class K> struct poolx_ranges {
    static constexpr int USE_MAX = 256, MOVE_MAX = 8;
    struct ent { K ap; size_t lo, hi; bool w; int64_t t0 = 0; std::thread::id tid; };   // t0: when it entered (a DMA's start; it leaves when the copy is done); tid: who entered
    struct tab { ent e[USE_MAX]; int n = 0; void drop(int i) { e[i] = e[--n]; } };
    std::mutex mu; std::condition_variable cv;
    tab use, moving;
    // a stall is a wait that really blocked (the predicate was false at the first look)
    std::atomic<int64_t> st_enter_n{0}, st_enter_us{0}, st_enter_max{0}, st_move_n{0}, st_move_us{0}, st_calls{0};
    static bool ovl(const ent & u, K ap, size_t lo, size_t hi) { return u.ap == ap && lo < u.hi && hi > u.lo; }
    static int64_t now_us() { return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    bool clear_of_moves(K ap, size_t lo, size_t hi) const { for (int i = 0; i < moving.n; ++i) { if (ovl(moving.e[i], ap, lo, hi)) { return false; } } return true; }
    bool clear_of_use(K ap, size_t lo, size_t hi) const { for (int i = 0; i < use.n; ++i) { if (ovl(use.e[i], ap, lo, hi)) { return false; } } return true; }
    void enter(K ap, size_t lo, size_t hi, bool w) {
        std::unique_lock<std::mutex> lk(mu);
        st_calls++;
        if (!clear_of_moves(ap, lo, hi)) {
            const int64_t t0 = now_us();
            cv.wait(lk, [&]() { return clear_of_moves(ap, lo, hi); });
            const int64_t d = now_us() - t0;
            st_enter_n++; st_enter_us += d;
            int64_t m = st_enter_max.load(); while (d > m && !st_enter_max.compare_exchange_weak(m, d)) {}
        }
        add(use, { ap, lo, hi, w }, USE_MAX);
    }
    // never waits: a worker blocked here could be the very upload a mover waits for (deadlock). false: inside a move range, the job is skipped.
    bool try_enter(K ap, size_t lo, size_t hi, bool w) {
        std::lock_guard<std::mutex> lk(mu);
        st_calls++;
        if (!clear_of_moves(ap, lo, hi)) { st_enter_n++; return false; }
        add(use, { ap, lo, hi, w }, USE_MAX);
        return true;
    }
    void leave(K ap, size_t lo, size_t hi, bool w) {
        {
            std::lock_guard<std::mutex> lk(mu);
            for (int i = 0; i < use.n; ++i) { if (use.e[i].ap == ap && use.e[i].lo == lo && use.e[i].hi == hi && use.e[i].w == w) { use.drop(i); break; } }
        }
        cv.notify_all();
    }
    // Async writes (bug-log 29: "all pool moves and changes thru central funcs"; "let dma copies and moves interleave such that thing cant be
    // moved from under dmaed range"; "safe but not slow"): a DMA queued on a stream (the cstream ring copies) outlives the thread that queued it. Its ranges
    // stay here, exact (one per contiguous destination run), from before its first copy is queued until its fence (an event recorded behind it) has passed.
    // job: the queuing thread's key while it queues (a mover overlapping it waits); arm_job: queued, the fence recorded (a mover overlapping it synchronizes the
    // fence itself, never waits for the thread); retire: the fence passed. A mover touches only the DMAs over its own range: the rest runs on.
    struct aent { K ap; size_t lo, hi; const void * job; const void * fence; int64_t t0; };
    std::vector<aent> async;
    bool clear_of_moves_any(K ap, const std::pair<size_t, size_t> * r, int n) const { for (int i = 0; i < n; ++i) { if (!clear_of_moves(ap, r[i].first, r[i].second)) { return false; } } return true; }
    void enter_job(K ap, const std::pair<size_t, size_t> * r, int n, const void * job) {
        std::unique_lock<std::mutex> lk(mu);
        st_calls++;
        if (!clear_of_moves_any(ap, r, n)) {
            const int64_t t0 = now_us();
            cv.wait(lk, [&]() { return clear_of_moves_any(ap, r, n); });
            const int64_t d = now_us() - t0;
            st_enter_n++; st_enter_us += d;
            int64_t m = st_enter_max.load(); while (d > m && !st_enter_max.compare_exchange_weak(m, d)) {}
        }
        const int64_t t = now_us();
        for (int i = 0; i < n; ++i) { if (r[i].second > r[i].first) { async.push_back({ ap, r[i].first, r[i].second, job, nullptr, t }); } }
    }
    void arm_job(const void * job, const void * fence) {
        {
            std::lock_guard<std::mutex> lk(mu);
            // an older entry of the same range under the same fence is covered by this one (the event is recorded again behind it, on the same stream): dropped,
            // so a range copied pass after pass stays one entry until a mover or a drain retires its fence
            std::vector<aent> mine;
            for (const auto & a : async) { if (a.job == job && !a.fence) { mine.push_back(a); } }
            async.erase(std::remove_if(async.begin(), async.end(), [&](const aent & o) {
                if (o.fence != fence) { return false; }
                for (const auto & a : mine) { if (a.ap == o.ap && a.lo == o.lo && a.hi == o.hi) { return true; } }
                return false;
            }), async.end());
            for (auto & a : async) { if (a.job == job && !a.fence) { a.fence = fence; } }
        }
        cv.notify_all();
    }
    void leave_job(const void * job) {   // the job's ranges were stale (its blocks changed before it held them): drop them unarmed, the job resolves again
        { std::lock_guard<std::mutex> lk(mu); async.erase(std::remove_if(async.begin(), async.end(), [&](const aent & a) { return a.job == job && !a.fence; }), async.end()); }
        cv.notify_all();
    }
    void retire(const void * fence) {
        { std::lock_guard<std::mutex> lk(mu); async.erase(std::remove_if(async.begin(), async.end(), [&](const aent & a) { return a.fence == fence; }), async.end()); }
        cv.notify_all();
    }
    // every armed DMA's fence synchronized and dropped (a pass's start and end, a lend: the events may be freed after)
    template <class S> void fence_all(S sync) {
        for (;;) {
            const void * f = nullptr;
            { std::lock_guard<std::mutex> lk(mu); for (const auto & a : async) { if (a.fence) { f = a.fence; break; } } }
            if (!f) { return; }
            sync(f);
            retire(f);
        }
    }
    size_t n_async() { std::lock_guard<std::mutex> lk(mu); return async.size(); }
    // false: users of the range were still inside after timeout_s (the move goes on regardless, the caller logs it). sync(fence): waits until that fence passed
    // (the DMAs over the range finished); nullptr: armed DMAs count as users and are waited for like them.
    template <class S> bool move_begin(K ap, size_t lo, size_t hi, int timeout_s, S sync) {
        std::unique_lock<std::mutex> lk(mu);
        add(moving, { ap, lo, hi, true }, MOVE_MAX);
        const int64_t t0 = now_us();
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
        bool ok = true;
        for (;;) {
            const void * f = nullptr; bool queuing = false;
            for (const auto & a : async) {
                if (a.ap != ap || lo >= a.hi || hi <= a.lo) { continue; }
                if (a.fence) { f = a.fence; break; }
                queuing = true;
            }
            if (f) { lk.unlock(); sync(f); lk.lock(); async.erase(std::remove_if(async.begin(), async.end(), [&](const aent & a) { return a.fence == f; }), async.end()); st_fence_n++; continue; }
            if (!queuing && clear_of_use(ap, lo, hi)) { break; }
            if (cv.wait_until(lk, until) == std::cv_status::timeout) { ok = false; break; }
        }
        if (now_us() - t0 > 50) { st_move_n++; st_move_us += now_us() - t0; }
        return ok;
    }
    bool move_begin(K ap, size_t lo, size_t hi, int timeout_s = 10) { return move_begin(ap, lo, hi, timeout_s, [](const void *) {}); }
    std::atomic<int64_t> st_fence_n{0};   // fences a mover synchronized (DMAs over a moved range)
    // a move announced on this pool covers [lo, hi) whole: every copy into the KV zone outside a graph runs inside one (kv_move_bytes checks it)
    bool moving_covers(K ap, size_t lo, size_t hi) {
        std::lock_guard<std::mutex> lk(mu);
        for (int i = 0; i < moving.n; ++i) { if (moving.e[i].ap == ap && moving.e[i].lo <= lo && hi <= moving.e[i].hi) { return true; } }
        return false;
    }
    void move_end(K ap) {
        {
            std::lock_guard<std::mutex> lk(mu);
            for (int i = 0; i < moving.n; ++i) { if (moving.e[i].ap == ap) { moving.drop(i); break; } }
        }
        cv.notify_all();
    }
    // the writes in flight (upload DMAs, keep-hot copies) that overlap [lo, hi): up to max of them into out, returns how many there are (the pool guard names them)
    int writers(K ap, size_t lo, size_t hi, ent * out, int max) {
        std::lock_guard<std::mutex> lk(mu);
        int n = 0;
        const std::thread::id me = std::this_thread::get_id();   // the caller's own entry is the copy it is making now (one thread, one stream: ordered), not a race
        for (int i = 0; i < use.n; ++i) { if (use.e[i].w && use.e[i].tid != me && ovl(use.e[i], ap, lo, hi)) { if (n < max) { out[n] = use.e[i]; } n++; } }
        // not the armed async DMAs: their fences are retired lazily, an armed range may be long done (a guard hit there would be no race)
        return n;
    }
    // A reader of pool bytes outside a graph (a card -> RAM copy-out: evict_to_ram, swap_out_victim) reads them only after every DMA still writing them (bug-log 41:
    // a stream steal evicted a block whose ring upload had not landed; the copy-out read the block's previous expert, the RAM pool kept it under the new name
    // and a later upload from RAM put another layer's weights on the card: NaN / garbage at night on Ergo). wait(fence) is called once per armed DMA over
    // [lo, hi) (the reader's stream waits for it, or the reader synchronizes it). false: a DMA over the range is still being queued (no fence yet) or another
    // thread's write is inside it: the bytes are not there yet, the reader must not read them (never waits here: the queuing thread may need the caller's lock).
    template <class W> bool read_after_writes(K ap, size_t lo, size_t hi, W wait) {
        std::vector<const void *> f;
        {
            std::lock_guard<std::mutex> lk(mu);
            const std::thread::id me = std::this_thread::get_id();   // the caller's own entry: its own copy, on its own stream (ordered)
            for (int i = 0; i < use.n; ++i) { if (use.e[i].w && use.e[i].tid != me && ovl(use.e[i], ap, lo, hi)) { return false; } }
            for (const auto & a : async) {
                if (a.ap != ap || lo >= a.hi || hi <= a.lo) { continue; }
                if (!a.fence) { return false; }
                if (std::find(f.begin(), f.end(), a.fence) == f.end()) { f.push_back(a.fence); }
            }
        }
        for (const void * x : f) { wait(x); }
        return true;
    }
private:
    static void add(tab & t, const ent & u, int cap) {
        if (t.n >= cap) { std::abort(); }   // "pool range table full"
        t.e[t.n] = u;
        t.e[t.n].tid = std::this_thread::get_id();
        t.e[t.n++].t0 = now_us();
    }
};

// ---- the hot cache: which block an expert may take ----------------------------------------------------------------------------------------------
// A free block (the highest one: prompts borrow the pool from its start, so the experts placed best end at the back), else a block whose cached expert has the lowest
// rank >= 0 (< 0: may not be evicted). Never a block lent to a graph (-2), under the KV zone (-3), with an upload in flight or a streamed expert (busy). Scans only the
// first n_active blocks (the rest lies under the KV rows). best: the rank of the victim, 0 for a free or empty block.
// expert(o, b): the expert layer o caches in block b (< 0: owned and empty); rank(o, e).
struct poolx_pick { int32_t slot = -1, owner = -1; };
template <class PS, class Busy, class Expert, class Rank>
static poolx_pick poolx_pick_slot(const PS & ps, int32_t n_active, Busy busy, Expert expert, Rank rank, double & best) {
    best = 1e300;
    poolx_pick p;
    int32_t top = -1;   // the highest block that is really free: an entry of the free stack can be stale (the block was lent or went under the zone since), never picked
    for (int32_t b : ps.free) { if (b > top && b < (int32_t) ps.owner.size() && ps.owner[b] == -1) { top = b; } }
    if (top >= 0) { p.slot = top; best = 0; return p; }
    for (int32_t b = 0; b < n_active; ++b) {
        const int32_t o = ps.owner[b];
        if (o < -1) { continue; }   // lent, under the KV zone, another class's bytes (-4: a grid block not claimed, llama-moecache-fork.cpp)
        // an empty block has no victim: the owner of an earlier candidate must not stay in the answer. A caller evicts by owner and slot, and an adoption took expert -1 of that
        // owner: a write before its table, and a general protection fault at the next step (Qwen Next, forced prompt mix)
        if (o < 0) { p.slot = b; p.owner = -1; best = 0; return p; }
        if (busy(o, b)) { continue; }
        const int32_t e = expert(o, b);
        if (e < 0) { p.slot = b; p.owner = -1; best = 0; return p; }
        const double r = rank(o, e);
        if (r >= 0 && r < best) { best = r; p.slot = b; p.owner = o; }
    }
    return p;
}

// Moves that keep the experts of blocks [from, to) in VRAM when that range leaves the cache (a prompt's lend from the front, CUDA's room from the top).
// owner[b]: >= 0 a layer, -1 free, < -1 not the cache's (lent, KV zone, CUDA's room, another class's bytes). score[b] for an owned block: >= 0 the expert's score
// (movable), -1 empty, NaN busy (upload in flight, streamed). Sources: owned, movable blocks in the range, hottest first. Destinations: blocks of [0, n_active)
// outside the range, free or empty first (the highest first), then the coldest; a move is made only while the source scores above the block it overwrites, so the range keeps
// only experts colder than everything else and none is lost while a free block exists. Returns (source, destination) pairs.
// (Earlier the destinations were only the blocks behind the range: CUDA's room at the pool's top had none, and evicted the 241 hottest experts
// of Qwen3.6 with 15214 of 25698 blocks free.)
static std::vector<std::pair<int32_t, int32_t>> poolx_move_plan(const std::vector<int32_t> & owner, const std::vector<double> & score, int32_t n_active, int32_t from, int32_t to) {
    struct ent { double sc; int32_t b; };
    std::vector<ent> hot, cold;
    const int32_t nb = std::min<int32_t>(n_active, (int32_t) owner.size());
    for (int32_t b = std::max(0, from); b < std::min<int32_t>(to, (int32_t) owner.size()); ++b) {
        if (owner[b] >= 0 && score[b] >= 0) { hot.push_back({ score[b], b }); }   // NaN and -1 fail the test
    }
    for (int32_t b = 0; b < nb; ++b) {
        if (b >= from && b < to) { continue; }
        if (owner[b] == -1) { cold.push_back({ -1.0, b }); continue; }
        if (owner[b] < -1 || score[b] != score[b]) { continue; }   // not the cache's, or busy
        cold.push_back({ score[b] < 0 ? -1.0 : score[b], b });
    }
    std::stable_sort(hot.begin(),  hot.end(),  [](const ent & a, const ent & b) { return a.sc > b.sc; });
    // among equals the highest block first (pick_slot's order): free blocks taken from the front sat in what every prompt's lend borrows next
    std::stable_sort(cold.begin(), cold.end(), [](const ent & a, const ent & b) { return a.sc < b.sc || (a.sc == b.sc && a.b > b.b); });
    std::vector<std::pair<int32_t, int32_t>> mv;
    for (size_t i = 0; i < hot.size() && i < cold.size() && hot[i].sc > cold[i].sc; ++i) { mv.push_back({ hot[i].b, cold[i].b }); }
    return mv;
}
// New blocks for uploads still queued (not one byte copied) into blocks [from, to) that leave the cache: the free blocks (owner -1) of [0, n_active) outside the
// range, the highest first (pick_slot's order: the experts placed best sit at the back), each once. dst[i] is queued[i]'s new block, -1 for a job outside the
// range or when no free block is left (the range drops that job, as before).
// (Qwen3.6 on one card: CUDA's room grew 80 ms after the boot fill over 241 blocks whose uploads were still queued or not yet published, and
// dropped them all with 15214 of 25698 blocks free: 281 misses on the first request.)
static std::vector<int32_t> poolx_retarget(const std::vector<int32_t> & owner, const std::vector<int32_t> & queued, int32_t n_active, int32_t from, int32_t to) {
    std::vector<int32_t> dst(queued.size(), -1);
    int32_t d = std::min<int32_t>(n_active, (int32_t) owner.size());
    for (size_t i = 0; i < queued.size(); ++i) {
        if (queued[i] < from || queued[i] >= to) { continue; }
        while (--d >= 0 && (owner[d] != -1 || (d >= from && d < to))) {}
        if (d < 0) { break; }
        dst[i] = d;
    }
    return dst;
}

// The picks of one step from one scan. poolx_pick_slot scans every block of the class for each pick: a decode step of Qwen3.8 made 9 to 21 picks of about 40 us
// each (335 to 854 us a token on the thread the card waits for). Between the picks of a step only the picked blocks change (their upload is in
// flight, or they left the free stack) and the ranks of the others stay, so the order of one scan answers every pick as a scan of its own would: a free block of the
// stack first, then the first block of the scan without a cached expert, then the lowest rank, the lower block among equals. cap: how many ranked blocks are kept (a
// step takes no more than its budget); when they run out and blocks were left out, the pick is a scan again (exact, never a guess).
struct poolx_pick_order {
    struct ent { double r; int32_t b, o, e; };
    std::vector<ent>     ranked;   // evictable blocks, the pick order; a block is skipped once it is busy or holds another expert
    std::vector<int32_t> empty;    // blocks without a cached expert, in scan order
    size_t i_ranked = 0, i_empty = 0;
    bool   cut = false;            // more evictable blocks than cap: the list is not all of them
};
template <class PS, class Busy, class Expert, class Rank>
static void poolx_pick_order_make(poolx_pick_order & ord, const PS & ps, int32_t n_active, Busy busy, Expert expert, Rank rank, size_t cap) {
    ord.ranked.clear(); ord.empty.clear();
    ord.i_ranked = ord.i_empty = 0;
    ord.cut = false;
    const auto less = [](const poolx_pick_order::ent & x, const poolx_pick_order::ent & y) { return x.r < y.r || (x.r == y.r && x.b < y.b); };
    for (int32_t b = 0; b < n_active; ++b) {
        const int32_t o = ps.owner[b];
        if (o < -1) { continue; }
        if (o < 0) { ord.empty.push_back(b); continue; }
        if (busy(o, b)) { continue; }
        const int32_t e = expert(o, b);
        if (e < 0) { ord.empty.push_back(b); continue; }
        const double r = rank(o, e);
        if (r < 0) { continue; }
        const poolx_pick_order::ent c = { r, b, o, e };
        if (ord.ranked.size() < cap) {
            ord.ranked.push_back(c);
            std::push_heap(ord.ranked.begin(), ord.ranked.end(), less);   // the highest of the kept ones on top
        } else {
            ord.cut = true;
            if (cap > 0 && less(c, ord.ranked.front())) {
                std::pop_heap(ord.ranked.begin(), ord.ranked.end(), less);
                ord.ranked.back() = c;
                std::push_heap(ord.ranked.begin(), ord.ranked.end(), less);
            }
        }
    }
    std::sort_heap(ord.ranked.begin(), ord.ranked.end(), less);
}
// the pick poolx_pick_slot would make now, from the order (the same busy, expert and rank as at its making)
template <class PS, class Busy, class Expert, class Rank>
static poolx_pick poolx_pick_order_next(poolx_pick_order & ord, const PS & ps, int32_t n_active, Busy busy, Expert expert, Rank rank, double & best) {
    best = 1e300;
    poolx_pick p;
    int32_t top = -1;
    for (int32_t b : ps.free) { if (b > top && b < (int32_t) ps.owner.size() && ps.owner[b] == -1) { top = b; } }
    if (top >= 0) { p.slot = top; best = 0; return p; }
    for (; ord.i_empty < ord.empty.size(); ++ord.i_empty) {
        const int32_t b = ord.empty[ord.i_empty], o = ps.owner[b];
        if (o == -1 || (o >= 0 && !busy(o, b) && expert(o, b) < 0)) { p.slot = b; best = 0; return p; }
    }
    for (; ord.i_ranked < ord.ranked.size(); ++ord.i_ranked) {
        const poolx_pick_order::ent & c = ord.ranked[ord.i_ranked];
        if (ps.owner[c.b] == c.o && !busy(c.o, c.b) && expert(c.o, c.b) == c.e) { p.slot = c.b; p.owner = c.o; best = c.r; return p; }
    }
    return ord.cut ? poolx_pick_slot(ps, n_active, busy, expert, rank, best) : p;
}

// ---- the prompt chain: which blocks of a class a layer's misses may take -------------------------------------------------------------------------
// fn(b, o) for every block that is free (-1), holds a layer's expert (>= 0) or, with grid (staging=0), is another class's bytes the chain may claim (-4). Every block
// of the class, not only the first n_active: a grid block a layer of this pass claimed sits past the home and stays this class's until cls_home, so the layers after
// it must see it as theirs to evict (a K3 4-token call after a 16k prompt: CUDA1's layers each claimed fresh grid blocks and the 26th found 38 for 50 misses, abort).
// Lent (-2), under the KV rows (-3), CUDA's room (POOLX_ROOM) and a stream shadow's (<= POOLX_SHADOW0) are never passed.
template <class PS, class Fn>
static void poolx_chain_scan(const PS & ps, bool grid, Fn fn) {
    for (int32_t b = 0; b < (int32_t) ps.owner.size(); ++b) {
        const int32_t o = ps.owner[b];
        if (o >= -1 || (grid && o == -4)) { fn(b, o); }
    }
}

// classes stay (exact sizes, no padding) and stay gapless: a class is n blocks [0, n) of one size; the KV, the working blocks and a
// neighbour class grow by taking blocks off its tail. poolx_tail_give: the k tail blocks leave the class; a tail expert hotter than the coldest expert
// left inside moves onto it (that one leaves the card), the rest of the tail leaves. heat < 0: an empty block; pinned blocks neither move nor are moved over.
// Returns the moves (from, to) and the evicted blocks; give.n_left = n - k. A pinned tail block stops the give at it (n_left > n - k).
struct poolx_give { std::vector<std::pair<int32_t, int32_t>> moves; std::vector<int32_t> evict; int32_t n_left = 0; };
static inline poolx_give poolx_tail_give(const std::vector<double> & heat, const std::vector<uint8_t> & pin, int32_t k) {
    poolx_give g;
    const int32_t n = (int32_t) heat.size();
    int32_t cut = std::max(0, n - k);
    for (int32_t b = n - 1; b >= cut; --b) { if (pin[(size_t) b]) { cut = b + 1; break; } }   // never past a pinned block
    g.n_left = cut;
    std::vector<int32_t> in;   // destinations inside: unpinned, coldest (empty first) first
    for (int32_t b = 0; b < cut; ++b) { if (!pin[(size_t) b]) { in.push_back(b); } }
    std::stable_sort(in.begin(), in.end(), [&](int32_t x, int32_t y) { return heat[(size_t) x] < heat[(size_t) y]; });
    std::vector<int32_t> out;   // the tail's experts, hottest first
    for (int32_t b = cut; b < n; ++b) { if (heat[(size_t) b] >= 0) { out.push_back(b); } }
    std::stable_sort(out.begin(), out.end(), [&](int32_t x, int32_t y) { return heat[(size_t) x] > heat[(size_t) y]; });
    size_t j = 0;
    for (int32_t b : out) {
        if (j < in.size() && heat[(size_t) b] > heat[(size_t) in[j]]) {
            if (heat[(size_t) in[j]] >= 0) { g.evict.push_back(in[j]); }
            g.moves.push_back({ b, in[j++] });
        } else {
            g.evict.push_back(b);
        }
    }
    return g;
}
// which class gives the next bytes: the one whose coldest unpinned expert has the least heat per byte (an empty block: 0, given first); -1: none can give
static inline int poolx_class_gives(const std::vector<std::vector<double>> & heat, const std::vector<std::vector<uint8_t>> & pin, const std::vector<size_t> & B) {
    int best = -1; double bv = 0;
    for (size_t c = 0; c < heat.size(); ++c) {
        for (size_t b = 0; b < heat[c].size(); ++b) {
            if (pin[c][b]) { continue; }
            const double v = std::max(0.0, heat[c][b]) / (double) B[c];
            if (best < 0 || v < bv) { best = (int) c; bv = v; }
        }
    }
    return best;
}
