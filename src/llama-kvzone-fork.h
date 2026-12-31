// KV zone placement in the expert pool, as templates over the pool type (anything with segs{base,n,B}, tail_end, floor_end, kv_fixed, kv_h, kv_row, kvt, span) so that
// fork/tests/kvzone_fuzz.cpp can drive them with random pool shapes and no GPU. llama-moecache-fork.cpp includes this and wraps it for moe_cache::alias_pool.
#pragma once
#include "llama-passplan-fork.h"    // ppx_fits: how much of a pass has room
#include "llama-poolalloc-fork.h"   // poolx_floor: a ring floor as the reading thread sees it (a trial on its own thread)
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

template <class P> static size_t kvz_bmax(const P & ap) {
    size_t b = 0;
    for (const auto & sg : ap.segs) { b = std::max<size_t>(b, sg.B); }
    return b;
}

// Is an occupied cell of a sliding-window cache free again? Only behind the window of ALL its users: users who share the start of a prompt share its cells
// (llama_memory_seq_cp), and one of them may still stand at the start while another is far ahead. masked(cell's position, next position of the user)
template <class CELLS, class MASKED> static bool kvz_behind_windows(const CELLS & cells, uint32_t idx, uint32_t n_seq, int32_t back, MASKED masked) {
    if (cells.is_empty(idx)) { return false; }
    const auto & set = cells.seq_get_all(idx);
    for (uint32_t s = 0; s < n_seq; ++s) {
        if (set.test(s) && !masked(cells.pos_get(idx), std::max(cells.seq_pos_max(s) + 1 - back, 0))) { return false; }
    }
    return true;
}

// The zone's bytes, one place for every caller. Earlier about 15 places worked out kv_start + kv_fixed + cells x kv_row or the padded cells by
// hand; a rule fixed in one copy and missed in the next is how layout bugs got in.
// bytes of a zone that backs `cells` growing cells: the fixed records first, then one combined row per cell
template <class P> static size_t kvz_bytes(const P & ap, size_t cells) { return ap.kv_fixed + cells * ap.kv_row; }
// the fixed records (sliding-window rings) at a horizon of h cells ((size_t) -1: full size, for plans). A pool type whose fixed part does not grow keeps
// kv_fixed; the expert pool overloads this (llama-moecache-fork.cpp): its rings grow with the zone up to their full size
// (Ergo's ring held 1.65 + 1.52 GiB from the first token)
// one ring at a horizon of h cells: its rows the zone backs (never past its own cells_max), on a 256-byte edge
static inline size_t kvz_ring_bytes(size_t h, size_t cells_max, size_t row) { return ((h < cells_max ? h : cells_max) * row + 255) / 256 * 256; }
template <class P> static size_t kvz_fixed_at(const P & ap, size_t /*h*/) { return ap.kv_fixed; }
// bytes of a zone with a horizon of h cells: the fixed records at that horizon, then h combined rows
template <class P> static size_t kvz_zone_bytes(const P & ap, size_t h) { return kvz_fixed_at(ap, h) + h * ap.kv_row; }
// where growing row `cell` starts in the pool buffer (cell = a count of cells: the end of that many rows)
template <class P> static size_t kvz_row_at(const P & ap, size_t cell) { return ap.kv_start + kvz_bytes(ap, cell); }
// the end of the zone as laid out (its horizon, kv_h cells)
template <class P> static size_t kvz_end(const P & ap) { return kvz_row_at(ap, ap.kv_h); }
// Does a layout change of the KV zone stop the reuse of a graph built before? A graph keeps the views it was built with, so any change of the zone's start OR of
// its size does (the draft's zone grown in place, same start, over expert blocks behind it: the reused graph's row write ran with the old extent, "illegal memory
// access" in k_set_rows on the second card 0.1-0.3 s later, Qwen3.8 + MTP draft on 2 x 3090; graph reuse off passed). A moved record alone missed it.
static inline bool kvz_layout_changed(size_t lo, size_t lo_old, size_t h, size_t h_old) { return lo != lo_old || h != h_old; }
// the cells the attention reads while `cells` are in use: rounded up to the pad (flash attention reads whole pads), at most `cap`
static inline size_t kvz_read_cells(size_t cells, size_t pad, size_t cap = (size_t) -1) {
    pad = pad > 0 ? pad : 1;
    return std::min((cells + pad - 1) / pad * pad, cap);
}
// Several users (sequences) share the zone when their cells are in one store (--kv-unified): the zone counts cells, not whose they are. Separate stores of a
// fixed size each (streams) cannot grow in it
static inline bool kvz_users_ok(uint32_t n_seq_max, bool one_store) { return n_seq_max <= 1 || one_store; }
// The cells a call of n tokens can reach. `end`: the highest cell in use + 1, `used`: the cells in use. A user who left leaves free cells between those of the
// others; the search takes the lowest free cells first (kvz_search_from), so a call only grows the zone by what those cannot hold
static inline size_t kvz_call_end(size_t end, size_t used, size_t n) { return std::max(end, used + n); }
// where that search starts: at cell 0 while a free cell lies between used ones, else behind the last one (nothing to scan for an answer token)
static inline uint32_t kvz_search_from(uint32_t end, uint32_t used) { return used < end ? 0 : end; }
// whether a context's KV can be the record that grows in the pool: flash attention, one store for all users, K and V of one type, the KV on the cards. The layer fit asks the
// same before the context exists: a KV that grows is not reserved, so a -c given by the user is no reason to leave layers in RAM
static inline bool kvz_grows(bool flash_off, uint32_t n_seq_max, bool one_store, bool same_type, bool on_cards) {
    return !flash_off && kvz_users_ok(n_seq_max, one_store) && same_type && on_cards;
}
// a context made beside one whose KV grows, neither for the pool nor as a draft, with a size of its own (the second stage of a song model): it lives for one answer and has rows
// before its first call. A plain store of that size, not a second growing record with the model's maximum and no memory yet
static inline bool kvz_beside(bool one_grows, bool pool, bool draft, uint32_t n_ctx) { return one_grows && !pool && !draft && n_ctx > 0; }
// the cells of the store without -c: each user may reach the model's maximum, all of them together what the cards' free VRAM holds (`fit`; every cell costs 52 bytes of RAM
// whether it is used or not), and one user alone always the maximum. OLMoE's 4 users shared its 4096 cells
static inline uint32_t kvz_store_cells(uint32_t n_ctx_train, uint32_t n_seq_max, uint64_t fit) {
    return (uint32_t) std::max<uint64_t>(n_ctx_train, std::min<uint64_t>({ (uint64_t) n_ctx_train * std::max<uint32_t>(1, n_seq_max), fit, UINT32_MAX / 256 * 256 }));
}
// The cells the zone backs for an answer call. `need`: the cells the call itself needs, in whole pads; `wide`: the cells its graph reads (rounded up to the
// answer's pad, llama-kvpad-fork.h). The wide count, whole, whenever the card can hold it: between the experts' floor and the least this graph borrows (`lend`,
// on a block edge) with the rings behind it. Where earlier calls left the zone does not count: it moves when it must (a copy on the card, once per pad).
// It took the wide rows only when they fitted without a move, or a part of them, so the width an answer token read followed the zone's history: request 1 of a
// server read 14592 cells where request 2 read 14848, the attention rounds each width differently, and a prompt asked twice got two texts (Qwen3.8 27B and
// Gemma 4 31B on two RTX 3090: they part after about 590 tokens; stock and the last release give the same text twice).
static inline size_t kvz_answer_cells(size_t need, size_t wide, size_t floor, size_t lend, size_t rings, size_t row) {
    return wide > need && floor > lend + rings + wide * row ? wide : need;
}
// The cells the zone is laid out with for a call. `laid`: the cells it keeps (0: it may shrink); `eff`: the cells the call needs (kvz_answer_cells for an answer);
// at most the record's `cells_max` and the `hard` cells that fit behind the lend in front of the experts' floor. In one place for the engine and its test: the
// engine took the larger of `laid` and `eff` before the answer's wide count was known, so the zone never got it
static inline size_t kvz_zone_cells(size_t laid, size_t eff, size_t cells_max, size_t hard) {
    return std::min({ std::max(laid, eff), cells_max, hard });
}
// the cells the zone can hold in whole pads: behind the least lend and the fixed part (the rings at full size), in front of `floor`. The KV's slot limit
static inline size_t kvz_slot_cells(size_t floor, size_t lend, size_t fixed, size_t cell_b, size_t pad) {
    pad = pad > 0 ? pad : 1;
    return cell_b > 0 && floor > lend + fixed ? (floor - lend - fixed) / cell_b / pad * pad : 0;
}
// the rows a sliding-window ring is laid out with for a call: the most rows the call can reach (reach: its rows in use or the window plus the call's tokens,
// find_slot from cell 0), padded as the attention reads them, never past the ring; never fewer than laid out now unless the zone may shrink (a call's start)
static inline size_t kvz_ring_want(size_t reach, size_t laid, size_t pad, size_t cap, bool shrink) {
    const size_t need = kvz_read_cells(reach, pad, cap);
    return shrink ? need : std::max(need, std::min(laid, cap));
}
// a call's start may shrink the zone: only when the bytes it gives back have a taker. While the cache holds at least that many free bytes (no expert is
// waiting for a block), a shrink only moves the rows and every graph built before reads the old place: they are all built again, and the next long prompt
// grows the zone back with another move (Inkling 2 Mini 16k: rings 2730 -> 210 MiB after each prompt with 6430 of 9502 blocks free)
static inline bool kvz_shrink_pays(size_t free_bytes, size_t release_bytes) {
    return release_bytes > 0 && free_bytes < release_bytes;
}

// The block edges of the pool: every class is a run of blocks of its own size, the classes back to back. A lend ends on the edge at or after its last byte and
// the KV zone starts on one (the blocks under each are whole); these two give the edge at or after x and at or before x (x itself past the blocks).
template <class P> static size_t kvz_block_ceil(const P & ap, size_t x) {
    for (const auto & sg : ap.segs) {
        const size_t end = sg.base + (size_t) sg.n * sg.B;
        if (sg.B > 0 && x > sg.base && x < end) { return sg.base + (x - sg.base + sg.B - 1) / sg.B * sg.B; }
    }
    return x;
}
template <class P> static size_t kvz_block_floor(const P & ap, size_t x) {
    for (const auto & sg : ap.segs) {
        const size_t end = sg.base + (size_t) sg.n * sg.B;
        if (sg.B > 0 && x > sg.base && x < end) { return sg.base + (x - sg.base) / sg.B * sg.B; }
    }
    return x;
}

// Where a KV zone may lie: [lo_min, floor_end), its start rounded up to `round`, over blocks of any size class (the classes lie back to back, nothing between them:
// the device tables mark uncached experts -1 and the kernels skip them, so no class keeps a zero block). Earlier each class ended in a zero block the zone
// had to avoid, which cut the pool into one gap per class: MiMo-V2.6-Flash's 3 GiB sliding-window part fitted none of its 9 classes on the x4 card behind an 11 GiB
// lend, with 9.5 GiB of the pool behind it. One walk for every question about where the zone fits (a rule fixed in one copy was once missing in the next, MiMo
// 12k, OLMoE 185 MiB pool). floor_end: every size class keeps one layer's experts behind the lend and the zone (no staging, the prompt
// chain must always fit); tail_end without a floor.
template <class P> static std::vector<std::pair<size_t, size_t>> kvz_gaps(const P & ap, size_t lo_min, size_t round) {   // round > 1: the start on a block edge
    std::vector<std::pair<size_t, size_t>> out;
    const size_t g0 = round > 1 ? kvz_block_ceil(ap, lo_min) : lo_min;
    if (poolx_floor(ap) > g0) { out.push_back({ g0, poolx_floor(ap) }); }
    return out;
}

// what the compute alias could lend if the KV zone moved behind the graph: the end of the pool less the zone (fixed part and max(cells laid out, min_cells) rows),
// down to the block edge the zone then starts on: the largest lend end (a lend ends on a block edge, poolx_lend_round). A pool without a zone (the KV in its
// own buffer: kv-tail=0, kv-token-major=0) lends up to the floor too, never into the stream's ring reserve behind it: its span let a 7936-token pass take 808
// of class 0's 938 blocks in front of the tail and leave 130 for a layer of 512 ("cstream: layer 0 finds too few blocks", Qwen3.8 at 8 GiB)
template <class P> static size_t kvz_lend_potential(const P & ap, size_t min_cells) {
    if (ap.kvt.empty()) { return poolx_floor(ap) > 0 ? std::min(ap.span, poolx_floor(ap)) : ap.span; }   // floor_end 0: no ring set (no stream), the whole span
    const size_t bmax = std::max<size_t>(1, kvz_bmax(ap)), zone = kvz_zone_bytes(ap, std::max<size_t>(ap.kv_h, min_cells));
    size_t best = 0;
    for (const auto & g : kvz_gaps(ap, 0, bmax)) {
        if (g.second >= g.first + zone) { best = std::max(best, kvz_block_floor(ap, g.second - zone)); }
    }
    return best;
}

// the most growing cells the largest gap behind lo_min can hold (after the fixed part)
template <class P> static size_t kvz_gap_fit(const P & ap, size_t bmax, size_t lo_min, size_t row, size_t F_in = (size_t) -1) {
    size_t best = 0;
    for (const auto & g : kvz_gaps(ap, lo_min, bmax)) {
        const size_t F = F_in != (size_t) -1 ? F_in : kvz_fixed_at(ap, (size_t) -1);   // the rings as given, else at full size (a plan)
        if (row > 0 && g.second > g.first + F) { best = std::max(best, (g.second - g.first - F) / row); }
    }
    return best;
}

// start of a zone of `size` bytes in the gap nearest to `want` (block-aligned, behind lo_min), or (size_t) -1 when no gap holds it
template <class P> static size_t kvz_gap_place(const P & ap, size_t bmax, size_t lo_min, size_t want, size_t size) {
    size_t best = (size_t) -1, bestd = (size_t) -1;
    for (const auto & g : kvz_gaps(ap, lo_min, bmax)) {
        if (g.second < g.first + size) { continue; }
        const size_t s = std::min(std::max(kvz_block_ceil(ap, want), g.first), kvz_block_floor(ap, g.second - size));
        if (s < g.first) { continue; }
        const size_t d = s > want ? s - want : want - s;
        if (d < bestd) { bestd = d; best = s; }
    }
    return best;
}

// the layout's invariants: nullptr when they hold, else what is broken. The zone lies in one gap (so over no zero block), behind the lend, inside the pool.
template <class P> static const char * kvz_bad(const P & ap, size_t lend_end) {
    if (ap.kv_h == 0 && ap.kv_fixed == 0) { return nullptr; }   // as poolx_kv_on: a zone of rings only is a zone
    const size_t lo = ap.kv_start, hi = kvz_end(ap);
    if (hi > ap.tail_end)   { return "zone ends past the pool"; }
    if (hi > poolx_floor(ap))  { return "zone ends inside the experts' floor (one layer per size class)"; }
    if (lo < lend_end)      { return "zone starts inside the lend"; }
    for (const auto & g : kvz_gaps(ap, 0, 1)) { if (lo >= g.first && hi <= g.second) { return nullptr; } }
    return "zone is not inside the expert blocks";
}

// The block owners agree with the zone of the region map (poolx_regions): every block of every class that [lo, hi) overlaps is the zone's (-3), and no other block
// is. nullptr when they agree, else what differs, the first such block in *cls / *blk. owner_of(pcls, b): the block's owner. kv_zone_commit checks it after every
// change of the zone (bug-log 38: the zone's place, its blocks and its views were written by three movers, each by hand).
template <class P, class OWN> static const char * kvz_owners_bad(const P & ap, size_t lo, size_t hi, OWN owner_of, int32_t * cls, int32_t * blk) {
    for (const auto & sg : ap.segs) {
        for (int32_t b = 0; b < sg.n; ++b) {
            const size_t b0 = sg.base + (size_t) b * sg.B, b1 = b0 + sg.B;
            const bool in = lo < hi && b0 < hi && b1 > lo;
            const bool z = owner_of(sg.pcls, b) == -3;
            if (in != z) { *cls = sg.pcls; *blk = b; return in ? "a block under the zone is not the zone's" : "a block outside the zone is still the zone's"; }
        }
    }
    return nullptr;
}

// The most cells (whole pads, at most cap) a monotone fit admits: fits(c) holds up to some c and fails past it (the lend grows with c, the gap behind it
// shrinks). Bisection over pads; 0 when not even one pad fits (the caller logs it: a slot limit of 0 refuses every pass, "n_tokens > size = 0").
template <class F> static size_t kvz_bisect_cells(size_t cap, size_t pad, F fits) {
    if (pad == 0) { return 0; }
    size_t lo = 0, hi = cap / pad;   // in pads: lo fits (0 cells), hi is the advertised limit
    while (lo < hi) {
        const size_t mid = (lo + hi + 1) / 2;
        if (fits(mid * pad)) { lo = mid; } else { hi = mid - 1; }
    }
    return lo * pad;
}

// The largest prompt pass (tokens) whose graph still leaves the zone for the whole prompt: the lend is mirror_b (the dense split's copies) + a + b * tokens (graph and
// scratch), and it ends on the block edge at or after that (poolx_lend_round); the zone is the prompt's rows rounded up to the attention's pad. The potential is a block
// edge, so a lend ends at or before it exactly when its bytes do: no extra blocks. The least pass: KVZ_LEAST_PASS below. See pp_cap_to_pool.
// The least prompt pass: the smallest graph the first start's calibration measures (llama-context.cpp, sizes 64..512), so no pass below it has a measured size
// to stand on. One name for every site that clamps to it (pass cap, kv-tail cap, the floor fallback).
static constexpr unsigned KVZ_LEAST_PASS = 64;

template <class P> static unsigned kvz_pass_cap(const P & ap, size_t n_prompt, unsigned ub, double a, double b, size_t pad, size_t mirror_b) {
    if (b <= 0.0) { return ub; }
    const size_t rows = kvz_read_cells(std::max<size_t>(n_prompt, ap.kv_h), pad);
    const double room = (double) kvz_lend_potential(ap, rows) - (double) mirror_b;
    return std::min(ub, std::max<unsigned>(KVZ_LEAST_PASS, (unsigned) ppx_fits({ a, b }, room, UINT32_MAX, 32)));   // open: the 32-token step is not derived yet (todo.md, constants audit)
}

// A staging range for a KV retype: the longest run of whole blocks of one size class, at most `cap` bytes, either between the lend's end (`from`) and the zone, or
// past the zone (`zend`, the larger of the old and new extents) up to the experts' floor. Never a class's zero block (segs end before it). Bug 317: on a cold start
// the zone sits about 10 MiB from the pool start, no whole block is in front of it, and the first request's retype failed; past the zone there are plenty.
template <class P> static bool kvz_stage_range(const P & ap, size_t from, size_t zend, size_t cap, size_t & lo, size_t & hi) {
    lo = hi = 0;
    const std::pair<size_t, size_t> win[2] = { { from, ap.kv_start }, { std::max(from, zend), poolx_floor(ap) } };
    for (const auto & w : win) {
        for (const auto & sg : ap.segs) {
            const size_t c0 = std::max(sg.base, w.first), c1 = std::min(sg.base + (size_t) sg.n * sg.B, w.second);
            if (c1 <= c0 || sg.B == 0) { continue; }
            const size_t b0 = sg.base + (c0 - sg.base + sg.B - 1) / sg.B * sg.B;
            if (b0 >= c1) { continue; }
            const size_t len = std::min<size_t>((c1 - b0) / sg.B * sg.B, cap / sg.B * sg.B);
            if (len > hi - lo) { lo = b0; hi = b0 + len; }
        }
    }
    return hi > lo;
}
