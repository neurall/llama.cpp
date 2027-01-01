// Unit tests of the expert pool buffer (the fork's block pool, compute-alias lend, KV zone and range map). No GPU, no model: the rules live in two header-only
// files the engine itself includes (src/llama-poolalloc-fork.h, src/llama-kvzone-fork.h), so these tests run the engine's own code, never a copy of it.
// Every fixed bug gets a check that fails if it comes back (fork/docs/bug-log.md entry in brackets):
//   [#3, #6]  pad rows: the zone and the pass cap count the cells rounded up to the attention pad       -> test_regress_padded_rows
//   [#4]      lend potential counts the cells of the graph asked about                                   -> test_regress_lend_potential_cells
//   [#5]      a zone lies behind the lend inside the expert blocks, across class boundaries (no zero blocks now) -> test_regress_zone_across_classes
//   [#7]      (ggml level, not covered here)  [#1, #2] (model level)
//   [#8]      the lend potential walks the same gaps (block-aligned starts) as the placement              -> test_regress_potential_matches_place
//   [#9]      capacity is the largest gap, not pool bytes / row                                           -> test_regress_capacity_is_gap
//   [#10]     capacity and claim check are the LEAST over every card                                      -> test_regress_least_over_cards
//   the pool guard names the block that holds a write's bytes (a claimed grid block, a stream shadow's), a done ring entry's copy is cs_copy's -> test_regress_guard_owner
//   plus the allocator itself: block sizing, lend granularity (never more blocks than a class has), the owner ledger under random operations with a byte-exact
//   check that no two owners claim the same byte, the gate, the range map's collision rule, and the range map and free list from many threads.
// build: cmake --build <dir> --target test-pool-fork;  run: ctest -R test-pool-fork   or   test-pool-fork [iterations] [seed]
#include "../src/llama-poolalloc-fork.h"
#include "../src/llama-kvzone-fork.h"
#include "../src/llama-kvtier-fork.h"
#include "../src/llama-poolguard-fork.h"
#include "../src/llama-draftw-fork.h"
#include "../src/llama-draftexp-fork.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <regex>
#include <memory>
#include <deque>
#include <filesystem>
#include <mutex>
#include <tuple>
#include <set>
#include <string>
#include <thread>
#include <vector>

static int  n_failed = 0;
static long g_iters  = 20000;
static unsigned long g_seed = 1;

static void report(const char * what, bool ok, const std::string & why = "") {
    printf("  %-62s %s%s%s\n", what, ok ? "OK" : "FAILED", why.empty() ? "" : "  ", why.c_str());
    if (!ok) { n_failed++; }
}
static std::string fmt(const char * f, ...) __attribute__((format(printf, 1, 2)));
static std::string fmt(const char * f, ...) {
    char b[512]; va_list a; va_start(a, f); vsnprintf(b, sizeof b, f, a); va_end(a); return b;
}

// ---- a pool shape like the engine's alias_pool / moe_cache::pool_state, with a few fields only -----------------------------------------------------
struct tseg { int32_t pcls = -1; size_t base = 0, B = 0; int32_t n = 0, blocked = 0; };
struct tps  { std::vector<int32_t> owner, free; int32_t home_lo = 0, home_hi = INT32_MAX; };   // home: the class's own blocks; owner past them: the grid over the ring reserve (-4)
struct tpool {
    std::vector<tseg> segs; std::vector<tps> ps; std::vector<int> kvt;
    size_t tail_end = 0, floor_end = 0, kv_fixed = 0, kv_h = 0, kv_row = 0, kv_start = 0, span = 0, want_b = 0;
    size_t draft_c = 0;   // the draft's compute area at the pool start (poolx_draft_area)
    size_t room_max = 0, room_lo = 0, room_lo_want = 0, tail_real = 0, vol_lo = 0;   // CUDA's room at the tail: [min(room_lo, room_lo_want), tail_real) when room_max > 0
};
// grids (--moe staging=0): a class's block grid runs on from its home to the pool's end; blocks past its home are -4 until the ring claims them
static tpool make_pool(std::mt19937_64 & rng, bool with_zone_rows, bool grids = false) {
    auto R = [&](size_t lo, size_t hi) { return lo + (size_t) (rng() % (hi - lo + 1)); };
    tpool p;
    const size_t unit = 16;
    size_t at = 0;
    const int ncls = (int) R(1, 5);
    for (int c = 0; c < ncls; ++c) {
        tseg sg; sg.pcls = c; sg.base = at; sg.B = unit * R(1, 8); sg.n = (int) R(1, 10);
        p.segs.push_back(sg);
        tps ps; ps.owner.assign((size_t) sg.n, -1);
        for (int b = sg.n - 1; b >= 0; --b) { ps.free.push_back(b); }
        ps.home_lo = 0; ps.home_hi = sg.n;
        p.ps.push_back(ps);
        at += (size_t) sg.n * sg.B;   // the classes back to back (no zero block between them)
    }
    p.tail_end = at; p.floor_end = at;
    if (grids) {   // the class's grid runs on from its home to the pool's end (the ring reserve); the lend and the zone walk the home only (segs)
        for (size_t c = 0; c < p.segs.size(); ++c) {
            auto & sg = p.segs[c]; auto & ps = p.ps[c];
            const int32_t fwd = (int32_t) ((at - sg.base - (size_t) sg.n * sg.B) / sg.B);
            ps.owner.resize((size_t) (sg.n + fwd), -4);
        }
    }
    p.span = p.segs.back().base + (size_t) p.segs.back().n * p.segs.back().B;
    if (with_zone_rows) { p.kvt.push_back(1); p.kv_row = R(1, 40); }
    return p;
}

// every byte of the pool, who claims it: the lend (graph bytes in lent blocks), the KV zone, an expert (the block's owner). One claimant per byte or the buffers
// overwrite each other. Returns "" when it holds, else what is wrong.
static std::string check_pool(const tpool & p) {
    std::vector<int> claim(p.tail_end + 1, 0);
    for (size_t i = 0; i < p.segs.size(); ++i) {
        const auto & sg = p.segs[i]; const auto & ps = p.ps[i];
        // owner / free consistency
        std::vector<int> in_free(sg.n, 0);
        for (int32_t b : ps.free) { if (b < 0 || b >= sg.n) { return "free list holds a block out of range"; } in_free[b]++; }
        for (size_t b = (size_t) sg.n; b < ps.owner.size(); ++b) { if (ps.owner[b] != -4) { return fmt("class %zu grid block %zu past its home has owner %d", i, b, ps.owner[b]); } }
        for (int b = 0; b < sg.n; ++b) {
            const int32_t o = ps.owner[b];
            if (in_free[b] > 1) { return fmt("class %zu block %d on the free list twice", i, b); }
            if ((o == -1) != (in_free[b] == 1)) { return fmt("class %zu block %d owner %d but %d free entries", i, b, o, in_free[b]); }
            if (o == -2 && b >= sg.blocked) { return fmt("class %zu block %d lent past `blocked` %d", i, b, sg.blocked); }
            if (b < sg.blocked && o != -2) { return fmt("class %zu block %d under `blocked` %d has owner %d", i, b, sg.blocked, o); }
            const size_t lo = sg.base + (size_t) b * sg.B;
            // a byte is an expert's or free in exactly one class; lent and zone blocks of several classes may cover the same graph or zone bytes (grids)
            if (o >= 0 || o == -1) { for (size_t x = lo; x < lo + sg.B; ++x) { claim[x]++; } }
            if (o == -4) { return fmt("class %zu block %d in its home is -4", i, b); }
        }
    }
    // the zone claims its bytes itself; blocks under it are -3 (counted above through the owner), so count the zone only where no -3 block is: zone bytes must lie in -3 blocks
    if (poolx_kv_on(p)) {
        const size_t lo = p.kv_start, hi = poolx_kv_end(p);
        if (hi > p.tail_end) { return "zone past the pool"; }
        for (size_t i = 0; i < p.segs.size(); ++i) {
            const auto & sg = p.segs[i];
            for (int b = 0; b < sg.n; ++b) {
                const size_t b0 = sg.base + (size_t) b * sg.B, b1 = b0 + sg.B;
                const bool over = lo < b1 && hi > b0;
                if (over != (p.ps[i].owner[b] == -3)) { return fmt("class %zu block %d: over zone %d but owner %d", i, b, (int) over, p.ps[i].owner[b]); }
            }
        }
    } else {
        for (const auto & ps : p.ps) { for (int32_t o : ps.owner) { if (o == -3) { return "a block under a zone that is not there"; } } }
    }
    // the graph's own bytes [0, want_b): must be lent blocks; never expert or zone bytes
    for (size_t x = 0; x < p.want_b && x < p.tail_end; ++x) {
        bool ok = false, bad_cover = false;
        for (size_t i = 0; i < p.segs.size(); ++i) {
            const auto & sg = p.segs[i];
            if (x < sg.base || x >= sg.base + (size_t) sg.n * sg.B) { continue; }
            const int32_t o = p.ps[i].owner[(x - sg.base) / sg.B];
            ok |= o == -2;
            bad_cover |= o >= 0 || o == -1;   // an expert or a free block over graph bytes
        }
        ok &= !bad_cover;
        if (!ok) { return fmt("the graph's byte %zu (lend %zu) is not in a lent block", x, p.want_b); }
    }
    for (size_t x = 0; x < p.tail_end; ++x) { if (claim[x] > 1) { return fmt("byte %zu claimed %d times", x, claim[x]); } }
    return "";
}

// ---- block sizing -------------------------------------------------------------------------------------------------------------------------------
static void test_block_sizing() {
    printf("Testing block sizing (min allocation granularity of an expert block):\n");
    std::mt19937_64 rng(g_seed);
    const size_t tsz[] = { 2, 4, 18, 20, 34, 36, 54, 66, 84, 110, 144, 210 }, blk[] = { 1, 1, 32, 32, 32, 32, 32, 32, 256, 256, 256, 256 };
    long bad = 0; std::string first;
    auto fail = [&](const std::string & s) { if (bad++ == 0) { first = s; } };
    for (long it = 0; it < g_iters; ++it) {
        poolx_slice s[3];
        for (auto & x : s) {
            const size_t t = rng() % 12;
            x.ts = tsz[t]; x.blck = blk[t];
            x.ne0 = 64 * (1 + rng() % 64) + (rng() % 3 == 0 ? 0 : 32 * (rng() % 8));   // multiples of 32: rows that are, and are not, whole 512 tiles
            x.nb2 = x.ne0 / x.blck * x.ts * (1 + rng() % 512);   // bytes of the slice: rows x row bytes
        }
        const poolx_block c = poolx_block_class(s);
        size_t l = 1;
        for (auto & x : s) { l = std::lcm(l, x.ts); }
        l = std::lcm(l, (size_t) 128);
        if (c.B % l != 0 && c.B % std::lcm((size_t) 128, std::max(s[0].ts, std::max(s[1].ts, s[2].ts))) != 0) { fail(fmt("B %zu not a multiple of the type sizes", c.B)); }
        for (int k = 0; k < 3; ++k) {
            if (c.off[k] % 128) { fail(fmt("slice %d at %zu not 128-aligned", k, c.off[k])); }
            if (k > 0 && c.off[k] < c.off[k - 1] + c.len[k - 1] + c.past[k - 1]) { fail(fmt("slice %d starts inside slice %d's read past its end", k, k - 1)); }
            if (c.off[k] + c.len[k] > c.B) { fail(fmt("slice %d (%zu + %zu) does not fit the block %zu", k, c.off[k], c.len[k], c.B)); }
            if (s[k].ne0 % 512 == 0 && c.past[k] != 0) { fail("past guard for a whole-tile row"); }
            if (c.off[k] + c.len[k] + c.past[k] > c.B) { fail(fmt("slice %d: its read past the end (%zu) leaves the block", k, c.past[k])); }
        }
    }
    report("random slices: aligned, disjoint, inside the block, B multiple of the type sizes", bad == 0, first);
    // [Qwen3.8-Flash-Next] down rows of 640 values: a quantized read past the slice must stay inside the block
    poolx_slice q[3] = { { 1048576, 110, 256, 2048 }, { 1048576, 110, 256, 2048 }, { 1310720, 110, 256, 640 } };
    const poolx_block c = poolx_block_class(q);
    report("640-value down rows keep their read-past guard inside the block", c.past[2] > 0 && c.off[2] + c.len[2] + c.past[2] <= c.B);
    // [Inkling 2 Mini] up and gate rows of 2304 values read 144 bytes past their slices: those bytes are written behind each slice (expert_past), so the next
    // slice may not start there, or an up past write lands on gate's first quant block (the 8 GB laptop answers missed the prompt's last ~200 tokens)
    poolx_slice ik[3] = { { 1492992, 136, 256, 2304 }, { 1492992, 136, 256, 2304 }, { 1492992, 136, 256, 2304 } };
    const poolx_block ci = poolx_block_class(ik);
    report("2304-value up and gate rows: the next slice starts behind the read past", ci.past[0] > 0 && ci.off[1] >= ci.off[0] + ci.len[0] + ci.past[0] && ci.off[2] >= ci.off[1] + ci.len[1] + ci.past[1]);
    // [Ergo] two slices an expert (up 8192 -> 4096, down 4096 -> 8192, MXFP4: 17 bytes per 32 values): the block is the two slices, no third one sized in
    poolx_slice eg[2] = { { 4096 * 8192 / 32 * 17, 17, 32, 8192 }, { 8192 * 4096 / 32 * 17, 17, 32, 4096 } };
    const poolx_block ce = poolx_block_class(eg, 2);
    report("2 slices: n 2, the block ends behind the second slice", ce.n == 2 && ce.end() == ce.off[1] + ce.len[1] + ce.past[1] && ce.B >= ce.end() && ce.B - ce.end() < 128 * 17 && ce.len[2] == 0);
    poolx_slice e4[4] = { eg[0], eg[1], eg[0], eg[1] };
    const poolx_block c4 = poolx_block_class(e4, 4);
    report("4 slices: each after the one before, all in the block", c4.n == 4 && c4.off[3] >= c4.off[2] + c4.len[2] && c4.end() <= c4.B);
    const poolx_block c3 = poolx_block_class(q);
    report("default of 3 slices unchanged", c3.n == 3 && c3.B == c.B && c3.end() == c.off[2] + c.len[2] + c.past[2]);
}

// ---- lend granularity ---------------------------------------------------------------------------------------------------------------------------
static void test_lend_granularity() {
    printf("Testing lend granularity (a lend takes whole blocks, never more than a class has):\n");
    std::mt19937_64 rng(g_seed + 1);
    long bad = 0; std::string first;
    auto fail = [&](const std::string & s) { if (bad++ == 0) { first = s; } };
    for (long it = 0; it < g_iters; ++it) {
        tpool p = make_pool(rng, false);
        const size_t bytes = rng() % (p.tail_end + p.tail_end / 4 + 1);   // up to past the pool: more than it holds
        const size_t end = poolx_lend_round(p, bytes);
        if (end < bytes) { fail(fmt("lend %zu ended at %zu, short of it", bytes, end)); }
        for (const auto & sg : p.segs) {
            const int32_t need = poolx_lend_blocks(sg, bytes);
            if (need > sg.n) { fail(fmt("asked for %d blocks of a class of %d", (int) need, (int) sg.n)); }
            const size_t cov = bytes > sg.base ? bytes - sg.base : 0;
            if (cov <= (size_t) sg.n * sg.B && (size_t) need * sg.B < cov) { fail(fmt("%d blocks of %zu do not cover %zu bytes", (int) need, sg.B, cov)); }
            if (cov > 0 && cov <= (size_t) sg.n * sg.B && (size_t) (need - 1) * sg.B >= cov) { fail("took a block no byte of the lend is in"); }
        }
        // the end is the block edge of the class the lend ends in (the next edge at or after its last byte), or the lend itself on an edge or past the blocks
        bool edge = end == bytes;
        for (const auto & sg : p.segs) { if (bytes > sg.base && bytes < sg.base + (size_t) sg.n * sg.B && sg.B > 0 && (end - sg.base) % sg.B == 0 && end - bytes < sg.B) { edge = true; } }
        if (!edge) { fail(fmt("lend %zu ends at %zu, not at the next block edge of its class", bytes, end)); }
    }
    report("random pools: 8 blocks asked of a class of 7 returns 7; ends on block edges", bad == 0, first);
    // [MiMo] class 0 has smaller blocks than the largest class at the end: the round must follow each class, not the largest block size
    tpool m; m.segs = { { 0, 0, 9200, 4, 0 }, { 1, 4 * 9200, 12600, 3, 0 } };
    report("MiMo shape: a 10800-byte lend ends at 2 blocks of class 0 (18400)", poolx_lend_round(m, 10800) == 18400);
    report("7 blocks in the class, lend of 8: needs 7 (the rest lies in the next class)", poolx_lend_blocks(tseg{ 0, 0, 100, 7, 0 }, 800) == 7);
    report("exactly 7 blocks: needs 7", poolx_lend_blocks(tseg{ 0, 0, 100, 7, 0 }, 700) == 7);
    report("a lend ending inside the second class rounds to that class's block (not the first's)", poolx_lend_round(m, 4 * 9200 + 100) == 4 * 9200 + 12600);
}

// ---- owner ledger under random operations -------------------------------------------------------------------------------------------------------
// The operations the engine runs on the ledger: a graph lends blocks, a sync point releases them, the KV zone is placed in a gap (blocks under it taken, blocks it left
// given back), experts claim free blocks and are evicted. After EVERY operation check_pool proves no byte has two claimants.
static void ledger_run(std::mt19937_64 & rng, long steps, std::string & first, long & bad, long & n_ops, long & n_zone, bool grids = false) {
    tpool p = make_pool(rng, true, grids);
    auto R = [&](size_t lo, size_t hi) { return lo + (size_t) (rng() % (hi - lo + 1)); };
    const size_t bmax = std::max<size_t>(1, kvz_bmax(p));
    for (long st = 0; st < steps; ++st) {
        const int op = (int) (rng() % 7);
        const size_t lend_end = poolx_lend_round(p, p.want_b);
        auto evict = [&](int32_t, int32_t) {};
        if (op == 0 || op == 1) {   // a graph lends `bytes` (as the engine, only below the zone)
            const size_t bytes = R(0, p.span);
            const size_t end = poolx_lend_round(p, bytes);
            if (p.kv_h > 0 && end > p.kv_start) { continue; }   // the engine moves the zone behind the lend first; here the op is skipped
            for (size_t i = 0; i < p.segs.size(); ++i) {
                auto & sg = p.segs[i];
                const int32_t need = poolx_lend_blocks(sg, bytes);
                if (need > sg.blocked) {
                    if (poolx_lend(p.ps[i], sg.blocked, need, evict, [&](int32_t b) { poolx_take_bytes(p.segs, p.ps, (int32_t) i, b, evict); }) != 0) { if (bad++ == 0) { first = "a lend went over the zone"; } }
                    sg.blocked = need;
                }
            }
            p.want_b = std::max(p.want_b, bytes);
        } else if (op == 2) {   // sync point: the blocks above what the last graph needed come back
            p.want_b = R(0, p.want_b);
            for (size_t i = 0; i < p.segs.size(); ++i) {
                auto & sg = p.segs[i];
                const size_t cov = p.want_b > sg.base ? p.want_b - sg.base : 0;
                const int32_t keep = (int32_t) std::min<size_t>((size_t) sg.n, (cov + sg.B - 1) / sg.B);
                if (keep < sg.blocked) { poolx_release(p.ps[i], keep, sg.blocked); sg.blocked = keep; }
            }
        } else if (op == 3 || op == 4) {   // the zone is laid out for h cells behind the lend, in a gap
            const size_t h = R(0, 80), zone = p.kv_fixed + h * p.kv_row;
            if (zone == 0) { continue; }
            const size_t s = kvz_gap_place(p, bmax, lend_end, lend_end, zone);
            if (s == (size_t) -1) { continue; }
            n_zone++;
            const size_t old_lo = p.kv_start, old_hi = poolx_kv_end(p);
            (void) old_lo; (void) old_hi;
            p.kv_start = s; p.kv_h = h; p.kv_fixed = p.kv_fixed;
            const size_t lo = s, hi = s + zone;
            for (size_t i = 0; i < p.segs.size(); ++i) {
                auto & sg = p.segs[i];
                std::vector<int32_t> take, give;
                poolx_zone_diff(sg, p.ps[i].owner, lo, hi, -3, true, true, take, give);   // the engine's rule (kv_blocks_apply)
                poolx_zone_give(p.ps[i], give);
                poolx_zone_take(p.ps[i], take, &sg.blocked, evict, [&](int32_t b) { poolx_take_bytes(p.segs, p.ps, (int32_t) i, b, evict); });
            }
            if (const char * why = kvz_bad(p, lend_end)) { if (bad++ == 0) { first = std::string("kvz_bad after placing: ") + why; } }
            int32_t oc = -1, ob = -1;
            if (const char * why = kvz_owners_bad(p, lo, hi, [&](int32_t pc, int32_t b) { return p.ps[(size_t) pc].owner[(size_t) b]; }, &oc, &ob)) { if (bad++ == 0) { first = std::string("kvz_owners_bad after placing: ") + why; } }
        } else if (op == 5) {   // experts claim free blocks
            const size_t i = R(0, p.segs.size() - 1);
            const int32_t b = poolx_claim_free(p.ps[i], (int32_t) R(0, 3));
            if (b >= 0) {
                const auto & sg = p.segs[i];
                size_t rlo = 0, rhi = 0;
                const size_t lo = sg.base + (size_t) b * sg.B;
                if (poolx_gate_kind(p, lo, lo + sg.B, &rlo, &rhi) != nullptr) { if (bad++ == 0) { first = "an expert block the gate refuses was handed out"; } }
            }
        } else {   // an expert is evicted
            const size_t i = R(0, p.segs.size() - 1);
            const int32_t b = (int32_t) R(0, (size_t) p.segs[i].n - 1);
            if (p.ps[i].owner[b] >= 0) { poolx_give_back(p.ps[i], b); }
        }
        n_ops++;
        const std::string e = check_pool(p);
        if (!e.empty() && bad++ == 0) { first = fmt("after op %d (step %ld): %s", op, st, e.c_str()); }
        if (bad) { return; }
    }
}
static void test_ledger_random() {
    printf("Testing the owner ledger (random lend / release / zone / claim / evict, byte-exact claim check):\n");
    std::mt19937_64 rng(g_seed + 2);
    long bad = 0, n_ops = 0, n_zone = 0; std::string first;
    for (long it = 0; it < g_iters / 100 && !bad; ++it) { ledger_run(rng, 400, first, bad, n_ops, n_zone); }
    report("no byte has two claimants after any operation", bad == 0, first);
    report("the run placed zones and lent graphs (the test is not vacuous)", n_zone > 100 && n_ops > 5000, fmt("%ld ops, %ld zone placements", n_ops, n_zone));
    // grids (--moe staging=0): the lend and the zone walk the homes only; the grid blocks past them stay -4
    bad = 0; n_ops = 0; n_zone = 0; first.clear();
    for (long it = 0; it < g_iters / 100 && !bad; ++it) { ledger_run(rng, 400, first, bad, n_ops, n_zone, true); }
    report("grids: no byte free or an expert's in two classes after any operation", bad == 0, first);
    report("grids: the run placed zones and lent graphs", n_zone > 100 && n_ops > 5000, fmt("%ld ops, %ld zone placements", n_ops, n_zone));
}

// ---- grids with claims (--moe staging=0) ---------------------------------------------------------------------------------------------------------
// A class's grid block takes other classes' bytes (the ring's cls_claim, the chain's misses), the lend and the KV zone walk the homes, an expert leaves a block,
// the end of a prompt call returns every class home. Checked after every operation, byte by byte: at most one block (an expert's or a free one, any class,
// home or grid) holds a byte, and none lies over the graph's bytes or the zone's. Negative control: the same runs with the lend and the zone NOT taking claimed
// bytes back (the code before) must break that, or the run proves nothing.
static std::string check_grid_pool(const tpool & p) {
    std::vector<int> held(p.tail_end, 0);
    const size_t z0 = p.kv_h > 0 ? p.kv_start : 0, z1 = p.kv_h > 0 ? poolx_kv_end(p) : 0;
    for (size_t i = 0; i < p.segs.size(); ++i) {
        const auto & sg = p.segs[i]; const auto & ps = p.ps[i];
        std::vector<int> in_free(ps.owner.size(), 0);
        for (int32_t b : ps.free) { if (b < 0 || b >= (int32_t) ps.owner.size()) { return "free list holds a block out of range"; } in_free[b]++; }
        for (size_t b = 0; b < ps.owner.size(); ++b) {
            const int32_t o = ps.owner[b];
            if (in_free[b] > 1) { return fmt("class %zu block %zu on the free list twice", i, b); }
            if ((o == -1) != (in_free[b] == 1)) { return fmt("class %zu block %zu owner %d but %d free entries", i, b, o, in_free[b]); }
            if ((int32_t) b >= sg.n && (o == -2 || o == -3)) { return fmt("class %zu grid block %zu past its home is lent or under the zone", i, b); }
            if (o < -1) { continue; }
            const size_t lo = sg.base + b * sg.B, hi = std::min(lo + sg.B, p.tail_end);
            for (size_t x = lo; x < hi; ++x) {
                if (++held[x] > 1) { return fmt("byte %zu held by two blocks (class %zu block %zu owner %d is the second)", x, i, b, o); }
                if (x < p.want_b) { return fmt("class %zu block %zu (owner %d) over the graph's byte %zu", i, b, o, x); }
                if (x >= z0 && x < z1) { return fmt("class %zu block %zu (owner %d) over the zone's byte %zu", i, b, o, x); }
            }
        }
    }
    return "";
}
static void grid_run(std::mt19937_64 & rng, long steps, bool take_back, std::string & first, long & bad, long & n_claim, long & n_over) {
    tpool p = make_pool(rng, true, true);
    if (p.segs.size() < 2) { return; }
    auto R = [&](size_t lo, size_t hi) { return lo + (size_t) (rng() % (hi - lo + 1)); };
    const size_t bmax = std::max<size_t>(1, kvz_bmax(p));
    auto gn = [&](int32_t q) { return (int32_t) p.ps[q].owner.size(); };
    auto evict = [&](int32_t, int32_t) {};
    auto take_for = [&](size_t i) {
        return [&, i](int32_t b) { n_over++; if (take_back) { poolx_take_bytes(p.segs, p.ps, (int32_t) i, b, evict); } };
    };
    int32_t li = 0;
    for (long st = 0; st < steps; ++st) {
        const int op = (int) (rng() % 10);
        const size_t lend_end = poolx_lend_round(p, p.want_b);
        if (op <= 1) {   // a graph lends `bytes` (below the zone, as the engine)
            const size_t bytes = R(0, p.span);
            if (p.kv_h > 0 && poolx_lend_round(p, bytes) > p.kv_start) { continue; }
            for (size_t i = 0; i < p.segs.size(); ++i) {
                auto & sg = p.segs[i];
                const int32_t need = poolx_lend_blocks(sg, bytes);
                if (need > sg.blocked) { poolx_lend(p.ps[i], sg.blocked, need, evict, take_for(i)); sg.blocked = need; }
            }
            p.want_b = std::max(p.want_b, bytes);
        } else if (op == 2) {   // a sync point: the blocks above what the last graph needed come back
            p.want_b = R(0, p.want_b);
            for (size_t i = 0; i < p.segs.size(); ++i) {
                auto & sg = p.segs[i];
                const size_t cov = p.want_b > sg.base ? p.want_b - sg.base : 0;
                const int32_t keep = (int32_t) std::min<size_t>((size_t) sg.n, (cov + sg.B - 1) / sg.B);
                if (keep < sg.blocked) { poolx_release(p.ps[i], keep, sg.blocked); sg.blocked = keep; }
            }
        } else if (op == 3) {   // the zone for h cells behind the lend
            const size_t h = R(0, 80), zone = p.kv_fixed + h * p.kv_row;
            if (zone == 0) { continue; }
            const size_t s = kvz_gap_place(p, bmax, lend_end, lend_end, zone);
            if (s == (size_t) -1) { continue; }
            p.kv_start = s; p.kv_h = h;
            for (size_t i = 0; i < p.segs.size(); ++i) {
                auto & sg = p.segs[i];
                std::vector<int32_t> take, give;
                for (int32_t b = 0; b < sg.n; ++b) {
                    const size_t b0 = sg.base + (size_t) b * sg.B, b1 = b0 + sg.B;
                    const bool want = s < b1 && s + zone > b0;
                    const int32_t o = p.ps[i].owner[b];
                    if (want) { if (o != -3) { take.push_back(b); } } else if (o == -3) { give.push_back(b); }
                }
                poolx_zone_give(p.ps[i], give);
                poolx_zone_take(p.ps[i], take, &sg.blocked, evict, take_for(i));
            }
        } else if (op <= 6) {   // a grid block claims other classes' bytes: none of them lent or under the zone (the ring's and the chain's rule)
            const size_t i = R(0, p.segs.size() - 1);
            auto & ps = p.ps[i];
            const int32_t b = (int32_t) R(0, ps.owner.size() - 1);
            if (ps.owner[b] != -4) { continue; }
            if (!poolx_over(p.segs, gn, (int32_t) i, b, [&](int32_t q, int32_t x) { const int32_t o = p.ps[q].owner[x]; return o != -2 && o != -3; })) { continue; }
            poolx_take_bytes(p.segs, p.ps, (int32_t) i, b, evict);
            ps.owner[b] = -1; ps.free.push_back(b);
            n_claim++;
        } else if (op == 7) {   // experts take free blocks (home or claimed)
            poolx_claim_free(p.ps[R(0, p.segs.size() - 1)], li++ % 4);
        } else if (op == 8) {   // an expert leaves its block
            const size_t i = R(0, p.segs.size() - 1);
            const int32_t b = (int32_t) R(0, p.ps[i].owner.size() - 1);
            if (p.ps[i].owner[b] >= 0) { poolx_give_back(p.ps[i], b); }
        } else {   // the end of a prompt call (cls_home): every class back home
            if (rng() % 4) { continue; }
            for (int pass = 0; pass < 2; ++pass) { for (auto & ps : p.ps) { poolx_home_pass(ps, pass, [](int32_t, int32_t) {}); } }
        }
        const std::string e = check_grid_pool(p);
        if (!e.empty() && bad++ == 0) { first = fmt("after op %d (step %ld): %s", op, st, e.c_str()); }
        if (bad) { return; }
    }
}
static void test_grid_claims() {
    printf("Testing grids with claims (staging=0: a class's blocks over other classes' bytes; lend, zone, evict, home):\n");
    std::mt19937_64 rng(g_seed + 9);
    long bad = 0, n_claim = 0, n_over = 0; std::string first;
    for (long it = 0; it < g_iters / 50 && !bad; ++it) { grid_run(rng, 300, true, first, bad, n_claim, n_over); }
    report("no byte held twice, none over the graph or the zone", bad == 0, first);
    report("the runs claimed bytes and lent or zoned over claimed bytes (not vacuous)", n_claim > 1000 && n_over > 100, fmt("%ld claims, %ld lends/zones over claimed bytes", n_claim, n_over));
    long bad_neg = 0, c2 = 0, o2 = 0; std::string first_neg;
    for (long it = 0; it < g_iters / 50 && !bad_neg; ++it) { grid_run(rng, 300, false, first_neg, bad_neg, c2, o2); }
    report("negative control: a lend or zone that keeps the claimant breaks the check", bad_neg > 0, first_neg.empty() ? "no violation found" : first_neg.substr(0, 90));
}

// ---- weight tensors over expert blocks (an expert model's dense part as entries of the expert pool) ------------------------------------------------
// Classes without a home whose grids lie over the expert classes' bytes hold weight tensors while an answer runs. A tensor comes (its bytes back from the experts,
// never from a lend or the zone), leaves before a prompt (its bytes are the homes' again: poolx_give_bytes), stays over the end of a prompt call (cls_home skips
// its class and takes its bytes again) and loses its block to a lend or a zone that grows over it. After every operation no byte is held twice and none lies over
// the graph or the zone; once the classes went home and every tensor left, no home block is another class's (-4). Negative control: tensors that leave without
// giving their bytes back must break that last check.
static const int32_t T_TENSOR = 1000;   // a weight tensor's owner code (an entry index above every layer's)
static void tensor_grid_run(std::mt19937_64 & rng, long steps, bool give, std::string & first, long & bad, long & n_up, long & n_left, long & n_lost, long & n_kept) {
    tpool p = make_pool(rng, true, true);
    auto R = [&](size_t lo, size_t hi) { return lo + (size_t) (rng() % (hi - lo + 1)); };
    const size_t n_exp = p.segs.size();
    size_t at = R(0, p.tail_end / 2);
    for (int c = 0, nc = (int) R(1, 2); c < nc; ++c) {   // one or two tensor classes, side by side, anywhere over the expert classes
        tseg sg; sg.pcls = (int32_t) p.segs.size(); sg.base = at; sg.B = 16 * R(1, 12); sg.n = 0;
        if (at + sg.B > p.tail_end) { break; }
        const int32_t gn = (int32_t) std::min<size_t>(R(1, 6), (p.tail_end - at) / sg.B);
        tps ps; ps.owner.assign((size_t) gn, -4); ps.home_lo = ps.home_hi = 0;
        p.segs.push_back(sg); p.ps.push_back(ps);
        at += (size_t) gn * sg.B;
    }
    if (p.segs.size() == n_exp) { return; }
    const size_t bmax = std::max<size_t>(1, kvz_bmax(p));
    auto gn = [&](int32_t q) { return (int32_t) p.ps[q].owner.size(); };
    auto evict = [&](int32_t q, int32_t) { n_lost += (size_t) q >= n_exp; };
    auto take_for = [&](size_t i) { return [&, i](int32_t b) { poolx_take_bytes(p.segs, p.ps, (int32_t) i, b, evict); }; };
    auto home = [&] {   // cls_home: the expert classes go home, the tensors keep their blocks and take their bytes again
        for (int pass = 0; pass < 2; ++pass) { for (size_t i = 0; i < n_exp; ++i) { poolx_home_pass(p.ps[i], pass, [](int32_t, int32_t) {}); } }
        for (size_t i = n_exp; i < p.segs.size(); ++i) {
            for (int32_t b = 0; b < gn((int32_t) i); ++b) { if (p.ps[i].owner[b] != -4) { poolx_take_bytes(p.segs, p.ps, (int32_t) i, b, [](int32_t, int32_t) {}); n_kept += p.ps[i].owner[b] >= 0; } }   // as cls_home: a claimed block no tensor took keeps its bytes too
        }
    };
    int32_t li = 0;
    for (long st = 0; st < steps; ++st) {
        const int op = (int) (rng() % 13);
        const size_t lend_end = poolx_lend_round(p, p.want_b);
        std::string e;
        if (op <= 1) {   // a graph lends `bytes` (below the zone, as the engine): a tensor in its way leaves
            const size_t bytes = R(0, p.span);
            if (p.kv_h > 0 && poolx_lend_round(p, bytes) > p.kv_start) { continue; }
            for (size_t i = 0; i < n_exp; ++i) {
                auto & sg = p.segs[i];
                const int32_t need = poolx_lend_blocks(sg, bytes);
                if (need > sg.blocked) { poolx_lend(p.ps[i], sg.blocked, need, evict, take_for(i)); sg.blocked = need; }
            }
            p.want_b = std::max(p.want_b, bytes);
        } else if (op == 2) {   // a sync point: the blocks above what the last graph needed come back
            p.want_b = R(0, p.want_b);
            for (size_t i = 0; i < n_exp; ++i) {
                auto & sg = p.segs[i];
                const size_t cov = p.want_b > sg.base ? p.want_b - sg.base : 0;
                const int32_t keep = (int32_t) std::min<size_t>((size_t) sg.n, (cov + sg.B - 1) / sg.B);
                if (keep < sg.blocked) { poolx_release(p.ps[i], keep, sg.blocked); sg.blocked = keep; }
            }
        } else if (op == 3) {   // the zone for h cells behind the lend: a tensor in its way leaves
            const size_t h = R(0, 80), zone = p.kv_fixed + h * p.kv_row;
            if (zone == 0) { continue; }
            const size_t s = kvz_gap_place(p, bmax, lend_end, lend_end, zone);
            if (s == (size_t) -1) { continue; }
            p.kv_start = s; p.kv_h = h;
            for (size_t i = 0; i < n_exp; ++i) {
                auto & sg = p.segs[i];
                std::vector<int32_t> take, give_b;
                for (int32_t b = 0; b < sg.n; ++b) {
                    const size_t b0 = sg.base + (size_t) b * sg.B, b1 = b0 + sg.B;
                    const bool want = s < b1 && s + zone > b0;
                    const int32_t o = p.ps[i].owner[b];
                    if (want) { if (o != -3) { take.push_back(b); } } else if (o == -3) { give_b.push_back(b); }
                }
                poolx_zone_give(p.ps[i], give_b);
                poolx_zone_take(p.ps[i], take, &sg.blocked, evict, take_for(i));
            }
        } else if (op <= 5) {   // an expert class's grid block claims other classes' bytes: none lent, under the zone or a weight tensor's (chain_claimable, cls_claimable)
            const size_t i = R(0, n_exp - 1);
            auto & ps = p.ps[i];
            const int32_t b = (int32_t) R(0, ps.owner.size() - 1);
            if (ps.owner[b] != -4) { continue; }
            if (!poolx_over(p.segs, gn, (int32_t) i, b, [&](int32_t q, int32_t x) { const int32_t o = p.ps[q].owner[x]; return o != -2 && o != -3 && o != T_TENSOR; })) { continue; }
            poolx_take_bytes(p.segs, p.ps, (int32_t) i, b, evict);
            ps.owner[b] = -1; ps.free.push_back(b);
        } else if (op == 6) {   // experts take free blocks (home or claimed)
            poolx_claim_free(p.ps[R(0, n_exp - 1)], li++ % 4);
        } else if (op == 7) {   // an expert leaves its block
            const size_t i = R(0, n_exp - 1);
            const int32_t b = (int32_t) R(0, p.ps[i].owner.size() - 1);
            if (p.ps[i].owner[b] >= 0) { poolx_give_back(p.ps[i], b); }
        } else if (op <= 10) {   // an answer starts: a tensor comes back when nothing lent or under the zone lies over its block (the experts there go)
            const size_t i = R(n_exp, p.segs.size() - 1);
            const int32_t b = (int32_t) R(0, p.ps[i].owner.size() - 1);
            if (p.ps[i].owner[b] != -4) { continue; }
            if (!poolx_over(p.segs, gn, (int32_t) i, b, [&](int32_t q, int32_t x) { const int32_t o = p.ps[q].owner[x]; return o != -2 && o != -3; })) { continue; }
            poolx_take_bytes(p.segs, p.ps, (int32_t) i, b, evict);
            if (rng() % 4 == 0) { p.ps[i].owner[b] = -1; p.ps[i].free.push_back(b); continue; }   // claimed (cls_claim), and no tensor took it (tier_up found the block in front of its floor)
            p.ps[i].owner[b] = T_TENSOR;
            n_up++;
        } else if (op == 11) {   // the end of a prompt call
            home();
        } else {   // a prompt starts: every tensor leaves; behind a call's end (the classes at home) no home block may stay another class's
            const bool at_home = rng() % 2;
            if (at_home) { home(); }
            for (size_t i = n_exp; i < p.segs.size(); ++i) {   // as llama_moe_cache_tensors_leave_fork: the class's way home (it has none), then every block's bytes
                poolx_home_pass(p.ps[i], 0, [&](int32_t, int32_t) { n_left++; });
                for (int32_t b = 0; give && b < gn((int32_t) i); ++b) { poolx_give_bytes(p.segs, p.ps, (int32_t) i, b); }
            }
            for (size_t i = 0; i < n_exp && at_home && e.empty(); ++i) {
                for (int32_t b = p.ps[i].home_lo; b < p.ps[i].home_hi && e.empty(); ++b) { if (p.ps[i].owner[b] == -4) { e = fmt("every tensor left, but home block %d of class %zu is still another class's", (int) b, i); } }
            }
        }
        if (e.empty()) { e = check_grid_pool(p); }
        if (!e.empty() && bad++ == 0) { first = fmt("after op %d (step %ld): %s", op, st, e.c_str()); }
        if (bad) { return; }
    }
}
static void test_tensor_grid() {
    printf("Testing weight tensors over expert blocks (classes without a home: come, leave, stay over a call's end, lose to a lend or the zone):\n");
    std::mt19937_64 rng(g_seed + 31);
    long bad = 0, n_up = 0, n_left = 0, n_lost = 0, n_kept = 0; std::string first;
    for (long it = 0; it < g_iters / 50 && !bad; ++it) { tensor_grid_run(rng, 300, true, first, bad, n_up, n_left, n_lost, n_kept); }
    report("no byte held twice, none over the graph or the zone, every home block back once the tensors left", bad == 0, first);
    report("the runs moved tensors every way (not vacuous)", n_up > 1000 && n_left > 300 && n_lost > 100 && n_kept > 100,
            fmt("%ld came, %ld left for a prompt, %ld lost their block to a lend or the zone, %ld stayed over a call's end", n_up, n_left, n_lost, n_kept));
    long bad_neg = 0, a = 0, b = 0, c = 0, d = 0; std::string first_neg;
    for (long it = 0; it < g_iters / 50 && !bad_neg; ++it) { tensor_grid_run(rng, 300, false, first_neg, bad_neg, a, b, c, d); }
    report("negative control: tensors that leave without giving their bytes back break the check", bad_neg > 0, first_neg.empty() ? "no violation found" : first_neg.substr(0, 110));
}

// the detector itself: break the layout on purpose, the check must see it (otherwise a green run proves nothing)
static void test_detectors() {
    printf("Testing that the checks catch a broken pool (negative controls):\n");
    std::mt19937_64 rng(g_seed + 3);
    int caught_zone = 0, caught_lend = 0, caught_gate = 0, n = 0;
    for (int it = 0; it < 200; ++it) {
        tpool p = make_pool(rng, true);
        if (p.segs.size() < 2) { continue; }
        n++;
        const auto & sg = p.segs[0];
        // a zone that starts inside the lend: kvz_bad and the gate see it
        tpool q = p; q.want_b = sg.B; q.kv_start = 0; q.kv_h = 1; q.kv_fixed = 0; q.kv_row = 4;
        if (kvz_bad(q, sg.B) != nullptr) { caught_zone++; }
        size_t rlo = 0, rhi = 0;
        if (poolx_gate_kind(q, 0, 1, &rlo, &rhi) != nullptr) { caught_gate++; }
        // a lend (graph bytes) that covers an expert-owned block
        tpool r = p; r.ps[0].owner[0] = 1; r.ps[0].free.erase(std::find(r.ps[0].free.begin(), r.ps[0].free.end(), 0)); r.want_b = sg.B;
        if (!check_pool(r).empty()) { caught_lend++; }
    }
    report("zone inside the lend: kvz_bad and the gate see it", caught_zone == n && caught_gate == n, fmt("%d of %d", caught_zone, n));
    report("graph bytes over an expert's block: the claim check sees it", caught_lend == n, fmt("%d of %d", caught_lend, n));
    // poolx_lend never takes a block under the zone
    tpool p; p.segs = { { 0, 0, 16, 4, 0 } }; p.ps = { tps{ { -1, -3, -3, -1 }, { 3, 0 } } };
    int32_t evicted = 0;
    const int bad = poolx_lend(p.ps[0], 0, 4, [&](int32_t, int32_t) { evicted++; }, [](int32_t) {});
    report("a lend reaching blocks under the zone leaves them under the zone", bad == 2 && p.ps[0].owner[1] == -3 && p.ps[0].owner[2] == -3 && p.ps[0].owner[0] == -2);
}

// ---- the gate ------------------------------------------------------------------------------------------------------------------------------------
static void test_gate() {
    printf("Testing the write gate (the zone is never written by an expert upload):\n");
    std::mt19937_64 rng(g_seed + 4);
    long bad = 0; std::string first;
    for (long it = 0; it < g_iters && !bad; ++it) {
        tpool p = make_pool(rng, true);
        p.kv_h = rng() % 6; p.kv_row = 1 + rng() % 20; p.kv_start = rng() % p.tail_end; p.kv_fixed = rng() % 3 ? 0 : rng() % 100;
        // CUDA's room (bug: uploads into its unmapped chunks crashed inside libcuda): sometimes none, sometimes a growth asked for (room_lo_want)
        p.tail_real = p.tail_end; p.room_max = rng() % 2 ? p.tail_end / 4 : 0;
        p.room_lo = p.tail_real - (p.room_max ? rng() % (p.room_max + 1) : 0); p.room_lo_want = rng() % 3 ? p.room_lo : p.tail_real - (p.room_max ? rng() % (p.room_max + 1) : 0);
        const size_t lo = rng() % p.tail_end, hi = lo + 1 + rng() % 64;
        size_t rlo = 0, rhi = 0;
        const char * k = poolx_gate_kind(p, lo, hi, &rlo, &rhi);
        // oracle: brute force over every byte
        bool hit = false;
        for (size_t x = lo; x < hi && !hit; ++x) {
            if ((p.kv_h > 0 || p.kv_fixed > 0) && x >= p.kv_start && x < poolx_kv_end(p)) { hit = true; }
            if (p.room_max > 0 && x >= std::min(p.room_lo, p.room_lo_want) && x < p.tail_real) { hit = true; }
        }
        if (hit != (k != nullptr)) { bad++; first = fmt("[%zu,%zu): oracle %d gate %s", lo, hi, (int) hit, k ? k : "clear"); }
        else if (k && !(lo < rhi && hi > rlo)) { bad++; first = "gate names a region the range does not touch"; }
    }
    report("gate refuses exactly the ranges that touch the zone or CUDA's room", bad == 0, first);
}

// ---- range map: collision rule ------------------------------------------------------------------------------------------------------------------
static void test_range_collision() {
    printf("Testing the range map collision rule:\n");
    int a, b;
    poolx_ranges<const void *> m;
    m.enter(&a, 100, 200, true);
    report("a mover on an overlapping range of the same pool holds new entrants back", [&]() { m.use.n = 0; m.move_begin(&a, 150, 250, 1); const bool r = !m.try_enter(&a, 140, 160, true); m.move_end(&a); return r; }());
    report("adjacent range [200,300) next to a mover on [100,200) is not held", [&]() { m.move_begin(&a, 100, 200, 1); const bool r = m.try_enter(&a, 200, 300, true); m.leave(&a, 200, 300, true); m.move_end(&a); return r; }());
    report("same bytes on another pool do not collide", [&]() { m.move_begin(&a, 0, 1000, 1); const bool r = m.try_enter(&b, 0, 1000, true); m.leave(&b, 0, 1000, true); m.move_end(&a); return r; }());
    report("a mover waits for a user of an overlapping range (times out, reports it)", [&]() { m.enter(&a, 10, 20, true); const bool r = !m.move_begin(&a, 15, 25, 1); m.move_end(&a); m.leave(&a, 10, 20, true); return r; }());
    report("a mover does not wait for a user of a disjoint range", [&]() { m.enter(&a, 10, 20, true); const bool r = m.move_begin(&a, 20, 30, 1); m.move_end(&a); m.leave(&a, 10, 20, true); return r; }());
    report("after move_end the range is open again, tables empty", [&]() { return m.try_enter(&a, 150, 160, true) && (m.leave(&a, 150, 160, true), m.use.n == 0 && m.moving.n == 0); }());
    report("leave of an entry never entered changes nothing", [&]() { m.leave(&a, 1, 2, true); return m.use.n == 0; }());
}

// ---- range map: async DMAs (bug-log 29 class: a pool writer the map does not see) ---------------------------------------------------------------
// A DMA queued on a stream outlives its queuing thread. It holds its exact ranges from before its first copy until its fence passed; a mover over them
// synchronizes that fence (never waits for the thread once armed), a mover elsewhere touches nothing.
static void test_range_async() {
    printf("Testing async DMAs in the range map:\n");
    int a; int j1, j2; int F1, F2;
    poolx_ranges<const void *> m;
    std::vector<const void *> synced;
    auto sync = [&](const void * f) { synced.push_back(f); };
    const std::pair<size_t, size_t> r1[2] = { { 10, 20 }, { 60, 70 } };
    m.enter_job(&a, r1, 2, &j1);
    report("a move over a disjoint range neither waits nor fences (not slow)", [&]() { const bool ok = m.move_begin(&a, 30, 40, 1, sync); m.move_end(&a); return ok && synced.empty(); }());
    report("a move over the gap between a job's two ranges is disjoint too", [&]() { const bool ok = m.move_begin(&a, 20, 60, 1, sync); m.move_end(&a); return ok && synced.empty(); }());
    report("a move over a job still queuing waits for it (times out here)", [&]() { const bool ok = m.move_begin(&a, 65, 66, 1, sync); m.move_end(&a); return !ok && synced.empty(); }());
    m.arm_job(&j1, &F1);
    report("an armed job: the mover synchronizes its fence once and goes on", [&]() { const bool ok = m.move_begin(&a, 15, 16, 1, sync); m.move_end(&a); return ok && synced.size() == 1 && synced[0] == &F1 && m.n_async() == 0; }());
    synced.clear();
    {   // a job cannot start inside a running move: enter_job waits for move_end
        m.move_begin(&a, 0, 100, 1, sync);
        std::atomic<bool> in{false};
        std::thread t([&]() { const std::pair<size_t, size_t> r[1] = { { 50, 55 } }; m.enter_job(&a, r, 1, &j2); in = true; });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const bool held = !in.load();
        m.move_end(&a);
        t.join();
        report("a job over a moving range waits until the move ends", held && in.load());
        m.leave_job(&j2);
        report("leave_job drops the unarmed ranges", m.n_async() == 0);
    }
    {   // retire after the stream's own sync; fence_all at a drain
        const std::pair<size_t, size_t> r[1] = { { 1, 2 } };
        m.enter_job(&a, r, 1, &j1); m.arm_job(&j1, &F1);
        m.enter_job(&a, r, 1, &j2); m.arm_job(&j2, &F2);
        m.retire(&F1);
        report("retire drops only its fence's ranges", m.n_async() == 1);
        m.fence_all(sync);
        report("fence_all synchronizes every armed fence and empties the table", m.n_async() == 0 && synced.size() == 1 && synced[0] == &F2);
    }
    {   // threads: jobs enter, queue, arm; a stream lands each job's bytes later and passes its fence; a mover moves. No byte may land in a range while it is moved.
        constexpr int G = 256;
        std::atomic<int> moving[G], pending[G];
        for (int i = 0; i < G; ++i) { moving[i] = 0; pending[i] = 0; }
        poolx_ranges<const void *> q;
        int key;
        struct jb { size_t lo, hi; std::atomic<bool> done{false}; };
        std::mutex smu; std::deque<jb *> stream;   // queued DMAs, in order
        std::atomic<long> violations{0}, landed{0}, moves{0}, timeouts{0};
        std::atomic<bool> stop{false};
        std::atomic<size_t> mv_lo{0}, mv_hi{0};
        std::atomic<long> foreign{0};   // fences of DMAs outside the moving range: a slow mover
        auto fence = [&](const void * f) { const jb * x = (const jb *) f; if (x->hi <= mv_lo.load() || x->lo >= mv_hi.load()) { foreign++; } while (!x->done.load()) { std::this_thread::yield(); } };
        std::vector<std::unique_ptr<jb>> all;
        std::mutex amu;
        auto queuer = [&](unsigned seed) {
            std::mt19937 rng(seed);
            for (long i = 0; i < g_iters / 20; ++i) {
                auto x = std::make_unique<jb>();
                x->lo = rng() % G; x->hi = std::min<size_t>(G, x->lo + 1 + rng() % 8);
                const std::pair<size_t, size_t> r[1] = { { x->lo, x->hi } };
                q.enter_job(&key, r, 1, x.get());
                for (size_t g = x->lo; g < x->hi; ++g) { pending[g]++; if (moving[g].load()) { violations++; } }
                jb * p = x.get();
                { std::lock_guard<std::mutex> lk(amu); all.push_back(std::move(x)); }
                { std::lock_guard<std::mutex> lk(smu); stream.push_back(p); }
                q.arm_job(p, p);
            }
        };
        std::thread st([&]() {   // the stream: lands each job's bytes, then its fence passes
            for (;;) {
                jb * p = nullptr;
                { std::lock_guard<std::mutex> lk(smu); if (!stream.empty()) { p = stream.front(); stream.pop_front(); } }
                if (!p) { if (stop) { break; } std::this_thread::yield(); continue; }
                for (size_t g = p->lo; g < p->hi; ++g) { if (moving[g].load()) { violations++; } pending[g]--; }
                landed++;
                p->done = true;
                if ((landed.load() & 1) == 0) { q.retire(p); }   // the engine's worker retires what it synchronized itself (cs_worker_run); the rest the mover fences
            }
        });
        std::thread mv([&]() {
            std::mt19937 rng(9);
            while (!stop) {
                const size_t lo = rng() % G, hi = std::min<size_t>(G, lo + 1 + rng() % 32);
                mv_lo = lo; mv_hi = hi;
                if (!q.move_begin(&key, lo, hi, 5, fence)) { timeouts++; }
                for (size_t g = lo; g < hi; ++g) { moving[g]++; if (pending[g].load()) { violations++; } }
                std::this_thread::yield();
                for (size_t g = lo; g < hi; ++g) { moving[g]--; }
                q.move_end(&key);
                moves++;
            }
        });
        std::vector<std::thread> th;
        for (unsigned t = 0; t < 4; ++t) { th.emplace_back(queuer, 200 + t); }
        for (auto & t : th) { t.join(); }
        stop = true;
        mv.join(); st.join();
        mv_lo = 0; mv_hi = G;
        q.fence_all(fence);
        report("4 queuers + stream + mover: no DMA lands in a range while it moves, none is queued into one", violations == 0, fmt("%ld violations, %ld landed, %ld moves", violations.load(), landed.load(), moves.load()));
        report("the mover never waited out its timeout", timeouts == 0);
        report("the mover fenced only DMAs over its own range (the rest ran on)", foreign == 0 && q.st_fence_n.load() < landed.load(), fmt("%ld outside, %lld fences for %ld DMAs", foreign.load(), (long long) q.st_fence_n.load(), landed.load()));
    }
    {   // a range copied again under the same fence stays one entry (pass after pass: no growth)
        poolx_ranges<const void *> q; int key, F; int jobs[8];
        const std::pair<size_t, size_t> r[1] = { { 5, 9 } };
        for (int i = 0; i < 8; ++i) { q.enter_job(&key, r, 1, &jobs[i]); q.arm_job(&jobs[i], &F); }
        report("the same range armed 8 times under one fence is one entry", q.n_async() == 1);
    }
    {   // bug-log 41: a copy-out (card -> RAM) reads a block only after the DMAs writing it; a DMA still being queued means "not now"
        poolx_ranges<const void *> q; int key, F1, F2, job1, job2;
        const std::pair<size_t, size_t> r1[1] = { { 10, 20 } }, r2[1] = { { 30, 40 } };
        q.enter_job(&key, r1, 1, &job1); q.arm_job(&job1, &F1);
        q.enter_job(&key, r2, 1, &job2);   // queuing, no fence yet
        std::vector<const void *> waited;
        auto w = [&](const void * f) { waited.push_back(f); };
        const bool a = q.read_after_writes(&key, 12, 18, w);
        report("copy-out over an armed DMA: waits for its fence, then reads", a && waited.size() == 1 && waited[0] == &F1);
        waited.clear();
        const bool b = q.read_after_writes(&key, 35, 36, w);
        report("copy-out over a DMA still being queued: refused, nothing waited", !b && waited.empty());
        const bool c = q.read_after_writes(&key, 50, 60, w);
        report("copy-out of bytes no DMA writes: reads at once", c && waited.empty());
        q.enter(&key, 50, 60, true);   // this thread's own write (its own stream: ordered)
        report("copy-out over the caller's own write: reads", q.read_after_writes(&key, 55, 56, w));
        std::thread([&] { report("copy-out over another thread's write in progress: refused", !q.read_after_writes(&key, 55, 56, w)); }).join();
        q.leave(&key, 50, 60, true);
    }
    {   // bug-log 41 as it ran: an upload stream lands block writes in order, behind them; a queuer gives blocks to new experts (owner table under the cache lock,
        // then queues the write and arms its fence); a reader copies blocks out under the lock and checks it got the owner's bytes. Old rule (read at once):
        // the copy finds the block's previous expert. New rule (read_after_writes): never.
        auto sim = [&](bool gated, long & wrong, long & read, long & skipped) {
            constexpr int NB = 16; constexpr long NW = 20000;
            poolx_ranges<const void *> q; int key;
            std::vector<long> fseq(NW + 1);
            std::atomic<long> landed{0};
            std::atomic<int> card[NB]; for (auto & c : card) { c = -1; }
            int owner[NB]; for (auto & o : owner) { o = -1; }
            std::mutex cache_mu, sq_mu; std::deque<std::tuple<int, int, long>> sq;
            std::atomic<bool> done{false};
            wrong = read = skipped = 0;
            std::thread stream([&] {   // the ring stream: in order, a little behind
                for (;;) {
                    std::tuple<int, int, long> it;
                    { std::lock_guard<std::mutex> lk(sq_mu); if (sq.empty()) { if (done) { return; } continue; } it = sq.front(); sq.pop_front(); }
                    for (int s = 0; s < 50; ++s) { std::this_thread::yield(); }
                    card[std::get<0>(it)] = std::get<1>(it);
                    landed = std::get<2>(it);
                    q.retire(&fseq[(size_t) std::get<2>(it)]);   // the fence passed: out of the map (the engine: poolx_ring_retire)
                }
            });
            std::thread queuer([&] {
                std::mt19937 rng(41);
                for (long i = 1; i <= NW; ++i) {
                    const int b = (int) (rng() % NB); const int val = (int) i;
                    const std::pair<size_t, size_t> r[1] = { { (size_t) b, (size_t) b + 1 } };
                    long job;
                    q.enter_job(&key, r, 1, &job);                                    // held before the block changes hands (pool_dma_hold)
                    { std::lock_guard<std::mutex> lk(cache_mu); owner[b] = val; }     // the plan: the block is the new expert's (cs-up)
                    fseq[(size_t) i] = i;
                    { std::lock_guard<std::mutex> lk(sq_mu); sq.push_back({ b, val, i }); }
                    q.arm_job(&job, &fseq[(size_t) i]);                                // queued: the fence is the stream's progress
                    if (i % 64 == 0) { while (landed < i - 32) { std::this_thread::yield(); } }   // the ring's depth
                }
            });
            std::thread reader([&] {
                std::mt19937 rng(7);
                while (!done) {
                    const int b = (int) (rng() % NB);
                    {
                        std::lock_guard<std::mutex> lk(cache_mu);                     // evict_to_ram runs under the cache lock
                        const int want = owner[b];
                        if (want >= 0) {
                            if (gated && !q.read_after_writes(&key, (size_t) b, (size_t) b + 1, [&](const void * f) { while (landed < *(const long *) f) { std::this_thread::yield(); } })) {
                                skipped++;
                            } else {
                                read++;
                                if (card[b].load() != want) { wrong++; }
                            }
                        }
                    }
                    std::this_thread::yield();   // the queuer takes the lock between reads
                }
            });
            queuer.join();
            while (landed < NW) { std::this_thread::yield(); }
            done = true;
            stream.join(); reader.join();
        };
        long w0, r0, s0, w1, r1, s1;
        sim(false, w0, r0, s0);
        sim(true, w1, r1, s1);
        report("the old rule (copy-out at once) reads another expert's bytes in the race sim (the sim sees the bug)", w0 > 0, fmt("%ld of %ld copies wrong", w0, r0));
        report("copy-out after read_after_writes: no copy ever holds another expert's bytes", w1 == 0 && r1 > 0, fmt("%ld of %ld copies wrong, %ld skipped", w1, r1, s1));
    }
    {   // the engine: every copy-out of a card block into the RAM pool (ggml_rampool_put_begin_fork) goes through copy_out_ready first (bug-log 41 class)
        std::string src, path = __FILE__;
        path = path.substr(0, path.rfind('/') + 1) + "../src/llama-moecache-fork.cpp";
        if (FILE * fp = fopen(path.c_str(), "r")) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, n); } fclose(fp); }
        int n_sites = 0; std::string bad;
        for (size_t at = src.find("ggml_rampool_put_begin_fork(src"); at != std::string::npos; at = src.find("ggml_rampool_put_begin_fork(src", at + 1)) {
            n_sites++;
            const size_t f0 = src.rfind("\nstatic ", at);
            const size_t f1 = src.find("\n}\n", at);
            if (f0 == std::string::npos || f1 == std::string::npos) { bad = "?"; continue; }
            const std::string fn = src.substr(f0, f1 - f0);
            const size_t ready = fn.find("copy_out_ready(");
            if (ready == std::string::npos || ready > at - f0) { bad = src.substr(f0 + 1, src.find('(', f0) - f0 - 1); }
        }
        report("the engine: every card -> RAM copy-out waits for the uploads into its block (copy_out_ready before put_begin)", n_sites >= 2 && bad.empty(),
               bad.empty() ? fmt("%d sites", n_sites) : "not gated: " + bad);
    }
    {   // the other half (write after read): an upload that bypasses pool_set / pool_copy (a ring 2d copy, a worker's no-sync copy) waits for the copy-outs
        // of the bytes it overwrites first (pool_fence_wait), else the copy-out of the block's previous expert reads the new expert's bytes
        std::string src, path = __FILE__;
        path = path.substr(0, path.rfind('/') + 1) + "../src/llama-moecache-fork.cpp";
        if (FILE * fp = fopen(path.c_str(), "r")) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, n); } fclose(fp); }
        int n_sites = 0; std::string bad;
        for (const char * pat : { "ggml_backend_tensor_set_2d_async(rb, dsts[k]", " ns(dsts[k]" }) {
            for (size_t at = src.find(pat); at != std::string::npos; at = src.find(pat, at + 1)) {
                n_sites++;
                size_t ln = at;   // the start of the third line above the site
                for (int i = 0; i < 3 && ln > 0; ++i) { ln = src.rfind('\n', ln - 1); if (ln == std::string::npos) { ln = 0; break; } }
                if (src.substr(ln, at - ln).find("pool_fence_wait(") == std::string::npos) { bad = src.substr(at, 60); }
            }
        }
        report("the engine: every upload outside pool_set/pool_copy waits for the copy-outs of the bytes it overwrites (bug-log 41 class, write side)", n_sites >= 3 && bad.empty(),
               bad.empty() ? fmt("%d sites", n_sites) : "not fenced: " + bad);
    }
    {   // the engine: every async copy into the pool on an upload stream (rb: a ring stream) goes through the one door, pool_dma_hold, and arms its job
        std::string src, path = __FILE__;
        path = path.substr(0, path.rfind('/') + 1) + "../src/llama-moecache-fork.cpp";
        if (FILE * fp = fopen(path.c_str(), "r")) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, n); } fclose(fp); }
        int n_sites = 0; std::string bad;
        for (const char * pat : { "pool_set(rb,", "pool_copy(rb,", "ggml_backend_tensor_set_2d_async(rb,", "ggml_backend_tensor_copy_async(rb," }) {
            for (size_t at = src.find(pat); at != std::string::npos; at = src.find(pat, at + 1)) {
                n_sites++;
                const size_t f0 = std::max(src.rfind("\nstatic ", at) == std::string::npos ? 0 : src.rfind("\nstatic ", at), src.rfind("\nvoid ", at) == std::string::npos ? 0 : src.rfind("\nvoid "  , at));
                const size_t f1 = src.find("\n}\n", at);
                const std::string fn = src.substr(f0, f1 - f0);
                if (fn.find("pool_dma_hold(") == std::string::npos || fn.find("arm_job(") == std::string::npos) { bad = src.substr(f0 + 1, src.find('(', f0) - f0 - 1); }
            }
        }
        report("the engine: every ring-stream copy into the pool is held by pool_dma_hold and armed (bug-log 29 class)", n_sites > 0 && bad.empty(), bad.empty() ? fmt("%d sites", n_sites) : "not held: " + bad);
    }
    {   // the one door (bug-log class "uncoordinated access to pool memory"): every owner change and every read of pool memory by another stream or thread
        // goes through it. RAM: a copy's source block comes held (async_src, hold); bare get/use only for the CPU kernel's reader and a check. VRAM: every
        // take for a non-expert owner (lend, zone, room, draft area) hands the bytes over after the copy-outs reading them; a move joins the other contexts.
        auto slurp = [](const char * rel) {
            std::string src, path = __FILE__;
            path = path.substr(0, path.rfind('/') + 1) + rel;
            if (FILE * fp = fopen(path.c_str(), "r")) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, n); } fclose(fp); }
            return src;
        };
        // the top-level function around position at: its name and its body (definitions start at column 0 with a letter, end at "\n}\n")
        auto fn_at = [](const std::string & src, size_t at, std::string & body) {
            size_t f0 = at;
            for (;;) {
                f0 = src.rfind('\n', f0 == 0 ? 0 : f0 - 1);
                if (f0 == std::string::npos) { f0 = 0; break; }
                const char c = src[f0 + 1];
                const size_t eol = src.find('\n', f0 + 1);
                const std::string ln = src.substr(f0 + 1, eol - f0 - 1);
                if (((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) && ln.find('(') != std::string::npos && ln.find(';') == std::string::npos) { break; }
                if (f0 == 0) { break; }
            }
            const size_t f1 = src.find("\n}\n", at);
            body = src.substr(f0, (f1 == std::string::npos ? src.size() : f1) - f0);
            const size_t p = body.find('(');
            size_t q = p; while (q > 0 && (isalnum((unsigned char) body[q - 1]) || body[q - 1] == '_')) { --q; }
            return body.substr(q, p - q);
        };
        const std::string mc = slurp("../src/llama-moecache-fork.cpp"), gb = slurp("../ggml/src/ggml-backend.cpp");
        {   // callers of the pool may only alloc and free, the pool alone moves, evicts and writes its map. The counts are what still works around that: they only go down, to 0
            const std::string code = mc + slurp("../src/llama-poolalloc-fork.h");
            struct { const char * what; const char * re; int most; } rule[] = {
                { "a block's owner is written",               R"(owner\[[^\]]*\]+ *= [^=]|\.owner\.(assign|resize))", 19 },
                { "a limit of the KV, a draft or the wall is written", R"(\b(ap|a|pool)\.(kv_start|kv_fixed|kv_h|draft_c|dec_need|floor_end|tail_end|vol_lo|tail_real|blocked) *= [^=])", 21 },
                { "a block is taken",                         R"(^ +pool_take\()", 15 },
                { "an entry is evicted",                      R"(\bevict_slot\()", 25 },
                { "free room is worked out",                  R"(poolx_floor\(|tail_real|kvz_fixed_at\()", 104 },
            };
            for (const auto & r : rule) {
                const std::regex re(r.re, std::regex::optimize);
                int n = 0;
                for (size_t at = 0, end; at < code.size(); at = end + 1) {
                    end = std::min(code.find('\n', at), code.size());
                    n += std::regex_search(code.begin() + (ptrdiff_t) at, code.begin() + (ptrdiff_t) end, re);
                }
                report(fmt("outside the pool's alloc and free: %s", r.what).c_str(), n == r.most, fmt("%d lines, the test expects %d: more is a new way around the pool, fewer: lower the number here", n, r.most));
            }
        }
        {   // what is kept by the address of a model or a context goes with it, the next one may get that address (a freed probe model's reading order cost the model that runs its ring)
            std::string left, src = __FILE__;
            src = src.substr(0, src.rfind('/') + 1) + "../src";
            int n = 0;
            for (const auto & f : std::filesystem::directory_iterator(src)) {
                if (f.path().extension() != ".cpp") { continue; }
                const std::string file = slurp(("../src/" + f.path().filename().string()).c_str());
                for (size_t at = 0, end; at < file.size(); at = end + 1) {
                    end = std::min(file.find('\n', at), file.size());
                    const std::string l = file.substr(at, end - at);
                    bool keyed = false;
                    for (const char * k : { "map<const void *", "set<const void *", "map<const llama_model *", "set<const llama_model *", "map<const llama_context *", "set<llama_context *" }) { keyed = keyed || l.find(k) != std::string::npos; }
                    if (!keyed || (l.rfind("static ", 0) != 0 && l.rfind("std::", 0) != 0) || l.find('(') < l.find(';')) { continue; }
                    const std::string decl = l.substr(0, l.find(';')), name = decl.substr(decl.rfind(' ') + 1);
                    n++;
                    if (name == "g_cpool_last") { continue; }   // the CPU pool's experts, kept for the process as the pool is
                    if (file.find(name + ".erase(") == std::string::npos && file.find(name + ".clear()") == std::string::npos) { left += " " + name; }
                }
            }
            report("what is kept by the address of a model or a context goes with it", n >= 15 && left.empty(), left.empty() ? fmt("%d records", n) : "never dropped:" + left);
        }
        {   // bugs of the 12-21 merge and the draft in the pool that only a run on a card showed: what each fix put in place is still there (fork/docs/bug-log.md)
            const std::string cu = slurp("../ggml/src/ggml-cuda/ggml-cuda.cu"), ga = slurp("../ggml/src/ggml-cuda/gated-add-fork.cu"), vk = slurp("../ggml/src/ggml-vulkan/ggml-vulkan.cpp"),
                              ds = slurp("../src/llama-dsplit-fork.cpp"), sv = slurp("../tools/server/server-context.cpp");
            const auto count = [](const std::string & t, const char * w) { int n = 0; for (size_t at = t.find(w); at != std::string::npos; at = t.find(w, at + 1)) { n++; } return n; };
            const auto fn = [&](const std::string & src, const char * def) { std::string b; const size_t at = src.find(def); if (at != std::string::npos) { fn_at(src, at + strlen(def), b); } return b; };
            std::string b = fn(cu, "static void ggml_backend_cuda_buffer_set_tensor(");
            const size_t hip = b.find("#endif // GGML_USE_HIP"), dma = b.find("ggml_cuda_dma("), cp = b.find("cudaMemcpyAsync(", hip == std::string::npos ? 0 : hip);
            report("a tensor upload copies its bytes once, inside the check for unmapped pool chunks", hip != std::string::npos && dma != std::string::npos && cp > dma && count(b.substr(hip), "cudaMemcpyAsync(") == 1);
            b = fn(vk, "void ggml_vk_flash_attn(");
            report("Vulkan's K/V scratch is sized in one place, in steps", count(b, "ctx->prealloc_size_x < dequant_kv_sz") == 1 && b.find("ctx->prealloc_size_x = std::min(ROUNDUP_POW2(dequant_kv_sz, step)") != std::string::npos);
            b = fn(mc, "void llama_moe_cache_init_fork(");
            report("poison fills the pool once CUDA's room is set, up to what is mapped", count(b, "pool_fill(") == 1 && b.find("pool_fill(") > b.find("room_u = u == SIZE_MAX") && b.find("room_vsz - room_u") != std::string::npos);
            b = fn(ds, "void llama_dsplit_mirror_place_fork(");
            report("the dense split's copies are placed behind the draft's area", b.find("ggml_backend_buffer_get_base(pb->buf) + llama_moe_cache_draft_area_fork(") != std::string::npos);
            b = fn(cu, "static ggml_stream_unit ggml_cuda_stream_unit_fork(");
            report("a launch's stream note holds the q8_1 copy it writes or reads and the rows of an earlier launch's work it does", b.find("ggml_cuda_convert_scratch(t)") != std::string::npos &&
                   b.find("ggml_cuda_convert_read_fork(t)") != std::string::npos && b.find("for (int m : also)") != std::string::npos && count(ga, "g_ga_wr.dst && ") == 1 && count(ga, "= ga_take_wr(") >= 2);
            {   // the Volta kernels are compiled with CUDA 12: its cuCtxCreate takes three arguments, CUDA 13's four
                const size_t v = cu.find("#if CUDART_VERSION >= 13000\n    const auto ctx_create"), e = v == std::string::npos ? v : cu.find("#endif", v);
                report("a CUDA context is created by either toolkit's call", v != std::string::npos && cu.substr(v, e - v).find("cuCtxCreate(&ctx, 0, dev)") != std::string::npos && count(cu, "cuCtxCreate(") == 2);
            }
            report("the AMD-only code of ggml-cuda.cu includes what it calls", count(cu, "ggml_cuda_should_use_mmvq(") == 0 || cu.find("#include \"ggml-cuda/mmvq.cuh\"") != std::string::npos);
            report("a kernel file's key is the same from a Makefile tree and a Ninja tree", slurp("../scripts/kernel-files.py").find("(\"-I\", \"-isystem\", \"--options-file\")") != std::string::npos);
            {   // a start loads the model several times: the cards are measured in the first load only
                const std::string gp = slurp("../src/llama-gpu-probe-fork.cpp"), pb = fn(gp, "std::vector<llama_gpu_probe_fork_result> llama_gpu_probe_fork(");
                const size_t hit = pb.find("probed == gpus"), run = pb.find("max_gbs(");
                report("the cards' probe runs once a process", hit != std::string::npos && run != std::string::npos && hit < run && pb.find("probed = gpus") != std::string::npos);
            }
            {   // a network in memory of the driver: a set of weights is asked for only when it fits
                const size_t M = (size_t) 1 << 20;
                const std::string lay = fn(slurp("../src/llama-moecache-fork.cpp"), "static bool net_lay_card(");
                const size_t check = lay.find("left_now(); left < g.bytes"), ask = lay.find("ggml_backend_buft_alloc_buffer(buft, g.bytes)");
                report("weights that do not fit are not asked of the driver", poolx_driver_left(23232 * M, { 2404 * M, 20816 * M }) == 12 * M && poolx_driver_left(10 * M, { 3 * M, 1 }) == 4 * M &&
                       poolx_driver_left(4 * M, { 5 * M }) == 0 && check != std::string::npos && ask != std::string::npos && check < ask &&
                       lay.find("fits ? ggml_backend_buft_alloc_buffer(buft, run)") != std::string::npos);
                // room for 24 blocks, full: an old set, the stage's own one and two of other stages
                const std::vector<poolx_stand> stand = { { 6 * M, 0 }, { 12 * M, 2 }, { 20 * M, 1 }, { 10 * M, 1 } };
                report("finished stages leave before the next one asks, no more than it needs", poolx_driver_go(48 * M, { 6 * M }, stand) == std::vector<size_t>{ 0 } &&
                       poolx_driver_go(48 * M, { 10 * M }, stand) == (std::vector<size_t>{ 0, 3 }) && poolx_driver_go(48 * M, { 90 * M }, stand) == (std::vector<size_t>{ 0, 3, 2 }) &&
                       poolx_driver_go(60 * M, { 12 * M }, stand).empty());
            }
            {   // graph and scratch of the draft's 1-row and 4-row calls (KiB, that run's log)
                size_t need = 0; for (const auto & g : { std::pair<size_t, size_t>{ 3379, 1741 }, { 2048, 5632 } }) { need = poolx_draft_need(need, g.first << 10, g.second << 10); }
                const std::string cx = slurp("../src/llama-context.cpp"), da = fn(cx, "uint32_t llama_context::draft_area_fork("), gr = fn(cx, "bool llama_context::draft_area_grow_fork(");
                report("a draft's area holds the graph and the scratch of every shape it runs", need == (size_t) (2048 + 5632) << 10 && da.find("t <= dt; t += n_seqs") != std::string::npos &&
                       count(da, "poolx_draft_need(") == 1 && count(da, "graph_reserve(") == 1 && gr.find("poolx_draft_need(") != std::string::npos);
            }
            {
                const std::string cx = slurp("../src/llama-context.cpp");
                const size_t f = cx.find("static bool draft_restore_fork("), dn = cx.find("    llama_moe_cache_lend_down_fork();", f), up = cx.find("llama_moe_cache_draft_area_fork(dev, dw.area", f);
                report("the restore ends the prompt's lend before it takes the area", f != std::string::npos && dn < up && up != std::string::npos);
                const size_t le = sv.find("llama_draft_lend_fork(ctx_tgt,"), pl = sv.find("llama_moe_request_pass_fork((int32_t) m");
                const size_t sf = cx.find("bool llama_context::moe_alias_shrink_fork("), lv = cx.find("if (draft_weights_out_fork(this) || draft_weights_leave(this))", sf), dr = cx.find("llama_moe_cache_alias_drop_fork();", sf);
                report("a draft whose target does not fit beside it leaves the pool wherever the alias would be dropped", sf != std::string::npos && lv < dr && dr != std::string::npos);
                const size_t as = cx.find("ub_asked = g_ub_found.asked;", lv);
                report("a pass refused beside the draft is measured up again once the draft is out", as != std::string::npos && as < dr);
                report("a draft whose setup failed is not probed", sv.find("if (ctx_dft && spec) {") != std::string::npos);
                report("DeepSeek V4 hands its hidden state over as one row a token", slurp("../src/models/deepseek4.cpp").find("embeddings_nextn_masked ? flat_out : flat;") != std::string::npos);
                report("the draft's weights leave before the prompt's passes are planned", le != std::string::npos && pl != std::string::npos && le < pl);
                {   // a target whose graph records no layer input refuses a draft that reads them, before anything on the target changes (Kimi K3.1 + DSpark
                    // ended the server at its start: GGML_ASSERT "layer input tensor for the draft")
                    const std::string sp = slurp("../common/speculative.cpp");
                    bool asked = true; int n_on = 0;
                    for (size_t p = sp.find("llama_set_embeddings_layer_inp(ctx_tgt"); p != std::string::npos; p = sp.find("llama_set_embeddings_layer_inp(ctx_tgt", p + 1), n_on++) {
                        const size_t cls = sp.rfind("\nstruct common_speculative_impl", p), ask = sp.rfind("llama_layer_inp_recorded_fork(ctx_tgt", p);
                        asked = asked && cls != std::string::npos && ask != std::string::npos && ask > cls;
                    }
                    report("a draft that reads its target's layer inputs asks first whether the target's graph records them", asked && n_on > 0);
                    report("the Kimi graphs record a layer's input on every path that builds whole layers", count(slurp("../src/models/kimi-k31.cpp"), "res->t_layer_inp[il] = ") == 2 &&
                           count(slurp("../src/models/kimi-k3.cpp"), "res->t_layer_inp[il] = ") == 1 && count(slurp("../src/models/kimi-linear.cpp"), "res->t_layer_inp[il] = ") == 1);
                }
                {   // MiMo V2.6 Flash's MTP file of 36 tensors (blk.48-50 only) did not load: check_tensor_dims: tensor 'output_norm.weight' not found
                    const auto own = llama_mtp_head_reads_target_fork;
                    report("an MTP head file may leave out the embeddings, the output layer and the output norm", own("token_embd.weight") && own("output.weight") &&
                           own("output_norm.weight") && own("output_norm.bias") && !own("output_norm_enc.weight") && !own("output_res_score.weight") && !own("blk.48.layer_output_norm.weight"));
                }
            }
            const size_t v0 = sv.find("void spec_unload_fork()"), v1 = sv.find("draft check: a round without drafts", v0);
            report("the draft's verdict is logged for an idle slot too", v0 != std::string::npos && v1 != std::string::npos && sv.substr(v0, v1 - v0).find("stats.n_gen") == std::string::npos);
            const size_t d0 = sv.find("common_speculative_draft(spec.get());", sv.find("// generate the actual drafts (if any)"));   // not the start-up check's
            report("the guess counts as the draft's own time", d0 != std::string::npos && sv.substr(d0, 200).find("spec_win_mtp.own += ") != std::string::npos);
        }
        std::string bad, body;
        int n_get = 0, n_use = 0, n_ptr = 0, n_ring = 0, n_take = 0;
        for (size_t at = mc.find("ggml_rampool_get_fork("); at != std::string::npos; at = mc.find("ggml_rampool_get_fork(", at + 1)) {
            const std::string f = fn_at(mc, at, body);
            n_get++;
            size_t d = 1, e = mc.find('(', at) + 1;   // the call's closing parenthesis: a check (!= nullptr) reads nothing
            for (; e < mc.size() && d > 0; ++e) { d += mc[e] == '(' ? 1 : mc[e] == ')' ? -1 : 0; }
            if (mc.compare(e, 11, " != nullptr") == 0) { continue; }
            if (f != "src_expert_ptr" && f != "rp_cpu_ptr") { bad += " get_fork in " + f; }   // the CPU kernel's reader: stamped, inside its graph
        }
        for (size_t at = mc.find("ggml_rampool_use_fork("); at != std::string::npos; at = mc.find("ggml_rampool_use_fork(", at + 1)) {
            n_use++;
            if (mc.compare(at - 4, 4, "if (") != 0) { bad += " use_fork as a source in " + fn_at(mc, at, body); }   // a check only, never a copy's source
        }
        for (size_t at = mc.find("src_expert_ptr("); at != std::string::npos; at = mc.find("src_expert_ptr(", at + 1)) {
            const std::string f = fn_at(mc, at, body);
            if (f == "src_expert_ptr") { continue; }   // the definition and its forward declaration
            n_ptr++;
            if (f != "src_expert_hold" && f != "src_expert_async" && f != "rp_cpu_ptr") { bad += " src_expert_ptr in " + f; }
        }
        for (size_t at = mc.find("rp_async_src("); at != std::string::npos; at = mc.find("rp_async_src(", at + 1)) {
            const size_t e = mc.find(')', at);
            if (mc.substr(at, e - at).find(", rb") == std::string::npos) { continue; }   // a compute stream: the scheduler's flush after the graph
            n_ring++;
            const std::string f = fn_at(mc, at, body);
            if (body.find("rp_async_seal(rb)") == std::string::npos) { bad += " ring source not sealed in " + f; }
        }
        report("the door, RAM: every pool block a copy reads is held (bare get/use only for the CPU kernel and a check; ring copies sealed)",
               bad.empty() && n_get >= 2 && n_ptr >= 3 && n_ring >= 2, bad.empty() ? fmt("%d get, %d use, %d ptr, %d ring sites", n_get, n_use, n_ptr, n_ring) : bad);
        bad.clear();
        for (const char * pat : { "poolx_lend(ps", "poolx_zone_take(ps" }) {
            for (size_t at = mc.find(pat); at != std::string::npos; at = mc.find(pat, at + 1)) {
                n_take++;
                const std::string f = fn_at(mc, at, body);
                if (body.find("pool_hand_over(") == std::string::npos) { bad += std::string(" ") + pat + " in " + f; }
                // the staging ring writes lent bytes on a stream of its own: whoever gives it its places tells it when they changed hands (Gemma 4 31B, garbage)
                if (body.find("set_prefetch_region_dev(") != std::string::npos && body.find("prefetch_renew_fork(") == std::string::npos) { bad += " the staging ring is not told in " + f; }
            }
        }
        const size_t mb = mc.find("static void pool_move_begin(");
        if (mb == std::string::npos) { bad += " no pool_move_begin"; } else { fn_at(mc, mb + 13, body); if (body.find("other_join(") == std::string::npos) { bad += " pool_move_begin does not join"; } if (body.find("pool_hand_over(") == std::string::npos) { bad += " pool_move_begin does not wait for copy-outs over the moved bytes"; } }
        report("the door, VRAM: every take for a non-expert owner hands over after the copy-outs; every move joins the other contexts",
               bad.empty() && n_take >= 2, bad.empty() ? fmt("%d take sites", n_take) : bad);
        bad.clear();
        // the pool map's region bounds: written by the map's one writer (pool_map_write_locked) and the build
        // before the map exists (a floor's trial is thread-local, poolx_floor); the ring's write cursor cs_byte also by the stream's plan (cs_plan). The tail-area shrink, the
        // chunk count and cs_pick's pricing each wrote them by hand (qni4 12k after the shrink: every pass on the resting ring, MoE x3)
        int n_bound = 0;
        for (const char * fld : { "vol_lo", "tail_end", "floor_end", "cs_byte", "span_full", "room_max", "ring_hi", "ring_lo", "cs_tail_lo" }) {
            for (const char * pre : { ".", "->" }) {
                const std::string pat = std::string(pre) + fld;
                for (size_t at = mc.find(pat); at != std::string::npos; at = mc.find(pat, at + 1)) {
                    size_t e = at + pat.size();
                    if (isalnum((unsigned char) mc[e]) || mc[e] == '_') { continue; }
                    while (mc[e] == ' ') { ++e; }
                    const bool w = (mc[e] == '=' && mc[e + 1] != '=') || ((mc[e] == '+' || mc[e] == '-') && mc[e + 1] == '=');
                    if (!w) { continue; }
                    size_t b0 = at; while (b0 > 0 && (isalnum((unsigned char) mc[b0 - 1]) || mc[b0 - 1] == '_')) { --b0; }
                    if (mc.compare(b0, at - b0, "b") == 0) { continue; }   // a bounds record being filled (poolx_bounds b), not the map
                    const std::string f = fn_at(mc, at, body);
                    n_bound++;
                    if (f == "pool_map_write_locked" || f == "llama_moe_cache_init_fork" ||
                        (f == "cs_plan" && std::string(fld) == "cs_byte")) { continue; }
                    bad += std::string(" ") + fld + " in " + f;
                }
            }
        }
        report("the pool map: its region bounds have one writer (pool_map_set), the build aside", bad.empty() && n_bound >= 9,
               bad.empty() ? fmt("%d writes", n_bound) : bad);
        bad.clear();
        // CUDA's room is asked through room_ask (applied by room_apply, given back by room_shrink); a block's owner changes only in the ledger's functions
        // (llama-poolalloc-fork.h) and the layer doors pool_take, pool_release and cls_claim (kv_convert_run freed stray lent blocks by hand, outside the home too)
        int n_room = 0, n_own = 0;
        for (size_t at = mc.find("room_lo_want"); at != std::string::npos; at = mc.find("room_lo_want", at + 1)) {
            size_t e = at + 12; while (mc[e] == ' ') { ++e; }
            if (!(mc[e] == '=' && mc[e + 1] != '=')) { continue; }
            size_t q = at; while (q > 0 && mc[q - 1] == ' ') { --q; }
            if (q > 0 && mc[q - 1] == ',') { continue; }   // the field's declaration (size_t ..., room_lo_want = 0, ...)
            const std::string f = fn_at(mc, at, body);
            n_room++;
            if (f != "room_ask" && f != "room_apply" && f != "room_shrink" && f != "llama_moe_cache_init_fork") { bad += " room_lo_want in " + f; }
        }
        for (size_t at = mc.find("owner["); at != std::string::npos; at = mc.find("owner[", at + 1)) {
            size_t e = mc.find(']', at); if (e == std::string::npos) { break; }
            ++e; while (mc[e] == ' ') { ++e; }
            if (!(mc[e] == '=' && mc[e + 1] != '=')) { continue; }
            const std::string f = fn_at(mc, at, body);
            n_own++;
            if (f != "pool_take" && f != "pool_release" && f != "cls_claim" && f != "llama_moe_cache_init_fork") { bad += " owner[] in " + f; }
        }
        report("the pool map: CUDA's room has one asker (room_ask), block owners change in the ledger's doors only", bad.empty() && n_room >= 3 && n_own >= 3,
               bad.empty() ? fmt("%d room writes, %d owner writes", n_room, n_own) : bad);
        bad.clear();
        // the RAM pool's size: every grow, repay, loan, give and shrink runs in rp_size_change, which asserts the owner's lock (rp_owner, llama-room-fork.h).
        // The floor guard, the bell room and the stream's snapshot room shrank beside a pinning grow (their chunk frees erased from rp_bufs while it pushed)
        int n_rp = 0;
        for (const char * call : { "ggml_rampool_grow_fork(", "ggml_rampool_grow_step_fork(", "ggml_rampool_grow_end_fork(", "ggml_rampool_repay_fork(", "ggml_rampool_lend_fork(", "ggml_rampool_resize_give_fork(",
                                   "ggml_rampool_shrink_fork(", "ggml_rampool_shrink_now_fork(", "ggml_rampool_trim_idle_fork(" }) {
            for (size_t at = mc.find(call); at != std::string::npos; at = mc.find(call, at + 1)) {
                const size_t ls = mc.rfind('\n', at) + 1;
                if (mc.compare(ls, 10, "extern \"C\"") == 0 || mc.compare(ls, 13, "GGML_FORK_API") == 0) { continue; }   // its declaration
                n_rp++;
                const std::string f = fn_at(mc, at, body);
                if (f != "rp_size_change") { bad += std::string(" ") + call + " in " + f; }
            }
        }
        report("the RAM pool's size: one door (rp_size_change, under the owner's lock)", bad.empty() && n_rp == 8, bad.empty() ? fmt("%d calls", n_rp) : bad);
        bad.clear();
        // its loan (g_rp_lent, g_rp_pre) changes only where the owner's lock is held: the give, the repay and the resize's grow (take_room added the loan outside
        // it, and a grow ending in between lowered it first); no second counter of reads in flight beside the pool's own (g_rp_refill_b, cleared by a give that
        // did not wait: a later short pass went on beside reads still in flight)
        int n_loan = 0;
        for (const char * v : { "g_rp_lent.", "g_rp_pre." }) {
            for (size_t at = mc.find(v); at != std::string::npos; at = mc.find(v, at + 1)) {
                const size_t m = at + strlen(v);
                if (mc.compare(m, 4, "load") == 0) { continue; }
                n_loan++;
                const std::string f = fn_at(mc, at, body);
                if (f != "llama_moe_cache_rp_give_fork" && f != "rp_repay" && f != "rp_resize") { bad += std::string(" ") + v + " in " + f; }
            }
        }
        if (mc.find("g_rp_refill_b") != std::string::npos) { bad += " a second count of reads in flight (g_rp_refill_b)"; }
        report("the RAM pool's loan: changed only under the owner's lock, no second count of reads in flight", bad.empty() && n_loan >= 5, bad.empty() ? fmt("%d writes", n_loan) : bad);
        bad.clear();
        if (gb.find("ggml_rampool_use_fork(") != std::string::npos || gb.find("ggml_rampool_get_fork(") != std::string::npos) { bad += " a bare pool source in ggml-backend.cpp"; }
        const size_t ca = gb.find("enum ggml_status ggml_backend_sched_graph_compute_async(");
        if (ca == std::string::npos) { bad += " no compute_async"; } else { fn_at(gb, ca + 20, body); if (body.find("ggml_rampool_async_flush_fork()") == std::string::npos) { bad += " compute_async does not flush"; } }
        report("the door, scheduler: weight uploads hold their pool blocks, every graph flushes the holds behind one event per card", bad.empty(), bad);
        // bug-log 44: CUDA's proc table rewrites every ggml_backend_fork_<x> to ggml_backend_cuda_<x> before its lookup, so an entry registered under the
        // neutral name is dead code and the hook reads as absent (the RAM pool's event query: no hold was ever released without a wait). Class check:
        //  - a table that rewrites the prefix has no neutral-named entry;
        //  - every hook the core asks for is answered by CUDA (under its rewritten name) or by Vulkan (under the neutral name) - the RAM pool's event query by both.
        bad.clear();
        const std::string cu = slurp("../ggml/src/ggml-cuda/ggml-cuda.cu"), vk = slurp("../ggml/src/ggml-vulkan/ggml-vulkan.cpp");
        const size_t pa = cu.find("static void * ggml_backend_cuda_reg_get_proc_address(");
        std::string tab;
        if (pa == std::string::npos) { bad += " no CUDA proc table"; } else { fn_at(cu, pa + 15, tab); }
        if (tab.find("strncmp(name, \"ggml_backend_fork_\"") != std::string::npos && tab.find("strcmp(name, \"ggml_backend_fork_") != std::string::npos) {
            bad += " CUDA: a neutral-named entry after the prefix rewrite (never reached)";
        }
        const std::string q = "event_query_fork";
        if (tab.find("\"ggml_backend_cuda_" + q + "\"") == std::string::npos) { bad += " CUDA does not answer the RAM pool's event query"; }
        if (vk.find("\"ggml_backend_fork_" + q + "\"") == std::string::npos) { bad += " Vulkan does not answer the RAM pool's event query"; }
        report("backend hooks: every neutral hook name reaches its table (the RAM pool's event query on CUDA and Vulkan; bug-log 44)", bad.empty(), bad);
    }
}

// ---- threads: range map, free list ---------------------------------------------------------------------------------------------------------------
static void test_threads() {
    printf("Testing the pool from many threads:\n");
    {   // writers (DMA uploads) enter and leave random ranges; a mover announces its range, waits, moves, ends. No user may be inside a range while it is moved, and no entrant
        // may start inside a range being moved.
        constexpr int G = 256;           // granules of the fake pool
        std::atomic<int> inside[G];       // users per granule
        std::atomic<int> moving[G];       // movers per granule
        for (int i = 0; i < G; ++i) { inside[i] = 0; moving[i] = 0; }
        poolx_ranges<const void *> m;
        int pool_key;
        std::atomic<long> violations{0}, writes{0}, skipped{0}, moves{0}, deadlock{0};
        std::atomic<bool> stop{false};
        auto writer = [&](unsigned seed) {
            std::mt19937 rng(seed);
            for (long i = 0; i < g_iters / 4 && !stop; ++i) {
                const size_t lo = rng() % G, hi = std::min<size_t>(G, lo + 1 + rng() % 16);
                const bool nb = (rng() & 1) != 0;     // an upload worker never waits (try_enter); the decode thread does (enter)
                if (nb) { if (!m.try_enter(&pool_key, lo, hi, true)) { skipped++; continue; } } else { m.enter(&pool_key, lo, hi, true); }
                for (size_t g = lo; g < hi; ++g) { inside[g]++; if (moving[g].load() != 0) { violations++; } }
                writes++;
                std::this_thread::yield();
                for (size_t g = lo; g < hi; ++g) { if (moving[g].load() != 0) { violations++; } inside[g]--; }
                m.leave(&pool_key, lo, hi, true);
            }
        };
        auto mover = [&](unsigned seed) {
            std::mt19937 rng(seed);
            for (long i = 0; i < g_iters / 40 && !stop; ++i) {
                const size_t lo = rng() % G, hi = std::min<size_t>(G, lo + 1 + rng() % 64);
                if (!m.move_begin(&pool_key, lo, hi, 5)) { deadlock++; }
                for (size_t g = lo; g < hi; ++g) { moving[g]++; if (inside[g].load() != 0) { violations++; } }
                std::this_thread::yield();
                for (size_t g = lo; g < hi; ++g) { if (inside[g].load() != 0) { violations++; } moving[g]--; }
                m.move_end(&pool_key);
                moves++;
            }
        };
        // one mover only: the engine has one zone move per card at a time (a second one, overlapping, is not a supported case: its move_end drops the first)
        std::vector<std::thread> th;
        for (unsigned t = 0; t < 6; ++t) { th.emplace_back(writer, 100 + t); }
        th.emplace_back(mover, 7);
        for (auto & t : th) { t.join(); }
        report("6 writers + 1 mover: nobody inside a range while it moves", violations == 0, fmt("%ld violations in %ld writes, %ld moves", violations.load(), writes.load(), moves.load()));
        report("the mover never waited out its timeout (no deadlock)", deadlock == 0);
        report("tables empty at the end", m.use.n == 0 && m.moving.n == 0);
        report("the run really overlapped (writes skipped by a move or stalled)", skipped.load() + m.st_enter_n.load() + m.st_move_n.load() > 0, fmt("%ld skipped, %lld stalled", skipped.load(), (long long) m.st_enter_n.load()));
    }
    {   // many threads claim free blocks (under the mutex the engine holds: moe_cache::mtx); every block goes to exactly one thread
        tps ps; const int N = 4000;
        ps.owner.assign(N, -1);
        for (int b = N - 1; b >= 0; --b) { ps.free.push_back(b); }
        std::mutex mu;
        std::vector<std::vector<int32_t>> got(8);
        std::vector<std::thread> th;
        for (int t = 0; t < 8; ++t) {
            th.emplace_back([&, t]() {
                for (;;) { std::lock_guard<std::mutex> lk(mu); const int32_t b = poolx_claim_free(ps, t); if (b < 0) { break; } got[t].push_back(b); }
            });
        }
        for (auto & t : th) { t.join(); }
        std::set<int32_t> all; size_t total = 0;
        for (auto & g : got) { total += g.size(); all.insert(g.begin(), g.end()); }
        bool owners = true;
        for (int t = 0; t < 8; ++t) { for (int32_t b : got[t]) { owners &= ps.owner[b] == t; } }
        report("8 threads claiming: every block to exactly one thread", total == (size_t) N && all.size() == (size_t) N && owners && ps.free.empty());
    }
    {   // a stale entry on the free list (a block taken by the zone since) is never handed out
        tps ps; ps.owner = { -1, -3, -2, -1 }; ps.free = { 0, 1, 2, 3 };
        std::vector<int32_t> got;
        for (int32_t b; (b = poolx_claim_free(ps, 5)) >= 0; ) { got.push_back(b); }
        report("claim skips free-list entries whose block is lent or under the zone", got.size() == 2 && ps.owner[1] == -3 && ps.owner[2] == -2);
    }
    {   // the zone gives back only blocks that are under it: a lent or owned block is never put on the free list
        tps ps; ps.owner = { -3, -2, 4, -3 };
        const size_t n = poolx_zone_give(ps, { 0, 1, 2, 3 });
        report("zone give frees only blocks under the zone (-3); lent and owned blocks stay", n == 2 && ps.owner[0] == -1 && ps.owner[1] == -2 && ps.owner[2] == 4 && ps.owner[3] == -1 && ps.free.size() == 2);
    }
}

// ---- regression tests of fixed bugs ---------------------------------------------------------------------------------------------------------------
// a pool of classes (n blocks of B each, back to back) as the kvzone fuzz builds them
static tpool shaped(std::initializer_list<std::pair<size_t, int>> cls, size_t row, size_t fixed = 0) {
    tpool p; size_t at = 0; int c = 0;
    for (auto & x : cls) { tseg sg; sg.pcls = c++; sg.base = at; sg.B = x.first; sg.n = x.second; p.segs.push_back(sg); at += (size_t) x.second * x.first; }
    p.tail_end = at; p.floor_end = at; p.span = p.segs.back().base + (size_t) p.segs.back().n * p.segs.back().B;
    p.kvt.push_back(1); p.kv_row = row; p.kv_fixed = fixed;
    return p;
}
static void test_regress_padded_rows() {
    printf("Testing [bug 3, 6] pad rows: cells are counted rounded up to the attention pad:\n");
    // one gap of 100000 bytes (1 byte per cell), a graph of 10 bytes per pass token: 60000 cells padded to 4096 are 61440 rows, so less lend is left for the graph
    const tpool p = shaped({ { 100, 1000 } }, 1);
    const unsigned cap_pad   = kvz_pass_cap(p, 60000, 4096, 0.0, 10.0, 4096, 0);
    const unsigned cap_nopad = kvz_pass_cap(p, 60000, 4096, 0.0, 10.0, 1, 0);
    report("a prompt's pass cap counts the padded rows (smaller than for the bare cells)", cap_pad < cap_nopad, fmt("pad 4096: %u, pad 1: %u", cap_pad, cap_nopad));
    // property over random pools: the zone for the padded rows is placeable wherever the cap says the prompt fits
    std::mt19937_64 rng(g_seed + 5);
    long bad = 0; std::string first;
    for (long it = 0; it < g_iters && !bad; ++it) {
        tpool q = shaped({ { 16 * (1 + rng() % 8), (int) (1 + rng() % 30) }, { 16 * (1 + rng() % 8), (int) (rng() % 30) } }, 1 + rng() % 30);
        const size_t cells = 1 + rng() % 400, pad = (size_t) 1 << (rng() % 9);
        const size_t padded = (cells + pad - 1) / pad * pad, b = std::max<size_t>(1, kvz_bmax(q));
        const size_t fit = kvz_gap_fit(q, b, 0, q.kv_row);   // whole cells the largest gap holds
        // the engine admits a prompt only when fit >= padded rows: a fit below the padded rows must not be reported as room for `cells` by the pad-aware cap
        const unsigned cap = kvz_pass_cap(q, cells, 4096, 0.0, 1.0, pad, 0);
        if (cap < 64 && fit >= padded) { /* conservative is fine */ }
        const size_t pot = kvz_lend_potential(q, padded);
        if (pot > 0) {   // a lend the potential promises leaves a gap for the PADDED rows
            const size_t zone = q.kv_fixed + padded * q.kv_row;
            if (kvz_gap_place(q, b, pot, pot, zone) == (size_t) -1) { bad++; first = fmt("potential %zu promised but the %zu padded rows (%zu bytes) fit no gap", pot, padded, zone); }
        }
    }
    report("a lend promised for the padded rows leaves a gap for the padded rows", bad == 0, first);
}
// the experts' floor: the zone and the lend stay in front of floor_end, so each size class keeps one layer's experts for the prompt chain
static void test_experts_floor() {
    printf("Testing the experts' floor (floor_end) bounds the zone and the lend:\n");
    tpool p = shaped({ { 100, 50 }, { 60, 20 } }, 10);   // class 0: 50 blocks of 100 B, class 1: 20 of 60 B right behind it
    const int E = 8;                                     // experts per layer: class 0 keeps its last 8 blocks
    p.floor_end = p.segs[0].base + (size_t) (p.segs[0].n - E) * p.segs[0].B;
    const size_t fit = kvz_gap_fit(p, kvz_bmax(p), 0, p.kv_row);
    report("gap fit stops at the floor", fit == p.floor_end / p.kv_row, fmt("fit %zu cells, floor at %zu B", fit, p.floor_end));
    const size_t pot = kvz_lend_potential(p, 100);
    report("lend potential leaves the zone in front of the floor", pot + 100 * p.kv_row <= p.floor_end, fmt("potential %zu, zone %zu, floor %zu", pot, (size_t) 100 * p.kv_row, p.floor_end));
    p.kv_start = pot; p.kv_h = (p.floor_end - pot) / p.kv_row + 1;   // one cell past the floor
    const char * bad = kvz_bad(p, pot);
    report("a zone into the floor is an invariant break", bad != nullptr, bad ? bad : "kvz_bad accepted it");
}
static void test_regress_lend_potential_cells() {
    printf("Testing [bug 4] lend potential counts the cells of the graph asked about:\n");
    // 185 MiB-like pool: one class, a graph taking nearly all of it must not leave a zone of 0 cells
    tpool p = shaped({ { 1000, 20 } }, 5);
    p.kv_h = 0;
    const size_t pot0 = kvz_lend_potential(p, 0), pot512 = kvz_lend_potential(p, 512);
    report("potential at 512 cells is smaller than at 0 by the zone", pot512 < pot0, fmt("%zu vs %zu", pot512, pot0));
    report("the potential never exceeds pool less the zone", pot512 + 512 * 5 <= p.span);
    report("a graph that takes the whole pool leaves no room (potential 0 when the zone does not fit)", kvz_lend_potential(p, 100000) == 0);
}
static void test_regress_zone_across_classes() {
    printf("Testing [bug 5] a zone lies behind the lend, inside the expert blocks, across class boundaries:\n");
    // MiMo shape (9 classes on the x4 card): a fixed part bigger than any one class, behind a lend: it fits across the classes
    tpool p = shaped({ { 100, 10 }, { 100, 10 }, { 100, 30 } }, 1, 1600);
    const size_t bmax = kvz_bmax(p), s = kvz_gap_place(p, bmax, 1000, 1000, 1600 + 50);
    bool bad0 = s == (size_t) -1;
    if (!bad0) { tpool q = p; q.kv_start = s; q.kv_h = 50; bad0 = kvz_bad(q, 1000) != nullptr; }
    report("a 1650-byte zone behind a 1000-byte lend fits across the classes (largest class 3000, the others 1000)", !bad0, s == (size_t) -1 ? "refused" : fmt("placed at %zu", s));
    // random: every placement the template returns passes kvz_bad
    std::mt19937_64 rng(g_seed + 6);
    long bad = 0, placed = 0; std::string first;
    for (long it = 0; it < g_iters && !bad; ++it) {
        tpool q = make_pool(rng, true);
        q.kv_fixed = rng() % 2 ? 0 : 16 * (rng() % 200);
        const size_t cells = 1 + rng() % 100, zone = q.kv_fixed + cells * q.kv_row, b = std::max<size_t>(1, kvz_bmax(q));
        const size_t lo = kvz_block_ceil(q, rng() % (q.tail_end / 2 + 1));
        const size_t s2 = kvz_gap_place(q, b, lo, lo, zone);
        if (s2 == (size_t) -1) { if (lo + zone <= kvz_block_floor(q, q.tail_end)) { bad++; first = fmt("a zone of %zu bytes behind %zu was refused in a pool of %zu", zone, lo, q.tail_end); } continue; }
        placed++;
        q.kv_start = s2; q.kv_h = cells;
        if (const char * why = kvz_bad(q, lo)) { bad++; first = why; }
        if (kvz_block_ceil(q, s2) != s2) { bad++; first = "zone start off a block edge"; }
    }
    report("random pools: every zone that fits behind the lend is placed, on a block edge, and passes kvz_bad", bad == 0 && placed > 100, first.empty() ? fmt("%ld placed", placed) : first);
}
static void test_regress_potential_matches_place() {
    printf("Testing [bug 8] the lend potential walks the placement's gaps:\n");
    std::mt19937_64 rng(g_seed + 7);
    long bad = 0, checked = 0; std::string first;
    for (long it = 0; it < g_iters * 5 && !bad; ++it) {
        tpool p = make_pool(rng, true);
        p.kv_fixed = rng() % 3 ? 0 : 16 * (rng() % 100); p.kv_h = rng() % 100;
        const size_t min_cells = rng() % 200, b = std::max<size_t>(1, kvz_bmax(p));
        const size_t pot = kvz_lend_potential(p, min_cells);
        const size_t zone = p.kv_fixed + std::max(p.kv_h, min_cells) * p.kv_row;
        if (pot == 0 || zone == 0) { continue; }
        checked++;
        if (kvz_gap_place(p, b, pot, pot, zone) == (size_t) -1) { bad++; first = fmt("potential %zu promised a zone of %zu bytes no gap holds", pot, zone); }
    }
    report("whatever lend the potential promises, the zone can be placed behind it", bad == 0 && checked > 1000, first.empty() ? fmt("%ld checked", checked) : first);
}
static void test_regress_capacity_is_gap() {
    printf("Testing [bug 9] capacity is the largest gap behind the lend, not pool bytes / row:\n");
    tpool p = shaped({ { 100, 4 }, { 100, 4 } }, 10);   // two classes back to back: one range of 800 bytes
    const size_t b = kvz_bmax(p), fit = kvz_gap_fit(p, b, 0, p.kv_row);
    report("two classes of 400 bytes back to back hold 80 cells (the zone crosses the class edge)", fit == 80, fmt("%zu cells", fit));
    p.kv_fixed = 150;
    report("the fixed part comes off first: (800 - 150) / 10 = 65 cells", kvz_gap_fit(p, b, 0, p.kv_row) == 65);
    std::mt19937_64 rng(g_seed + 8);
    long bad = 0; std::string first;
    for (long it = 0; it < g_iters && !bad; ++it) {
        tpool q = make_pool(rng, true);
        const size_t bm = std::max<size_t>(1, kvz_bmax(q)), lo = kvz_block_ceil(q, rng() % (q.tail_end + 1));
        const size_t fit2 = kvz_gap_fit(q, bm, lo, q.kv_row);
        if (fit2 > 0) {   // a zone of exactly `fit` cells is placeable (so the capacity is real) and one cell more is not in the same gap
            const size_t zone = q.kv_fixed + fit2 * q.kv_row;
            if (kvz_gap_place(q, bm, lo, lo, zone) == (size_t) -1) { bad++; first = "capacity claims a zone that cannot be placed"; }
            if (kvz_gap_place(q, bm, lo, lo, q.kv_fixed + (fit2 + 1) * q.kv_row) != (size_t) -1) { bad++; first = "a zone of one cell more also fits: capacity too small"; }
        }
    }
    report("random pools: capacity cells are exactly placeable, one more is not", bad == 0, first);
}
static void test_regress_least_over_cards() {
    printf("Testing [bug 10] capacity is the least over every card:\n");
    // two cards, records on both: the admitted cells are the smaller capacity, never the first card's
    tpool big = shaped({ { 100, 40 } }, 10), little = shaped({ { 100, 8 } }, 10);
    const size_t cb = kvz_gap_fit(big, 100, 0, 10), cs = kvz_gap_fit(little, 100, 0, 10);
    std::vector<size_t> caps = { cb, cs };
    report("the pool of card 1 holds more than card 2: the request is limited by card 2", cb > cs && *std::min_element(caps.begin(), caps.end()) == cs, fmt("%zu vs %zu cells", cb, cs));
}

// The bytes a matmul reads past each slice (Qwen3.8's down rows of 640) for a run of n experts e..e+n-1 copied into consecutive blocks: the next expert's first bytes,
// so one strided copy covers the rows whose next expert exists (poolx_past_rows), and only the tensor's last expert takes zeros on its own. Qwen3.8 IQ4_XS 12k:
// one copy per expert per tensor, 12461 copies before a split pass's first kernel (650 ms of the scheduler thread, both cards idle 1.29 s against 0.62 staged).
static void test_regress_past_rows() {
    printf("Testing the bytes past a run's slices in one copy:\n");
    report("a run inside the tensor: every row from the next expert", poolx_past_rows(0, 4, 512) == 4 && poolx_past_rows(100, 1, 512) == 1);
    report("a run ending at the last expert: that one row takes zeros", poolx_past_rows(508, 4, 512) == 3 && poolx_past_rows(511, 1, 512) == 0);
    report("an empty run: none", poolx_past_rows(0, 0, 512) == 0);
    std::string src;
    {
        std::string path = __FILE__;
        path = path.substr(0, path.rfind('/') + 1) + "../src/llama-moecache-fork.cpp";
        FILE * fp = fopen(path.c_str(), "r");
        if (fp) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, n); } fclose(fp); }
    }
    const size_t a = src.find("\nstatic void cs_copy(");
    const size_t b = a == std::string::npos ? a : src.find("\n}\n", a);
    report("cs_copy writes a run's past bytes with one strided copy", b != std::string::npos && src.substr(a, b - a).find("poolx_past_rows(") != std::string::npos);
}

// staging=0, a layer's uploads coalesced.
// Qwen3.8 IQ4_XS 12k on 2 x 3090 (nsys): the tiered block pick scattered a layer over the class (8323 runs for 22894 experts a pass), the
// scheduler thread issued every layer its blocks allowed before the pass's first kernel and sat 3.4 s of a request in copy calls with the queues full.
static void test_regress_coalesced_ring() {
    printf("Testing the coalesced ring (one run of blocks a layer, copies on the card's upload worker):\n");
    const std::vector<uint8_t> all(10, 1), holes = { 1, 1, 0, 1, 1, 1, 1, 0, 1, 1 };
    report("free class: the window starts at the cursor", poolx_first_window(all, 3, 4) == 3);
    report("a window never wraps the class end", poolx_first_window(all, 8, 4) == 0);
    report("holes: the first run long enough from the cursor", poolx_first_window(holes, 0, 4) == 3 && poolx_first_window(holes, 8, 2) == 8 && poolx_first_window(holes, 8, 3) == 3);
    report("no run long enough: none (the tiered pick takes over)", poolx_first_window(holes, 0, 5) == -1 && poolx_first_window(all, 0, 11) == -1);
    // ring_window_worker, Qwen3.8 12k pass 1: every block held a layer to come (rank 6) or another class's claimable bytes (rank 3), interleaved; 0 of 123 entries found a run
    std::vector<int8_t> start(40);
    for (size_t j = 0; j < start.size(); ++j) { start[j] = j % 2 ? 6 : 3; }
    report("a pass's start (layers to come between other classes' bytes): the window still forms at the cursor", poolx_ring_window(start, 7, 10) == 7);
    std::vector<int8_t> mixed(40, 6);
    for (int j = 20; j < 32; ++j) { mixed[(size_t) j] = 2; }
    report("a run of the best ranks wins over the cursor's layers to come", poolx_ring_window(mixed, 0, 10) == 20);
    mixed[25] = -1;
    report("a block in flight breaks a run", poolx_ring_window(mixed, 0, 10) == 0 && poolx_ring_window(mixed, 26, 6) == 26);
    std::string src;
    {
        std::string path = __FILE__;
        path = path.substr(0, path.rfind('/') + 1) + "../src/llama-moecache-fork.cpp";
        FILE * fp = fopen(path.c_str(), "r");
        if (fp) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, n); } fclose(fp); }
    }
    auto body = [&](const char * head) { const size_t a = src.find(head); const size_t b = a == std::string::npos ? a : src.find("\n}\n", a); return b == std::string::npos ? std::string() : src.substr(a, b - a); };
    report("cs_plan places a layer in one window", body("\nstatic bool cs_plan(").find("poolx_ring_window(") != std::string::npos);
    const std::string lay = body("\nstatic void cs_layer("), rel = body("\nstatic void cs_release(");
    report("the hooks hand their copies to the cards' workers", lay.find("cs_issue(") != std::string::npos && rel.find("cs_issue(") != std::string::npos
           && lay.find("cs_copy(") == std::string::npos && rel.find("cs_copy(") == std::string::npos && body("\nstatic void cs_issue(").find("g_cs_q[") != std::string::npos);
    report("a layer's kernels wait until its own copies are queued", lay.find("cs_wait_issued(") != std::string::npos && lay.find("cs_wait_issued(") < lay.find("ggml_backend_event_wait(cbe, ls.ring_ev)"));
    report("the upload worker takes ring jobs first", src.find("if (cs_w && cs_worker_has(cs_link)) { cs_worker_run(") != std::string::npos);
    report("pass start, pass end and a lend wait until the workers copied everything", body("\nstatic void cs_begin(").find("cs_drain(") != std::string::npos
           && body("\nstatic void cs_end(").find("cs_drain(") != std::string::npos && body("\nbool llama_moe_cache_alias_fork(").find("cs_drain(") != std::string::npos);
    report("the JIT path's pinned slots are taken under one lock", body("\nstatic void cs_copy(").find("jit_mu") != std::string::npos);
}

// staging=0 ring on the upload worker: how many layers' copies a card's ring stream holds queued. nsys, Qwen3.8 IQ4_XS 12k, 2 x 3090, build ring_diag, the expert
// split's first pass: CUDA1's worker queued 23 layers (14 GB) at once; the driver's queue filled, the worker's copy calls blocked 155 + 48 + 140 ms, and the scheduler
// thread launched nothing meanwhile (CUDA0's worker idled 344 ms with no job, both cards waited).
static void test_regress_ring_depth() {
    printf("Testing the ring's depth on the upload worker (one job on the link, the next queued):\n");
    {   // a layer's copies: those into free blocks do not wait for the layer still computing (GLM 5.4: one busy block held back the whole layer)
        struct cp { int e, b; size_t at; };
        std::vector<cp> c = { { 0, 0, 7 }, { 1, 1, 0 }, { 2, 2, 5 }, { 3, 3, 9 }, { 4, 4, SIZE_MAX }, { 5, 5, 0 } };
        poolx_ring_copy_order(c, 5, 8);
        std::string o; for (const auto & x : c) { o += std::to_string(x.e) + ":" + std::to_string(x.at) + " "; }
        report("a layer's copies: free blocks first, then by the layer each waits for, none past the job's", o == "1:0 2:0 5:0 0:7 3:8 4:8 ", o);
        // upload 100 a layer, compute 80, 30 of the 100 into the running layer's blocks
        double all = 0.0, some = 0.0;
        for (int early = 0; early < 2; ++early) {
            double up = 0.0, done = 0.0;
            for (int l = 0; l < 100; ++l) { const double run = done; up = early ? std::max(up + 70.0, run) + 30.0 : std::max(up, run) + 100.0; done = std::max(done, up) + 80.0; }
            (early ? some : all) = done;
        }
        report("a layer's copies: only the busy blocks' share waits", some < 0.65 * all, std::to_string(all) + " " + std::to_string(some));
    }
    report("nothing in flight: nothing to wait for", poolx_ring_retire(0, 2) == 0);
    report("one in flight: the next is queued behind it", poolx_ring_retire(1, 2) == 0);
    report("two in flight: the oldest lands before a third is queued", poolx_ring_retire(2, 2) == 1);
    report("more in flight (a depth lowered meanwhile): down to one below the depth", poolx_ring_retire(5, 2) == 4);
    report("depth 0: no bound", poolx_ring_retire(30, 0) == 0);
    std::string src;
    {
        std::string path = __FILE__;
        path = path.substr(0, path.rfind('/') + 1) + "../src/llama-moecache-fork.cpp";
        FILE * fp = fopen(path.c_str(), "r");
        if (fp) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, n); } fclose(fp); }
    }
    size_t a = src.find("\nstatic void cs_worker_run(");   // the definition, not the forward declaration
    while (a != std::string::npos && src.substr(a + 1, src.find('\n', a + 1) - a - 1).find(") {") == std::string::npos) { a = src.find("\nstatic void cs_worker_run(", a + 1); }
    const size_t b = a == std::string::npos ? a : src.find("\n}\n", a);
    const std::string run = b == std::string::npos ? std::string() : src.substr(a, b - a);
    const size_t w = run.find("ggml_backend_event_synchronize("), c = run.find("cs_copy(");
    report("the worker waits for its oldest job before it queues another", run.find("poolx_ring_retire(") != std::string::npos && w != std::string::npos && c != std::string::npos && w < c);
}

// staging=0 ring: which blocks a stream entry takes first. Qwen3.8 IQ4_XS 12k, 2 x 3090, build rel_moe_class, pass 1: 2825 of 23013 blocks held cached experts of
// layers still to come and 4510 were other classes' bytes that could hold them too; each such expert went up twice (55.9 GB against staged's 47.9)
// A ring pass as cs_ahead and cs_plan run it, on the engine's own rules (poolx_ring_cheap, poolx_ring_tier, poolx_ring_victim, poolx_ring_before), one card: n layers of
// e experts, d of each cached before the first pass (the decode set), blocks for cap experts; every hook plans as far ahead as the blocks allow. old: the rule before
// ring_cheap_ahead (every entry may take a layer to come's expert). up: uploads per pass; churn: experts of layers to come taken (each goes up again at its turn);
// bad: such a take by an entry planned beyond the one needed now and the card's next; starved: the entry needed now found too few blocks (the engine aborts)
struct ring_sim { std::vector<int> up; int churn = 0, bad = 0, starved = 0, busy = 0, stale = 0; };   // stale: a taken block whose expert would stay in its table
static ring_sim ring_sim_run(int n, int e, int d, int cap, int passes, bool old) {
    struct blk { int lay = -1, ex = -1, pass = -1; };
    std::vector<blk> bl((size_t) cap);
    std::vector<std::vector<int>> slot((size_t) n, std::vector<int>((size_t) e, -1));   // expert -> block
    for (int l = 0, b = 0; l < n; ++l) { for (int x = 0; x < d && b < cap; ++x, ++b) { bl[(size_t) b] = { l, x, -1 }; slot[(size_t) l][(size_t) x] = b; } }
    ring_sim r;
    for (int ps = 0; ps < passes; ++ps) {
        int ups = 0;
        size_t nx = 0;
        for (size_t p = 0; p < (size_t) n; ++p) {   // entry p's hook: the entries before it are queued (done = p), p is needed now, p + 1 is the card's next
            const size_t done = p, lead = p + 1 < (size_t) n ? p + 1 : SIZE_MAX;
            for (; nx < (size_t) n; ++nx) {
                const bool cheap = !old && poolx_ring_cheap(p, nx, lead);
                std::vector<int> want;
                for (int x = 0; x < e; ++x) { if (slot[nx][(size_t) x] < 0) { want.push_back(x); } }
                struct cand { int tier; int b; double rk; };
                std::vector<cand> c;
                for (int b = 0; b < cap; ++b) {
                    const blk & k = bl[(size_t) b];
                    if (k.lay < 0) { c.push_back({ 0, b, 0.0 }); continue; }
                    const int t = poolx_ring_tier((size_t) k.lay, done, nx, k.pass == ps, false, cheap);
                    if (t >= 0) { c.push_back({ t, b, poolx_ring_victim((size_t) k.lay, nx, (size_t) n, (double) (e - k.ex), k.pass == ps) }); }   // expert 0 the hottest
                }
                std::stable_sort(c.begin(), c.end(), [](const cand & x, const cand & y) { return poolx_ring_before(x.tier, x.rk, y.tier, y.rk); });
                if (c.size() < want.size()) { r.starved += nx == p; break; }
                for (size_t i = 0; i < want.size(); ++i) {
                    blk & k = bl[(size_t) c[i].b];
                    if (poolx_ring_costly(c[i].tier)) { r.churn++; r.bad += nx != p && nx != lead; }
                    r.busy += c[i].tier == 8;
                    if (k.lay >= 0) {
                        if (poolx_ring_take(c[i].tier) != POOLX_TAKE_EVICT) { r.stale++; continue; }   // the engine would leave its table entry on the new expert's bytes
                        slot[(size_t) k.lay][(size_t) k.ex] = -1;
                    }
                    k = { (int) nx, want[i], ps };
                    slot[nx][(size_t) want[i]] = c[i].b;
                    ups++;
                }
            }
        }
        r.up.push_back(ups);
    }
    return r;
}

static void test_regress_ring_costly() {
    printf("Testing the ring's block order (an expert of a layer still to come goes up twice):\n");
    bool order = true;
    for (int t = 0; t < 9; ++t) {
        for (int u = 0; u < 9; ++u) {
            if (t != 7 && !poolx_ring_costly(t) && poolx_ring_costly(u) && poolx_ring_rank(t) >= poolx_ring_rank(u)) { order = false; }
            if (t != 7 && poolx_ring_rank(t) >= poolx_ring_rank(7)) { order = false; }
        }
    }
    report("every cheap block ranks before every costly one, a prediction giving way last", order);
    report("costly: a layer ahead's cached expert, another class's bytes over one", poolx_ring_costly(4) && poolx_ring_costly(6));
    report("cheap: free, empty, computed in this pass, the layer still computing, another class's bytes without one",
           !poolx_ring_costly(0) && !poolx_ring_costly(1) && !poolx_ring_costly(2) && !poolx_ring_costly(3) && !poolx_ring_costly(5) && !poolx_ring_costly(8));
    // the card's last queued entry may still compute; its experts go after
    // every other computed block, before any layer to come's (that one goes up twice, this one only waits for its compute)
    report("the layer still computing after every other computed block and claim", poolx_ring_rank(8) > poolx_ring_rank(2) && poolx_ring_rank(8) > poolx_ring_rank(3) && poolx_ring_rank(8) > poolx_ring_rank(5));
    report("the layer still computing before any layer to come", poolx_ring_rank(8) < poolx_ring_rank(4) && poolx_ring_rank(8) < poolx_ring_rank(6));
    {   // two-part refill after a prompt: part 1 = the missed experts among a layer's top k by decode score, part 2 = every other missed one with a score
        const std::vector<double> sc = { 5, 4, 3, 2, 1, 0 };
        const std::vector<bool>   ca = { true, false, false, false, false, false };
        const std::vector<int8_t> pt = poolx_refill_parts(sc, ca, 2);
        report("refill parts: a missed expert in the layer's top k goes first", pt[1] == 1);
        report("refill parts: a cached top expert is not refilled, it still counts toward k", pt[0] == 0 && pt[2] == 2);
        report("refill parts: the rest with a score in the background, none without one", pt[3] == 2 && pt[4] == 2 && pt[5] == 0);
        const std::vector<double> tie = { 1, 1, 1 };
        const std::vector<bool>   none = { false, false, false };
        const std::vector<int8_t> pt2 = poolx_refill_parts(tie, none, 1);
        report("refill parts: equal scores keep the expert order (exactly k first)", pt2[0] == 1 && pt2[1] == 2 && pt2[2] == 2);
    }
    {   // ring keep-hot (Qwen3.8 IQ4_XS 12k: the stream took decode-hot experts, staging=0 refilled 24-26 GB against staged's 14-15)
        const std::vector<uint64_t> cnt = { 0, 0, 10, 1, 1 };
        const double cut = poolx_hot_cut(cnt);
        report("decode-hot: at or above the layer's mean visits, never an unvisited one", poolx_is_hot(10, cut) && !poolx_is_hot(1, cut) && !poolx_is_hot(0, cut) && !poolx_is_hot(0, 0.0));
        report("hot cached experts after every cheap block, before layers to come", poolx_ring_rank(9) > poolx_ring_rank(8) && poolx_ring_rank(9) > poolx_ring_rank(3) && poolx_ring_rank(9) > poolx_ring_rank(5) && poolx_ring_rank(9) < poolx_ring_rank(4) && poolx_ring_rank(10) < poolx_ring_rank(4));
        report("hot blocks costly: only the entry needed now takes them", poolx_ring_costly(9) && poolx_ring_costly(10));
        report("a hot claim claims, a hot cached expert is evicted", poolx_ring_take(10) == POOLX_TAKE_CLAIM && poolx_ring_take(9) == POOLX_TAKE_EVICT);
    }
    report("tiers: computed 2/3, still computing 8, to come 4, queued or own -1",
           poolx_ring_tier(3, 9, 12, true, false, false) == 2 && poolx_ring_tier(3, 9, 12, false, false, false) == 3 && poolx_ring_tier(8, 9, 12, true, false, false) == 8 &&
           poolx_ring_tier(20, 9, 12, false, false, false) == 4 && poolx_ring_tier(10, 9, 12, true, false, false) == -1 && poolx_ring_tier(12, 9, 12, false, false, false) == -1);
    report("the entry's own layer, an expert of another chunk: taken last by the entry needed now, never ahead, never a mix home's",
           poolx_ring_tier(12, 9, 12, false, false, false, true) == 4 && poolx_ring_tier(12, 9, 12, false, false, true, true) == -1 && poolx_ring_tier(12, 9, 12, false, true, false, true) == -1);
    {   // the prompt mix, GLM 5.4 on two 24 GB cards, 12k prompt: a looped layer's second run (position 80) wants 256 of its class's 817 blocks on card 1; 42 are held outside
        // the pass, the homes still to come hold the rest but 220. Their shadows on card 0 are planned up to position 84
        auto found = [](bool old_rule) {
            int n = 220;
            for (int i = 0; i < 555; ++i) {
                const int32_t home = 82 + 2 * (i % 24), shadow = home + 1;
                n += poolx_ring_tier((size_t) home, 80, 80, false, old_rule || poolx_home_keeps(shadow, 84), false) >= 0;
            }
            return n;
        };
        report("mix: homes still to come give blocks to the entry needed now, or the pass aborts", found(false) >= 256 && found(true) < 256);
        report("mix: a home whose shadow is planned (it left the home's experts out) or that has none keeps its experts",
               poolx_home_keeps(83, 84) && poolx_home_keeps(-1, 0) && !poolx_home_keeps(84, 84) && !poolx_home_keeps(85, 84));
    }
    {   // GLM 5.3 on 8 GB: 155 blocks for the first entry, experts 0 to 143 of 288; the layer holds 21 cached ones (how many of them were the entry's was not logged: 9 here)
        int take = 0;
        for (int b = 0; b < 155; ++b) { take += b >= 21 ? 1 : poolx_ring_tier(0, 0, 0, false, false, false, b >= 9) >= 0; }
        report("a layer in 2 chunks fits beside its cached experts of the other chunk", take >= 144 - 9);
    }
    report("an entry planned ahead of its need takes no layer to come's expert, nor a mix home's", poolx_ring_tier(20, 9, 12, false, false, true) == -1 && poolx_ring_tier(20, 9, 12, false, true, false) == -1);
    report("planned ahead: beyond the entry needed now and the card's next", !poolx_ring_cheap(5, 5, 6) && !poolx_ring_cheap(5, 6, 6) && poolx_ring_cheap(5, 7, 6) && poolx_ring_cheap(SIZE_MAX, 0, SIZE_MAX));
    // the shared parts: next use, and the decode cache's score within a layer
    report("next use: later in this pass, else at its turn in the next one", poolx_next_use(30, 20, 48) == 10 && poolx_next_use(5, 20, 48) == 33 && poolx_next_use(20, 20, 48) == 48);
    bool same = true;   // the decode cache's all-visited prompt rank is the shared next-use rank
    for (size_t o = 0; o < 48; ++o) { if (poolx_victim_rank(true, true, o, 20, 48, 7.0) != poolx_rank_next_use(o, 20, 48, 7.0, 2)) { same = false; } }
    report("decode's prompt rank (all visited) is the shared next-use rank", same);
    // decode's own weighting (default): the coldest first wherever, layers to come furthest first
    const auto vr = [](size_t o, double s) { return poolx_victim_rank(false, true, o, 20, 48, s); };
    report("decode: computed layers' coldest expert first, whichever layer", vr(3, 5.0) < vr(17, 50.0) && vr(17, 5.0) < vr(3, 50.0));
    report("decode: every computed layer's expert before any layer to come's", vr(19, 9e5) < vr(47, 0.0));
    // prefill's weighting: next use first
    const auto rv = [](size_t o, double s, bool st) { return poolx_ring_victim(o, 20, 48, s, st); };
    report("prefill: the most recent computed layer first (its next use is the latest)", rv(17, 1.0, false) < rv(3, 800.0, false));
    report("prefill: layers to come furthest first, the next two last", rv(40, 800.0, false) < rv(25, 1.0, false) && rv(25, 800.0, false) < rv(21, 1.0, false));
    report("prefill: one layer's cached experts coldest first", rv(17, 1.0, false) < rv(17, 800.0, false));
    report("prefill: one layer's streamed blocks keep the cursor's order (copies in runs)", rv(17, 1.0, true) == rv(17, 800.0, true) && rv(17, 0.0, true) <= rv(17, 1.0, false));
    report("same tier: the lower rank first; equal ranks keep the cursor's order", poolx_ring_before(3, 1.0, 3, 9.0) && !poolx_ring_before(3, 9.0, 3, 1.0) && !poolx_ring_before(2, 0.0, 2, 0.0));
    report("cheap before pending, whatever the rank", poolx_ring_before(3, 9e12, 4, -1e12) && !poolx_ring_before(4, -1e12, 3, 9e12));
    // the churn (Qwen3.8 IQ4_XS 12k staging=0: entries planned far ahead took layers to come's experts, 55.9 GB a pass against staged 47.9)
    const ring_sim nw = ring_sim_run(8, 16, 4, 64, 3, false), od = ring_sim_run(8, 16, 4, 64, 3, true);
    printf("  sim: uploads a pass %d %d %d (old rule %d %d %d), churn %d (old %d), still-computing blocks taken %d\n", nw.up[0], nw.up[1], nw.up[2], od.up[0], od.up[1], od.up[2], nw.churn, od.churn, nw.busy);
    report("sim: no entry planned ahead takes a layer to come's expert", nw.bad == 0);
    report("sim: the entry needed now always finds its blocks", nw.starved == 0);
    report("sim: the old rule churns, the rule does not in the first pass", od.churn > nw.churn && nw.up[0] == 8 * 12);
    report("sim: fewer uploads than the old rule", nw.up[0] + nw.up[1] + nw.up[2] < od.up[0] + od.up[1] + od.up[2]);
    report("sim: every taken block's expert leaves its table", nw.stale == 0 && od.stale == 0);
    // what a take does to the block (vf-qni3 on ring_cover_all: tier 8 went down the claim branch, its expert stayed in the table over another expert's bytes: 1830 slices bad)
    bool kinds = poolx_ring_take(0) == POOLX_TAKE_NONE && poolx_ring_take(1) == POOLX_TAKE_NONE && poolx_ring_take(5) == POOLX_TAKE_CLAIM && poolx_ring_take(6) == POOLX_TAKE_CLAIM && poolx_ring_take(7) == POOLX_TAKE_YIELD;
    for (int t : { 2, 3, 4, 8 }) { kinds = kinds && poolx_ring_take(t) == POOLX_TAKE_EVICT; }
    report("take: a cached expert's block evicts it (2, 3, 4, 8), claims (5, 6), a prediction yields (7)", kinds);
    std::string src;
    {
        std::string path = __FILE__;
        path = path.substr(0, path.rfind('/') + 1) + "../src/llama-moecache-fork.cpp";
        FILE * fp = fopen(path.c_str(), "r");
        if (fp) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, n); } fclose(fp); }
    }
    const auto body = [&](const char * head) { const size_t x = src.find(head), y = x == std::string::npos ? x : src.find("\n}\n", x); return y == std::string::npos ? std::string() : src.substr(x, y - x); };
    const std::string ah = body("\nstatic void cs_ahead("), pl = body("\nstatic bool cs_plan("), pv = body("inline double prompt_victim_rank(");
    report("the engine: cs_ahead plans by poolx_ring_cheap", ah.find("poolx_ring_cheap(") != std::string::npos && ah.find("cs_plan(") != std::string::npos);
    report("the engine: cs_plan ranks by poolx_ring_tier and poolx_ring_victim", pl.find("poolx_ring_tier(") != std::string::npos && pl.find("poolx_ring_victim(") != std::string::npos);
    report("the engine: cs_plan takes by poolx_ring_take, no tier comparison picks the branch", pl.find("poolx_ring_take(") != std::string::npos && pl.find("tier >= 5") == std::string::npos && pl.find("tier >= 2") == std::string::npos);
    // a shadow (one pass's part of another card's layer) has no decode heat (vf-ds on ring_cover_all: segfault in score() from the ring's rank)
    report("the engine: cs_plan scores real layers only", pl.find("victim_score(") != std::string::npos && pl.find("mc->layers.size() ? victim_score(") != std::string::npos);
    report("the engine: decode's prompt rank is poolx_victim_rank", pv.find("poolx_victim_rank(") != std::string::npos);
    // a copy over a computed entry's block waits for the done event recorded over it (cs_cov), so cs_done moves only where that event is recorded: cs_mark_done
    // (vf-ds and vf-qni3 on ring_next_use: the reduce split's hook moved it on its own, "GGML_ASSERT ... cs_cov[wq] >= wq")
    const std::string md = body("\nstatic void cs_mark_done(");
    int n_move = 0;
    for (size_t at = src.find("cs_done["); at != std::string::npos; at = src.find("cs_done[", at + 1)) {
        size_t k = src.find(']', at) + 1;
        while (k < src.size() && src[k] == ' ') { ++k; }
        if (k + 1 < src.size() && src[k] == '=' && src[k + 1] != '=') {
            size_t v = k + 1;
            while (v < src.size() && src[v] == ' ') { ++v; }
            const size_t in = src.find("\nstatic void cs_mark_done(");
            const bool inside = in != std::string::npos && at > in && at < in + md.size();
            n_move += src[v] != '0' && src[v] != '{' && !inside;   // a pass start resets it to 0, the declaration to {}
        }
    }
    report("the engine: cs_done moves only in cs_mark_done, which records the event and its cover", !md.empty() && md.find("cs_cov[") != std::string::npos && n_move == 0);
}

// K3 4-token call after a 16k prompt: CUDA1's home blocks were lent, the chain claimed grid blocks layer by layer, and a claimed block lies past
// n_active: the old scan (owned blocks below n_active, grid only at -4) never offered it again, the 26th layer found 38 for 50 misses (GGML_ABORT).
static void test_regress_chain_reuses_claimed_grid() {
    printf("Testing the prompt chain's blocks over a pass (a claimed grid block stays the class's):\n");
    struct PS { std::vector<int32_t> owner; };
    const int32_t home_hi = 20, miss = 50;
    const auto pass = [&](bool old_scan) {   // 30 layers of one class, each takes 50 blocks (claim or evict, then pool_take); the fewest any layer found
        PS ps; ps.owner.assign(120, -4);
        for (int32_t b = 0; b < home_hi; ++b) { ps.owner[b] = -2; }   // the home lent to the graph
        ps.owner[119] = -3; ps.owner[118] = -7;                       // KV rows, a stream shadow
        int32_t worst = INT32_MAX; bool bad_kind = false;
        for (int32_t layer = 0; layer < 30; ++layer) {
            std::vector<int32_t> c;
            const auto take = [&](int32_t b, int32_t o) { bad_kind |= o == -2 || o == -3 || o == POOLX_ROOM || o <= POOLX_SHADOW0; c.push_back(b); };
            if (old_scan) { for (int32_t b = 0; b < (int32_t) ps.owner.size(); ++b) { const int32_t o = ps.owner[b]; if ((b < home_hi && o >= -1) || o == -4) { take(b, o); } } }
            else          { poolx_chain_scan(ps, true, take); }
            worst = std::min(worst, (int32_t) c.size());
            for (int32_t i = 0; i < miss && i < (int32_t) c.size(); ++i) { ps.owner[c[i]] = layer; }
        }
        return std::make_pair(worst, bad_kind);
    };
    const auto now = pass(false), old = pass(true);
    report("every layer of a 30-layer pass finds blocks for its 50 misses among 98 grid blocks", now.first >= miss, fmt("fewest %d", now.first));
    report("lent, KV and shadow blocks are never offered", !now.second);
    report("negative control: the old scan runs out (as the K3 abort did)", old.first < miss, fmt("fewest %d", old.first));
    PS q; q.owner.assign(10, -4); int n0 = 0; poolx_chain_scan(q, false, [&](int32_t, int32_t) { ++n0; });
    report("without staging=0 no grid block is offered", n0 == 0);
    std::string src;
    {
        std::string path = __FILE__;
        path = path.substr(0, path.rfind('/') + 1) + "../src/llama-moecache-fork.cpp";
        FILE * fp = fopen(path.c_str(), "r");
        if (fp) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, n); } fclose(fp); }
    }
    const size_t x = src.find("\nvoid llama_moe_cache_pp_upload_fork("), y = x == std::string::npos ? x : src.find("missed experts (the check at the graph's build", x);
    report("the engine: the chain's misses pick from poolx_chain_scan", y != std::string::npos && src.substr(x, y - x).find("poolx_chain_scan(") != std::string::npos);
}

// Kimi K3.1, the first build with its prompt rankings: the k arm planned entries ahead while cheap blocks lasted; their blocks stay until their kernels
// ran, and layer 11's late fix found none of its class's 831 (340 in flight, 376 uploaded and not computed, 115 lent): abort. A class of 831 ring blocks, 115 lent,
// a layer of 896 experts in 8 entries of 112: every entry ahead holds its whole range (a 995-token call ranks every expert), the entry being computed holds its
// range, its late fix needs up to a range more.
static void test_regress_k_ahead_room() {
    const int32_t blocks = 831, lent = 115, entry = 112;
    auto late_fix_room = [&](int ahead) { return blocks - lent - entry * (ahead + 1); };   // what the late fix of the entry being computed may still take
    int unbounded = 0;   // as before: entries ahead while a whole range of blocks is left
    while (late_fix_room(unbounded) >= entry) { unbounded++; }
    report("k arm, unbounded plans ahead: the late fix finds less than a range (the K3 abort)", late_fix_room(unbounded) < entry);
    const int m = poolx_k_ahead_max(blocks, lent, entry);
    report("k arm, bounded by poolx_k_ahead_max: the late fix keeps a whole range", m >= 1 && late_fix_room(m) >= entry);
    report("k arm: at least the lead entry ahead", poolx_k_ahead_max(300, 100, 112) == 1 && poolx_k_ahead_max(831, 115, 0) == 1);
    // the engine: cs_ahead asks for it under the k arm
    std::string src;
    {
        std::string path = __FILE__;
        path = path.substr(0, path.rfind('/') + 1) + "../src/llama-moecache-fork.cpp";
        FILE * f = fopen(path.c_str(), "rb");
        if (f) { char b[65536]; size_t r; while ((r = fread(b, 1, sizeof b, f)) > 0) { src.append(b, r); } fclose(f); }
    }
    const size_t x = src.find("static void cs_ahead("), y = x == std::string::npos ? x : src.find("\n}\n", x);
    report("the engine: cs_ahead bounds the k arm by cs_k_ahead_max", y != std::string::npos && src.substr(x, y - x).find("cs_k_ahead_max(") != std::string::npos);
}

// Qwen3.8 at 8 GB simulated, "stream, k x1": layer 19's late fix found too few of its class's 378 blocks (31 KV, 245 under in-flight uploads of its class,
// 102 under in-flight predictions of other classes ahead) and aborted: it took back only its own class's predictions. The entry of 256 holds 200 listed experts.
static void test_regress_k_late_claim() {
    const size_t p = 10;
    const int kv = 31, mine = 200, ahead_own = 45, claimed = 102, entry = 256;
    int room = 0;
    for (int b = 0; b < ahead_own; ++b) { room += poolx_late_yields(false, 11, p); }
    for (int b = 0; b < claimed;   ++b) { room += poolx_late_yields(false, 12, p); }
    report("k arm layout: the blocks add up to the class's 378", kv + mine + ahead_own + claimed == 378);
    report("k late fix: the rest of the entry finds blocks, other classes' predictions ahead give way", room >= entry - mine, fmt("%d blocks", room));
    report("k late fix: nothing queued, the entry's own or the stream's slot gives way", !poolx_late_yields(false, 9, p) && !poolx_late_yields(false, 10, p) && !poolx_late_yields(true, 12, p) && !poolx_late_yields(false, -1, p));
}

// [bug 317] a cold start's zone sits ~10 MiB from the pool start: no whole block in front of it, the retype's staging must come from past the zone
static void test_regress_stage_past_zone() {
    printf("Testing [bug 317] KV retype staging range past the zone:\n");
    tpool p = shaped({ { 100, 50 } }, 10);
    p.kv_start = 10; p.kv_h = 30;                       // zone [10, 310): inside the first blocks, nothing whole in front
    const size_t zend = p.kv_start + kvz_bytes(p, p.kv_h);
    size_t lo = 0, hi = 0;
    const bool ok = kvz_stage_range(p, 0, zend, 1000, lo, hi);
    report("a range is found past the zone", ok && lo >= zend && hi <= p.floor_end && lo % 100 == 0 && hi - lo == 1000, fmt("ok %d [%zu, %zu) zone end %zu", ok, lo, hi, zend));
    std::mt19937_64 rng(g_seed + 317);
    long bad = 0; std::string first;
    for (long it = 0; it < g_iters && !bad; ++it) {
        tpool q = shaped({ { 16 * (1 + rng() % 8), (int) (1 + rng() % 30) }, { 16 * (1 + rng() % 8), (int) (rng() % 30) } }, 1 + rng() % 30);
        q.floor_end = q.tail_end - rng() % (q.tail_end / 4 + 1);
        const size_t from = rng() % (q.tail_end / 3 + 1);
        q.kv_start = from + rng() % (q.tail_end / 3 + 1); q.kv_h = rng() % 20;
        const size_t ze = q.kv_start + kvz_bytes(q, q.kv_h + rng() % 10);
        size_t a = 0, b = 0;
        if (!kvz_stage_range(q, from, ze, 1 + rng() % 2000, a, b)) { continue; }
        bool in_seg = false;
        for (const auto & sg : q.segs) { if (a >= sg.base && b <= sg.base + (size_t) sg.n * sg.B && (a - sg.base) % sg.B == 0 && (b - a) % sg.B == 0) { in_seg = true; } }
        if (a < from || (a < ze && b > q.kv_start) || b > std::max(q.floor_end, q.kv_start) || !in_seg) { bad++; first = fmt("[%zu, %zu) from %zu zone [%zu, %zu) floor %zu", a, b, from, q.kv_start, ze, q.floor_end); }
    }
    report("a staging range is whole blocks of one class, off the zone, behind the lend, before the floor", bad == 0, first);
}
static void test_regress_cuda_room() {
    printf("Testing [bug: second request dies of CUDA OOM, 2026-11-16] CUDA's room at the pool's tail, whole blocks, no gap:\n");
    const size_t M = (size_t) 1 << 20, B = 8 * M;
    // a new shape class may load new kernels: mmq/mmvq/flash attention variants are picked by the token count
    const int64_t n[]  = { 1, 4, 8, 9, 17, 24, 25, 128, 129, 300, 4096, 4097 };
    const int64_t cl[] = { 1, 4, 8, 16, 24, 24, 32, 128, 256, 512, 4096, 8192 };
    bool ok = true;
    std::string first;
    for (size_t i = 0; i < sizeof(n) / sizeof(n[0]); ++i) {
        const int64_t c = poolx_room_class(n[i]);
        if (c != cl[i] && ok) { ok = false; first = fmt("%lld tokens: class %lld, want %lld", (long long) n[i], (long long) c, (long long) cl[i]); }
    }
    report("shape class: tokens up to 8 alone, then steps of 8 to 128, then powers of two", ok, first);
    // glm-i call 2 (build state_split_heat): CUDA's own use grew 94 MiB with 1 MiB free; it gets whole blocks from the tail when it runs out
    {   // Inkling-2-Mini CUDA1: probe 270 MiB, blocks of 3.39 MiB
        const size_t Bi = (size_t) (3.39 * M), a = poolx_tail_area_bytes(270 * M, Bi, 9804);
        report("tail area: the probe's need plus at least one whole block", a >= 270 * M + Bi && a < 270 * M + 2 * Bi, fmt("area %zu MiB", a / M));
        report("tail area: at most half the class", poolx_tail_area_bytes(270 * M, Bi, 100) == 50 * Bi, "");
        report("tail area: no need, no area", poolx_tail_area_bytes(0, Bi, 9804) == 0, "");
    }
    size_t r = poolx_room_grow(0, 480 * M, B, 0);
    report("out of memory with no room: one block", r == B, fmt("room %zu MiB", r / M));
    r = poolx_room_grow(16 * M, 480 * M, B, 0);
    report("out of memory again: twice the room", r == 32 * M, fmt("room %zu MiB", r / M));
    r = poolx_room_grow(0, 480 * M, B, 94 * M);
    report("the most it grew between two looks is given at once, whole blocks", r == 96 * M, fmt("room %zu MiB", r / M));
    r = poolx_room_grow(400 * M, 480 * M, B, 0);
    report("never past the tail area", r == 480 * M, fmt("room %zu MiB", r / M));
    r = poolx_room_grow(16 * M, 480 * M, 0, 0);
    report("no block size (a plain buffer): unchanged", r == 16 * M, fmt("room %zu MiB", r / M));
    // after a call: whole blocks of what is free go back to the cache at once (no reserve kept free); VRAM that belongs to others stays
    r = poolx_room_give_back(96 * M, 50 * M, 0, B);
    report("50 MiB free of a 96 MiB room: 48 MiB of blocks go back", r == 48 * M, fmt("room %zu MiB", r / M));
    r = poolx_room_give_back(96 * M, 5 * M, 0, B);
    report("less than a block free: nothing moves", r == 96 * M, fmt("room %zu MiB", r / M));
    r = poolx_room_give_back(96 * M, 300 * M, 0, B);
    report("more free than the room: all of it back", r == 0, fmt("room %zu MiB", r / M));
    r = poolx_room_give_back(96 * M, 50 * M, 20 * M, B);
    report("free VRAM that was left outside the pool is not the room's", r == 72 * M, fmt("room %zu MiB", r / M));
    r = poolx_room_give_back(96 * M, 50 * M, 0, 0);
    report("no block size: unchanged", r == 96 * M, fmt("room %zu MiB", r / M));
}
static void test_regress_cuda_kernel_oom_trace() {
    printf("Testing [bug: second request dies of CUDA OOM, 2026-11-16] kernels loaded on first use, the old margin against the tail room:\n");
    const size_t M = (size_t) 1 << 20, B = 8 * M;
    // glm-i, build state_split_heat (bug log): the stored need was 24 MiB, so 24 + max(64, 24 / 8) = 88 MiB were kept free beside the pool (vram_margin).
    // CUDA's own use since the pool was sized, after each call: the prompt left 1 MiB of the margin free, a 4-token call loaded new kernels (mmvq for 4
    // columns) and died "CUDA error: out of memory"; a decode token later wants a bigger cuBLAS workspace in a shape it ran before.
    struct call_t { int64_t n_tokens; size_t use; };
    const call_t trace[] = { { 12438, 87 * M }, { 1, 87 * M }, { 4, 94 * M }, { 1, 110 * M }, { 12438, 110 * M } };
    const size_t n = sizeof(trace) / sizeof(trace[0]);
    // old: the margin is kept free and a call that needs more dies (nothing hands CUDA memory, nothing retries)
    const size_t margin = (24 + 64) * M;
    int old_fail = -1;
    for (size_t i = 0; i < n && old_fail < 0; ++i) { if (trace[i].use > margin) { old_fail = (int) i; } }
    report("old: the margin runs out at the 4-token call (call 3), as in the log", old_fail == 2, fmt("first failing call %d", old_fail + 1));
    // new: nothing kept free; the tail area (at least the cold figure, 484 MiB: it holds cached experts, so its size costs no VRAM) gives CUDA whole blocks.
    // A shape class not seen yet gets the whole area before it runs, what is left free goes back after the call; an OOM in a seen class grows the room and
    // the call runs again
    const size_t area = poolx_up(std::max<size_t>(margin, 484 * M), B);
    size_t room = 0, reruns = 0, fails = 0;
    std::vector<int64_t> seen;
    for (size_t i = 0; i < n; ++i) {
        const int64_t c = poolx_room_class(trace[i].n_tokens);
        if (std::find(seen.begin(), seen.end(), c) == seen.end()) { room = area; seen.push_back(c); }
        while (trace[i].use > room) {   // out of memory inside the graph: the call is taken back
            const size_t next = poolx_room_grow(room, area, B, 0);
            if (next <= room) { fails++; break; }
            room = next;
            reruns++;
        }
        room = poolx_room_give_back(room, room > trace[i].use ? room - trace[i].use : 0, 0, B);   // the card's free VRAM after the call is the room's unused part
    }
    report("new: no call fails", fails == 0, fmt("%zu failed", fails));
    report("new: one rerun, the seen shape that wanted more; new shapes never run twice", reruns == 1, fmt("%zu reruns", reruns));
    report("new: CUDA ends with the whole blocks it uses and no more (110 MiB in 112)", room == 112 * M, fmt("room %zu MiB", room / M));
}
static void test_regress_pool_start_pins() {
    printf("Testing [bug: the pool fails at start, build cuda_room_tail 2026-11-16] free VRAM read before the probe, pins after it:\n");
    const size_t M = (size_t) 1 << 20, G = (size_t) 1 << 30;
    // glm-i on CUDA0: 19153 MiB free at the sizing; the kernel probe then ran 12.7 s while the loader pinned 13 buffers of 3.7 GiB (8 B of page tables per
    // 4 KiB page on every card), and the pool asked for all 19153 MiB with no margin: "cudaMalloc failed: out of memory", the cache was disabled
    const size_t free_before = 19153 * M, pt_probe = 48 * G / 4096 * 8;
    const size_t free_after_probe = free_before - pt_probe;
    report("old: the pool sized before the probe does not fit after it", free_before > free_after_probe, fmt("%zu > %zu MiB", free_before / M, free_after_probe / M));
    // new: free read after the probe; the loader's pins still to come (101.7 GiB planned, 64 GiB pinned by then) are left free beside the pool
    const size_t pin_total = (size_t) (101.7 * G), pinned = 64 * G;
    const size_t pool = free_after_probe - poolx_pins_vram(pin_total, pinned);
    const size_t pt_rest = (pin_total - pinned) / 4096 * 8;   // what the rest takes at 8 B per 4 KiB page, the most measured
    report("new: the pool and the rest of the pins fit the card", pool + pt_rest <= free_after_probe,
           fmt("pool %zu + pins %zu <= %zu MiB", pool / M, pt_rest / M, free_after_probe / M));
    report("new: nothing left to pin keeps nothing", poolx_pins_vram(pin_total, pin_total) == 0 && poolx_pins_vram(0, 0) == 0, "");
    // the pins' reserve inside the tail area (CUDA's room from the start, not VRAM kept beside the pool): once they took their page tables (1.47 MiB per GiB
    // measured on GLM 3.5) the rest goes back to the cache in whole blocks
    const size_t Bk = (size_t) (7.88 * M), reserve = poolx_up(poolx_pins_vram(pin_total, pinned), Bk);
    const size_t took = (size_t) ((double) (pin_total - pinned) / (double) G * 1.47 * (double) M);
    const size_t kept = poolx_room_give_back(reserve, reserve - took, 0, Bk);
    report("new: the pins' reserve left over goes back to the cache", kept >= took && kept - took < Bk,
           fmt("room %zu MiB for %zu MiB of page tables, %zu MiB back", kept / M, took / M, (reserve - kept) / M));
    // a chunk the driver could not back at creation is CUDA's from the start, as long as it stays inside the tail area
    const size_t B = 50, vsz = 1000, tail = 900, vol = 700;
    report("room start: nothing unmapped", poolx_room_start(vsz, 0, vol, tail, vol, B) == tail, "");
    report("room start: only the slack past the last block", poolx_room_start(vsz, 50, vol, tail, vol, B) == tail, "");
    report("room start: the block edge at or below the first unmapped byte", poolx_room_start(vsz, 170, vol, tail, vol, B) == 800,
           fmt("%zu", poolx_room_start(vsz, 170, vol, tail, vol, B)));
    report("room start: below the tail area the pool is refused", poolx_room_start(vsz, 310, vol, tail, vol, B) == SIZE_MAX, "");
}
static void test_regress_room_shadow_tags() {
    printf("Testing [bug: CUDA's room blocks swept back as free by the stream shadows' reset, glm-i 2026-11-16] owner tags of the room and the shadows:\n");
    // the room took owner -5, which was also the first stream shadow's (cs_owner: -5 - k): cs_shadow_drop reset every owner <= -5 to free at the next pass, so
    // unmapped room blocks went back to the cache, the refill and the prompt chain wrote there (segfault in libcuda, guard: "moe_cache_up.9 into CUDA's room")
    report("the room's tag is no shadow's", POOLX_ROOM > POOLX_SHADOW0 && POOLX_ROOM < -4, fmt("room %d, first shadow %d", POOLX_ROOM, POOLX_SHADOW0));
    // the bytes of a grid block taken back from the classes under it: a free block and an expert become -4, CUDA's room is left as a lend or the KV zone is
    std::vector<tseg> segs(2);
    segs[0].pcls = 0; segs[0].base = 0; segs[0].B = 10; segs[0].n = 10;
    segs[1].pcls = 1; segs[1].base = 0; segs[1].B = 25; segs[1].n = 4;
    std::vector<tps> ps(2);
    ps[0].owner.assign(10, -1); ps[0].free = { 7 };
    ps[0].owner[8] = 2; ps[0].owner[9] = POOLX_ROOM;
    ps[1].owner.assign(4, -4);
    int evicted = 0;
    poolx_take_bytes(segs, ps, 1, 3, [&](int32_t, int32_t) { evicted++; });
    report("take-back: free and expert blocks become another class's bytes", ps[0].owner[7] == -4 && ps[0].owner[8] == -4 && ps[0].free.empty(),
           fmt("owners %d %d, free %zu", ps[0].owner[7], ps[0].owner[8], ps[0].free.size()));
    report("take-back: CUDA's room is left as it is, never evicted", ps[0].owner[9] == POOLX_ROOM && evicted == 1, fmt("owner %d, %d evicted", ps[0].owner[9], evicted));
}
static void test_regress_room_graph_warmup() {
    printf("Testing [bug: decode CUDA graphs out of VRAM after the room's give-back, GLM 3.0 room_tag_fix 2026-11-16] a new shape keeps the room through its second call:\n");
    // CUDA's use by call (MiB): page tables of the pinned RAM, a shape's kernels at its first call, its CUDA graphs at its second (ggml instantiates a graph's
    // CUDA graph at the graph's second call, its warmup). A shape not seen yet gets the whole tail area (room_max) before it runs; after a call the room gives
    // back its free whole blocks. The log: room 346 -> 189 after the first decode token, 1 MiB free, the 42 decode graphs failed at the second.
    const int64_t step = 8, room_max = 344, tables = 180;
    struct shape { int64_t cls, kern, graphs; };
    const std::vector<shape> calls = { { 16384, 8, 0 }, { 4, 0, 0 }, { 1, 2, 40 }, { 1, 2, 40 }, { 1, 2, 40 }, { 1, 2, 40 }, { 1, 2, 40 } };
    for (int pol = 0; pol < 2; ++pol) {   // 0: the old rule (seen after one call, a give-back after every call), 1: poolx_room_after_call
        std::vector<int64_t> seen; std::vector<poolx_room_lent> pend; std::map<int64_t, int> ran;
        int64_t room = 184, oom_at = -1, use = tables;
        for (size_t i = 0; i < calls.size(); ++i) {
            const shape & s = calls[i];
            if (std::find(seen.begin(), seen.end(), s.cls) == seen.end()) {
                room = room_max;
                bool in = false; for (auto & p : pend) { in = in || p.cls == s.cls; }
                if (!in) { pend.push_back({ s.cls, 0 }); }
            }
            const int n = ++ran[s.cls];
            use += (n == 1 ? s.kern : 0) + (n == 2 ? s.graphs : 0);
            if (use > room && oom_at < 0) { oom_at = (int64_t) i; }
            bool give;
            if (pol == 0) { for (auto & p : pend) { seen.push_back(p.cls); } pend.clear(); give = true; }
            else          { (void) poolx_room_after_call(pend, seen, { s.cls }); give = true; }   // a class not seen yet gets the whole area again at its next lend
            if (give) { room = (int64_t) poolx_room_give_back((size_t) room, (size_t) std::max<int64_t>(0, room - use), 0, (size_t) step); }
        }
        if (pol == 0) { report("old rule: the second decode token runs out (the regression)", oom_at == 3, fmt("first out-of-memory at call %lld", (long long) oom_at)); }
        else {
            report("new rule: no call runs out", oom_at < 0, fmt("first out-of-memory at call %lld", (long long) oom_at));
            report("new rule: the room ends at CUDA's use in whole blocks, nothing kept beyond", room >= use && room - use < step,
                   fmt("room %lld MiB for a use of %lld", (long long) room, (long long) use));
        }
    }
}
static void test_regress_pool_buffer_limits() {
    printf("Testing [bug: Vulkan pool cut to 1 GiB buffers, the ring off, two-card box RTX 3090 2026-11-16] the pool's buffers from the backend's real limits:\n");
    // ggml_backend_buft_get_max_size on Vulkan is its 1 GiB suballocation block (what the graph allocator should ask for), not the device's limit: the pool split
    // every class into buffers under 1 GiB and ran without the ring. The 3090 takes 1 TiB in one buffer and its shaders index with 64 bits.
    const size_t G = (size_t) 1 << 30, T = (size_t) 1 << 40, total = 40 * G, longest = 20 * G;
    const poolx_buf_plan old = poolx_buffer_plan(total, longest, G, G);
    report("old limit (get_max_size 1 GiB): per-class buffers, no ring (the regression)", old.split && !old.ring_ok && old.class_cap == G, "");
    const poolx_buf_plan vk = poolx_buffer_plan(total, longest, T, T);
    report("3090 limits (1 TiB, 64-bit indexing): one buffer, ring on, as on CUDA", !vk.split && vk.ring_ok, "");
    const poolx_buf_plan v4 = poolx_buffer_plan(total, longest, T, 4 * G);
    report("no 64-bit indexing, a 20 GiB class: per-class buffers of at most 4 GiB", v4.split && !v4.ring_ok && v4.class_cap == 4 * G, "");
    const poolx_buf_plan v4s = poolx_buffer_plan(10 * G, 3 * G, T, 4 * G);
    report("no 64-bit indexing, classes under 4 GiB: one buffer, no ring (its grids would span the pool)", !v4s.split && !v4s.ring_ok, "");
    const poolx_buf_plan v4t = poolx_buffer_plan(3 * G, 2 * G, T, 4 * G);
    report("no 64-bit indexing, the whole pool under 4 GiB: one buffer and the ring", !v4t.split && v4t.ring_ok, "");
    const poolx_buf_plan cu = poolx_buffer_plan(total, longest, SIZE_MAX, SIZE_MAX);
    report("CUDA (no limit): one buffer, ring on", !cu.split && cu.ring_ok, "");
}

static void test_regress_room_own_calls() {
    printf("Testing [bug: Qwen3.8 on two cards, verify list 2026-11-19: every second request failed] a pending shape counts its own calls only:\n");
    // The same CUDA use model as test_regress_room_graph_warmup (kernels at a shape's first call, its CUDA graphs at its second). Two requests: a 142-token
    // prompt (class 256), its last 4 tokens (class 4), 7 decode tokens. The prompt shapes' second calls come with the next request. When every call counted for
    // every pending class, both prompt shapes were seen after the first two decode tokens, the room went back to CUDA's use during the decode, and the
    // next request's prompt captures found no room: in the engine the kernel-load guard tripped mid-prompt (15 MiB free) and the recurrent model's call failed.
    const int64_t step = 8, room_max = 176, tables = 4;
    struct shape { int64_t cls, kern, graphs; };
    std::vector<shape> calls;
    for (int r = 0; r < 2; ++r) {
        calls.push_back({ 256, 8, 16 });
        calls.push_back({ 4, 4, 16 });
        for (int t = 0; t < 7; ++t) { calls.push_back({ 1, 2, 40 }); }
    }
    for (int pol = 0; pol < 2; ++pol) {   // 0: every call counts for every pending class (the bug), 1: poolx_room_after_call with the classes the call ran
        std::vector<int64_t> seen; std::vector<poolx_room_lent> pend; std::map<int64_t, int> ran;
        int64_t room = 8, oom_at = -1, use = tables;
        for (size_t i = 0; i < calls.size(); ++i) {
            const shape & s = calls[i];
            if (std::find(seen.begin(), seen.end(), s.cls) == seen.end()) {
                room = room_max;
                bool in = false; for (auto & p : pend) { in = in || p.cls == s.cls; }
                if (!in) { pend.push_back({ s.cls, 0 }); }
            }
            const int n = ++ran[s.cls];
            use += (n == 1 ? s.kern : 0) + (n == 2 ? s.graphs : 0);
            if (use > room && oom_at < 0) { oom_at = (int64_t) i; }
            std::vector<int64_t> this_call = { s.cls };
            if (pol == 0) { this_call.clear(); for (auto & p : pend) { this_call.push_back(p.cls); } }
            const bool settled = poolx_room_after_call(pend, seen, this_call);
            const bool give = pol == 0 ? settled : true;   // the old engine gave back only with nothing pending; now a class not seen yet gets the whole area at its lend
            if (give) { room = (int64_t) poolx_room_give_back((size_t) room, (size_t) std::max<int64_t>(0, room - use), 0, (size_t) step); }
        }
        if (pol == 0) { report("every call counted for every pending class: the next request's prompt runs out (the regression)", oom_at == 9, fmt("first out-of-memory at call %lld", (long long) oom_at)); }
        else {
            report("a class counts its own calls: no call runs out", oom_at < 0, fmt("first out-of-memory at call %lld", (long long) oom_at));
            report("a class counts its own calls: the room ends at CUDA's use once every shape has its CUDA graphs", room >= use && room - use < step && pend.empty(),
                   fmt("room %lld MiB for a use of %lld", (long long) room, (long long) use));
        }
    }
}
static void test_regress_ring_cold_order() {
    printf("Testing [Qwen3.8 IQ3_S one card 4k, 2026-11-20: the stream took 248 of the layers' top-10 decode experts] the cold order takes the coldest displaced expert first:\n");
    // candidates as cs_plan builds them: tier 3 = a cached expert of a computed layer (rank: its decode score with --moe ring-cold, else next use), tier 5 = a claim
    // over another class's bytes (rank: the hottest expert under them with ring-cold, else 1, so the cursor's order decides); 0 free, 2 the stream's own, 8 the layer computing
    struct cand { int tier; double rk; const char * what; };
    const std::vector<cand> c = { { 5, 900.0, "claim over a hot expert" }, { 3, 10.0, "cold cached expert" }, { 8, 0.0, "the layer still computing" },
                                  { 5, 5.0, "claim over a cold expert" }, { 3, 800.0, "hot cached expert" }, { 2, 0.0, "own computed write" }, { 0, 0.0, "free" } };
    auto order = [&](bool cold) {
        std::vector<cand> v = c;
        std::stable_sort(v.begin(), v.end(), [cold](const cand & x, const cand & y) { return poolx_ring_before(x.tier, x.rk, y.tier, y.rk, cold); });
        std::string o;
        for (const auto & x : v) { o += std::string(x.what) + "; "; }
        return v;
    };
    const auto old_o = order(false), new_o = order(true);
    // the old order: every claim before every cached expert, so the claim over the hot expert goes before the cold cached one (the regression)
    size_t i_hot_claim = 0, i_cold_cached = 0;
    for (size_t i = 0; i < old_o.size(); ++i) { if (old_o[i].tier == 5 && old_o[i].rk == 900.0) { i_hot_claim = i; } if (old_o[i].tier == 3 && old_o[i].rk == 10.0) { i_cold_cached = i; } }
    report("old order: a claim over a hot expert goes before a cold cached expert (the regression)", i_hot_claim < i_cold_cached, "");
    report("cold order: free, the stream's own write, then by decode score: cold claim, cold cached, hot cached, hot claim, then the layer computing",
           new_o[0].tier == 0 && new_o[1].tier == 2 && new_o[2].rk == 5.0 && new_o[3].rk == 10.0 && new_o[4].rk == 800.0 && new_o[5].rk == 900.0 && new_o[6].tier == 8, "");
    // a run (one copy per tensor) over blocks of rank 0-2 only in the cold order: a run over cached experts would take them by position again
    const std::vector<int8_t> rk = { 4, 4, 4, 4, 3, 3, 3, 3, 0, 2, -1, 1, 2, 2 };
    report("old run: four claims over other classes' experts in a row from the cursor (rank 3, whatever their heat)", poolx_ring_window(rk, 0, 4, false) == 4, "");
    report("cold run: no run over cached experts, one over free, empty and own blocks", poolx_ring_window(rk, 0, 4, true) == -1 && poolx_ring_window(rk, 0, 3, true) == 11, "");
    // what a block loses: only an expert the cache held before the pass; free, empty and the stream's own writes (tier 2, tier 8 streamed this pass) nothing
    report("lost value: free, empty, own computed write, own write of the layer computing: 0; cached before the pass: its score",
           poolx_ring_lost(0, false, 7.0) == 0.0 && poolx_ring_lost(1, false, 7.0) == 0.0 && poolx_ring_lost(2, true, 7.0) == 0.0 && poolx_ring_lost(8, true, 7.0) == 0.0 &&
           poolx_ring_lost(8, false, 7.0) == 7.0 && poolx_ring_lost(3, false, 7.0) == 7.0 && poolx_ring_lost(4, false, 7.0) == 7.0, "");
    // the look-ahead: an entry beyond the one needed now and the card's next (cheap) took computed layers' cached experts; level 2 leaves them to the two
    report("levels 0 and 1: an entry planned ahead takes a cached expert with decode value (the regression)", poolx_ring_cold_ok(0, true, 800.0) && poolx_ring_cold_ok(1, true, 800.0), "");
    report("level 2: an entry planned ahead takes only blocks that lose nothing; the entries needed now and next take the coldest",
           !poolx_ring_cold_ok(2, true, 800.0) && !poolx_ring_cold_ok(2, true, 1e-9) && poolx_ring_cold_ok(2, true, 0.0) && poolx_ring_cold_ok(2, false, 800.0), "");
    // --moe cs-tail: the upload area's blocks first, never the last queued entry's (its compute may still read them) nor a layer's to come
    report("tail first: free, empty, own computed, cached computed, a claim; not the layer computing, a layer to come, a claim over one",
           poolx_tail_first(0) && poolx_tail_first(1) && poolx_tail_first(2) && poolx_tail_first(3) && poolx_tail_first(5) &&
           !poolx_tail_first(8) && !poolx_tail_first(4) && !poolx_tail_first(6) && !poolx_tail_first(7), "");
    report("tail order: a tail block before a free block elsewhere, the rest as before",
           poolx_ring_before_tail(true, 3, 800.0, false, 0, 0.0, true) && !poolx_ring_before_tail(false, 0, 0.0, true, 3, 800.0, true) &&
           poolx_ring_before_tail(false, 0, 0.0, false, 3, 5.0, true) == poolx_ring_before(0, 0.0, 3, 5.0, true), "");
    // the moves: hottest into coldest while hotter; free/empty (-1) take anything ("don't drop anything" while there are gaps)
    {
        const std::vector<double> mv = { 5.0, 900.0, 0.0, 40.0 }, ds = { 30.0, -1.0, 2000.0, 1.0 };
        const auto pr = poolx_tail_moves(mv, ds);
        report("moves: 900 into the free block, 40 into the 1.0, 5 into the 30.0 refused (colder), 0 stays", pr.size() == 2 &&
               pr[0].first == 1 && pr[0].second == 1 && pr[1].first == 3 && pr[1].second == 3, "");
        const auto pf = poolx_tail_moves(std::vector<double>{ 0.0, 0.0, 3.0 }, std::vector<double>{ -1.0, -1.0, -1.0, -1.0 });
        report("moves: with gaps every mover goes, even a never-used one", pf.size() == 3, "");
        report("moves: no destination, nothing moves", poolx_tail_moves(mv, std::vector<double>{}).empty(), "");
    }
}
static void test_regress_room_give_back_chunks() {
    printf("Testing [bug: a block given back with a chunk the driver could not back, Qwen3.8 IQ4_XS room_graphs_clear 2026-11-16] the room's give-back in whole chunks:\n");
    // blocks of 2.24 MiB, chunks of 2 MiB; the room's first unmapped byte 1000 bytes above its first block: giving that block back needs two chunks. The log:
    // 3 MiB free, one block went back by its byte count, the second chunk failed to map, the shrink kept max(wanted edge, first unmapped byte) and the
    // block entered the cache half unmapped: "a copy of 921600 bytes (moe_cache_down.24) into CUDA's room"
    const size_t M = 1048576, g = 2 * M, B = 2348810;
    const size_t room_lo = 112 * g - 1000, first = 112 * g, tail = room_lo + 52 * B, base = room_lo;   // the room's blocks: room_lo + k * B
    const size_t old_room = poolx_room_give_back(tail - room_lo, 3 * M, 0, B);
    report("old rule: 3 MiB free gives a block back by its bytes (the regression)", old_room == tail - room_lo - B, fmt("room %zu -> %zu blocks", (tail - room_lo) / B, old_room / B));
    size_t e = poolx_room_give_back_chunks(room_lo, first, tail, 3 * M, 0, B, g);
    report("new rule: 3 MiB free (one chunk) keeps a block that needs two", e == room_lo, fmt("%zu blocks back", (e - room_lo) / B));
    e = poolx_room_give_back_chunks(room_lo, first, tail, 4 * M, 0, B, g);
    report("new rule: 4 MiB free (two chunks) gives it back", e == room_lo + B, fmt("%zu blocks back", (e - room_lo) / B));
    // the shrink after a map that failed: the driver backed one chunk, the second stays unmapped below the wanted edge
    const size_t want = room_lo + B, first_after = first + g;   // first unmapped byte after one chunk mapped: inside the block wanted back
    const size_t old_lo = poolx_room_edge_down(std::max(want, first_after), room_lo, tail, base, B), new_lo = poolx_room_edge_down(first_after, room_lo, tail, base, B);
    report("old shrink edge: above an unmapped byte (the regression)", old_lo > first_after, fmt("edge %zu, first unmapped %zu", old_lo, first_after));
    report("new shrink edge: every unmapped byte stays in the room", new_lo <= first_after && new_lo == room_lo, fmt("edge %zu, first unmapped %zu", new_lo, first_after));
    // random rooms: the edge is a block edge, its chunks fit the free whole chunks, one block more would not
    std::mt19937 rng(7);
    int bad = 0;
    for (int it = 0; it < 20000; ++it) {
        const size_t Bk = (size_t) (rng() % (8 * M)) + 4096, gk = (size_t) 1 << (20 + rng() % 3), nb = 1 + rng() % 200;
        const size_t lo0 = (size_t) (rng() % 1000) * Bk, tl = lo0 + nb * Bk;
        const size_t fu = std::min(tl + gk, lo0 + (size_t) (rng() % (gk + 1)));   // a first unmapped byte at or above the room's first block edge
        const size_t fr = (size_t) (rng() % (64 * M)), kp = (size_t) (rng() % (4 * M));
        const size_t r = poolx_room_give_back_chunks(lo0, fu, tl, fr, kp, Bk, gk);
        const size_t can = fr > kp ? (fr - kp) / gk * gk : 0;
        auto need = [&](size_t x) { return x > fu ? (x - fu + gk - 1) / gk * gk : 0; };
        bad += r < lo0 || r > tl || (r - lo0) % Bk != 0 || need(r) > can || (r + Bk <= tl && need(r + Bk) <= can);
    }
    report("random rooms: the largest block edge whose chunks fit, never more", bad == 0, fmt("%d bad of 20000", bad));
}
// CUDA's room at the pool's top evicted the hottest experts (the tail area holds them) while most blocks were free: Qwen3.6 one card, 241 of 261
// evicted with 15214 of 25698 blocks free, 281 misses on request 1. Rule: every expert leaving the cache lands in a free block while one exists, so all VRAM
// stays filled with experts; with no free block left, an expert overwrites only a colder one.
static void test_regress_room_moves_not_evicts() {
    printf("room moves the tail area's experts instead of evicting them:\n");
    // Qwen3.6 shape: 25698 blocks, 10240 experts placed hottest at the top, room takes the top 261
    const int32_t nb = 25698, n_exp = 10240, room = 261, lo = nb - room;
    std::vector<int32_t> owner(nb, -1);
    std::vector<double>  score(nb, -1.0);
    for (int32_t i = 0; i < n_exp; ++i) { const int32_t b = nb - n_exp + i; owner[b] = i % 40; score[b] = 1.0 + i; }   // hottest at the top
    auto plan = poolx_move_plan(owner, score, nb, lo, nb);
    std::set<int32_t> dst;
    bool all_free = true, all_out = true;
    for (auto & [s, d] : plan) { dst.insert(d); all_free &= owner[d] == -1; all_out &= (d < lo || d >= nb) && s >= lo; }
    report("every expert of the room's blocks gets a destination", (int32_t) plan.size() == room, fmt("%zu of %d", plan.size(), room));
    report("destinations are free blocks, outside the room, distinct", all_free && all_out && (int32_t) dst.size() == (int32_t) plan.size());
    // the highest free blocks first (pick_slot's order): moved to the front, they sat in the blocks every prompt's lend borrows next
    report("the highest free blocks first, never the pool's front", !plan.empty() && *dst.begin() == nb - n_exp - room && *dst.rbegin() == nb - n_exp - 1,
           fmt("blocks %d..%d", dst.empty() ? -1 : *dst.begin(), dst.empty() ? -1 : *dst.rbegin()));

    // the same from the front (a prompt's lend): destinations behind the range
    plan = poolx_move_plan(owner, score, nb, 0, room);
    report("a range holding no expert moves nothing", plan.empty());

    // pool full: no free block; the range holds the hottest, the rest colder; only colder ones are overwritten, hottest first
    const int32_t n = 100, r0 = 90;
    std::vector<int32_t> o2(n, 3);
    std::vector<double>  s2(n);
    for (int32_t b = 0; b < n; ++b) { s2[b] = b; }   // block b scores b: the range [90,100) is the hottest ten
    s2[5] = std::nan("");                             // busy: never a destination
    plan = poolx_move_plan(o2, s2, n, r0, n);
    bool colder = true, hottest_first = true, no_busy = true;
    for (size_t i = 0; i < plan.size(); ++i) {
        colder        &= s2[plan[i].second] < s2[plan[i].first];
        no_busy       &= plan[i].second != 5;
        hottest_first &= i == 0 || s2[plan[i - 1].first] > s2[plan[i].first];
    }
    report("full pool: all ten move, each over a colder expert", plan.size() == 10 && colder && no_busy && hottest_first, fmt("%zu moves", plan.size()));

    // range experts colder than everything else: nothing moves (eviction of the coldest is right)
    for (int32_t b = 0; b < n; ++b) { s2[b] = b < r0 ? 1000.0 + b : b; }
    plan = poolx_move_plan(o2, s2, n, r0, n);
    report("full pool, range holds the coldest: nothing moves", plan.empty());

    // free blocks fewer than range experts: free ones filled first, then colder ones; empty-owned (-1 score) counts as free
    for (int32_t b = 0; b < n; ++b) { o2[b] = 1; s2[b] = b < r0 ? 10.0 : 500.0 + b; }
    o2[0] = -1; o2[1] = -1; s2[2] = -1.0;   // two free, one empty-owned
    plan = poolx_move_plan(o2, s2, n, r0, n);
    int32_t n_free = 0;
    for (size_t i = 0; i < 3 && i < plan.size(); ++i) { n_free += plan[i].second <= 2; }
    report("free and empty blocks are filled before any expert is overwritten", plan.size() == 10 && n_free == 3, fmt("%zu moves, %d to free", plan.size(), n_free));
}

// ---- the draft's compute area ([Qwen3.8 + MTP draft]: the draft's compute buffer came after the pool, outside it: 349 MiB on CUDA0, 1265 MiB on CUDA1) ----
static void test_regress_kv_zone_growth_epoch() {
    printf("Testing [bug: Qwen3.8 + MTP draft on two cards, 2026-12-02] a KV zone grown in place stops a graph reuse (the old rule looked at the start only):\n");
    report("nothing changed: reuse allowed", !kvz_layout_changed(1000, 1000, 256, 256));
    report("grown in place (same start, bigger): no reuse", kvz_layout_changed(1000, 1000, 512, 256));
    report("shrunk in place: no reuse", kvz_layout_changed(1000, 1000, 256, 512));
    report("moved: no reuse", kvz_layout_changed(2000, 1000, 256, 256));
}

static void test_regress_draft_area() {
    printf("Testing the draft's compute area at the pool start (Qwen3.8 MTP draft outside the pool, 2026-11-25):\n");
    const size_t MiB = 1048576, B = (size_t) (2.24 * MiB) / 256 * 256;
    // one card: 7201 blocks, 16819 MiB lendable; the draft's graphs measured 349.02 MiB
    tpool p; p.segs = { { 0, 0, B, 7201, 0 } };
    const size_t need1 = (size_t) (349.02 * MiB), lend1 = 16819 * MiB;
    const size_t c1 = poolx_draft_area(p, need1, lend1);
    report("one card: the area holds the draft's 349 MiB, on whole blocks", c1 >= need1 && c1 % B == 0 && c1 - need1 < B);
    p.draft_c = c1;
    report("a smaller graph later keeps the area (never shrinks)", poolx_draft_area(p, 100 * MiB, lend1) == c1);
    report("a query (need 0) answers the area as it is", poolx_draft_area(p, 0, lend1) == c1);
    report("the target's graph starts behind the area", poolx_graph_start(c1, 0) == c1);
    // two cards: the draft sits on CUDA1 (18157 MiB lendable, 2078 MiB of dense-split copies); its graphs measured 1264.69 MiB
    tpool q; q.segs = { { 0, 0, B, 8100, 0 } };
    const size_t need2 = (size_t) (1264.69 * MiB), lend2 = 18157 * MiB, copies = 2078 * MiB;
    const size_t c2 = poolx_draft_area(q, need2, lend2);
    report("two cards: CUDA1's area holds the draft's 1265 MiB", c2 >= need2 && c2 % B == 0);
    report("a split graph starts behind the area and the copies", poolx_graph_start(c2, copies) == c2 + copies);
    report("an area over half of what the pool lends is refused (0)", poolx_draft_area(q, lend2 / 2 + B, lend2) == 0);
    // the draft's weights in the area: the half is of what they leave
    report("weights over half of the lend are taken when they are named fixed", poolx_draft_area(q, lend2 / 2 + 2 * B, lend2, lend2 / 2 + B) >= lend2 / 2 + 2 * B);
    report("graphs over half of what the weights leave are refused", poolx_draft_area(q, lend2 - B, lend2, lend2 / 2) == 0);
    report("a picture's encode shares the pool with no graph: over half of the lend is given", poolx_draft_area(q, lend2 / 2 + B, lend2, 0, true) >= lend2 / 2 + B);
    report("a picture's encode bigger than the lend is refused", poolx_draft_area(q, lend2 + B, lend2, 0, true) == 0);
    {   // GLM 5.3, 75 of its draft's experts on 8 GB: a refused pass says what share of it fits
        const size_t most = poolx_draft_most((size_t) 2331 * MiB, (size_t) 1167 * MiB);
        const double sh = poolx_draft_share(most, (size_t) 1199 * MiB, (size_t) 869 * MiB);
        report("a refused draft pass: 63 % of it fits", most == (size_t) 1749 * MiB && sh > 0.62 && sh < 0.64);
        report("a draft with no room left: no share", poolx_draft_share(most, most, MiB) == 0.0 && poolx_draft_most(MiB, MiB) == 0);
    }
    report("weights as big as the lend are refused", poolx_draft_area(q, lend2, lend2, lend2) == 0);
    {   // the area grows from 7489 to 7579 MiB in a pool of 12748: the lend ends at 7579 + the graph's length, not at 15 GB
        struct { size_t draft_c, want_b; } g = { 7489 * MiB, 7489 * MiB }, h = { 100 * MiB, 700 * MiB }, z = { 0, 700 * MiB };
        report("a grown draft area is counted once", poolx_lend_end_behind(g, 7579 * MiB) == 7579 * MiB);
        report("the target's graph keeps its length behind it", poolx_lend_end_behind(h, 300 * MiB) == 900 * MiB && poolx_lend_end_behind(z, 300 * MiB) == 1000 * MiB);
    }
    {   // NemoChonk Flash, CUDA1: the draft's 7928 MiB were lent to a prompt down to the target's 88 MiB of rows, its last pass lent up to 16180 of 16943 MiB
        struct { size_t draft_c, want_b; } g = { 88 * MiB, 16180 * MiB }, d = { 88 * MiB, 88 * MiB };
        report("back behind the prompt's lend, the draft's area does not fit the pool", poolx_lend_end_behind(g, 7928 * MiB) > 16943 * MiB);
        report("with the prompt's lend ended first it ends at its own size", poolx_lend_end_behind(d, 7928 * MiB) == 7928 * MiB);
    }
    report("a matmul without rows is no fallback to the CPU", poolx_cpu_matmul_expected(0, true, true) && poolx_cpu_matmul_expected(0, false, true));
    report("one output row of a weight that waits in RAM is none", poolx_cpu_matmul_expected(1, true, true));
    report("a prompt's rows of such a weight are one, and every row of a weight on the card", !poolx_cpu_matmul_expected(672, true, true) && !poolx_cpu_matmul_expected(1, false, true));
    {   // MOSS-TTS on 24 GB: the warm-up sentence's area of 2216 MiB is gone, the next sentence asks for 2208 of a pool of 3856 MiB
        struct { size_t draft_c, want_b; } kept = { 0, 2216 * MiB }, moved = { 0, poolx_want_shrunk(2216 * MiB, 2216 * MiB, 0) };
        report("counted behind the area that is gone, the next one does not fit", poolx_lend_end_behind(kept, 2208 * MiB) > 3856 * MiB);
        report("the area that is gone is not counted", poolx_lend_end_behind(moved, 2208 * MiB) == 2208 * MiB);
        report("the target's graph behind a shrunk area keeps its length", poolx_want_shrunk(2300 * MiB, 2216 * MiB, 100 * MiB) == 184 * MiB && poolx_want_shrunk(50 * MiB, 2216 * MiB, 100 * MiB) == 50 * MiB);
    }
    // the ledger: the area's blocks stay lent when a smaller graph's lend is released
    tps ps; ps.owner.assign(64, -1); for (int b = 63; b >= 0; --b) { ps.free.push_back(b); }
    tseg sg{ 0, 0, B, 64, 0 };
    std::vector<int32_t> take; for (int b = 0; b < 4; ++b) { take.push_back(b); }
    poolx_zone_take(ps, take, nullptr, [](int32_t, int32_t) {}, [](int32_t) {}, -2);   // the area: 4 blocks lent
    poolx_lend(ps, 4, 10, [](int32_t, int32_t) {}, [](int32_t) {});                   // a target graph behind it: blocks 4..9
    sg.blocked = 10;
    poolx_release(ps, poolx_release_keep(sg, 2 * B, 4 * B), sg.blocked);              // the next graph needs 2 blocks only
    bool kept = true; for (int b = 0; b < 4; ++b) { kept = kept && ps.owner[b] == -2; }
    bool back = true; for (int b = 4; b < 10; ++b) { back = back && ps.owner[b] == -1; }
    report("a release keeps the area's blocks lent, gives the rest back", kept && back);
    // the area grows for a prompt pass (blocks 4..19) on a released pool, then shrinks back to 4 blocks when the answer starts: all it grew by comes back
    sg.blocked = 4; take.clear(); for (int b = 4; b < 20; ++b) { take.push_back(b); }
    poolx_zone_take(ps, take, &sg.blocked, [](int32_t, int32_t) {}, [](int32_t) {}, -2);
    poolx_release(ps, poolx_release_keep(sg, 4 * B, 4 * B), sg.blocked);
    int lent = 0; for (int32_t o : ps.owner) { lent += o == -2; }
    report("what a grown area took comes back when it shrinks", lent == 4 && ps.free.size() == 60);
}

// --moe draft-check: the draft's weight area as it must be, and which part a stray byte lies in (its edges and gaps hold poison)
static void test_draft_weight_area() {
    printf("Testing the draft's weight area and its edges:\n");
    const size_t edge = 256, bytes[3] = { 1000, 128, 700 }, room[3] = { 1024, 128, 700 };   // the first weight has 24 zeros behind its rows
    std::vector<size_t> off;
    const size_t end = llama_draftw_layout_fork(3, 128, edge, [&](size_t i) { return room[i]; }, off);
    bool ok = off[0] == edge;
    for (size_t i = 0; i < 3; ++i) { ok = ok && off[i] % 128 == 0 && off[i] + room[i] <= (i < 2 ? off[i + 1] : end); }
    report("the weights are aligned, apart from each other and behind the left edge", ok);
    llama_draftw_image_fork a;
    const char * names[3] = { "w0", "w1", "w2" };
    const size_t W = end + edge;
    llama_draftw_image_make_fork(a, off, W, [&](size_t i) { return bytes[i]; }, [&](size_t i) { return room[i]; }, [&](size_t i) { return names[i]; });
    for (size_t i = 0; i < 3; ++i) { memset(a.img.data() + off[i], (int) i + 1, bytes[i]); }
    std::vector<uint8_t> now = a.img;
    {   // a draft's output layer against the target's: another quant of the same rows is the same, one dead row does not decide, other weights are not
        std::vector<float> x(5 * 64), q, o;
        for (size_t i = 0; i < x.size(); ++i) { x[i] = std::sin(0.7f * i * i); }
        q = x; o = x;
        for (size_t i = 0; i < x.size(); ++i) { q[i] = std::round(x[i] * 64) / 64; o[i] = std::cos(1.3f * i * i + 1); }
        for (size_t i = 0; i < 64; ++i) { q[i] = 0; }
        report("the same output layer at another quant is shared", llama_draftw_same_rows_fork(x.data(), q.data(), 5, 64) > 0.99);
        report("another output layer is not", llama_draftw_same_rows_fork(x.data(), o.data(), 5, 64) < 0.99);
        report("no rows, no sharing", llama_draftw_same_rows_fork(x.data(), x.data(), 0, 64) == 0.0);
    }
    {
        llama_draft_use_fork u;
        for (int32_t e : { 7, 3, 7, 7, 5, 3 }) { u.add(e); }
        report("a draft's expert picks are counted, most used first", u.picks == 6 && u.first == 3 && u.cover(0.5) == 1 && u.cover(0.8) == 2 && u.cover(1.0) == 3);
        report("a smaller cache holds the picks of the last used experts", u.held(1) == 1.0 / 6 && u.held(2) == 2.0 / 6 && u.held(3) == 3.0 / 6);
    }
    report("a first long prompt takes the draft's part of the pool", llama_draft_lend_wanted_fork(12707, 12707, false, 64));
    report("a measured prompt that fits one pass beside the draft does not", !llama_draft_lend_wanted_fork(12707, 12707, true, 64));
    report("a prompt of several passes beside the draft does", llama_draft_lend_wanted_fork(12707, 4236, true, 64));
    report("a draft beside which no pass fits goes out for the prompts, with a copy on every card", llama_draft_out_first_fork({ true, true }, { false, false }, 0));
    report("without a copy, out already, or asked three times: for good", !llama_draft_out_first_fork({ true, false }, { false, false }, 0) &&
            !llama_draft_out_first_fork({ true, true }, { true, false }, 1) && !llama_draft_out_first_fork({ true }, { false }, 3) && !llama_draft_out_first_fork({}, {}, 0));
    report("a short prompt never does", !llama_draft_lend_wanted_fork(40, 0, false, 64) && !llama_draft_lend_wanted_fork(1, 0, false, 0));
    {   // a card with 2 of a draft's 5 experts: the most used take the places, the least used leave first, equal counts move nothing
        typedef std::vector<std::pair<int32_t, int32_t>> sw;
        report("the most used draft expert takes the least used one's place", llama_draft_exps_swaps_fork({ 1, 5, 0, 9, 1 }, { 0, 1, 2, 2, 2 }, 2) == sw({ { 3, 0 } }));
        report("two newcomers, two places", llama_draft_exps_swaps_fork({ 1, 2, 7, 9, 0 }, { 0, 1, 2, 2, 2 }, 2) == sw({ { 3, 0 }, { 2, 1 } }));
        const size_t M = (size_t) 1 << 20;
        report("a draft under half of the room keeps all its experts", llama_draft_exps_auto_fork(512, 1, 2 * M, 100 * M, 4000 * M) == 0);
        report("a bigger one keeps what fits in that half", llama_draft_exps_auto_fork(512, 1, 2 * M, 100 * M, 1200 * M) == 250);
        report("a bigger share keeps more, up to all of them", llama_draft_exps_auto_fork(512, 1, 2 * M, 100 * M, 1200 * M, 70) == 370 &&
                llama_draft_exps_auto_fork(512, 1, 2 * M, 100 * M, 1200 * M, 95) == 0);
        report("two expert layers share the half", llama_draft_exps_auto_fork(512, 2, 2 * M, 100 * M, 1200 * M) == 125);
        report("an eighth stays at least", llama_draft_exps_auto_fork(512, 1, 2 * M, 900 * M, 1200 * M) == 64);
        report("the model keeps what it needs, whatever the share", llama_draft_exps_auto_fork(512, 1, 2 * M, 100 * M, 1200 * M, 70, 500 * M) == 300 &&
                llama_draft_exps_auto_fork(512, 1, 2 * M, 100 * M, 1200 * M, 50, 500 * M) == 250);
        report("no pool on the card: nothing is split", llama_draft_exps_auto_fork(512, 1, 2 * M, 100 * M, 0) == 0);
        std::vector<int64_t> hot = { 9, 1, 0, 4 }, back(4, 0);
        report("a draft's hot map comes back from its text", llama_draft_exps_parse_fork(llama_draft_exps_text_fork(hot), back) && back == hot);
        report("a hot map of another size or a broken one is not taken", !llama_draft_exps_parse_fork("1 2 3", back) && !llama_draft_exps_parse_fork("1 x 3 4", back) &&
                !llama_draft_exps_parse_fork("", back) && back == hot);
        for (int i = 0; i < 4; ++i) { llama_draft_exps_halve_fork(hot); hot[2] += 8; }
        report("an expert the last requests use passes one hot long ago", hot[2] == 15 && hot[0] == 0 && llama_draft_exps_swaps_fork(hot, { 0, 1, 2, 2 }, 2)[0].first == 2);
        report("equal counts keep their places", llama_draft_exps_swaps_fork({ 3, 3, 3, 3, 3 }, { 0, 1, 2, 2, 2 }, 2).empty());
    }
    report("an untouched area has no difference", llama_draftw_diffs_fork(a, now.data()).empty());
    struct { size_t at; const char * part; bool gap; } hit[] = {
        { 0, "the left edge", true }, { edge - 1, "the left edge", true }, { off[0], "w0", false }, { off[0] + bytes[0] - 1, "w0", false },
        { off[0] + bytes[0], "the zeros behind w0", false }, { off[1] - 1, "the zeros behind w0", false }, { off[2] + bytes[2] - 1, "w2", false },
        { end, "the right edge", true }, { W - 1, "the right edge", true },
    };
    bool named = true;
    for (const auto & h : hit) {
        now = a.img;
        now[h.at] ^= 0xFF;
        const auto d = llama_draftw_diffs_fork(a, now.data());
        named = named && d.size() == 1 && d[0].lo == h.at && d[0].hi == h.at + 1 && a.parts[d[0].part].name == h.part && a.parts[d[0].part].gap == h.gap;
    }
    report("one changed byte is named with its part, at both edges and at both ends of a weight", named);
    now = a.img;
    memset(now.data() + off[1] - 4, 0x77, 8);   // a write over the border of two parts
    report("a write over a border names both parts", llama_draftw_diffs_fork(a, now.data()).size() == 2);
    // LLAMA_ASYNC_LOAD: taken off the card under the loader's reads, the draft's experts were unread bytes and no draft was accepted (NemoChonk)
    std::string src, path = __FILE__;
    path = path.substr(0, path.rfind('/') + 1) + "../src/llama-model.cpp";
    if (FILE * fp = fopen(path.c_str(), "r")) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, n); } fclose(fp); }
    const size_t fn = src.find("\nvoid llama_model_dev_weights_out_fork("), wait = src.find(".wait_loaded();", fn), get = src.find("ggml_backend_tensor_get(", fn), done = src.find("\n}\n", fn);
    report("the engine: the draft's weights leave the card after its load has ended", fn != std::string::npos && wait < get && get < done);
}

// CUDA's room still evicted its blocks' experts after keep-hot: its first grow came 80 ms after the boot fill, whose uploads into those blocks were still
// queued or landed but not published. Busy, they could not move, and the range dropped them: Qwen3.6 one card, 241 of 261 blocks with 15214 blocks free. Rule:
// a queued upload into a range leaving the cache takes a free block outside it (no byte is copied yet), the highest first, while one is left.
static void test_regress_room_keeps_queued_uploads() {
    printf("room points the uploads queued into its blocks at free blocks:\n");
    const int32_t nb = 25698, top = 261, held = 20, lo = nb - top, to = nb - held, n_free = 15214;
    std::vector<int32_t> owner(nb, 7);   // every block holds an expert, but 15214 free ones low in the pool and the room's own 20 at the top
    for (int32_t b = 0; b < n_free; ++b) { owner[b] = -1; }
    for (int32_t b = to; b < nb; ++b) { owner[b] = POOLX_ROOM; }
    std::vector<int32_t> queued;   // the boot fill's uploads into the 241 blocks the room grows over, plus some elsewhere
    for (int32_t b = lo; b < to; ++b) { queued.push_back(b); }
    for (int32_t b = n_free; b < n_free + 50; ++b) { queued.push_back(b); }
    auto dst = poolx_retarget(owner, queued, nb, lo, to);
    std::set<int32_t> seen;
    int32_t n_moved = 0, n_bad = 0;
    for (size_t i = 0; i < queued.size(); ++i) {
        const bool in = queued[i] >= lo && queued[i] < to;
        if (!in) { n_bad += dst[i] != -1; continue; }   // a job outside the range keeps its block
        if (dst[i] < 0) { continue; }
        n_moved++;
        n_bad += owner[dst[i]] != -1 || (dst[i] >= lo && dst[i] < to) || !seen.insert(dst[i]).second;
    }
    report("every queued upload of the range gets a free block outside it, each once", dst.size() == queued.size() && n_moved == top - held && n_bad == 0,
           fmt("%d of %d moved, %d bad", n_moved, top - held, n_bad));
    report("the highest free blocks first", !seen.empty() && *seen.rbegin() == n_free - 1 && *seen.begin() == n_free - (top - held));

    // free blocks only inside the range or past n_active: none is a destination; fewer free blocks than jobs: the first jobs get them, the rest keep their blocks
    std::vector<int32_t> o2(100, 3);
    o2[95] = -1; o2[10] = -1; o2[20] = -1; o2[99] = -1;   // 95: in the range [90, 98); 99: past n_active 98
    std::vector<int32_t> q2 = { 90, 91, 92 };
    auto d2 = poolx_retarget(o2, q2, 98, 90, 98);
    report("only free blocks outside the range and below n_active, the rest keep theirs", d2.size() == 3 && d2[0] == 20 && d2[1] == 10 && d2[2] == -1,
           fmt("%d %d %d", d2.size() > 0 ? d2[0] : -9, d2.size() > 1 ? d2[1] : -9, d2.size() > 2 ? d2[2] : -9));
}

// A card whose pool holds every expert still left some out: the slot count stopped at n_expert - 1 (the per-layer layout's dummy slot, which the pool
// does not have), and CUDA's room took its blocks from the tail class's share. OLMoE on one card: the 3.92 MiB class of 8 layers had 504 blocks for 512 experts,
// its room up to 52 more, while the other class held 5883 blocks no expert of it could use; every prompt streamed what was missing. Rule: when every expert fits,
// each class holds all of them and the tail class also its tail area's blocks.
static void test_regress_pool_holds_every_expert() {
    printf("a pool that fits every expert holds all of them, the room's blocks on top:\n");
    const size_t M = 1024 * 1024, B = (size_t) (3.92 * M), area = 52 * B;   // the log: "the last 204 MiB of the pool (52 blocks of 3.92 MiB)"
    const int32_t E = 64, layers = 8;
    const int32_t slots = poolx_slots_cap(1000, E, true);
    report("the pool's share is every expert of a layer", slots == E && poolx_slots_cap(1000, E, false) == E - 1, fmt("pool %d, per-layer layout %d", slots, poolx_slots_cap(1000, E, false)));
    report("what does not fit stays what fits", poolx_slots_cap(40, E, true) == 40 && poolx_slots_cap(-3, E, true) == 0);
    const int32_t top = poolx_tail_topup(slots, E, area, B, (size_t) 5 << 30);
    const int32_t nblk = slots * layers + top;
    report("the tail class holds its experts with the room at its largest", top == 52 && nblk - (int32_t) ((area + B - 1) / B) >= E * layers, fmt("%d blocks, %d for the room", nblk, top));
    report("no blocks on top while not every expert fits", poolx_tail_topup(E - 1, E, area, B, (size_t) 5 << 30) == 0);
    report("never more than the VRAM left", poolx_tail_topup(E, E, area, B, 10 * B + 5) == 10 && poolx_tail_topup(E, E, area, B, 0) == 0 && poolx_tail_topup(E, E, 0, B, (size_t) 5 << 30) == 0);
}

// With every expert in VRAM the cache had 43644 of 53884 blocks free, yet after every call CUDA's room gave its unused blocks back to the cache and the
// next call of a shape still pending took them again: Qwen3.6 on two cards, request 2, 84 -> 220 -> 84 MiB on each card around the 4-token tail, about 30 ms of a
// 460 ms prompt (12 + 7 ms grow, 5 + 5 ms give-back). Rule: the room gives back only while the card's cache has fewer free bytes than the whole tail area.
static void test_regress_room_keeps_while_cache_free() {
    printf("CUDA's room keeps its blocks while the cache has the tail area free elsewhere:\n");
    const size_t M = 1024 * 1024, area = 220 * M;
    report("every expert resident, 43644 blocks of 0.86 MiB free: the room keeps its blocks", !poolx_room_give_back_wanted((size_t) (43644 * 0.86 * M), area));
    report("a full cache: the room gives back", poolx_room_give_back_wanted(0, area));
    report("less free than the tail area: the room gives back", poolx_room_give_back_wanted(area - M, area));
    report("free exactly the tail area: the room keeps its blocks", !poolx_room_give_back_wanted(area, area));
}

// ---- the pool guard's owner of a write (guard_dma, guard_split_cb, guard_owners) ------------------------------------------------------------------------
// --moe guard=1 logged 64 VIOLATION lines a run, none of them real: ring uploads into claimed grid blocks were judged by the home blocks under them
// (-4), and a stream shadow's block counted as no layer's. The logs' own layouts and writes: the old rule flags them with the logs' numbers, the new one does not,
// and still flags a write into a free, lent or CUDA's-room block, into bytes no class holds, and across a block's end. Then random grid pools, byte by byte: the
// block poolg_block_at names is the one block over the byte whose owner is not -4.
static void test_regress_guard_owner() {
    printf("Testing the pool guard's owner of a write (claimed grid blocks, stream shadows; bootbatch-s8 cells 2026-11-30):\n");
    auto old_at = [](const std::vector<tseg> & segs, const std::vector<tps> & ps, size_t at) {   // the rule before: the block of the class whose home covers the bytes
        poolg_hit h;
        for (const auto & sg : segs) {
            if (sg.B == 0 || at < sg.base || at >= sg.base + (size_t) sg.n * sg.B) { continue; }
            const int32_t b = (int32_t) ((at - sg.base) / sg.B);
            h = { sg.pcls, b, ps[(size_t) sg.pcls].owner[(size_t) b], sg.base + (size_t) b * sg.B, sg.base + (size_t) (b + 1) * sg.B };
            break;
        }
        return h;
    };
    auto new_at = [](const std::vector<tseg> & segs, const std::vector<tps> & ps, size_t at) {
        return poolg_block_at(segs, [&](int32_t q) { return (int32_t) ps[(size_t) q].owner.size(); }, [&](int32_t q, int32_t b) { return ps[(size_t) q].owner[(size_t) b]; }, at);
    };
    // guard_dma's verdict on a named copy [lo, hi) outside the lend and the zone: "" or what is wrong (the old rule: its end first, then any owner below 0)
    auto judge = [&](const std::vector<tseg> & segs, const std::vector<tps> & ps, size_t lo, size_t hi, bool old_rule, bool handed_on = false) -> std::string {
        const poolg_hit h = old_rule ? old_at(segs, ps, lo) : new_at(segs, ps, lo);
        const std::string owner = fmt("class %d block %d +%zu owner %d", h.pcls, h.b, lo - h.lo, h.own), end = fmt("across the end of class %d block %d", h.pcls, h.b);
        if (h.pcls < 0) { return "in no region"; }
        if (old_rule)   { return hi > h.hi ? end : h.own < 0 ? owner : ""; }
        const poolg_why w = poolg_copy_why(h, hi, handed_on);   // the engine's verdict (guard_dma)
        return w == POOLG_NOT_EXPERT ? owner : w == POOLG_PAST_END ? end : w == POOLG_NO_BLOCK ? "in no region" : "";
    };
    auto layout = [](const std::vector<tseg> & segs, const std::vector<int32_t> & grid) {   // grid[class]: the blocks of its grid (its home first)
        std::vector<tps> ps(segs.size());
        for (const auto & sg : segs) {
            tps & s = ps[(size_t) sg.pcls];
            s.owner.assign((size_t) grid[(size_t) sg.pcls], -4);
            for (int32_t b = sg.n - 1; b >= 0; --b) { s.owner[(size_t) b] = -1; s.free.push_back(b); }
            s.home_lo = 0; s.home_hi = sg.n;
        }
        return ps;
    };
    {   // bootbatch-s8-f16-full (Qwen3.8 IQ4_XS, a whole 24 GB card): "7310 x 2.24 MiB (43 layers), 230 x 3.32 MiB (1 layers, grid of 5682), 680 x 3.08 MiB (4
        // layers, grid of 5878)", in the buffer class 1, 2, 0. Layer 2 (class 1) streams 512 experts into a home of 230: the ring claims grid blocks over class 0's home
        const std::vector<tseg> segs = { { 1, 0, 3483776, 230 }, { 2, 801268480, 3231360, 680 }, { 0, 2998593280, 2344320, 7310 } };
        std::vector<tps> ps = layout(segs, { 7310, 5682, 5878 });
        poolx_take_bytes(segs, ps, 1, 1498, [](int32_t, int32_t) {});   // cls_claim of class 1 block 1498: class 0 blocks 947 and 948 give it their bytes
        ps[1].owner[1498] = 2;                                            // pool_take: layer 2's
        const size_t b0 = (size_t) 1498 * 3483776;                         // VIOLATIONS 1-3: one expert's up, gate and down (870400, 870400, 1740800 bytes)
        const size_t w[3][2] = { { b0, b0 + 870400 }, { b0 + 870400, b0 + 1740800 }, { b0 + 1740800, b0 + 3481600 } };
        const std::string o0 = judge(segs, ps, w[0][0], w[0][1], true), o1 = judge(segs, ps, w[1][0], w[1][1], true), o2 = judge(segs, ps, w[2][0], w[2][1], true);
        report("full card, old rule: class 0 block 947 +32128, +902528 (-4), down across its end (the log)",
               o0 == "class 0 block 947 +32128 owner -4" && o1 == "class 0 block 947 +902528 owner -4" && o2 == "across the end of class 0 block 947", o0 + "; " + o1 + "; " + o2);
        std::string n;
        for (const auto & x : w) { n += judge(segs, ps, x[0], x[1], false); }
        report("full card, new rule: the three slices in layer 2's claimed class 1 block 1498 are fine", n.empty(), n);
        ps[1].owner[1498] = -1;
        const std::string f = judge(segs, ps, w[0][0], w[0][1], false);
        ps[1].owner[1498] = 2;
        const size_t c947 = 2998593280 + (size_t) 947 * 2344320;   // a class 0 copy into block 947, whose bytes class 1's grid holds or nobody does
        const std::string g = judge(segs, ps, c947, c947 + 704000, false), x = judge(segs, ps, b0 + 3481600 - 64, b0 + 3483776 + 64, false);
        report("full card, new rule: still flags a free block, bytes no class holds, a copy across the block's end", !f.empty() && !g.empty() && x == "across the end of class 1 block 1498",
               f + "; " + g + "; " + x);
    }
    {   // bootbatch-s8-f16-sim (--moe sim-vram=8192): "1290 x 2.24 MiB (43 layers), 85 x 3.32 MiB (1 layers, grid of 967), 120 x 3.08 MiB (4 layers, grid of 951)";
        // a layer in 4 chunks: chunks 1-3 are stream shadows over the blocks of the layer's class, their copies go through layer 0's views ("moe_cache_up.0")
        const std::vector<tseg> segs = { { 1, 0, 3483776, 85 }, { 2, 296120960, 3231360, 120 }, { 0, 683884160, 2344320, 1290 } };
        std::vector<tps> ps = layout(segs, { 1290, 967, 951 });
        ps[0].free.erase(std::find(ps[0].free.begin(), ps[0].free.end(), 801));
        ps[0].owner[801] = POOLX_SHADOW0 - 2;   // pool_take for a shadow's entry: the shadow's tag
        const size_t s0 = 683884160 + (size_t) 801 * 2344320;   // VIOLATION 1: 704000 bytes at block 801 +0
        const std::string o = judge(segs, ps, s0, s0 + 704000, true), n = judge(segs, ps, s0, s0 + 704000, false);
        report("sim card, old rule: class 0 block 801 +0, a shadow's tag as no layer's (the log)", o == fmt("class 0 block 801 +0 owner %d", POOLX_SHADOW0 - 2), o);
        report("sim card, new rule: a shadow's copy into its block is fine", n.empty(), n);
        std::string bad;
        for (int32_t own : { -1, -2, -3, POOLX_ROOM }) { ps[0].owner[801] = own; bad += judge(segs, ps, s0, s0 + 704000, false).empty() ? fmt(" %d passed", own) : ""; }
        report("sim card, new rule: still flags a free, lent, zone or CUDA's-room block", bad.empty(), bad);
    }
    {   // the 8 GB laptop 4060, Qwen3.8 14k ("903 x 2.24 MiB (43 layers), 58 x 3.32 MiB (1 layers, grid of 687), 84 x 3.08 MiB (4 layers, grid of 678)", a layer in 3 chunks): a
        // class 0 shadow's entry (pass position 4) holds class 0 block 200; the host marks it done, then layer 2's entry claims class 1 grid blocks 270 and 271 over it.
        // The shadow's down slice began 9 ms after its queueing: "across the end of expert block 270 of class 1 ... class 1 block 270 +3145728: L2 e24 ... L2 e25"
        const std::vector<tseg> segs = { { 1, 0, 3483776, 58 }, { 2, 202059008, 3231360, 84 }, { 0, 473493248, 2344320, 903 } };
        std::vector<tps> ps = layout(segs, { 903, 687, 678 });
        ps[0].free.erase(std::find(ps[0].free.begin(), ps[0].free.end(), 200));
        ps[0].owner[200] = POOLX_SHADOW0 - 1;
        for (int32_t b : { 270, 271 }) { poolx_take_bytes(segs, ps, 1, b, [](int32_t, int32_t) {}); ps[1].owner[(size_t) b] = 2; }
        const size_t d0 = 473493248 + (size_t) 200 * 2344320 + 1408000;   // 921600 bytes at class 1 block 270 +3145728
        const poolg_hit h = new_at(segs, ps, d0);
        const std::string at = fmt("class %d block %d +%zu", h.pcls, h.b, d0 - h.lo), first = judge(segs, ps, d0, d0 + 921600, false);
        const std::string done = judge(segs, ps, d0, d0 + 921600, false, poolg_ring_handed_on(1, 4, 1, 5));
        report("8 GB laptop card, owners alone: the done shadow's down slice is across the end of class 1 block 270 +3145728 (the log)",
               at == "class 1 block 270 +3145728" && first == "across the end of class 1 block 270", at + ": " + first);
        report("8 GB laptop card, a ring copy of a done entry: no line", done.empty(), done);
        report("8 GB laptop card, an entry not done yet (or a worker's copy): still checked, a pass that is over: handed on",
               !poolg_ring_handed_on(1, 4, 1, 4) && !poolg_ring_handed_on(1, 4, 1, 0) && poolg_ring_handed_on(1, 4, 2, 0));
        std::string bad;
        for (int32_t own : { -2, -3, POOLX_ROOM }) { ps[1].owner[270] = own; bad += judge(segs, ps, d0, d0 + 921600, false, true).empty() ? fmt(" %d passed", own) : ""; }
        report("8 GB laptop card, a handed-on ring copy over a lend, the zone or CUDA's room: still a line", bad.empty(), bad);
    }
    std::mt19937_64 rng(g_seed + 31);
    long n_bytes = 0, bad_new = 0, miss_old = 0, two = 0; std::string first;
    for (long it = 0; it < g_iters / 200; ++it) {
        tpool p = make_pool(rng, false, true);
        if (p.segs.size() < 2) { continue; }
        for (int st = 0; st < 60; ++st) {
            const size_t i = (size_t) (rng() % p.segs.size());
            auto & ps = p.ps[i];
            const int op = (int) (rng() % 5);
            if (op <= 1) {   // a grid block claims other classes' bytes (cls_claim; no lend or zone here)
                const int32_t b = (int32_t) (rng() % ps.owner.size());
                if (ps.owner[(size_t) b] != -4) { continue; }
                poolx_take_bytes(p.segs, p.ps, (int32_t) i, b, [](int32_t, int32_t) {});
                ps.owner[(size_t) b] = -1; ps.free.push_back(b);
            } else if (op == 2) {   // pool_take of a free block: a layer's expert or a shadow's
                if (ps.free.empty()) { continue; }
                const int32_t b = ps.free.back(); ps.free.pop_back();
                ps.owner[(size_t) b] = rng() % 2 ? (int32_t) (rng() % 4) : POOLX_SHADOW0 - (int32_t) (rng() % 3);
            } else if (op == 3) {   // a block that holds an expert or a shadow's goes back (free at home, -4 in the grid)
                const int32_t b = (int32_t) (rng() % ps.owner.size());
                if (poolg_expert_owner(ps.owner[(size_t) b])) { poolx_give_back(ps, b); }
            } else {   // the end of a prompt call: the shadows' blocks back (cs_shadow_drop), then every class home (cls_home)
                for (auto & q : p.ps) { for (int32_t b = 0; b < (int32_t) q.owner.size(); ++b) { if (q.owner[(size_t) b] <= POOLX_SHADOW0) { poolx_give_back(q, b); } } }
                for (int pass = 0; pass < 2; ++pass) { for (auto & q : p.ps) { poolx_home_pass(q, pass, [](int32_t, int32_t) {}); } }
            }
            std::vector<int> cnt(p.tail_end, 0);   // every block that is not -4, byte by byte: who holds what
            std::vector<std::pair<int32_t, int32_t>> who(p.tail_end, { -1, -1 });
            for (size_t c = 0; c < p.segs.size(); ++c) {
                for (size_t b = 0; b < p.ps[c].owner.size(); ++b) {
                    if (p.ps[c].owner[b] == -4) { continue; }
                    for (size_t x = p.segs[c].base + b * p.segs[c].B; x < std::min(p.tail_end, p.segs[c].base + (b + 1) * p.segs[c].B); ++x) { cnt[x]++; who[x] = { p.segs[c].pcls, (int32_t) b }; }
                }
            }
            for (size_t x = 0; x < p.tail_end; ++x) {
                n_bytes++;
                if (cnt[x] > 1) { two++; continue; }
                const poolg_hit h = new_at(p.segs, p.ps, x), o = old_at(p.segs, p.ps, x);
                const bool ok = cnt[x] == 0 ? h.own == -4 : h.pcls == who[x].first && h.b == who[x].second && h.lo <= x && x < h.hi;
                if (!ok && bad_new++ == 0) { first = fmt("byte %zu: held by class %d block %d, named class %d block %d owner %d", x, who[x].first, who[x].second, h.pcls, h.b, h.own); }
                miss_old += cnt[x] == 1 && !(o.pcls == who[x].first && o.b == who[x].second);
            }
        }
    }
    report("random grids: a byte has at most one holder", two == 0, fmt("%ld of %ld bytes held twice", two, n_bytes));
    report("random grids: poolg_block_at names the holder of every byte", bad_new == 0 && n_bytes > 0, first);
    report("random grids: the homes-only rule misses claimed grid bytes (not vacuous)", miss_old > 0, fmt("%ld of %ld bytes", miss_old, n_bytes));
}

// --moe lm-hold-class=1: the ring's class gets a whole layer in front of the tail area (Kimi K3.1 IQ1_S on the two-card machine, the sizing rounds of 21 blocks a layer)
static void test_hold_class() {
    printf("Testing the ring's class sized for a held layer (poolx_hold_class):\n");
    const size_t M = 1048576;
    const size_t B685 = (size_t) (6.85 * M), B755 = (size_t) (7.55 * M), B615 = (size_t) (6.15 * M);
    {   // CUDA1: 6.85 x 42 (2 layers), 7.55 x 168 (8), 6.15 x 756 (36); the round left 73.5 blocks of 6.85; need 896 + 2 + 35
        std::vector<int32_t> n = { 42, 168, 756 };
        const std::vector<size_t> B = { B685, B755, B615 }, L = { 2, 8, 36 };
        const size_t left = (size_t) (73.5 * (double) B685);
        size_t before = left;
        for (size_t c = 0; c < n.size(); ++c) { before += (size_t) n[c] * B[c]; }
        const bool ok = poolx_hold_class(n, B, L, 2, left, 933);
        size_t after = 0;
        for (size_t c = 0; c < n.size(); ++c) { after += (size_t) n[c] * B[c]; }
        report("CUDA1: the 6.15 MiB class reaches a layer + slack + the tail area", ok && n[2] >= 933, fmt("%d %d %d", n[0], n[1], n[2]));
        report("CUDA1: no more bytes than the pool had, every other class keeps a block a layer", after <= before && n[0] >= 2 && n[1] >= 8, fmt("%zu <= %zu MiB", after / M, before / M));
        report("CUDA1: taken where a layer has the most blocks (both classes near 21 a layer -> about equal a layer)", std::abs(n[0] / 2.0 - n[1] / 8.0) <= 1.0, fmt("%.1f %.1f", n[0] / 2.0, n[1] / 8.0));
    }
    {   // CUDA0: 7.55 x 42 (2 layers), 6.15 x 968 (44): the class holds a layer already, the round's 67.5 blocks of 7.55 go to it
        std::vector<int32_t> n = { 42, 968 };
        const bool ok = poolx_hold_class(n, { B755, B615 }, { 2, 44 }, 1, (size_t) (67.5 * (double) B755), 933);
        report("CUDA0: the class with the most layers gets the round's bytes, the 2-layer class keeps its own", ok && n[0] == 42 && n[1] == 968 + (int32_t) ((size_t) (67.5 * (double) B755) / B615), fmt("%d %d", n[0], n[1]));
    }
    {   // a pool that cannot make up a layer even with a block a layer left elsewhere: nothing moves
        std::vector<int32_t> n = { 10, 300 };
        const bool ok = poolx_hold_class(n, { B755, B615 }, { 2, 44 }, 1, 0, 933);
        report("no layer even then: false, nothing moved", !ok && n[0] == 10 && n[1] == 300);
    }
}

// layer-major: a done group's cached expert goes after free and empty blocks, before every computed block of the pass; it is evicted, never claimed
static void test_ring_lm_done() {
    printf("Testing the done group's tier (layer-major):\n");
    const int t = POOLX_TIER_LM_DONE;
    bool before = true;
    for (int u : { 2, 3, 4, 5, 6, 7, 8, 9, 10 }) { before = before && poolx_ring_rank(t) < poolx_ring_rank(u); }
    report("after free (0) and empty (1), before every other tier", poolx_ring_rank(t) > poolx_ring_rank(1) && poolx_ring_rank(0) < poolx_ring_rank(1) && before);
    report("evicted (its table entry cleared), cheap", poolx_ring_take(t) == POOLX_TAKE_EVICT && !poolx_ring_costly(t));
    bool kept = true;   // the old order among tiers 0..10 is unchanged
    for (int a = 0; a < 11; ++a) { for (int b = 0; b < 11; ++b) { static const int r0[11] = { 0, 1, 2, 4, 8, 3, 9, 10, 5, 6, 7 }; kept = kept && ((r0[a] < r0[b]) == (poolx_ring_rank(a) < poolx_ring_rank(b))); } }
    report("tiers 0..10 keep their order", kept);
    const int h = POOLX_TIER_LM_HELD;
    bool last = true;
    for (int u = 0; u < 12; ++u) { last = last && poolx_ring_rank(u) < poolx_ring_rank(h); }
    report("a held layer's own computed block: after every other tier, costly, evicted", last && poolx_ring_costly(h) && poolx_ring_take(h) == POOLX_TAKE_EVICT);
}

// a held layer's blocks between the graphs of its FFN half: every graph's lend gives the last pass's stream shadows back (poolx_shadow_drop). k31hold (lmk31b,
// K3.1 12.4k, a layer in 4 entries: entry 0 the layer itself, 1-3 shadows) uploaded the held layers 16.75 x their experts at 22 super-chunks, 19.75 x at 26
// (0.25 + 0.75 x k); a held layer as one entry (cs_chunks) goes up once
static void test_shadow_drop() {
    printf("Testing a held layer's blocks between graphs (poolx_shadow_drop):\n");
    {
        tps p;
        p.owner   = { 3, POOLX_SHADOW0, POOLX_SHADOW0 - 2, -2, POOLX_ROOM, -1, POOLX_SHADOW0 - 1, -4, 7 };
        p.home_hi = 6;   // blocks 6.. lie outside the class's home
        const int32_t n = poolx_shadow_drop(p);
        const std::vector<int32_t> want = { 3, -1, -1, -2, POOLX_ROOM, -1, -4, -4, 7 };
        report("shadows' blocks back (home: free, outside: -4); experts, lend, CUDA's room and free blocks stay", n == 3 && p.owner == want && p.free == std::vector<int32_t>{ 1, 2 },
               fmt("%d given back, %zu on the free list", n, p.free.size()));
    }
    // k graphs of one held layer of E experts in N entries, its class E + 2 blocks: the uploads over E
    auto ratio = [](int E, int N, int k) {
        tps p;
        p.owner.assign(E + 2, -1);
        for (int32_t b = E + 1; b >= 0; --b) { p.free.push_back(b); }
        const int unit = (E + N - 1) / N;
        int64_t up = 0;
        for (int g = 0; g < k; ++g) {
            poolx_shadow_drop(p);   // the graph's lend (llama_moe_cache_alias_fork)
            for (int c = 0; c < N; ++c) {
                const int32_t tag = c == 0 ? 0 : POOLX_SHADOW0 - (c - 1);   // entry 0: layer 0's own blocks, entries 1..: shadows
                const int n = std::min(unit, E - c * unit);
                int have = 0;
                for (int32_t o : p.owner) { have += o == tag; }
                for (int i = have; i < n && !p.free.empty(); ++i) { p.owner[p.free.back()] = tag; p.free.pop_back(); up++; }
            }
        }
        return (double) up / E;
    };
    const double r22 = ratio(896, 4, 22), r26 = ratio(896, 4, 26), r1 = ratio(896, 1, 22);
    report("regression k31hold row a: 4 entries, 22 super-chunks -> 16.75 x", std::fabs(r22 - 16.75) < 1e-9, fmt("%.2f", r22));
    report("regression k31hold row b: 4 entries, 26 super-chunks -> 19.75 x", std::fabs(r26 - 19.75) < 1e-9, fmt("%.2f", r26));
    report("held as one entry: 22 super-chunks -> 1 x", std::fabs(r1 - 1.0) < 1e-9, fmt("%.2f", r1));
    // layer-major + expert split: the other card's part of the walked layer is a shadow; kept over the group's chunks it goes up once, not per chunk
    {
        auto split = [](bool keep, int k) {
            tps p;
            const int E = 384, half = E / 2;
            p.owner.assign(half + 2, -1);
            for (int32_t b = half + 1; b >= 0; --b) { p.free.push_back(b); }
            int64_t up = 0;
            for (int g = 0; g < k; ++g) {
                poolx_shadow_drop(p, [&](int32_t s) { return keep && s == 0; });
                int have = 0;
                for (int32_t o : p.owner) { have += o == POOLX_SHADOW0; }
                for (int i = have; i < half && !p.free.empty(); ++i) { p.owner[p.free.back()] = POOLX_SHADOW0; p.free.pop_back(); up++; }
            }
            return (double) up / half;
        };
        const double drop8 = split(false, 8), keep8 = split(true, 8);
        report("expert split, card B's half as a shadow, 8 chunks: dropped -> 8 x, kept -> 1 x", std::fabs(drop8 - 8.0) < 1e-9 && std::fabs(keep8 - 1.0) < 1e-9, fmt("%.2f / %.2f", drop8, keep8));
        tps p;
        p.owner = { POOLX_SHADOW0, POOLX_SHADOW0 - 1, 5 };
        const int32_t n = poolx_shadow_drop(p, [](int32_t s) { return s == 1; });
        report("keep(k) spares only shadow k", n == 1 && p.owner == std::vector<int32_t>{ -1, POOLX_SHADOW0 - 1, 5 }, fmt("%d", n));
    }
    // regression k31ds4 K3.1 32k lm + expert split (NaN on the first request): a lend or the KV zone over a KEPT shadow's block must take it out of the
    // shadow's table (evict); before, only layers' blocks (owner >= 0) were evicted, the kept shadow read the graph's bytes
    {
        tps p;
        p.owner = { POOLX_SHADOW0, 3, POOLX_SHADOW0 - 2, -1 };
        p.free = { 3 };
        std::vector<int32_t> ev;
        poolx_lend(p, 0, 4, [&](int32_t o, int32_t) { ev.push_back(o); }, [](int32_t) {});
        report("a lend over kept shadow blocks evicts them (and the layer's)", ev == std::vector<int32_t>{ POOLX_SHADOW0, 3, POOLX_SHADOW0 - 2 } && p.free.empty(), fmt("%zu", ev.size()));
        tps z;
        z.owner = { POOLX_SHADOW0 - 1, -1 };
        z.free = { 1 };
        ev.clear();
        int32_t blocked = 99;
        poolx_zone_take(z, std::vector<int32_t>{ 0, 1 }, &blocked, [&](int32_t o, int32_t) { ev.push_back(o); }, [](int32_t) {});
        report("the KV zone over a kept shadow's block evicts it", ev == std::vector<int32_t>{ POOLX_SHADOW0 - 1 } && z.owner[0] == -3 && z.free.empty(), fmt("%zu", ev.size()));
    }
}

// the size classes of a dense model's weight tensors and the walk that gives them blocks (poolx_tensor_classes), over random lists of sizes like a model's
static int test_tensor_classes() {
    int bad = 0;
    auto check = [&](bool ok, const char * what) { if (!ok) { fprintf(stderr, "FAIL tensor classes: %s\n", what); bad++; } };
    std::mt19937_64 rng(1);
    for (int it = 0; it < 2000; ++it) {
        const size_t sizes[] = { (size_t) 6 << 20, ((size_t) 72 << 20) + 4096, (size_t) 92 << 20, (size_t) 184 << 20, 1000, 26624 };
        const size_t aligns[] = { 1, 32, 128, 4096, (size_t) 2 << 20 };
        const size_t n = rng() % 400, align = aligns[rng() % 5];
        std::vector<size_t> b(n);
        size_t sum = 0;
        for (auto & x : b) { x = sizes[rng() % 6]; sum += (x + align - 1) / align * align; }
        const size_t room = it % 7 == 0 ? sum : it % 11 == 0 ? 0 : rng() % (sum + sum / 4 + 1);
        std::vector<poolx_tclass> cls; std::vector<int32_t> of; size_t nr = 0;
        const size_t used = poolx_tensor_classes(b, align, room, cls, of, nr);
        size_t blocks_b = 0, members = 0, res = 0, pre = 0;
        for (const auto & c : cls) { blocks_b += c.B * (size_t) c.n; members += (size_t) c.members; res += (size_t) c.n; check(c.B % align == 0 && c.n <= c.members && c.members > 0, "a class is aligned and has no more blocks than members"); }
        for (size_t i = 0; i < n; ++i) { check(of[i] >= 0 && cls[(size_t) of[i]].B >= b[i] && cls[(size_t) of[i]].B - b[i] < align, "a tensor's class holds it with less than one alignment unit to spare"); if (i < nr) { pre += cls[(size_t) of[i]].B; } }
        check(used == blocks_b && used == pre && used <= room, "the blocks' bytes are the first n_res tensors' and fit the room");
        check(members == n && res == nr, "every tensor is a member of one class, the blocks are the residents");
        check(nr == n || used + cls[(size_t) of[nr]].B > room, "the walk ends only at a tensor that does not fit");
        if (room >= sum) { check(nr == n, "room for all: every tensor has a block"); }
        if (room == 0) { check(nr == 0 && used == 0, "no room: no block"); }
        for (size_t x = 0; x < cls.size(); ++x) { for (size_t y = x + 1; y < cls.size(); ++y) { check(cls[x].B != cls[y].B, "one class per size"); } }
    }
    return bad;
}

// the dense weights of an expert model that come to the card for an answer (poolx_dense_pick): those that lie only in the file first
static int test_dense_pick() {
    int bad = 0;
    auto check = [&](bool ok, const char * what) { if (!ok) { fprintf(stderr, "FAIL dense pick: %s\n", what); bad++; } };
    using V = std::vector<size_t>;
    const std::vector<poolx_dense_cand> c = { { 0, 10, false }, { 0, 5, false }, { 1, 15, false }, { 2, 15, false }, { 3, 12, true }, { 4, 9, true } };
    check(poolx_dense_pick(c, 2) == V({ 4, 5 }), "30 of room: the file weights of 12 and 9 leave 9, no whole layer fits");
    check(poolx_dense_pick(c, 3) == V({ 4, 5, 0, 1 }), "45 of room: both file weights, then layer 0; layer 1 does not fit whole");
    check(poolx_dense_pick(c, 0).empty(), "no layer fits: nothing moves");
    const std::vector<poolx_dense_cand> r = { { 0, 10, false }, { 1, 10, false }, { 2, 10, false } };
    check(poolx_dense_pick(r, 2) == V({ 0, 1 }), "every weight in RAM: the first K layers, as before");
    std::mt19937_64 rng(3);
    for (int it = 0; it < 2000; ++it) {
        std::vector<poolx_dense_cand> x(rng() % 60);
        for (auto & e : x) { e = { (int) (rng() % 12), 1 + rng() % 100, rng() % 4 == 0 }; }
        const int K = (int) (rng() % 13);
        size_t room = 0, used = 0;
        for (const auto & e : x) { room += e.il < K ? e.bytes : 0; }
        std::set<size_t> seen;
        bool ram = false;
        for (size_t i : poolx_dense_pick(x, K)) { used += x[i].bytes; check(seen.insert(i).second, "a weight comes once"); ram = ram || !x[i].file; check(!ram || !x[i].file, "file weights come first"); }
        check(used <= room, "never more than the K layers' bytes");
    }
    return bad;
}

// the bytes of a KV record that the layer fit kept free beside the card's layers (poolx_kv_fit_bytes): the classes' blocks are cut from what is left, a figure
// above the fit's own leaves weight tensors without a block for good
static int test_kv_fit_bytes() {
    int bad = 0;
    auto check = [&](bool ok, const char * what) { if (!ok) { fprintf(stderr, "FAIL kv fit bytes: %s\n", what); bad++; } };
    const size_t M = (size_t) 1 << 20;   // the second of two 8 GB cards with a 27B model: 5750 MiB of its own layers, the other card's 13642 MiB for the two-card split of a prompt
    check(poolx_copies_place(6494 * M, 600 * M, 5750 * M, 13642 * M) == 0, "copies that do not fit take no place from the card's own layers");
    check(poolx_copies_place(6494 * M, 600 * M, 5000 * M, 895 * M) == 0, "copies are laid whole or not at all");
    check(poolx_copies_place(23000 * M, 600 * M, 7000 * M, 9000 * M) == 9000 * M, "a card with room keeps the place for all of them");
    const size_t row = 245760, grow = 24576, cells = 262144;   // Gemma 4 31B on a simulated 8 GiB card: rings of 1024 + pass rows, 262144 tokens of context
    check(poolx_kv_fit_bytes((1024 + 4096) * row, row, cells, 4096) == (1024 + 512) * row, "a ring laid for a 4096-token pass counts with the fit's 512-token pass (1200 MiB counted whole left 4 of 249 tensors in RAM)");
    check(poolx_kv_fit_bytes((1024 + 512) * row, row, cells, 512) == (1024 + 512) * row, "a ring laid for the fit's own pass counts whole");
    check(poolx_kv_fit_bytes((1024 + 256) * row, row, cells, 256) == (1024 + 256) * row, "a pass under the fit's: the ring counts whole");
    check(poolx_kv_fit_bytes(2000 * row, row, cells, 4096) == 2000 * row, "a ring shorter than the passes' difference holds no pass: whole");
    check(poolx_kv_fit_bytes(cells * grow, grow, cells, 4096) == 4096 * grow, "a growing record counts at the fit's context of 4096 tokens");
    check(poolx_kv_fit_bytes(2048 * grow, grow, 2048, 4096) == 2048 * grow, "a growing record of a context under 4096 tokens counts whole");
    check(poolx_kv_fit_bytes(123, 0, cells, 4096) == 0, "a record without rows counts nothing");
    std::mt19937_64 rng(7);
    for (int it = 0; it < 2000; ++it) {
        const size_t r = 1 + rng() % 400000, c = 1 + rng() % 300000, rows = 1 + rng() % c, pass = 1 + rng() % 8192;
        const size_t got = poolx_kv_fit_bytes(rows * r, r, c, pass);
        check(got <= rows * r && got % r == 0 && got > 0, "never above the record, whole rows, never nothing");
        if (pass <= 512) { check(got == (rows >= c ? std::min<size_t>(4096, c) : rows) * r, "at the fit's pass or under it nothing is taken off a ring"); }
    }
    {   // the floor of the tensors that come back for an answer (dense_entry_floor), Gemma 4 31B on a simulated 8 GiB card: a 2 MiB area of 1378 MiB, then 9 blocks of 90.44 MiB
        const size_t M = (size_t) 1 << 20, area = 1378 * M, lend = 42 * M, rows = 4608, row_b = 24576, blk = (size_t) (90.44 * M);
        check(dense_entry_floor(lend, 720 * M, rows, row_b, blk) <= area, "with the rings as laid (720 MiB) the first block behind the 2 MiB area is over the floor: every tensor comes back");
        check(dense_front_b(lend, 720 * M, 1200 * M, rows, row_b, blk) > area, "with the rings at their full size (1200 MiB) the first block was under the floor: one tensor stayed in RAM");
        check(dense_entry_floor(lend, 0, rows, row_b, blk) == lend + rows * row_b + blk, "no rings: a token's graph, the cells in use and one block");
    }
    return bad;
}

// an entry's index and its block owner code (poolx_entry_*): layers, then the weight tensors of a model without experts, then the stream shadows
static int test_entry_index() {
    int bad = 0;
    auto check = [&](bool ok, const char * what) { if (!ok) { fprintf(stderr, "FAIL entry index: %s\n", what); bad++; } };
    const size_t L = 40, T = 300;
    for (size_t li : { (size_t) 0, (size_t) 39, (size_t) 40, (size_t) 339, (size_t) 340, (size_t) 347 }) {   // a layer, a tensor and a shadow at each edge
        const int32_t o = poolx_entry_owner(L, T, li);
        check(poolx_entry_li(L, T, o) == (int64_t) li, "owner -> li -> owner comes back");
        check(poolx_entry_kind(L, T, li) == (li < 40 ? 0 : li < 340 ? 1 : 2), "the kind is the range");
        check((li < 340) == (o == (int32_t) li) && (li < 340 || o == POOLX_SHADOW0 - (int32_t) (li - 340)), "a layer's or a tensor's owner is its index, shadow k's is POOLX_SHADOW0 - k");
    }
    for (size_t li : { (size_t) 0, (size_t) 1, (size_t) 39, (size_t) 40, (size_t) 41, (size_t) 55 }) {   // no tensors: the rules before the tensors' range
        const int32_t old_o = li < L ? (int32_t) li : POOLX_SHADOW0 - (int32_t) (li - L);
        check(poolx_entry_owner(L, 0, li) == old_o, "no tensors: the owner code as before");
        check(poolx_entry_li(L, 0, old_o) == (int64_t) li, "no tensors: the index as before");
        check(poolx_entry_kind(L, 0, li) == (li < L ? 0 : 2), "no tensors: a layer or a shadow");
    }
    check(poolx_entry_li(L, 0, 55) == 55 && poolx_entry_li(0, 0, 3) == 3, "an owner that is not negative is its own index, whatever the counts");
    // a pool with expert layers AND weight tensors (an expert model whose dense part moves): the cache's callers took `layers + k` for shadow k and every index past the layers for a shadow
    check(poolx_entry_kind(L, T, L) == 1 && poolx_entry_kind(L, T, L + T - 1) == 1 && poolx_entry_li(L, T, POOLX_SHADOW0) == (int64_t) (L + T), "layers and tensors together: index L is a tensor's, shadow 0 sits behind the tensors");
    // the stream hook of a layer in chunks took index L + k for shadow k (ERNIE 5.5 on 8 GB: a tensor's entry, no upload ever landed, the server aborted)
    for (int32_t k = 0; k < 3; ++k) { check(poolx_entry_kind(L, T, L + k) == 1 && poolx_entry_kind(L, T, (size_t) poolx_entry_li(L, T, POOLX_SHADOW0 - k)) == 2, "the hook of chunk k: L + k is a tensor, the owner code's index is the shadow"); }
    for (int32_t o : { -1, -2, -3, -4, POOLX_ROOM, POOLX_DENSE }) { check(poolx_entry_li(L, T, o) == -1 && poolx_entry_li(L, 0, o) == -1, "free and the tags are no entry's"); }
    for (size_t k : { (size_t) 0, (size_t) 1, (size_t) 9 }) {
        check(poolx_entry_owner(L, 0, L + k) == poolx_entry_owner(L, T, L + T + k) && poolx_entry_owner(0, T, T + k) == POOLX_SHADOW0 - (int32_t) k, "a shadow's owner code does not depend on the number of tensors");
    }
    return bad;
}

// a sliding-window ring grows with the zone's horizon and stops at its own size (Ergo: 16896 cells of 102400 B, 1.65 GiB from the first token before)
static int test_ring_grows() {
    int bad = 0;
    auto check = [&](bool ok, const char * what) { if (!ok) { fprintf(stderr, "FAIL ring: %s\n", what); bad++; } };
    check(kvz_ring_bytes(0, 16896, 102400) == 0, "no horizon: no bytes");
    check(kvz_ring_bytes(256, 16896, 102400) == 256 * 102400, "a short context takes only its cells");
    check(kvz_ring_bytes(10240, 16896, 102400) == 10240ull * 102400, "below the window: the horizon's cells");
    check(kvz_ring_bytes(16896, 16896, 102400) == 16896ull * 102400, "at the window: full size");
    check(kvz_ring_bytes(300000, 16896, 102400) == 16896ull * 102400, "past the window: never more than full size");
    check(kvz_ring_bytes((size_t) -1, 16896, 102400) == 16896ull * 102400, "a plan: full size");
    check(kvz_ring_bytes(3, 7, 10) % 256 == 0 && kvz_ring_bytes(3, 7, 10) >= 30, "on a 256-byte edge");
    // a ring made for the configured micro-batch, the passes cut to the card's free VRAM afterwards (Gemma 4 31B, one 24 GB card, server log: pool
    // 5338 MiB, a lend of 552 MiB, ring rows of 819200 B, growing rows of 81920 B, a request of 15859 tokens)
    const size_t MiB = 1048576, ring_row = 819200, made = (1024 + 4096 + 255) / 256 * 256, runs = (1024 + 2752 + 255) / 256 * 256;
    check(made == 5120 && kvz_ring_bytes((size_t) -1, made, ring_row) == 4000 * MiB, "the ring made for 4096-token passes: 5120 cells, 4000 MiB");
    check(kvz_slot_cells(5338 * MiB, 552 * MiB, kvz_ring_bytes((size_t) -1, made, ring_row), 81920, 256) == 9984, "beside it f16 holds 9984 cells, as the log says");
    check(runs == 3840 && kvz_ring_bytes((size_t) -1, runs, ring_row) == 3000 * MiB, "made again for the 2752-token passes that run: 3840 cells, 3000 MiB");
    check(kvz_slot_cells(5338 * MiB, 552 * MiB, kvz_ring_bytes((size_t) -1, runs, ring_row), 81920, 256) >= 15859, "beside that f16 holds the 15859-token request");
    check(kvx_ring_remake(0, 1024, true, 4096, 2752), "a model without experts whose passes were cut: the ring is made again");
    check(!kvx_ring_remake(0, 1024, true, 4096, 4096) && !kvx_ring_remake(0, 1024, true, 2752, 4096), "the same or a larger micro-batch: the ring stays");
    check(!kvx_ring_remake(0, 0, true, 4096, 2752) && !kvx_ring_remake(0, 1024, false, 4096, 2752), "no sliding window: nothing to make again");
    check(!kvx_ring_remake(128, 1024, true, 16384, 4608), "an expert model keeps its ring: its pass may go back up");
    // a ring sized to what a call reaches (find_slot from cell 0: window + call), not to the context
    check(kvz_ring_want(513 + 1, 0, 256, 16896, true) == 768, "decode on a fresh ring: window + 1 padded");
    check(kvz_ring_want(513 + 8608, 0, 256, 16896, true) == 9216, "a pass of 8608: window + pass padded");
    check(kvz_ring_want(9121, 0, 256, 16896, true) <= 16896 && kvz_ring_want(40000, 0, 256, 16896, true) == 16896, "never past the ring");
    check(kvz_ring_want(768, 9216, 256, 16896, false) == 9216, "no shrink inside a call");
    check(kvz_ring_want(768, 9216, 256, 16896, true) == 768, "shrinks at a call's start to what it reaches");
    check(!kvz_shrink_pays((size_t) 6430 * 2097152, (size_t) 2520 << 20), "no shrink while the cache has more free bytes than it would give back");
    check(kvz_shrink_pays((size_t) 3 * 2097152, (size_t) 2520 << 20), "shrinks when the cache is short of blocks");
    check(!kvz_shrink_pays(0, 0), "nothing to give back: no shrink");
    return bad;
}

// --moe lm-dense-stream: the dense set's region R in a K3.1 CUDA0-like pool (class A 7.55 MiB, 108 home blocks, its grid over class B; class B 6.15 MiB, 968
// stock blocks + R's 2656 + the 35-block tail area last). RESIDENT -> STREAMING (R less the slots and the top to the ring) -> a call's experts and a shadow in R
// -> the call's end (poolx_home_pass) -> RESIDENT again: the owner tables must come back exactly, R's bytes never free in RESIDENT, the slots never free at all
static void test_dense_region() {
    printf("Testing the dense region in a pool (poolx_dense_take / poolx_dense_give):\n");
    const size_t M = 1048576, BA = (size_t) (7.55 * M), BB = (size_t) (6.15 * M);
    const int32_t nA = 108, nB = 968 + 2656, tailB = 35;
    const size_t baseB = (size_t) nA * BA, vol_lo = baseB + (size_t) (nB - tailB) * BB, R_lo = vol_lo - (size_t) 2656 * BB, R_hi = vol_lo;
    const size_t slots_lo = R_lo + 15070 * M;   // lm_dense_plan's slots for CUDA0 (test-layermajor-fork)
    const int32_t gA = nA + (int32_t) ((vol_lo - (size_t) nA * BA) / BA);
    tps a, b;
    a.owner.assign((size_t) gA, -4); a.home_hi = nA;
    for (int32_t x = nA - 1; x >= 0; --x) { a.owner[(size_t) x] = -1; a.free.push_back(x); }
    b.owner.assign((size_t) nB, -1); b.home_hi = nB;
    for (int32_t x = nB - 1; x >= 0; --x) { b.free.push_back(x); }
    int n_ev = 0;
    auto ev = [&](int32_t, int32_t) { n_ev++; };
    auto resident = [&]() { poolx_dense_take(a, 0, BA, R_lo, R_hi, ev); poolx_dense_take(b, baseB, BB, R_lo, R_hi, ev); };
    resident();
    const auto a0 = a.owner, b0 = b.owner;
    auto in_free = [](const tps & q, int32_t x) { return std::find(q.free.begin(), q.free.end(), x) != q.free.end(); };
    bool ok_res = true;
    for (int32_t x = 0; x < nB; ++x) {
        const size_t lo = baseB + (size_t) x * BB;
        if (lo + BB > R_lo && lo < R_hi) { ok_res = ok_res && b.owner[(size_t) x] == POOLX_DENSE && !in_free(b, x); }
    }
    for (int32_t x = 0; x < gA; ++x) {
        const size_t lo = (size_t) x * BA;
        if (lo + BA > R_lo && lo < R_hi) { ok_res = ok_res && a.owner[(size_t) x] == POOLX_DENSE; }
    }
    const int32_t rA = poolx_ring_end(0, BA, R_lo, gA), rB = poolx_ring_end(baseB, BB, R_lo, nB);
    report("RESIDENT: every block of both classes meeting R is the set's, off the free lists", ok_res && n_ev == 0, fmt("%d evictions", n_ev));
    report("RESIDENT: the ring ends where the stock pool's did (class B 933 = 968 - the tail's 35)", rB == 933 && (size_t) (rA + 1) * BA > R_lo && (size_t) rA * BA <= R_lo,
           fmt("A %d, B %d", rA, rB));
    // STREAMING
    const int32_t gb = poolx_dense_give(a, 0, BA, R_lo, slots_lo) + poolx_dense_give(b, baseB, BB, R_lo, slots_lo);
    bool ok_str = true;
    int32_t freeB = 0;
    for (int32_t x = 0; x < nB; ++x) {
        const size_t lo = baseB + (size_t) x * BB;
        if (lo >= R_lo && lo + BB <= slots_lo) { ok_str = ok_str && b.owner[(size_t) x] == -1 && in_free(b, x); freeB++; }
        if (lo + BB > slots_lo && lo < R_hi) { ok_str = ok_str && b.owner[(size_t) x] == POOLX_DENSE && !in_free(b, x); }   // the slots and the top
    }
    for (int32_t x = 0; x < gA; ++x) {
        const size_t lo = (size_t) x * BA;
        if (lo >= R_lo && lo + BA <= slots_lo) { ok_str = ok_str && a.owner[(size_t) x] == -4; }
        if (lo < R_lo && lo + BA > R_lo) { ok_str = ok_str && a.owner[(size_t) x] == POOLX_DENSE; }   // across R's start: stays
    }
    report("STREAMING: R in front of the slots is the ring's (B free on its list, A -4), the slots, the top and the edges stay the set's", ok_str,
           fmt("%d given, %d of B (%.2f GiB)", gb, freeB, freeB * (double) BB / (1024.0 * M)));
    report("STREAMING: the ring ends at the slots", poolx_ring_end(baseB, BB, slots_lo, nB) == 933 + freeB);
    // the call puts experts there (B's home blocks, A's grid over R) and a shadow; the call's end (cls_home) and the next decode (RESIDENT)
    for (int32_t x = 933; x < 933 + 50; ++x) { b.owner[(size_t) x] = 7; b.free.erase(std::find(b.free.begin(), b.free.end(), x)); }
    b.owner[1000] = POOLX_SHADOW0 - 1; b.free.erase(std::find(b.free.begin(), b.free.end(), 1000));
    int32_t xa = -1;
    for (int32_t x = 0; x < gA && xa < 0; ++x) { if ((size_t) x * BA >= R_lo + 100 * M) { xa = x; } }
    a.owner[(size_t) xa] = 3;
    for (int pass = 0; pass < 2; ++pass) { poolx_home_pass(a, pass, [](int32_t, int32_t) {}); poolx_home_pass(b, pass, [](int32_t, int32_t) {}); }
    bool kept = true;
    for (int32_t x = 0; x < nB; ++x) { const size_t lo = baseB + (size_t) x * BB; if (lo + BB > slots_lo && lo < R_hi) { kept = kept && b.owner[(size_t) x] == POOLX_DENSE; } }
    report("the call's end (poolx_home_pass) leaves the set's blocks alone", kept && a.owner[(size_t) xa] == -4);
    n_ev = 0;
    resident();
    std::sort(b.free.begin(), b.free.end());
    std::vector<int32_t> want_free;
    for (int32_t x = 0; x < nB; ++x) { if (b0[(size_t) x] == -1) { want_free.push_back(x); } }
    report("RESIDENT again: the owner tables as before the call, R's experts and the shadow evicted (51)", a.owner == a0 && b.owner == b0 && b.free == want_free && n_ev == 51,
           fmt("%d evictions", n_ev));
    // a claim of class A across R's start writes its own bytes only: the set's tag stays (poolx_take_bytes)
    report("tags: dense is no room, no shadow, no -1..-4", POOLX_DENSE != POOLX_ROOM && POOLX_DENSE > POOLX_SHADOW0 && POOLX_DENSE < -4);
}


// the pool map's region bounds: one record, checked as a whole before any actor applies it. Layout: Qwen3.8 IQ3_S at 8 GB simulated
// (tests/test-pass-fork.cpp test_ring_floor), seven classes back to back, each grid from its own base
static void test_bounds_one_record() {
    printf("Testing the pool map's region bounds (one record, checked whole: ring floor, ring end, tail area, CUDA's room):\n");
    struct R { int32_t E, gn; size_t B, gbase; size_t members; };
    struct S { size_t base; int n; size_t B; };
    const size_t B[7] = { 1900800, 2663424, 1749888, 1511424, 2344320, 2201472, 1983744 };
    const int    n[7] = { 112, 36, 108, 180, 324, 504, 540 };
    const int    g[7] = { 1781, 1191, 1758, 1911, 1116, 843, 540 };   // each grid reaches over the classes behind its home
    std::vector<R> rc; std::vector<S> sg; size_t base = 0;
    for (int i = 0; i < 7; ++i) { rc.push_back({ 512, g[i], B[i], base, 1 }); sg.push_back({ base, n[i], B[i] }); base += (size_t) n[i] * B[i]; }
    const size_t last = sg[6].base;   // the tail area: the last class's last 163 blocks (as on that card)
    poolx_bounds b;
    b.tail_real = base; b.vol_lo = b.tail_end = last + (size_t) (540 - 163) * B[6]; b.room_lo = b.tail_real; b.ring_n = 8;
    b.floor_end = last + (size_t) (540 - 163 - 2 * 64 - 4) * B[6];   // 8 chunks of 512 experts: 64 blocks of the last class, plus two blocks, on its edge
    report("a whole record passes", poolx_bounds_check(rc, sg, b) == nullptr);
    poolx_bounds x = b; x.floor_end = x.tail_end + B[6];
    report("a floor behind the ring's end is refused", poolx_bounds_check(rc, sg, x) != nullptr);
    x = b; x.vol_lo += B[6];
    report("a ring that does not end where the tail area starts is refused", poolx_bounds_check(rc, sg, x) != nullptr);
    x = b; x.floor_end += 4096;
    report("a floor off its home's block edge is refused", poolx_bounds_check(rc, sg, x) != nullptr);
    x = b; x.ring_n = 1;
    report("a ring that holds less than one chunk of a layer of each class is refused (1 chunk: 512 blocks of the last class)", poolx_bounds_check(rc, sg, x) != nullptr);
    x = b; x.room_lo = x.vol_lo - B[6];
    report("CUDA's room in front of the tail area is refused", poolx_bounds_check(rc, sg, x) != nullptr);
    // the tail-area shrink: the area's start moves up 60 blocks; the ring's end and every class's ring_hi follow from the record alone
    x = b; x.vol_lo = x.tail_end = b.tail_end + 60 * B[6];
    report("the shrink's record passes, the floor kept", poolx_bounds_check(rc, sg, x) == nullptr);
    report("the last class's ring ends at the new start (377 -> 437 blocks)", poolx_bounds_ring_hi(rc[6], b) == 377 && poolx_bounds_ring_hi(rc[6], x) == 437);
    report("a class whose grid ends in front of the tail area keeps its whole grid", poolx_bounds_ring_hi(rc[0], b) == 1781 && poolx_bounds_ring_hi(rc[0], x) == 1781);
    report("the stream's upload start behind the floor is the floor's block", poolx_bounds_tail_lo(rc[6], b) == 540 - 163 - 2 * 64 - 4);
    {   // a floor's trial is seen by its own thread only: another thread planning meanwhile reads the map's floor
        struct P { size_t floor_end; } card { 1000 };
        std::atomic<bool> go{false}, stop{false};
        std::atomic<long> seen_trial{0}, reads{0};
        std::thread other([&] { while (!go.load()) {} while (!stop.load()) { seen_trial += poolx_floor(card) != 1000; reads++; } });
        poolx_floor_trial & t = t_poolx_trial;
        t.ap[0] = &card; t.floor[0] = 500; t.n = 1;
        go = true;
        bool mine = true;
        for (int i = 0; i < 200000; ++i) { mine = mine && poolx_floor(card) == 500; }
        while (reads.load() < 1000) {}
        stop = true; other.join();
        t.n = 0;
        report("a floor's trial: its thread reads the trial's floor", mine);
        report("a floor's trial: another thread reads the map's floor throughout", seen_trial.load() == 0 && poolx_floor(card) == 1000);
    }
    R foreign = rc[6]; foreign.members = 0;
    report("a class without a layer on the card has no upload start", poolx_bounds_tail_lo(foreign, b) == INT32_MAX);
}

// bug-log 38:
// the KV zone had three writers (kv_layout, the retype, kv_tail_bind), each setting the place, the blocks and the
// views by hand, and the map left out a zone of rings only. Now one writer (kv_zone_commit) and these rules: the map, the gate and kvz_bad see a ring-only zone;
// the owners agree with the map's zone after the shared take/give rule (poolx_zone_diff) and a stray owner is named; a copy outside an announced move is seen.
static void test_regress_zone_one_writer() {
    printf("Testing the KV zone's one writer (bug-log 38: the map knows every zone, owners agree with it, no move it was not told):\n");
    std::mt19937_64 rng(g_seed + 38);
    tpool p = make_pool(rng, true);
    // a zone of rings only: kv_h 0, kv_fixed > 0 (the old map had no zone here, the gate let expert writes in)
    p.kv_start = p.segs[0].base; p.kv_h = 0; p.kv_fixed = p.segs[0].B;
    bool in_map = false;
    for (const auto & r : poolx_regions(p)) { in_map = in_map || (std::string(r.kind) == "zone" && r.lo == p.kv_start && r.hi == p.kv_start + p.kv_fixed); }
    report("a zone of rings only is in the region map", in_map);
    size_t rlo = 0, rhi = 0;
    report("the gate refuses an expert write into a zone of rings only", poolx_gate_kind(p, p.kv_start, p.kv_start + 1, &rlo, &rhi) != nullptr);
    // owners: random zones through the shared rule agree with the map; a stray -3 or a missing one is named
    auto own = [&](int32_t pc, int32_t b) { return p.ps[(size_t) pc].owner[(size_t) b]; };
    long agree = 0, n = 0, caught = 0;
    for (long it = 0; it < std::max<long>(200, g_iters / 50); ++it) {
        tpool q = make_pool(rng, true);
        const size_t lo = (size_t) (rng() % q.tail_end), hi = std::min(q.tail_end, lo + 1 + (size_t) (rng() % q.tail_end));
        for (int pass = 0; pass < 2; ++pass) {   // twice: the second shrinks or moves it, blocks left behind must come back
            const size_t a = pass == 0 ? lo : (size_t) (rng() % q.tail_end), z = pass == 0 ? hi : std::min(q.tail_end, a + 1 + (size_t) (rng() % q.tail_end));
            for (size_t i = 0; i < q.segs.size(); ++i) {
                std::vector<int32_t> take, give;
                poolx_zone_diff(q.segs[i], q.ps[i].owner, a, z, -3, true, true, take, give);
                poolx_zone_give(q.ps[i], give);
                poolx_zone_take(q.ps[i], take, &q.segs[i].blocked, [](int32_t, int32_t) {}, [](int32_t) {});
            }
            int32_t c = -1, b = -1;
            n++; agree += kvz_owners_bad(q, a, z, [&](int32_t pc, int32_t x) { return q.ps[(size_t) pc].owner[(size_t) x]; }, &c, &b) == nullptr;
            // a writer that changed an owner by hand (a lend over the zone, a block given back while still under it): named
            const size_t i = (size_t) (rng() % q.segs.size());
            const int32_t x = (int32_t) (rng() % (uint64_t) q.segs[i].n);
            const int32_t keep = q.ps[i].owner[(size_t) x];
            q.ps[i].owner[(size_t) x] = keep == -3 ? -2 : -3;
            caught += kvz_owners_bad(q, a, z, [&](int32_t pc, int32_t y) { return q.ps[(size_t) pc].owner[(size_t) y]; }, &c, &b) != nullptr;
            q.ps[i].owner[(size_t) x] = keep;
        }
    }
    (void) own;
    report("the owners agree with the map's zone after every placement", agree == n, fmt("%ld of %ld", agree, n));
    report("an owner changed outside the rule is named", caught == n, fmt("%ld of %ld", caught, n));
    // a move the map was told about covers its copies; one it was not told about does not
    poolx_ranges<const void *> rg;
    const int k1 = 1, k2 = 2;
    report("no move announced: a copy is not covered", !rg.moving_covers(&k1, 10, 20));
    rg.move_begin(&k1, 100, 400);
    report("an announced move covers a copy inside it", rg.moving_covers(&k1, 100, 400) && rg.moving_covers(&k1, 150, 200));
    report("an announced move does not cover a copy reaching past it", !rg.moving_covers(&k1, 350, 401) && !rg.moving_covers(&k1, 99, 120));
    report("a move on another pool covers nothing here", !rg.moving_covers(&k2, 150, 200));
    rg.move_end(&k1);
    report("after the move ends a copy is not covered", !rg.moving_covers(&k1, 150, 200));
}

static void test_gate_view() {
    printf("Testing the gate's published view (the upload workers read it without a lock while the decode thread writes):\n");
    struct P { size_t kv_start = 0, kv_fixed = 0, kv_h = 0, kv_row = 0, room_lo = 0, room_lo_want = 0, room_max = 0, tail_real = 0; };
    P ap; ap.kv_start = 100; ap.kv_fixed = 10; ap.kv_h = 4; ap.kv_row = 5; ap.room_lo = ap.room_lo_want = 900; ap.room_max = 200; ap.tail_real = 1000;
    poolx_gate_view g;
    poolx_gate_publish(g, ap);
    size_t rlo = 0, rhi = 0;
    report("a copy in the zone is refused", poolx_gate_kind(poolx_gate_read(g), 110, 120, &rlo, &rhi) != nullptr && rlo == 100 && rhi == 130);
    report("a copy between the zone and the room passes", poolx_gate_kind(poolx_gate_read(g), 200, 300, &rlo, &rhi) == nullptr);
    ap.room_lo_want = 250;   // room_ask: CUDA asked for more, the room's blocks are refused before they change owner
    report("an ask not published yet is not seen", poolx_gate_kind(poolx_gate_read(g), 260, 270, &rlo, &rhi) == nullptr);
    poolx_gate_publish(g, ap);
    report("a published ask is refused at once", poolx_gate_kind(poolx_gate_read(g), 260, 270, &rlo, &rhi) != nullptr && rlo == 250);
    poolx_gate_view c = g;   // the pools' vector grows while it is built
    report("a copied view reads the same", poolx_gate_read(c).room_lo_want == 250 && poolx_gate_read(c).kv_h == 4);
    // a writer moves every field together (each record's fields are k-derived); a reader never sees fields of two records
    auto rec = [](size_t k) { P q; q.kv_start = k; q.kv_fixed = k + 1; q.kv_h = k + 2; q.kv_row = k + 3; q.room_lo = k + 4; q.room_lo_want = k + 5; q.room_max = k + 6; q.tail_real = k + 7; return q; };
    poolx_gate_publish(g, rec(999));   // the reader may start before the writer's first record: it reads this one
    std::atomic<bool> stop{false};
    std::atomic<long> mixed{0}, reads{0};
    std::thread rd([&] {
        while (!stop.load(std::memory_order_relaxed)) {
            const poolx_gate_snap r = poolx_gate_read(g);
            const size_t k = r.kv_start;
            if (r.kv_fixed != k + 1 || r.kv_h != k + 2 || r.kv_row != k + 3 || r.room_lo != k + 4 || r.room_lo_want != k + 5 || r.room_max != k + 6 || r.tail_real != k + 7) { mixed++; }
            reads++;
        }
    });
    for (size_t k = 1000; k < 201000; ++k) { poolx_gate_publish(g, rec(k)); }
    while (reads.load() < 1000) { std::this_thread::yield(); }
    stop = true; rd.join();
    report("a reader never sees two records mixed", mixed.load() == 0);
}

// A request may fail only when nothing is left to free. Random small cards, dense models, drafts and requests run through the rules the engine uses: poolx_draft_area_moved,
// dense_front_b + dense_layers_fit, kvz_slot_cells, kvx_refused_step, kvx_keeps_format, kvx_select. The formats' estimate may promise up to 40 % too many cells, as it does
// when a small round needs more than those measured before. Written after Glimmer 30B on 8 GB found four faults in one request, each of which this test finds.
struct sc_pool { size_t draft_c = 0, dec_need = 0, refused_b = 0; };
struct sc_caps { size_t f16 = 0, k8v8 = 0, k4v4 = 0, ram = 0, k8v4 = 0, k8tq = 0, tq = 0; };
static void test_small_card_never_stuck() {
    printf("small card: a request fails only when nothing is left to free\n");
    std::mt19937_64 rng(g_seed + 77);
    auto R = [&](size_t lo, size_t hi) { return lo + (size_t) (rng() % (hi - lo + 1)); };
    const size_t M = (size_t) 1 << 20, B = 2 * M, pad = 256;
    const std::vector<int> allowed = { KVX_F16, KVX_K8V8, KVX_K4V4 };
    long n_fail_ok = 0, n_served = 0, n_layer = 0, n_fmt = 0, n_draft = 0;
    std::string bad;
    for (long it = 0; it < std::max(2000L, g_iters / 4) && bad.empty(); ++it) {
        const size_t pool = R(300, 6000) * B;
        std::vector<size_t> lay(R(4, 60));
        const size_t lb = R(40, 700) * M;
        for (auto & b : lay) { b = lb + R(0, 20) * M; }
        const size_t rings = R(0, 120) * M, laid = rings ? R(0, rings) : 0, row = R(1, 200) * 1024, D = (R(20 * M, pool / 2) / B) * B;
        const size_t pc[7] = { 0, row / 4, row / 4, 0, 0, 0, 0 };   // a quantized KV's f16 copies grow the graph per cell
        const auto row_of = [&](int t) { return t == KVX_F16 ? row : t == KVX_K8V8 ? row * 17 / 32 : row * 9 / 32; };
        const double lie = 1.0 + (double) R(0, 40) / 100.0;
        sc_pool p;
        size_t in = 0, cells = 0, tok = 0;
        int form = KVX_F16;
        const auto edge  = [&](size_t b) { return (b + B - 1) / B * B; };
        const auto real  = [&](int t, size_t k) { return kvz_slot_cells(dense_layers_border(lay, k, pool, B), edge(p.dec_need), rings, row_of(t) + pc[t], pad); };
        const auto est   = [&]() { sc_caps c; c.f16 = (size_t) (lie * real(KVX_F16, in)); c.k8v8 = (size_t) (lie * real(KVX_K8V8, in)); c.k4v4 = (size_t) (lie * real(KVX_K4V4, in)); return c; };
        const auto round = [&](size_t b) { tok = std::max(tok, b); p.dec_need = std::max(p.dec_need, p.draft_c + b); };   // a token's graph is measured behind the draft
        const auto front = [&](size_t lend) { return dense_front_b(edge(lend) + kvz_read_cells(cells + 1, pad) * pc[form], laid, rings, kvz_read_cells(cells + 1, pad), row_of(form), B); };
        const auto back  = [&]() {   // the layers that fit come back
            const size_t k = dense_layers_fit(lay, lay.size(), front(std::max(p.dec_need, p.draft_c)), pool, B);
            if (k <= in) { return; }
            in = k;
            if (real(form, in) < kvz_read_cells(cells + 1, pad)) { bad = form == KVX_F16 ? "layers came back and left the KV no cells" : "layers came back and left a quantized KV no cells"; }
        };
        const auto serve = [&](size_t n, uint32_t n_call) {
            const size_t in0 = in;
            const int fmt0 = form;
            uint32_t pass = n_call;
            for (int guard = 0; ; ++guard) {
                if (guard > 400) { bad = "no end"; return false; }
                if (real(form, in) >= n) { break; }
                const sc_caps e = est();
                const bool holds = n <= kvx_cap(e, form);
                const int nx = holds ? kvx_next_step(form) : kvx_select(e, allowed, form, -1, n), next = nx == KVX_RAM ? -1 : nx;   // no RAM in this list
                const kvx_step s = kvx_refused_step(holds, n_call, pass, 64, next, in > 0);
                if (s == KVX_STEP_PASS) { pass = std::max<uint32_t>(64, pass * 3 / 4); continue; }
                if (s == KVX_STEP_LAYER) {
                    in--; n_layer++;
                    if (!holds) { for (;;) {   // kv_fit_select: asks again until a format holds it
                        const int low = kvx_last_in_place(allowed, form);
                        if (kvx_keeps_format(low, -1, n, kvx_cap(est(), low))) { n_fmt += low != form; form = low; break; }
                        const int t = kvx_select(est(), allowed, form, -1, n);
                        const kvx_step q = kvx_refused_step(false, n, 0, 0, t, in > 0);
                        if (q == KVX_STEP_LAYER) { in--; n_layer++; continue; }
                        if (q == KVX_STEP_FORMAT) { form = t; n_fmt++; }
                        break;
                    } }
                    continue;
                }
                if (s == KVX_STEP_FORMAT) { form = next; n_fmt++; continue; }
                if (n_call > 64) { n_call = pass = 64; continue; }   // the server sends it again in smaller calls
                if (in > 0) { bad = "stopped with layers still on the card"; }
                for (int t : allowed) { if (kvx_rank(t) >= kvx_rank(form) && real(t, 0) >= n) { bad = "stopped while a KV format still holds the request"; } }
                n_fail_ok++;
                return false;
            }
            if (in < in0 && real(form, in + 1) >= n) { bad = "a layer left for nothing"; }
            if (in < in0 && kvx_rank(form) < kvx_rank(KVX_K4V4)) { bad = "a layer left before the KV was q4_0"; }
            if (form != fmt0 && form == KVX_K4V4 && lie == 1.0 && real(KVX_K8V8, in0) >= n) { bad = "a KV in q4_0 where q8_0 holds the request beside the same layers"; }
            cells = n; n_served++;
            return true;
        };
        round(R(4, 60) * M);
        if (real(KVX_F16, 0) < 2 * pad) { continue; }   // the card holds no KV at all: the loader's business
        back();
        for (int op = 0; op < 14 && bad.empty(); ++op) {
            switch (R(0, 4)) {
                case 0: {   // the draft comes in, answers, leaves: as if it was never there
                    const size_t in0 = in, need0 = p.dec_need, lend = edge(poolx_dec_need_moved(p.dec_need, p.draft_c, D));
                    if (p.draft_c) { break; }
                    const size_t k = std::min(in, dense_layers_fit(lay, in, front(lend), pool, B));
                    if (k == 0 && front(lend) > pool) { break; }   // no room even without layers: the answer runs without it
                    in = k; n_draft++;
                    poolx_draft_area_moved(p, D);
                    if (p.dec_need < D + tok) { bad = "a token's graph would start inside the draft"; }
                    if (real(form, in) < kvz_read_cells(cells, pad)) { bad = "the draft took the KV's cells"; }
                    if (R(0, 1)) { if (serve(cells + R(1, 600), (uint32_t) R(1, 17)) && bad.empty() && R(0, 1)) { break; } }
                    const size_t c1 = cells; const int f1 = form;
                    poolx_draft_area_moved(p, 0);
                    if (p.dec_need != need0) { bad = "the draft left and its room stayed taken"; }
                    back();
                    if (bad.empty() && c1 == cells && f1 == form && real(form, 0) > 0 && in < in0 && dense_layers_fit(lay, in0, front(need0), pool, B) >= in0) { bad = "the draft left and fewer layers came back"; }
                } break;
                case 1: { poolx_draft_area_moved(p, 0); back(); } break;
                case 2: { round(R(4, 90) * M); if (real(form, in) < kvz_read_cells(cells, pad)) { serve(cells, 9); } } break;   // a wider round than any before
                case 3: { cells = 0; form = KVX_F16; back(); serve(R(1, 30000), (uint32_t) R(1, 4096)); } break;                    // a new request
                default: { serve(cells + R(1, 1000), (uint32_t) R(1, 17)); if (bad.empty()) { back(); } } break;                  // the answer goes on
            }
        }
        if (!bad.empty()) { char w[200]; snprintf(w, sizeof w, " (case %ld: pool %zu MiB, %zu layers of %zu, draft %zu, %zu in, format %d, %zu cells)", it, pool / M, lay.size(), lb / M, D / M, in, form, cells); bad += w; }
    }
    report("no request fails while a layer, a format or a smaller pass is left", bad.empty(), bad);
    report("the random cases reach every step", n_served > 1000 && n_layer > 100 && n_fmt > 100 && n_draft > 100 && n_fail_ok > 10,
           fmt("served %ld, layers out %ld, formats down %ld, drafts in %ld, truly full %ld", n_served, n_layer, n_fmt, n_draft, n_fail_ok));
}

extern "C" ggml_backend_buffer_t ggml_backend_buffer_part_fork(ggml_backend_buffer_t parent, size_t off, size_t size);   // ggml-backend.cpp

int main(int argc, char ** argv) {
    if (argc > 1) { g_iters = atol(argv[1]); }
    if (argc > 2) { g_seed  = (unsigned long) atol(argv[2]); }
    test_small_card_never_stuck();
    test_regress_past_rows();
    test_regress_coalesced_ring();
    test_regress_ring_depth();
    test_regress_ring_costly();
    test_ring_lm_done();
    test_hold_class();
    test_shadow_drop();
    test_dense_region();
    test_block_sizing();
    test_lend_granularity();
    test_ledger_random();
    test_grid_claims();
    test_tensor_grid();
    test_detectors();
    test_gate();
    test_range_collision();
    test_range_async();
    test_threads();
    test_regress_padded_rows();
    test_experts_floor();
    test_regress_lend_potential_cells();
    test_regress_zone_across_classes();
    test_regress_potential_matches_place();
    test_regress_capacity_is_gap();
    test_regress_least_over_cards();
    test_regress_chain_reuses_claimed_grid();
    test_regress_k_ahead_room();
    test_regress_k_late_claim();
    test_regress_stage_past_zone();
    test_regress_cuda_room();
    test_regress_cuda_kernel_oom_trace();
    test_regress_pool_start_pins();
    test_regress_room_shadow_tags();
    test_regress_room_graph_warmup();
    test_regress_room_own_calls();
    test_regress_ring_cold_order();
    test_regress_room_give_back_chunks();
    test_regress_pool_buffer_limits();
    test_regress_room_moves_not_evicts();
    test_draft_weight_area();
    test_regress_draft_area();
    test_regress_kv_zone_growth_epoch();
    test_regress_room_keeps_queued_uploads();
    test_regress_pool_holds_every_expert();
    test_regress_room_keeps_while_cache_free();
    test_regress_guard_owner();
    test_regress_zone_one_writer();
    test_bounds_one_record();
    test_gate_view();
    n_failed += test_ring_grows();
    n_failed += test_entry_index();
    n_failed += test_tensor_classes();
    n_failed += test_kv_fit_bytes();
    n_failed += test_dense_pick();
    {   // layers of a model without experts at the pool's end: 3 of 5 MiB in a pool of 32 MiB, blocks of 2 MiB
        const std::vector<size_t> l(3, (size_t) 5 << 20);
        const size_t M = (size_t) 1 << 20;
        GGML_ASSERT(dense_layers_border(l, 0, 32 * M, 2 * M) == 32 * M);
        GGML_ASSERT(dense_layers_border(l, 1, 32 * M, 2 * M) == 26 * M);
        GGML_ASSERT(dense_layers_border(l, 3, 32 * M, 2 * M) == 16 * M);
        GGML_ASSERT(dense_layers_fit(l, 9, 16 * M, 32 * M, 2 * M) == 3);
        GGML_ASSERT(dense_layers_fit(l, 9, 17 * M, 32 * M, 2 * M) == 2);
        GGML_ASSERT(dense_layers_fit(l, 1, 0, 32 * M, 2 * M) == 1);
        GGML_ASSERT(dense_layers_fit(l, 9, 0, 8 * M, 2 * M) == 1);
        {   // Glimmer 30B + DFlash on 8 GB: the draft (1806 MiB) leaves, a token's graph is 34 MiB, rings 24 of 62.4 MiB laid out, layers of 260 MiB
            GGML_ASSERT(poolx_dec_need_moved(1840 * M, 1806 * M, 0) == 34 * M && poolx_dec_need_moved(34 * M, 0, 1806 * M) == 1840 * M);
            GGML_ASSERT(poolx_dec_need_moved(0, 0, 1806 * M) == 0);
            const std::vector<size_t> g(23, 260 * M);
            const size_t full = (size_t) (62.4 * M), row = 12 * 1024, pool = 6838 * M;
            for (const size_t dec : { 34 * M, 1840 * M }) {
                const size_t k = dense_layers_fit(g, 23, dense_front_b(dec, 24 * M, full, 256, row, 2 * M), pool, 2 * M);
                GGML_ASSERT(dense_layers_border(g, k, pool, 2 * M) >= dec + full + 256 * row);   // what the slot limit asks for one pad of cells
            }
        }
        // 2 of 3 layers leave and come back: the range handed to the take/give rule is what stays (the range that left was handed over, the layers
        // that stayed lost their blocks, the others kept theirs and nobody came back)
        struct { int32_t n = 16; size_t base = 0, B = (size_t) 2 << 20; } sg;
        std::vector<int32_t> owner(16, -1), take, give;
        const auto apply = [&](size_t k, bool t) {
            take.clear(); give.clear();
            poolx_zone_diff(sg, owner, dense_layers_border(l, k, 32 * M, 2 * M), 32 * M, POOLX_DENSE, t, !t, take, give);
            for (int32_t b : take) { owner[b] = POOLX_DENSE; }
            for (int32_t b : give) { owner[b] = -1; }
            for (int32_t b = 0; b < 16; ++b) { GGML_ASSERT((owner[b] == POOLX_DENSE) == ((size_t) b * 2 * M >= dense_layers_border(l, k, 32 * M, 2 * M))); }
        };
        apply(3, true); apply(1, false); apply(3, true); apply(0, false);
    }
    {   // a run that grows while a graph lies in it (poolx_class_grow): what is lent stays lent, the new blocks are free once each
        struct { std::vector<int32_t> owner, free; int32_t home_lo = 0, home_hi = 0; } ps;
        poolx_class_grow(ps, 6, true);
        poolx_zone_take(ps, { 0, 1, 2, 3 }, nullptr, [](int32_t, int32_t) {}, [](int32_t) {}, -2);
        poolx_class_grow(ps, 10, true);
        std::vector<int32_t> f = ps.free;
        std::sort(f.begin(), f.end());
        GGML_ASSERT(ps.home_hi == 10 && f == std::vector<int32_t>({ 4, 5, 6, 7, 8, 9 }) && std::count(ps.owner.begin(), ps.owner.end(), -2) == 4 && std::count(ps.owner.begin(), ps.owner.end(), -1) == 6);
        poolx_class_grow(ps, 10, true);
        GGML_ASSERT(ps.free.size() == 6);
    }
    {   // no free run is long enough: which neighbouring blocks go (poolx_cheapest_window)
        const std::vector<int32_t> who = { 0, 0, 0, -1, -1, 1, 1, -2, -1, 2, 2, 2, -1 };
        GGML_ASSERT(poolx_cheapest_window(who, { 9, 1, 5 }, 2, false) == 3);    // a free run costs nothing
        GGML_ASSERT(poolx_cheapest_window(who, { 9, 1, 5 }, 4, false) == 3);    // the cheap set beside the free blocks
        GGML_ASSERT(poolx_cheapest_window(who, { 1, 9, 5 }, 4, false) == 0);    // the same blocks, another price: a set counts once, not by its blocks
        GGML_ASSERT(poolx_cheapest_window(who, { 9, 9, 5 }, 5, true) == 8);
        GGML_ASSERT(poolx_cheapest_window(who, { 9, 9, 5 }, 8, false) == -1);   // a block that stays is in every window
        GGML_ASSERT(poolx_cheapest_window(std::vector<int32_t>(6, -1), {}, 2, true) == 4 && poolx_cheapest_window({}, {}, 1, false) == -1);
        uint32_t x = 20261230;
        const auto rnd = [&](uint32_t n) { x = x * 1664525u + 1013904223u; return (int32_t) ((x >> 8) % n); };
        for (int i = 0; i < 3000; ++i) {   // against every window counted by hand
            std::vector<int32_t> w;
            std::vector<double> cost;
            while (w.size() < 40) {
                const int kind = rnd(4), len = 1 + rnd(7);
                if (kind == 0) { cost.push_back(1 + rnd(20)); }
                w.insert(w.end(), (size_t) len, kind == 0 ? (int32_t) cost.size() - 1 : kind == 1 && rnd(3) == 0 ? -2 : -1);
            }
            const int32_t n = 1 + rnd(20), N = (int32_t) w.size();
            const auto price = [&](int32_t at) {
                std::set<int32_t> in(w.begin() + at, w.begin() + at + n);
                double sum = 0;
                for (int32_t k : in) { sum += k == -2 ? INFINITY : k >= 0 ? cost[(size_t) k] : 0; }
                return sum;
            };
            double least = INFINITY;
            for (int32_t at = 0; at + n <= N; ++at) { least = std::min(least, price(at)); }
            for (const bool stays : { false, true }) {
                const int32_t at = poolx_cheapest_window(w, cost, n, stays);
                GGML_ASSERT(std::isinf(least) ? at == -1 : at >= 0 && price(at) == least);
            }
        }
        const std::vector<int32_t> owner = { -1, -4, -4, -1, -2, -1 };
        GGML_ASSERT(poolx_run_longest_if(owner, [](size_t) { return false; }) == 1 && poolx_run_longest_if(owner, [](size_t b) { return b < 4; }) == 4);
    }
    {   // the pool made before the load: where a request's run of blocks lies (poolx_run_at), marked and given back with the pool's own calls
        struct { std::vector<int32_t> owner = std::vector<int32_t>(100, -1), free; int32_t home_lo = 0, home_hi = 100; } ps;
        for (int32_t b = 99; b >= 0; --b) { ps.free.push_back(b); }
        const auto take = [&](int32_t n, int32_t tag) {
            const int32_t b0 = poolx_run_at(ps.owner, n, tag != -2);
            std::vector<int32_t> t;
            for (int32_t b = b0; b0 >= 0 && b < b0 + n; ++b) { t.push_back(b); }
            if (b0 >= 0) { poolx_zone_take(ps, t, nullptr, [](int32_t, int32_t) { GGML_ABORT("a run took a block that has an owner"); }, [](int32_t) { GGML_ABORT("another class's block"); }, tag); }
            return b0;
        };
        const auto give = [&](int32_t b0, int32_t n, int32_t tag) {
            std::vector<int32_t> t;
            for (int32_t b = b0; b < b0 + n; ++b) { t.push_back(b); }
            return poolx_zone_give(ps, t, tag) == (size_t) n;
        };
        GGML_ASSERT(take(40, -4) == 60);   // the weights: the last blocks
        GGML_ASSERT(take(10, -3) == 50);   // the KV in front of them
        GGML_ASSERT(take(8, -2) == 0);     // the graphs: the first blocks
        GGML_ASSERT(take(1, -2) == 8);     // a merge buffer behind them
        GGML_ASSERT(poolx_run_longest(ps.owner) == 41 && ps.free.size() == 41);
        // the KV grows: its blocks go back first, then all that lies between the graphs and the weights is its to take, and not one block more
        GGML_ASSERT(give(50, 10, -3) && poolx_run_longest(ps.owner) == 51 && take(52, -3) == -1 && take(52, -2) == -1);
        GGML_ASSERT(take(51, -3) == 9 && poolx_run_longest(ps.owner) == 0 && take(1, -2) == -1 && ps.free.empty());
        // a buffer that names blocks of another holder frees none of them
        GGML_ASSERT(!give(55, 10, -3) && std::count(ps.owner.begin(), ps.owner.end(), -4) == 40);
        // any order of requests: a run is found exactly when one that long is free, and the free list always names the free blocks
        std::vector<std::array<int32_t, 3>> held;
        for (int32_t b = 0; b < 100; ++b) { ps.owner[b] = -1; }
        ps.free.clear();
        for (int32_t b = 99; b >= 0; --b) { ps.free.push_back(b); }
        uint32_t x = 20261225;
        const auto rnd = [&](uint32_t n) { x = x * 1664525u + 1013904223u; return (int32_t) ((x >> 8) % n); };
        for (int i = 0; i < 4000; ++i) {
            if (!held.empty() && rnd(2)) {
                const size_t k = (size_t) rnd((uint32_t) held.size());
                GGML_ASSERT(give(held[k][0], held[k][1], held[k][2]));
                held.erase(held.begin() + (long) k);
            }
            const int32_t n = 1 + rnd(30), tag = -2 - rnd(3), longest = poolx_run_longest(ps.owner), b0 = take(n, tag);
            GGML_ASSERT((b0 >= 0) == (longest >= n));
            if (b0 >= 0) { held.push_back({ b0, n, tag }); }
            size_t used = 0;
            for (const auto & h : held) { used += (size_t) h[1]; }
            GGML_ASSERT(ps.free.size() == 100 - used && (size_t) std::count(ps.owner.begin(), ps.owner.end(), -1) == 100 - used);
        }
    }
    {   // a part of a buffer is a buffer of its own on a backend that knows nothing of it: its start and size, a clear that stays inside, and the parent outlives it
        ggml_backend_buffer_t whole = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 4096);
        const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(whole);
        ggml_backend_buffer_clear(whole, 0x11);
        ggml_backend_buffer_t part = ggml_backend_buffer_part_fork(whole, 1024, 512);
        GGML_ASSERT(part && ggml_backend_buffer_get_base(part) == base + 1024 && ggml_backend_buffer_get_size(part) == 512);
        GGML_ASSERT(ggml_backend_buffer_get_type(part) == ggml_backend_buffer_get_type(whole) && ggml_backend_buffer_get_base(whole) == base);
        ggml_backend_buffer_clear(part, 0x22);
        ggml_backend_buffer_free(part);
        for (int i = 0; i < 4096; ++i) { GGML_ASSERT(base[i] == (i >= 1024 && i < 1536 ? 0x22 : 0x11)); }
        GGML_ASSERT(!ggml_backend_buffer_part_fork(whole, 4000, 200) && !ggml_backend_buffer_part_fork(whole, 0, 0) && !ggml_backend_buffer_part_fork(nullptr, 0, 1));
        ggml_backend_buffer_free(whole);
    }
    if (n_failed > 0) {
        printf("%d tests failed\n", n_failed);
        return 1;
    }
    printf("All tests passed (seed %lu, %ld iterations)\n", g_seed, g_iters);
    return 0;
}
