// Lookup-table matvec for IQ1_S and IQ3_S x Q8_K on AVX2 (the T-MAC idea: tables on the activation side, vpshufb on the weight side), for one token (n = 1).
//
// A token's activations are fixed for all rows of a matrix, so the sums a row needs are tabulated once per token (lut1_tables / lut3_tables) and a row
// does a table lookup per 4-bit code instead of multiplies. vpshufb looks up 32 codes in one 16-entry table at once, so the 32 codes have to belong to
// the SAME activations: 32 rows are processed together and the weights are repacked once (lut1_repack / lut3_repack), column by column.
//   IQ1_S: weights are -1, 0, +1 times a per-32 scale (2s+1) plus a per-32 shift of +-1/8. Two bit planes (+1, -1), byte = pos | neg << 4, and per 4
//   activations the 16 sums of its subsets. A sum v is in -508..508: v = (v & 31) + 32 * (v >> 5), parts 0..31 and -16..15, which stay in bytes for the
//   8 groups of a 32-weight sub-block (248, -128..120) and are widened once per sub-block. 2.19 bits per weight repacked (1.56 in ggml).
//   IQ3_S: see below, 4.19 bits per weight repacked (3.44 in ggml).
// The integer sums are those of ggml's _generic dot products; only the order of the float additions over blocks differs.
// Rows come in batches of 32: a matrix whose row count is not a multiple of 32 is repacked with lut_batches() batches, the missing rows as zero blocks
// (their d is 0), and the caller drops their outputs.
// Needs AVX2 + FMA + F16C at run time. Test and timing: tests/test-lut-matvec-fork.cpp.
#pragma once
#include <vector>
#include <cstdint>

#include <cstdint>

// Whether a matrix gets a repacked copy and runs a table kernel at all: only for a table variant the kernel pick measured quicker than the dots (each
// at its best thread count, the weights from RAM as in decode) or the user forced. The dots (-1) and no pick (-2: a shape the pick did not time, LLAMA_BELL_PICK=0) are
// a dot per row. Until 2026-12-21 no pick meant "a copy once one thread's in-cache timing has the tables quicker" (a background thread made it): chains
// the pick could not time ran the tables it had refused for their type and shape on the chains it did time (MiMo 12k on PC1: q3_K 2048x4096 measured
// 97.6 us a layer on the dots against 138.8 on the tables at 32 threads, 165.8 against 215.8 at 8, yet the q2_K + q3_K chains' gate matrices took copies: decode -7%).
static inline bool lut_copy_wanted(int var) { return var >= 0; }
// Whether a type's one-row dot may be replaced by this library's own at all. IQ2_S (type 22) keeps the CPU backend's: this library's AVX2 form won the one-thread
// timing in cache by 3-7 %, but its 20 KB of tables cost 15 % more cycles a row than stock's with all threads from RAM (Ryzen 9 8945HS, 2026-12-22).
static inline bool bell_dot1_replaceable(int type) { return type != 22; }
// A new copy (its table bytes, plus `snap` bytes a caller holds beside it) fits when it stays under the cap AND RAM available now keeps the system's floor.
// The cap alone was half the free RAM measured once at the first copy, before the RAM pool grew: Ergo 1 card (rc_1220_kmeasure2, relgate_safe 2026-12-21)
// took iq1_m copies at 10 MB each in decode against a "116715 MiB" cap while the pool held 211 GiB, RAM available fell 3.6 -> 0.83 GiB and the server died.
static inline bool lut_copy_fits(size_t total, size_t need, size_t snap, size_t cap, size_t avail, size_t floor) {
    return total + need <= cap && avail >= need + snap + floor;
}

// What a use of a matrix the warm-up pick gave to the tables does with its copy. The kernel of a matrix is decided at its first use and kept for the session:
// copies made in the background "once their uses pay" let request 1 run a matrix on the dots and request 2 on its copy, and greedy answers differed between
// requests of one server (W10 Inkling 12k, 2026-12-21). ready: the copy exists; pending: another thread makes it now; dots: this matrix was served by the
// dots once (no room then), so it stays on them; fits: lut_copy_fits for a new copy.
enum lut_first_use { LUT_USE_COPY, LUT_USE_WAIT, LUT_USE_MAKE, LUT_USE_DOTS, LUT_USE_DOTS_FOR_GOOD };
static inline lut_first_use lut_first_use_of(bool ready, bool pending, bool dots, bool fits) {
    if (ready)   { return LUT_USE_COPY; }
    if (dots)    { return LUT_USE_DOTS; }
    if (pending) { return LUT_USE_WAIT; }
    return fits ? LUT_USE_MAKE : LUT_USE_DOTS_FOR_GOOD;
}
// Whether a matrix's missing copy is made now: once the uses it already had would have saved what the copy costs (owed_ns: their sum of saved ns; copy_ns:
// one repack, both from the kernel pick's own runs; 0: made at the first use). At worst a copy then costs as much again as the dots already did, whatever
// the number of uses to come. DeepSeek 4.1 12k with a DSpark draft on PC1 (2026-12-21): the tables save 5.5 us a use of an iq1_m matrix and its copy takes
// 11.4 ms, 2000 uses; made at the first use, the copies took 55 s of two 1024-token answers (18-21 o/s against 56-62) and the draft was judged a loss.
static inline bool lut_copy_due(double owed_ns, double copy_ns) { return owed_ns >= copy_ns; }

// ---- kernel pick per machine + type + shape: measured where a measurement exists, estimated until then ----
// Variants of a table kernel: index = 2 * (0: 32, 1: 64, 2: 128 rows a call) + (1: prefetch of the next block's codes). LUT_PICK_DOTS: a dot per row.
// Index 6, 7, 8: tile (32, 64, 128 rows a call repacked from the weights at each call into the thread's scratch: no copy in RAM, the weights' own bytes).
// Index 9, 10, 11: z2, z4, z8: the AVX-512 kernels on their own copy (lut-matvec512-fork.h: 128, 256, 512 rows a call), only where the CPU has them.
#define LUT_N_VAR 12
#define LUT_PICK_DOTS (-1)
static inline bool lut_var_tile(int v) { return v >= 6 && v < 9; }
static inline bool lut_var_z(int v) { return v >= 9; }
static inline int lut_var_rows(int v) { return lut_var_z(v) ? 128 << (v - 9) : 32 << (lut_var_tile(v) ? v - 6 : v / 2); }
static inline bool lut_var_pf(int v) { return v < 6 && (v & 1) != 0; }
// the copy a variant reads: 0 the AVX2 one, 1 the weights themselves, 2 the AVX-512 one (a matrix holds one of each kind while the pick measures)
static inline int lut_var_copy(int v) { return v < 0 ? 0 : lut_var_tile(v) ? 1 : lut_var_z(v) ? 2 : 0; }
static inline const char * lut_var_name(int v) {
    static const char * const n[LUT_N_VAR] = { "t1", "t1pf", "t2", "t2pf", "t4", "t4pf", "tile1", "tile2", "tile4", "z2", "z4", "z8" };
    return v >= 0 && v < LUT_N_VAR ? n[v] : "dots";
}
// The measured pick: the quickest table variant when it is quicker than the dots, else the dots. tab_ns[v] <= 0: variant not measured.
static inline int lut_pick_measured(const double * tab_ns, double dots_ns) {
    int best = LUT_PICK_DOTS;
    double t = dots_ns;
    for (int v = 0; v < LUT_N_VAR; ++v) { if (tab_ns[v] > 0 && tab_ns[v] < t) { t = tab_ns[v]; best = v; } }
    return best;
}
// The pick from repeated runs. A kernel's runs spread (other work, the clock's steps, which experts a run got): its range is the lower to the upper
// quartile of its runs (one preempted run does not widen it), and the tables are picked only when a variant's whole range lies below the dots'
// (hi[v] < lo[dots]: the margin exceeds the runs' spread); among those the lowest median. Otherwise the dots (the stock path needs no proof).
// Model check that asked for it: PC1 OLMoE iq1_m, t2pf 40.5 us against dots 40.8 was picked and the model ran 6% slower.
// Index k = variant + 1, k = 0: the dots. med[k] <= 0: not measured.
#include <vector>
#define LUT_N_KERN (LUT_N_VAR + 1)
#define LUT_PICK_MIN_RUNS 5   // the fewest runs whose quartiles are not their extremes (sorted runs 1 and 3 of 0..4)
static inline void lut_runs_range(double * runs /* sorted here */, int n, double * lo, double * med, double * hi) {
    for (int i = 1; i < n; ++i) { const double x = runs[i]; int j = i; for (; j > 0 && runs[j - 1] > x; --j) { runs[j] = runs[j - 1]; } runs[j] = x; }
    *lo = n > 0 ? runs[n / 4] : 0.0; *med = n > 0 ? runs[n / 2] : 0.0; *hi = n > 0 ? runs[n - 1 - n / 4] : 0.0;
}
static inline int lut_pick_margin(const double * lo, const double * med, const double * hi) {
    int best = LUT_PICK_DOTS;
    for (int v = 0; v < LUT_N_VAR; ++v) {
        if (med[v + 1] > 0 && hi[v + 1] < lo[0] && (best < 0 || med[v + 1] < med[best + 1])) { best = v; }
    }
    return best;
}
// One more round of runs is worth it while it still changes the answer. A round is LUT_PICK_ROUND runs of every kernel (as ram_read_probe_fork's
// rounds of 3 passes); it changed the answer when the pick differs from the one before it, or when the round's median of a kernel that decides (the
// dots, the quickest variant) lies outside ALL that kernel's earlier runs (a drift: the clock rising, pages still coming in; one more run of a
// steady kernel cannot do that: the median of 3 new runs beats all of 6 old ones in 1 of 12 cases). mn / mx: the earlier runs' extremes.
#define LUT_PICK_ROUND 3
static inline bool lut_pick_settled(int pick_before, int pick_after, const double * mn_before, const double * mx_before, const double * round_med, int quickest_var) {
    if (pick_before != pick_after) { return false; }
    const int ks[2] = { 0, quickest_var + 1 };
    for (int i = 0; i < (quickest_var >= 0 ? 2 : 1); ++i) {
        const int k = ks[i];
        if (round_med[k] > 0 && (round_med[k] < mn_before[k] || round_med[k] > mx_before[k])) { return false; }
    }
    return true;
}
// The runs a measurement may take when it does not settle: what fits the time budget at the measured cost of a run of every kernel, never under
// the first check's (rounds that hold LUT_PICK_MIN_RUNS, then one more round).
#define LUT_PICK_FIRST_CHECK (((LUT_PICK_MIN_RUNS + LUT_PICK_ROUND - 1) / LUT_PICK_ROUND + 1) * LUT_PICK_ROUND)
static inline int lut_pick_max_runs(double run_ns, double budget_ns) {
    const double r = run_ns > 0 ? budget_ns / run_ns : 0.0;
    return r < LUT_PICK_FIRST_CHECK ? LUT_PICK_FIRST_CHECK : r > 1e6 ? 1000000 : (int) r;
}
// ---- thread count per machine + shape + picks a call (user 2026-12-20: "make thread decision measured and fast"; estimates narrow, measurement picks) ----
// The counts timed, most first: all workers; the count whose reads fill RAM (bw_all / bw1, one thread's rate measured: fewer would leave RAM idle on
// rows read from RAM); half and a quarter of the workers (small shapes: a layer's rows are microseconds, and the wake and the barrier of every worker
// cost more than their share of rows saves: PC1 iq1_s 1152x2304 up+gate, 1.04 MB in 32 us at 32 threads, a quarter of RAM's rate). Unique, >= 1.
static inline int lut_thread_candidates(int n_workers, double bw1, double bw_all, int * out /* [4] */) {
    const int c[4] = { n_workers, bw1 > 0 && bw_all > 0 ? (int) (bw_all / bw1 + 0.999) : 0, n_workers / 2, n_workers / 4 };
    int k = 0;
    for (int i = 0; i < 4; ++i) {
        const int t = c[i] > n_workers ? n_workers : c[i];
        bool dup = t < 1;
        for (int j = 0; j < k && !dup; ++j) { dup = out[j] == t; }
        if (!dup) { out[k++] = t; }
    }
    for (int i = 1; i < k; ++i) { const int x = out[i]; int j = i; for (; j > 0 && out[j - 1] < x; --j) { out[j] = out[j - 1]; } out[j] = x; }
    return k;
}
// The pick among timed (thread count, kernel) pairs, index 0 the default (all workers, the kernel pick's choice): another pair only when its runs'
// range lies wholly below the default's (hi[i] < lo[0], as lut_pick_margin: the default needs no proof); among those the lowest median. med <= 0: not timed.
static inline int lut_pick_threads(const double * lo, const double * med, const double * hi, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) { if (med[i] > 0 && hi[i] < lo[0] && (best == 0 || med[i] < med[best])) { best = i; } }
    return best;
}
// A measurement's runs per kernel (0: the dots, variant + 1), in order of time, and the pick from them. round(): after every LUT_PICK_ROUND runs of
// each kernel; use(): the pick, the dots while not settled (an unsettled timing proves nothing).
struct lut_runs {
    std::vector<double> t[LUT_N_KERN];
    double lo[LUT_N_KERN] = {}, med[LUT_N_KERN] = {}, hi[LUT_N_KERN] = {};
    int pick = LUT_PICK_DOTS, rounds = 0;
    bool settled = false;
    bool round() {
        double mn[LUT_N_KERN], mx[LUT_N_KERN], rm[LUT_N_KERN], x;
        const int p0 = pick;
        bool had = !t[0].empty();
        int quick = -1;
        for (int k = 0; k < LUT_N_KERN; ++k) {
            const int n = (int) t[k].size(), r = n < LUT_PICK_ROUND ? n : LUT_PICK_ROUND;   // the last r runs: this round's
            std::vector<double> a(t[k].begin(), t[k].end() - r), b(t[k].end() - r, t[k].end()), all = t[k];
            lut_runs_range(a.data(), n - r, &x, &x, &x);
            mn[k] = n - r > 0 ? a[0] : 0.0; mx[k] = n - r > 0 ? a[n - r - 1] : 0.0;
            lut_runs_range(b.data(), r, &x, &rm[k], &x);
            lut_runs_range(all.data(), n, &lo[k], &med[k], &hi[k]);
            if (n < LUT_PICK_MIN_RUNS) { lo[k] = med[k] = hi[k] = rm[k] = 0.0; }
            if (k == 0 && n - r < LUT_PICK_MIN_RUNS) { had = false; }
            if (k > 0 && med[k] > 0 && (quick < 0 || med[k] < med[quick + 1])) { quick = k - 1; }
        }
        rounds++;
        pick = med[0] > 0 ? lut_pick_margin(lo, med, hi) : LUT_PICK_DOTS;
        if (quick >= 0 && (int) t[quick + 1].size() - LUT_PICK_ROUND < LUT_PICK_MIN_RUNS) { had = false; }
        settled = had && lut_pick_settled(p0, pick, mn, mx, rm, quick);
        return settled;
    }
    int use() const { return settled ? pick : LUT_PICK_DOTS; }
    int runs() const { return (int) t[0].size(); }
};
// The estimate, for one layer call (or one matrix on one thread), ns. Memory rate of `workers` threads: each streams bw1 bytes/ns alone, all together
// at most bw_all (both measured on this machine at start: PC1 reads 110 GB/s with 32 threads, W10 (dual channel) 47.5 with 8).
static inline double lut_est_bw(int workers, double bw1, double bw_all) {
    const double b = (double) (workers > 1 ? workers : 1) * bw1;
    return b < bw_all ? b : bw_all;
}
// Dots: rows are read in order, the hardware prefetcher overlaps the stream with the arithmetic: the slower of the two decides.
// compute_ns: one thread, weights in cache; bytes: weight bytes that come from RAM (0: in cache).
static inline double lut_est_dots_ns(double compute_ns, double bytes, int workers, double bw1, double bw_all) {
    const double c = compute_ns / (double) (workers > 1 ? workers : 1), m = bytes / lut_est_bw(workers, bw1, bw_all);
    return c > m ? c : m;
}
// Tables: the copy's bytes are read behind the lookup chain and add to it (Zen 4, 14336 x 4096, one thread, 16 GB/s: IQ1_S predicted 1564 us, measured
// 1413-1796 over the variants; Q3_K 3406 against 3063-3658; IQ3_S 3155 against 2879-3391), the tables are built on the calling thread before the
// workers start (serial_ns), and a copy's repack is shared by its expected uses.
static inline double lut_est_tables_ns(double compute_ns, double serial_ns, double bytes, int workers, double bw1, double bw_all, double repack_ns, double uses) {
    return serial_ns + compute_ns / (double) (workers > 1 ? workers : 1) + bytes / lut_est_bw(workers, bw1, bw_all) + (uses > 0 ? repack_ns / uses : 0.0);
}
// The estimated pick: tab_compute_ns[v] <= 0: no such variant.
static inline int lut_pick_estimated(const double * tab_compute_ns, double dots_compute_ns, double serial_ns, double copy_bytes, double weight_bytes,
                                     int workers, double bw1, double bw_all, double repack_ns, double uses, double * est_ns /* [LUT_N_VAR + 1], last: dots; may be null */) {
    double t[LUT_N_VAR];
    for (int v = 0; v < LUT_N_VAR; ++v) {
        // a tile variant reads the weights themselves and has no copy to earn (its repack is in its compute time)
        t[v] = tab_compute_ns[v] <= 0 ? 0.0 : lut_var_tile(v) ? lut_est_tables_ns(tab_compute_ns[v], serial_ns, weight_bytes, workers, bw1, bw_all, 0.0, 0.0)
                                            : lut_est_tables_ns(tab_compute_ns[v], serial_ns, copy_bytes, workers, bw1, bw_all, repack_ns, uses);
        if (est_ns) { est_ns[v] = t[v]; }
    }
    const double d = lut_est_dots_ns(dots_compute_ns, weight_bytes, workers, bw1, bw_all);
    if (est_ns) { est_ns[LUT_N_VAR] = d; }
    return lut_pick_measured(t, d);
}

#if defined(__AVX2__) && !defined(LUT_MATVEC_RULES_ONLY)   // RULES_ONLY: only the pure rules above (src/llama-moecache-fork.cpp)

#include <immintrin.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(GGML_COMMON_DECL)
#define GGML_COMMON_DECL_CPP
#endif
#if !defined(GGML_COMMON_IMPL)
#define GGML_COMMON_IMPL_CPP
#endif
#include "../ggml-common.h"   // block types and grids (static const, one copy per TU: every function here is static)

static inline int lut_batches(int rows) { return (rows + 31) / 32; }

// Batches of 32 rows a table kernel takes per call (1, 2, 4 up to nt_max): as many as keep a block's tables (tab_block bytes) and the batches' codes
// (w_block bytes each) within 3/4 of the L1 data cache; the rest is for the activations, the scales and the stack. Zen 2 (32 KiB) timings: the
// codebook kernels (12 KiB of tables, 4.3 KiB of codes) are fastest at 2 and lose 10-25% at 4.
static inline int lut_pick_nt(size_t l1d_bytes, size_t tab_block, size_t w_block, int nt_max) {
    int nt = 1;
    while (2 * nt <= nt_max && tab_block + 2 * nt * w_block <= l1d_bytes / 4 * 3) { nt *= 2; }
    return nt;
}

// Whether one more repacked copy pays for the RAM it takes from plain experts. The copy saves saved_ns per use and is used uses_per_s times a second;
// to make room, plain experts of displaced_bytes leave the pool, which were hit displaced_hits_per_s times a second and cost displaced_reload_ns to bring
// back per hit. With free room (nothing displaced) any use pays.
static inline bool lut_repack_pays(double uses_per_s, double saved_ns, double displaced_hits_per_s, double displaced_reload_ns) {
    return uses_per_s * saved_ns > displaced_hits_per_s * displaced_reload_ns;
}

// 32 rows are processed together. The byte vectors hold rows 0-15 | 16-31; after the byte and word unpacks lane l of the four int32 / float vectors
// holds row lane_row[l].
static const int lane_row[32] = { 0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23, 8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31 };

// the per-row 4-bit scale codes of a sub-block (row r in nibble r%2 of byte r/2) as one byte per row
static inline __m256i lut_nibbles32(const uint8_t * p) {
    const __m128i v = _mm_loadu_si128((const __m128i *) p), m = _mm_set1_epi8(15);
    const __m128i lo = _mm_and_si128(v, m), hi = _mm_and_si128(_mm_srli_epi16(v, 4), m);
    return _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
}

static inline void lut_out32(const __m256 * accf, float * out) {
    float tmp[32];
    for (int k = 0; k < 4; ++k) { _mm256_storeu_ps(tmp + 8 * k, accf[k]); }
    for (int l = 0; l < 32; ++l) { out[lane_row[l]] = tmp[l]; }
}

// ================= IQ1_S
// per group of 4 activations 32 bytes: T0[16] = v & 31, T1[16] = v >> 5, v = the sum of the subset the index names. Blocks [b0, b1).
static void lut1_tables(const block_q8_K * y, int b0, int b1, uint8_t * tab) {
    __m256i mask[4];
    for (int k = 0; k < 4; ++k) {
        int16_t m[16];
        for (int e = 0; e < 16; ++e) { m[e] = (e >> k) & 1 ? -1 : 0; }
        mask[k] = _mm256_loadu_si256((const __m256i *) m);
    }
    for (int b = b0; b < b1; ++b) {
        for (int g = 0; g < 64; ++g) {
            const int8_t * a = y[b].qs + 4 * g;
            __m256i v = _mm256_and_si256(_mm256_set1_epi16(a[0]), mask[0]);
            v = _mm256_add_epi16(v, _mm256_and_si256(_mm256_set1_epi16(a[1]), mask[1]));
            v = _mm256_add_epi16(v, _mm256_and_si256(_mm256_set1_epi16(a[2]), mask[2]));
            v = _mm256_add_epi16(v, _mm256_and_si256(_mm256_set1_epi16(a[3]), mask[3]));
            const __m256i p = _mm256_packs_epi16(_mm256_and_si256(v, _mm256_set1_epi16(31)), _mm256_srai_epi16(v, 5));
            _mm256_storeu_si256((__m256i *) (tab + 32 * (64 * b + g)), _mm256_permute4x64_epi64(p, 0xD8));
        }
    }
}

struct lut1_block {
    uint8_t  idx[64][32];   // group g, row r: plane +1 in the low nibble, plane -1 in the high one
    uint8_t  sc[8][16];     // sub-block, row r: nibble = 3-bit scale | shift sign << 3
    uint16_t d[32];         // lane l: fp16 d of row lane_row[l]
};

// 32 IQ1_S rows of row_blocks blocks each -> row_blocks lut1_blocks
static void lut1_repack(const block_iq1_s * x, int row_blocks, lut1_block * out) {
    for (int b = 0; b < row_blocks; ++b) {
        lut1_block & o = out[b];
        memset(o.sc, 0, sizeof(o.sc));
        for (int r = 0; r < 32; ++r) {
            const block_iq1_s & xb = x[(size_t) r * row_blocks + b];
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qh = xb.qh[ib];
                o.sc[ib][r / 2] |= (uint8_t) ((qh >> 12) << (4 * (r % 2)));
                for (int l = 0; l < 4; ++l) {
                    const int8_t * grid = (const int8_t *) (iq1s_grid + (xb.qs[4 * ib + l] | (((qh >> 3 * l) & 7) << 8)));
                    for (int h = 0; h < 2; ++h) {
                        int pos = 0, neg = 0;
                        for (int j = 0; j < 4; ++j) { pos |= (grid[4 * h + j] == 1) << j; neg |= (grid[4 * h + j] == -1) << j; }
                        o.idx[8 * ib + 2 * l + h][r] = (uint8_t) (pos | neg << 4);
                    }
                }
            }
        }
        for (int l = 0; l < 32; ++l) { o.d[l] = x[(size_t) lane_row[l] * row_blocks + b].d; }
    }
}

// The same repack by table: a grid index's two code bytes (planes of its weights 0-3 and 4-7) come from one 4 KiB table instead of 16 compares.
static const uint16_t * lut1_code_tab() {
    static const uint16_t * const tab = [] {
        static uint16_t t[2048];
        for (int i = 0; i < 2048; ++i) {
            const int8_t * grid = (const int8_t *) (iq1s_grid + i);
            int c = 0;
            for (int h = 0; h < 2; ++h) { for (int j = 0; j < 4; ++j) { c |= (grid[4 * h + j] == 1) << (8 * h + j); c |= (grid[4 * h + j] == -1) << (8 * h + 4 + j); } }
            t[i] = (uint16_t) c;
        }
        return t;
    }();
    return tab;
}
static void lut1_repack_fast(const block_iq1_s * x, int row_blocks, lut1_block * out) {
    const uint16_t * T = lut1_code_tab();
    for (int b = 0; b < row_blocks; ++b) {
        lut1_block & o = out[b];
        for (int r = 0; r < 32; r += 2) {   // two rows: their scale nibbles share a byte
            const block_iq1_s & x0 = x[(size_t) r * row_blocks + b], & x1 = x[(size_t) (r + 1) * row_blocks + b];
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t q0 = x0.qh[ib], q1 = x1.qh[ib];
                o.sc[ib][r / 2] = (uint8_t) ((q0 >> 12) | (q1 >> 12) << 4);
                for (int l = 0; l < 4; ++l) {
                    const uint16_t c0 = T[x0.qs[4 * ib + l] | (((q0 >> 3 * l) & 7) << 8)], c1 = T[x1.qs[4 * ib + l] | (((q1 >> 3 * l) & 7) << 8)];
                    uint8_t * p = o.idx[8 * ib + 2 * l];
                    p[r] = (uint8_t) c0; p[r + 1] = (uint8_t) c1; p[32 + r] = (uint8_t) (c0 >> 8); p[32 + r + 1] = (uint8_t) (c1 >> 8);
                }
            }
        }
        for (int l = 0; l < 32; ++l) { o.d[l] = x[(size_t) lane_row[l] * row_blocks + b].d; }
    }
}

// NT batches of 32 rows at once (batch k at w + k * nb): out[32k..32k+31] = its rows . y. A group's tables are loaded once for the NT batches.
// PF: the index rows of the next block are prefetched. ONE: a group's two tables come from one 32-byte load.
template <int NT, bool PF, bool ONE>
static inline void lut1_dot(const lut1_block * w, int nb, const block_q8_K * y, const uint8_t * tab, float * out) {
    const __m256i nib = _mm256_set1_epi8(15), z = _mm256_setzero_si256();
    // scale code -> 8 * (2s+1) and +-(2s+1)
    const __m256i t_ls8 = _mm256_broadcastsi128_si256(_mm_setr_epi8(8, 24, 40, 56, 72, 88, 104, 120, 8, 24, 40, 56, 72, 88, 104, 120));
    const __m256i t_lsd = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15));
    __m256 accf[NT][4];
    for (int k = 0; k < NT; ++k) { for (int j = 0; j < 4; ++j) { accf[k][j] = _mm256_setzero_ps(); } }
    for (int b = 0; b < nb; ++b) {
        __m256i acc[NT][4];
        for (int k = 0; k < NT; ++k) { for (int j = 0; j < 4; ++j) { acc[k][j] = z; } }
        for (int sb = 0; sb < 8; ++sb) {
            __m256i p0[NT], p1[NT], n0[NT], n1[NT];
            for (int k = 0; k < NT; ++k) {
                p0[k] = p1[k] = n0[k] = n1[k] = z;
                if (PF && b + 1 < nb) {
                    const char * nx = (const char *) w[(size_t) k * nb + b + 1].idx[8 * sb];
                    _mm_prefetch(nx, _MM_HINT_T0); _mm_prefetch(nx + 64, _MM_HINT_T0); _mm_prefetch(nx + 128, _MM_HINT_T0); _mm_prefetch(nx + 192, _MM_HINT_T0);
                }
            }
            for (int g = 0; g < 8; ++g) {
                const uint8_t * t = tab + 32 * (64 * b + 8 * sb + g);
                __m256i t0, t1;
                if (ONE) {
                    const __m256i tt = _mm256_loadu_si256((const __m256i *) t);
                    t0 = _mm256_permute4x64_epi64(tt, 0x44); t1 = _mm256_permute4x64_epi64(tt, 0xEE);
                } else {
                    t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) t));
                    t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (t + 16)));
                }
                for (int k = 0; k < NT; ++k) {
                    const __m256i ix = _mm256_loadu_si256((const __m256i *) w[(size_t) k * nb + b].idx[8 * sb + g]);
                    const __m256i ip = _mm256_and_si256(ix, nib), in = _mm256_and_si256(_mm256_srli_epi16(ix, 4), nib);
                    p0[k] = _mm256_add_epi8(p0[k], _mm256_shuffle_epi8(t0, ip));
                    p1[k] = _mm256_add_epi8(p1[k], _mm256_shuffle_epi8(t1, ip));
                    n0[k] = _mm256_add_epi8(n0[k], _mm256_shuffle_epi8(t0, in));
                    n1[k] = _mm256_add_epi8(n1[k], _mm256_shuffle_epi8(t1, in));
                }
            }
            const __m256i bs = _mm256_set1_epi16((short) (y[b].bsums[2 * sb] + y[b].bsums[2 * sb + 1]));
            for (int k = 0; k < NT; ++k) {
                // lsum = (p0 - n0) + 32 * (p1 - n1) per row, as int16: p0, n0 unsigned bytes, p1, n1 signed
                const __m256i lo  = _mm256_sub_epi16(_mm256_unpacklo_epi8(p0[k], z), _mm256_unpacklo_epi8(n0[k], z));   // rows 0-7, 16-23
                const __m256i hi  = _mm256_sub_epi16(_mm256_unpackhi_epi8(p0[k], z), _mm256_unpackhi_epi8(n0[k], z));   // rows 8-15, 24-31
                const __m256i lo1 = _mm256_sub_epi16(_mm256_srai_epi16(_mm256_unpacklo_epi8(z, p1[k]), 8), _mm256_srai_epi16(_mm256_unpacklo_epi8(z, n1[k]), 8));
                const __m256i hi1 = _mm256_sub_epi16(_mm256_srai_epi16(_mm256_unpackhi_epi8(z, p1[k]), 8), _mm256_srai_epi16(_mm256_unpackhi_epi8(z, n1[k]), 8));
                const __m256i sl = _mm256_add_epi16(lo, _mm256_slli_epi16(lo1, 5));
                const __m256i sh = _mm256_add_epi16(hi, _mm256_slli_epi16(hi1, 5));
                // per row 8 ls * lsum + (ls delta) * bsum: one vpmaddwd on the pairs (lsum, bsum) x (8 ls, ls delta)
                const __m256i code = lut_nibbles32(w[(size_t) k * nb + b].sc[sb]);
                const __m256i a8 = _mm256_shuffle_epi8(t_ls8, code), d8 = _mm256_shuffle_epi8(t_lsd, code);
                const __m256i al = _mm256_unpacklo_epi8(a8, z), ah = _mm256_unpackhi_epi8(a8, z);
                const __m256i dl = _mm256_srai_epi16(_mm256_unpacklo_epi8(z, d8), 8), dh = _mm256_srai_epi16(_mm256_unpackhi_epi8(z, d8), 8);
                acc[k][0] = _mm256_add_epi32(acc[k][0], _mm256_madd_epi16(_mm256_unpacklo_epi16(sl, bs), _mm256_unpacklo_epi16(al, dl)));
                acc[k][1] = _mm256_add_epi32(acc[k][1], _mm256_madd_epi16(_mm256_unpackhi_epi16(sl, bs), _mm256_unpackhi_epi16(al, dl)));
                acc[k][2] = _mm256_add_epi32(acc[k][2], _mm256_madd_epi16(_mm256_unpacklo_epi16(sh, bs), _mm256_unpacklo_epi16(ah, dh)));
                acc[k][3] = _mm256_add_epi32(acc[k][3], _mm256_madd_epi16(_mm256_unpackhi_epi16(sh, bs), _mm256_unpackhi_epi16(ah, dh)));
            }
        }
        const __m256 dy = _mm256_set1_ps(y[b].d * 0.125f);
        for (int k = 0; k < NT; ++k) {
            for (int j = 0; j < 4; ++j) {
                const __m256 dx = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (w[(size_t) k * nb + b].d + 8 * j)));
                accf[k][j] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dy), _mm256_cvtepi32_ps(acc[k][j]), accf[k][j]);
            }
        }
    }
    for (int k = 0; k < NT; ++k) { lut_out32(accf[k], out + 32 * k); }
}
// out[0..31] = the 32 rows of w (nb blocks) . y
// Tile: no copy in RAM. The 32 * NT rows of a call are repacked from the weights themselves into a scratch of this thread that stays in cache
// (2240 bytes a block and batch), then the table kernel runs on it: the bytes read from RAM are the weights' own (1600 a block and batch).
struct lut1_raw { block_iq1_s b[32]; };   // w[k * nb .. k * nb + nb - 1]: the 32 rows of batch k, row by row, nb blocks each
template <int NT>
static void lut1_tile_dot(const lut1_raw * w, int nb, const block_q8_K * y, const uint8_t * tab, float * out) {
    // a 64-byte aligned scratch of this thread (std::vector + alignment: aligned_alloc is missing from the Windows C runtime)
    static thread_local std::vector<char> raw;
    static thread_local lut1_block * s = nullptr;
    static thread_local int cap = 0;
    if (cap < NT * nb) { cap = NT * nb; raw.resize((size_t) cap * sizeof(lut1_block) + 64); s = (lut1_block *) (((uintptr_t) raw.data() + 63) & ~(uintptr_t) 63); }
    for (int k = 0; k < NT; ++k) { lut1_repack_fast((const block_iq1_s *) (w + (size_t) k * nb), nb, s + (size_t) k * nb); }
    lut1_dot<NT, false, false>(s, nb, y, tab, out);
}
static void lut1_dot32(const lut1_block * w, int nb, const block_q8_K * y, const uint8_t * tab, float * out) { lut1_dot<1, false, false>(w, nb, y, tab, out); }

// ================= IQ3_S: weights are +-(1, 3, .., 15) times a per-32 scale (2s+1): a 4-bit code per weight (magnitude index | sign << 3) and, per
// activation, the table of its 16 products. A product v is in -1905..1905: v = (v & 15) + 16 * ((v >> 4) & 15) + 256 * (v >> 8), parts 0..15, 0..15 and
// -8..7, which stay in bytes over 16 weights (240, 240, -128..112). Repacked 4 bits per weight + 4 per 32 + 16 per 256 = 4.19 bits per weight (IQ3_S 3.44).
// per activation 48 bytes: the three part tables
static void lut3_tables(const block_q8_K * y, int b0, int b1, uint8_t * tab) {
    int16_t wv[16];
    for (int c = 0; c < 16; ++c) { wv[c] = (int16_t) ((c & 8 ? -1 : 1) * (2 * (c & 7) + 1)); }
    const __m256i w = _mm256_loadu_si256((const __m256i *) wv), m15 = _mm256_set1_epi16(15);
    for (int b = b0; b < b1; ++b) {
        for (int k = 0; k < QK_K; ++k) {
            const __m256i v = _mm256_mullo_epi16(w, _mm256_set1_epi16(y[b].qs[k]));
            const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi16(_mm256_and_si256(v, m15), _mm256_and_si256(_mm256_srli_epi16(v, 4), m15)), 0xD8);
            const __m256i p2  = _mm256_permute4x64_epi64(_mm256_packs_epi16(_mm256_srai_epi16(v, 8), _mm256_setzero_si256()), 0xD8);
            uint8_t * t = tab + 48 * ((size_t) QK_K * b + k);
            _mm256_storeu_si256((__m256i *) t, p01);
            _mm_storeu_si128((__m128i *) (t + 32), _mm256_castsi256_si128(p2));
        }
    }
}

struct lut3_block {
    uint8_t  idx[128][32];   // weights 2p and 2p+1 of row r: code of 2p in the low nibble
    uint8_t  sc[8][16];      // sub-block, row r: nibble = 4-bit scale
    uint16_t d[32];
};

static void lut3_repack(const block_iq3_s * x, int row_blocks, lut3_block * out) {
    for (int b = 0; b < row_blocks; ++b) {
        lut3_block & o = out[b];
        memset(o.sc, 0, sizeof(o.sc));
        for (int r = 0; r < 32; ++r) {
            const block_iq3_s & xb = x[(size_t) r * row_blocks + b];
            uint8_t code[QK_K];
            for (int k = 0; k < QK_K; ++k) {
                const int gi = xb.qs[k / 4] | (((xb.qh[k / 32] >> ((k / 4) % 8)) & 1) << 8);
                const int mag = (iq3s_grid[gi] >> (8 * (k % 4))) & 255;
                const int neg = (xb.signs[k / 8] >> (k % 8)) & 1;
                code[k] = (uint8_t) ((mag - 1) / 2 | neg << 3);
            }
            for (int p = 0; p < 128; ++p) { o.idx[p][r] = (uint8_t) (code[2 * p] | code[2 * p + 1] << 4); }
            for (int ib = 0; ib < 8; ++ib) { o.sc[ib][r / 2] |= (uint8_t) (((xb.scales[ib / 2] >> (4 * (ib % 2))) & 15) << (4 * (r % 2))); }
        }
        for (int l = 0; l < 32; ++l) { o.d[l] = x[(size_t) lane_row[l] * row_blocks + b].d; }
    }
}

// The repacks by table (lut1_repack_fast above is the first): the same bytes as the compare ones, which stay as the unit tests' reference.
// A grid entry's magnitudes (a byte each: 4 in a uint32, 8 in a uint64) -> their codes, a nibble each; built at first use from ggml's own grids.
template <typename T, typename G, typename F> static const T * lut_grid_tab(T * t, const G * grid, int n, F code) {
    for (int i = 0; i < n; ++i) {
        T c = 0;
        for (int j = 0; j < 2 * (int) sizeof(T); ++j) { c |= (T) ((T) code((int) ((grid[i] >> 8 * j) & 255)) << 4 * j); }
        t[i] = c;
    }
    return t;
}
// the sign bits of 8 weights -> bit 3 of their 8 code nibbles
static const uint32_t * lut_sign_tab() {
    static const uint32_t * const tab = [] {
        static uint32_t t[256];
        for (int s = 0; s < 256; ++s) { uint32_t v = 0; for (int j = 0; j < 8; ++j) { v |= (uint32_t) ((s >> j) & 1) << (4 * j + 3); } t[s] = v; }
        return t;
    }();
    return tab;
}
static void lut3_repack_fast(const block_iq3_s * x, int row_blocks, lut3_block * out) {
    static uint16_t tg[512];
    static const uint16_t * const T = lut_grid_tab(tg, iq3s_grid, 512, [](int mag) { return (mag - 1) / 2; });
    const uint32_t * S = lut_sign_tab();
    for (int b = 0; b < row_blocks; ++b) {
        lut3_block & o = out[b];
        memset(o.sc, 0, sizeof(o.sc));
        for (int r = 0; r < 32; ++r) {
            const block_iq3_s & xb = x[(size_t) r * row_blocks + b];
            for (int g = 0; g < 32; ++g) {   // 8 weights: two grid entries and a sign byte -> 4 index bytes
                const uint32_t qh = xb.qh[g / 4] >> ((2 * g) % 8);
                const uint32_t v = (uint32_t) T[xb.qs[2 * g] | (qh & 1) << 8] | (uint32_t) T[xb.qs[2 * g + 1] | (qh & 2) << 7] << 16 | S[xb.signs[g]];
                uint8_t * p = o.idx[4 * g];
                p[r] = (uint8_t) v; p[32 + r] = (uint8_t) (v >> 8); p[64 + r] = (uint8_t) (v >> 16); p[96 + r] = (uint8_t) (v >> 24);
            }
            for (int ib = 0; ib < 8; ++ib) { o.sc[ib][r / 2] |= (uint8_t) (((xb.scales[ib / 2] >> (4 * (ib % 2))) & 15) << (4 * (r % 2))); }
        }
        for (int l = 0; l < 32; ++l) { o.d[l] = x[(size_t) lane_row[l] * row_blocks + b].d; }
    }
}

// NT batches of 32 rows at once (batch k at w + k * nb); PF: the index rows of the next block are prefetched
template <int NT, bool PF>
static inline void lut3_dot(const lut3_block * w, int nb, const block_q8_K * y, const uint8_t * tab, float * out) {
    const __m256i nib = _mm256_set1_epi8(15), z = _mm256_setzero_si256();
    const __m256i t_ls = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31));
    __m256 accf[NT][4];
    for (int k = 0; k < NT; ++k) { for (int j = 0; j < 4; ++j) { accf[k][j] = _mm256_setzero_ps(); } }
    for (int b = 0; b < nb; ++b) {
        __m256i acc[NT][4];
        for (int k = 0; k < NT; ++k) { for (int j = 0; j < 4; ++j) { acc[k][j] = z; } }
        for (int sb = 0; sb < 8; ++sb) {
            __m256i sl[NT][2], sh[NT][2];   // the two 16-weight halves as int16: rows 0-7,16-23 and 8-15,24-31
            for (int h = 0; h < 2; ++h) {
                __m256i a0[NT], a1[NT], a2[NT];
                for (int k = 0; k < NT; ++k) {
                    a0[k] = a1[k] = a2[k] = z;
                    if (PF && b + 1 < nb) {
                        const char * nx = (const char *) w[(size_t) k * nb + b + 1].idx[16 * sb + 8 * h];
                        _mm_prefetch(nx, _MM_HINT_T0); _mm_prefetch(nx + 64, _MM_HINT_T0); _mm_prefetch(nx + 128, _MM_HINT_T0); _mm_prefetch(nx + 192, _MM_HINT_T0);
                    }
                }
                for (int p = 0; p < 8; ++p) {
                    const int pp = 16 * sb + 8 * h + p;
                    const uint8_t * t = tab + 48 * ((size_t) QK_K * b + 2 * pp);
                    __m256i tt[6];
                    for (int j = 0; j < 6; ++j) { tt[j] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (t + 16 * j))); }
                    for (int k = 0; k < NT; ++k) {
                        const __m256i ix = _mm256_loadu_si256((const __m256i *) w[(size_t) k * nb + b].idx[pp]);
                        const __m256i c0 = _mm256_and_si256(ix, nib), c1 = _mm256_and_si256(_mm256_srli_epi16(ix, 4), nib);
                        a0[k] = _mm256_add_epi8(_mm256_add_epi8(a0[k], _mm256_shuffle_epi8(tt[0], c0)), _mm256_shuffle_epi8(tt[3], c1));
                        a1[k] = _mm256_add_epi8(_mm256_add_epi8(a1[k], _mm256_shuffle_epi8(tt[1], c0)), _mm256_shuffle_epi8(tt[4], c1));
                        a2[k] = _mm256_add_epi8(_mm256_add_epi8(a2[k], _mm256_shuffle_epi8(tt[2], c0)), _mm256_shuffle_epi8(tt[5], c1));
                    }
                }
                for (int k = 0; k < NT; ++k) {
                    // a0 + 16 * a1 + 256 * a2: a2 becomes the high byte of the int16 as it is
                    sl[k][h] = _mm256_add_epi16(_mm256_unpacklo_epi8(a0[k], a2[k]), _mm256_slli_epi16(_mm256_unpacklo_epi8(a1[k], z), 4));
                    sh[k][h] = _mm256_add_epi16(_mm256_unpackhi_epi8(a0[k], a2[k]), _mm256_slli_epi16(_mm256_unpackhi_epi8(a1[k], z), 4));
                }
            }
            for (int k = 0; k < NT; ++k) {
                const __m256i s8 = _mm256_shuffle_epi8(t_ls, lut_nibbles32(w[(size_t) k * nb + b].sc[sb]));
                const __m256i s_lo = _mm256_unpacklo_epi8(s8, z), s_hi = _mm256_unpackhi_epi8(s8, z);
                acc[k][0] = _mm256_add_epi32(acc[k][0], _mm256_madd_epi16(_mm256_unpacklo_epi16(sl[k][0], sl[k][1]), _mm256_unpacklo_epi16(s_lo, s_lo)));
                acc[k][1] = _mm256_add_epi32(acc[k][1], _mm256_madd_epi16(_mm256_unpackhi_epi16(sl[k][0], sl[k][1]), _mm256_unpackhi_epi16(s_lo, s_lo)));
                acc[k][2] = _mm256_add_epi32(acc[k][2], _mm256_madd_epi16(_mm256_unpacklo_epi16(sh[k][0], sh[k][1]), _mm256_unpacklo_epi16(s_hi, s_hi)));
                acc[k][3] = _mm256_add_epi32(acc[k][3], _mm256_madd_epi16(_mm256_unpackhi_epi16(sh[k][0], sh[k][1]), _mm256_unpackhi_epi16(s_hi, s_hi)));
            }
        }
        const __m256 dy = _mm256_set1_ps(y[b].d);
        for (int k = 0; k < NT; ++k) {
            for (int j = 0; j < 4; ++j) {
                const __m256 dx = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (w[(size_t) k * nb + b].d + 8 * j)));
                accf[k][j] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dy), _mm256_cvtepi32_ps(acc[k][j]), accf[k][j]);
            }
        }
    }
    for (int k = 0; k < NT; ++k) { lut_out32(accf[k], out + 32 * k); }
}
static void lut3_dot32(const lut3_block * w, int nb, const block_q8_K * y, const uint8_t * tab, float * out) { lut3_dot<1, false>(w, nb, y, tab, out); }

// ================= rounded tables (lossy): the table entries are the sums / products divided by a per-sub-block scale and rounded to a few bits, so one
// table and one byte accumulator do where the exact kernels need two (IQ1_S) or three (IQ3_S) part tables. The repacked weights are the exact kernels'.
// Not bit-exact: for a switch, judged by perplexity. The error of the result is measured in tests/test-lut-matvec-fork.cpp (variants i8*).
// scale of a sub-block whose values span lim, for entries up to qmax: entry = round(v * m / 32768), v ~ entry * (32768 / m); exact (m ~ 1) when lim <= qmax
static inline int lutq_mul(int lim, int qmax, float * s) {
    const int m = lim <= qmax ? 32767 : (int) ((int64_t) qmax * 32768 / lim);
    *s = lim <= qmax ? 1.0f : 32768.0f / (float) m;
    return m;
}

// IQ1_S: per block 64 groups * 16 bytes (entry = (subset sum - the group's lowest sum) / s in 0..31: 8 groups add up in a byte, and a row's + and -
// planes both take 8 entries, so the offsets cancel in their difference), then the 8 sub-block scales s as floats.
static const size_t lut1q_tab_bytes = 64 * 16 + 8 * sizeof(float);
static void lut1q_tables(const block_q8_K * y, int b0, int b1, uint8_t * tab) {
    __m256i mask[4];
    for (int k = 0; k < 4; ++k) {
        int16_t m[16];
        for (int e = 0; e < 16; ++e) { m[e] = (e >> k) & 1 ? -1 : 0; }
        mask[k] = _mm256_loadu_si256((const __m256i *) m);
    }
    for (int b = b0; b < b1; ++b) {
        uint8_t * tb = tab + lut1q_tab_bytes * b;
        for (int sb = 0; sb < 8; ++sb) {
            int mn[8], range = 0;
            for (int g = 0; g < 8; ++g) {
                const int8_t * a = y[b].qs + 32 * sb + 4 * g;
                int lo = 0, hi = 0;
                for (int k = 0; k < 4; ++k) { lo += a[k] < 0 ? a[k] : 0; hi += a[k] > 0 ? a[k] : 0; }
                mn[g] = lo; range = hi - lo > range ? hi - lo : range;
            }
            float s;
            const __m256i m = _mm256_set1_epi16((short) lutq_mul(range, 31, &s));
            memcpy(tb + 64 * 16 + sizeof(float) * sb, &s, sizeof(float));
            for (int g = 0; g < 8; ++g) {
                const int8_t * a = y[b].qs + 32 * sb + 4 * g;
                __m256i v = _mm256_and_si256(_mm256_set1_epi16(a[0]), mask[0]);
                v = _mm256_add_epi16(v, _mm256_and_si256(_mm256_set1_epi16(a[1]), mask[1]));
                v = _mm256_add_epi16(v, _mm256_and_si256(_mm256_set1_epi16(a[2]), mask[2]));
                v = _mm256_add_epi16(v, _mm256_and_si256(_mm256_set1_epi16(a[3]), mask[3]));
                const __m256i e = _mm256_mulhrs_epi16(_mm256_sub_epi16(v, _mm256_set1_epi16((short) mn[g])), m);
                _mm_storeu_si128((__m128i *) (tb + 16 * (8 * sb + g)), _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_packus_epi16(e, e), 0xD8)));
            }
        }
    }
}

template <int NT>
static inline void lut1q_dot(const lut1_block * w, int nb, const block_q8_K * y, const uint8_t * tab, float * out) {
    const __m256i nib = _mm256_set1_epi8(15), z = _mm256_setzero_si256();
    const __m256i t_ls8 = _mm256_broadcastsi128_si256(_mm_setr_epi8(8, 24, 40, 56, 72, 88, 104, 120, 8, 24, 40, 56, 72, 88, 104, 120));
    const __m256i t_lsd = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15));
    __m256 accf[NT][4];
    for (int k = 0; k < NT; ++k) { for (int j = 0; j < 4; ++j) { accf[k][j] = _mm256_setzero_ps(); } }
    for (int b = 0; b < nb; ++b) {
        const uint8_t * tb = tab + lut1q_tab_bytes * b;
        __m256 accb[NT][4];
        for (int k = 0; k < NT; ++k) { for (int j = 0; j < 4; ++j) { accb[k][j] = _mm256_setzero_ps(); } }
        for (int sb = 0; sb < 8; ++sb) {
            __m256i p[NT], n[NT];
            for (int k = 0; k < NT; ++k) { p[k] = n[k] = z; }
            for (int g = 0; g < 8; ++g) {
                const __m256i t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (tb + 16 * (8 * sb + g))));
                for (int k = 0; k < NT; ++k) {
                    const __m256i ix = _mm256_loadu_si256((const __m256i *) w[(size_t) k * nb + b].idx[8 * sb + g]);
                    p[k] = _mm256_add_epi8(p[k], _mm256_shuffle_epi8(t0, _mm256_and_si256(ix, nib)));
                    n[k] = _mm256_add_epi8(n[k], _mm256_shuffle_epi8(t0, _mm256_and_si256(_mm256_srli_epi16(ix, 4), nib)));
                }
            }
            float s;
            memcpy(&s, tb + 64 * 16 + sizeof(float) * sb, sizeof(float));
            const __m256 sv = _mm256_set1_ps(s);
            // the shift term in units of s too, so one vpmaddwd does 8 ls * lsum + (ls delta) * bsum as in the exact kernel
            const __m256i bs = _mm256_set1_epi16((short) std::lrint((float) (y[b].bsums[2 * sb] + y[b].bsums[2 * sb + 1]) / s));
            for (int k = 0; k < NT; ++k) {
                const __m256i sl = _mm256_sub_epi16(_mm256_unpacklo_epi8(p[k], z), _mm256_unpacklo_epi8(n[k], z));
                const __m256i sh = _mm256_sub_epi16(_mm256_unpackhi_epi8(p[k], z), _mm256_unpackhi_epi8(n[k], z));
                const __m256i code = lut_nibbles32(w[(size_t) k * nb + b].sc[sb]);
                const __m256i a8 = _mm256_shuffle_epi8(t_ls8, code), d8 = _mm256_shuffle_epi8(t_lsd, code);
                const __m256i al = _mm256_unpacklo_epi8(a8, z), ah = _mm256_unpackhi_epi8(a8, z);
                const __m256i dl = _mm256_srai_epi16(_mm256_unpacklo_epi8(z, d8), 8), dh = _mm256_srai_epi16(_mm256_unpackhi_epi8(z, d8), 8);
                accb[k][0] = _mm256_fmadd_ps(sv, _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_unpacklo_epi16(sl, bs), _mm256_unpacklo_epi16(al, dl))), accb[k][0]);
                accb[k][1] = _mm256_fmadd_ps(sv, _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_unpackhi_epi16(sl, bs), _mm256_unpackhi_epi16(al, dl))), accb[k][1]);
                accb[k][2] = _mm256_fmadd_ps(sv, _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_unpacklo_epi16(sh, bs), _mm256_unpacklo_epi16(ah, dh))), accb[k][2]);
                accb[k][3] = _mm256_fmadd_ps(sv, _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_unpackhi_epi16(sh, bs), _mm256_unpackhi_epi16(ah, dh))), accb[k][3]);
            }
        }
        const __m256 dy = _mm256_set1_ps(y[b].d * 0.125f);
        for (int k = 0; k < NT; ++k) {
            for (int j = 0; j < 4; ++j) {
                const __m256 dx = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (w[(size_t) k * nb + b].d + 8 * j)));
                accf[k][j] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dy), accb[k][j], accf[k][j]);
            }
        }
    }
    for (int k = 0; k < NT; ++k) { lut_out32(accf[k], out + 32 * k); }
}

// IQ3_S: per block 256 activations * 16 bytes (entry = round(weight * activation / s), |entry| <= 127 / (2 Q): the 2 Q entries of Q index bytes add up
// in a byte before they are widened), then the 8 sub-block scales. Q = 1, 2, 4, 8: 6, 5, 4, 3 bits and sign.
static const size_t lut3q_tab_bytes = QK_K * 16 + 8 * sizeof(float);
template <int Q>
static void lut3q_tables(const block_q8_K * y, int b0, int b1, uint8_t * tab) {
    int16_t wv[16];
    for (int c = 0; c < 16; ++c) { wv[c] = (int16_t) ((c & 8 ? -1 : 1) * (2 * (c & 7) + 1)); }
    const __m256i w = _mm256_loadu_si256((const __m256i *) wv);
    for (int b = b0; b < b1; ++b) {
        uint8_t * tb = tab + lut3q_tab_bytes * b;
        for (int sb = 0; sb < 8; ++sb) {
            int amax = 0;
            for (int k = 0; k < 32; ++k) { const int a = std::abs((int) y[b].qs[32 * sb + k]); amax = a > amax ? a : amax; }
            float s;
            const __m256i m = _mm256_set1_epi16((short) lutq_mul(15 * amax, 127 / (2 * Q), &s));
            memcpy(tb + QK_K * 16 + sizeof(float) * sb, &s, sizeof(float));
            for (int k = 32 * sb; k < 32 * sb + 32; ++k) {
                const __m256i e = _mm256_mulhrs_epi16(_mm256_mullo_epi16(w, _mm256_set1_epi16(y[b].qs[k])), m);
                _mm_storeu_si128((__m128i *) (tb + 16 * k), _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_packs_epi16(e, e), 0xD8)));
            }
        }
    }
}

template <int NT, int Q>
static inline void lut3q_dot(const lut3_block * w, int nb, const block_q8_K * y, const uint8_t * tab, float * out) {
    const __m256i nib = _mm256_set1_epi8(15), z = _mm256_setzero_si256();
    const __m256i t_ls = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31));
    __m256 accf[NT][4];
    for (int k = 0; k < NT; ++k) { for (int j = 0; j < 4; ++j) { accf[k][j] = _mm256_setzero_ps(); } }
    for (int b = 0; b < nb; ++b) {
        const uint8_t * tb = tab + lut3q_tab_bytes * b;
        __m256 accb[NT][4];
        for (int k = 0; k < NT; ++k) { for (int j = 0; j < 4; ++j) { accb[k][j] = _mm256_setzero_ps(); } }
        for (int sb = 0; sb < 8; ++sb) {
            __m256i lo[NT], hi[NT], a8[NT];   // the sub-block's sums as int16: rows 0-7,16-23 and 8-15,24-31
            for (int k = 0; k < NT; ++k) { lo[k] = hi[k] = a8[k] = z; }
            for (int p = 0; p < 16; ++p) {
                const int pp = 16 * sb + p;
                const __m256i t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (tb + 16 * (2 * pp))));
                const __m256i t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (tb + 16 * (2 * pp + 1))));
                for (int k = 0; k < NT; ++k) {
                    const __m256i ix = _mm256_loadu_si256((const __m256i *) w[(size_t) k * nb + b].idx[pp]);
                    a8[k] = _mm256_add_epi8(a8[k], _mm256_add_epi8(_mm256_shuffle_epi8(t0, _mm256_and_si256(ix, nib)),
                                                                   _mm256_shuffle_epi8(t1, _mm256_and_si256(_mm256_srli_epi16(ix, 4), nib))));
                    if (p % Q == Q - 1) {
                        const __m256i sg = _mm256_cmpgt_epi8(z, a8[k]);
                        lo[k] = _mm256_add_epi16(lo[k], _mm256_unpacklo_epi8(a8[k], sg));
                        hi[k] = _mm256_add_epi16(hi[k], _mm256_unpackhi_epi8(a8[k], sg));
                        a8[k] = z;
                    }
                }
            }
            float s;
            memcpy(&s, tb + QK_K * 16 + sizeof(float) * sb, sizeof(float));
            const __m256 sv = _mm256_set1_ps(s);
            for (int k = 0; k < NT; ++k) {
                const __m256i s8 = _mm256_shuffle_epi8(t_ls, lut_nibbles32(w[(size_t) k * nb + b].sc[sb]));
                const __m256i s_lo = _mm256_unpacklo_epi8(s8, z), s_hi = _mm256_unpackhi_epi8(s8, z);
                accb[k][0] = _mm256_fmadd_ps(sv, _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_unpacklo_epi16(lo[k], z), _mm256_unpacklo_epi16(s_lo, z))), accb[k][0]);
                accb[k][1] = _mm256_fmadd_ps(sv, _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_unpackhi_epi16(lo[k], z), _mm256_unpackhi_epi16(s_lo, z))), accb[k][1]);
                accb[k][2] = _mm256_fmadd_ps(sv, _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_unpacklo_epi16(hi[k], z), _mm256_unpacklo_epi16(s_hi, z))), accb[k][2]);
                accb[k][3] = _mm256_fmadd_ps(sv, _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_unpackhi_epi16(hi[k], z), _mm256_unpackhi_epi16(s_hi, z))), accb[k][3]);
            }
        }
        const __m256 dy = _mm256_set1_ps(y[b].d);
        for (int k = 0; k < NT; ++k) {
            for (int j = 0; j < 4; ++j) {
                const __m256 dx = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (w[(size_t) k * nb + b].d + 8 * j)));
                accf[k][j] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dy), accb[k][j], accf[k][j]);
            }
        }
    }
    for (int k = 0; k < NT; ++k) { lut_out32(accf[k], out + 32 * k); }
}

// ================= codebook types (IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ4_XS): a weight is one of 16 signed values (4-bit code) times a sub-block scale,
// as IQ3_S above, but the products are larger than three byte parts over 16 weights hold. A config C names the split of a product v into P byte parts
// (P-1 parts of B bits, the rest signed) and how many weights a byte sum takes: S01 for the low parts and SH for the signed part (16, or 8 = the two
// weights of an index byte go to two byte sums). Parts 0 and 1 make the int16 L, the others the int16 H, and one vpmaddwd takes L * s + H * (s << 2B).
// lutc_fits() is the proof that no byte or int16 sum of a config overflows for any activation in -128..127; lutc_dot does not compile without it.
//   C::cb[16] codebook, C::mult factor on d, C::NS scales per block (8: per 32 weights, 16: per 16), C::SCB 4: scale code s is a nibble, scale 2s+1;
//   8: the scale itself as int8 (-32..31), C::DUP: the tables are stored twice (32 bytes) so that vpshufb reads them from memory.
template <typename C> constexpr bool lutc_fits() {
    int cmax = 0, cmin = 0;
    for (int c = 0; c < 16; ++c) { cmax = C::cb[c] > cmax ? C::cb[c] : cmax; cmin = C::cb[c] < cmin ? C::cb[c] : cmin; }
    // products with activations in C::YMIN..127 (-128, or -127: quantize_row_q8_K never gives -128)
    const int vmax = 127 * cmax > C::YMIN * cmin ? 127 * cmax : C::YMIN * cmin, vmin = C::YMIN * cmax < 127 * cmin ? C::YMIN * cmax : 127 * cmin;
    const int low = C::B * (C::P - 1), pmax = (1 << C::B) - 1, lb = C::P == 2 ? C::B : 2 * C::B;   // lb: the bits of L
    const int himax = vmax >> low, himin = -((-vmin + (1 << low) - 1) >> low);
    return (C::P == 2 || C::P == 3 || C::P == 4) && (C::S01 == 8 || C::S01 == 16) && (C::SH == 8 || C::SH == 16) && (C::NS == 8 || C::NS == 16)
        && pmax * C::S01 <= 255 && himax * C::SH <= 127 && himin * C::SH >= -128
        && (256 / C::NS) * ((1 << lb) - 1) <= 32767                                   // L over the weights of one scale
        && (256 / C::NS) * (((vmax > -vmin ? vmax : -vmin) >> lb) + 1) <= 32767       // H
        && (32 << lb) <= 32768;                                                       // s << lb, |s| <= 32 (only -32 reaches it)
}
#define LUTC_SIGNED(a, b, c, d, e, f, g, h) { a, b, c, d, e, f, g, h, -(a), -(b), -(c), -(d), -(e), -(f), -(g), -(h) }
// IQ3_XXS: magnitudes 4, 12, .., 52, 62 (code = magnitude >> 3), here halved
template <int B_, int P_, int S01_, int SH_, bool DUP_> struct lutc_iq3xxs {
    static constexpr int B = B_, P = P_, S01 = S01_, SH = SH_, NS = 8, SCB = 4; static constexpr bool DUP = DUP_, MIN = false; static constexpr int YMIN = -128; static constexpr float mult = 0.5f;
    static constexpr int16_t cb[16] = LUTC_SIGNED(2, 6, 10, 14, 18, 22, 26, 31);
};
// IQ2_XXS (NS 8), IQ2_XS and IQ2_S (NS 16): magnitudes 8, 25, 43
template <int NS_, int B_, int P_, int S01_, int SH_, bool DUP_> struct lutc_iq2 {
    static constexpr int B = B_, P = P_, S01 = S01_, SH = SH_, NS = NS_, SCB = 4; static constexpr bool DUP = DUP_, MIN = false; static constexpr int YMIN = -128; static constexpr float mult = 0.125f;
    static constexpr int16_t cb[16] = LUTC_SIGNED(8, 25, 43, 0, 0, 0, 0, 0);
};
template <int B_, int P_, int S01_, int SH_, bool DUP_> struct lutc_iq4xs {
    static constexpr int B = B_, P = P_, S01 = S01_, SH = SH_, NS = 8, SCB = 8; static constexpr bool DUP = DUP_, MIN = false; static constexpr int YMIN = -128; static constexpr float mult = 1.0f;
    static constexpr int16_t cb[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };   // kvalues_iq4nl
};
// Q3_K: q - 4 or q (q in 0..3) times a 6-bit scale - 32 per 16 weights; code = q | high bit << 2. Two parts (P 2) hold the products only for
// activations from -127, which is what quantize_row_q8_K gives (an activation of -128 would overflow the high byte sum).
template <int B_, int P_, int S01_, int SH_, bool DUP_> struct lutc_q3k {
    static constexpr int B = B_, P = P_, S01 = S01_, SH = SH_, NS = 16, SCB = 8; static constexpr bool DUP = DUP_, MIN = false; static constexpr int YMIN = P_ == 2 ? -127 : -128; static constexpr float mult = 1.0f;
    static constexpr int16_t cb[16] = { -4, -3, -2, -1, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0 };
};
// Q2_K: d * scale * q - dmin * min, q in 0..3, a 4-bit scale and a 4-bit min per 16 weights. C::MIN: the block also holds the mins and dmin, and a
// row's min term is the sum of min * (the 16 activations' sum, bsums of Q8_K) over the 16 halves.
template <int B_, int P_, int S01_, int SH_, bool DUP_> struct lutc_q2k {
    static constexpr int B = B_, P = P_, S01 = S01_, SH = SH_, NS = 16, SCB = 8; static constexpr bool DUP = DUP_, MIN = true; static constexpr int YMIN = -128; static constexpr float mult = 1.0f;
    static constexpr int16_t cb[16] = { 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
};

template <bool MIN> struct lutc_min_part {};
template <> struct lutc_min_part<true> {
    uint8_t  mn[16][32];                            // min of row r for each 16 weights
    uint16_t dmin[32];                              // as d
};
template <typename C> struct lutc_block : lutc_min_part<C::MIN> {
    uint8_t  idx[128][32];                          // weights 2p and 2p+1 of row r: code of 2p in the low nibble
    uint8_t  sc[C::NS][C::SCB == 4 ? 16 : 32];      // scale of row r: nibble r%2 of byte r/2, or byte r
    uint16_t d[32];
};
template <typename C> static constexpr size_t lutc_tab_bytes = (size_t) QK_K * 16 * C::P * (C::DUP ? 2 : 1);   // per block of 256 activations

template <typename C> static void lutc_tables(const block_q8_K * y, int b0, int b1, uint8_t * tab) {
    const __m256i w = _mm256_loadu_si256((const __m256i *) C::cb), m = _mm256_set1_epi16((1 << C::B) - 1);
    const int ts = C::DUP ? 32 : 16;
    for (int b = b0; b < b1; ++b) {
        for (int k = 0; k < QK_K; ++k) {
            const __m256i v = _mm256_mullo_epi16(w, _mm256_set1_epi16(y[b].qs[k]));
            uint8_t * t = tab + (size_t) ts * C::P * ((size_t) QK_K * b + k);
            for (int j = 0; j < C::P; ++j) {
                const __m256i part = j < C::P - 1 ? _mm256_and_si256(_mm256_srli_epi16(v, C::B * j), m) : _mm256_srai_epi16(v, C::B * j);
                const __m128i p8 = _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_packs_epi16(part, part), 0xD8));
                _mm_storeu_si128((__m128i *) (t + ts * j), p8);
                if (C::DUP) { _mm_storeu_si128((__m128i *) (t + ts * j + 16), p8); }
            }
        }
    }
}

// dec(block, code[256], sc[NS]): the 4-bit codes and the scale codes of one ggml block
template <typename BLK> static inline uint16_t lutc_d(const BLK & xb) { return xb.d; }
static inline uint16_t lutc_d(const block_q2_K & xb) { return xb.data.data.d; }
template <typename C, typename BLK, typename DEC> static inline void lutc_repack_with(const BLK * x, int row_blocks, lutc_block<C> * out, DEC dec) {
    for (int b = 0; b < row_blocks; ++b) {
        lutc_block<C> & o = out[b];
        memset(o.sc, 0, sizeof(o.sc));
        for (int r = 0; r < 32; ++r) {
            const BLK & xb = x[(size_t) r * row_blocks + b];
            uint8_t code[QK_K]; int8_t sc[16];
            dec(xb, code, sc);
            for (int p = 0; p < 128; ++p) { o.idx[p][r] = (uint8_t) (code[2 * p] | code[2 * p + 1] << 4); }
            for (int i = 0; i < C::NS; ++i) {
                if (C::SCB == 4) { o.sc[i][r / 2] |= (uint8_t) (sc[i] << (4 * (r % 2))); } else { o.sc[i][r] = (uint8_t) sc[i]; }
            }
        }
        for (int l = 0; l < 32; ++l) { o.d[l] = lutc_d(x[(size_t) lane_row[l] * row_blocks + b]); }
    }
}
// a grid entry's 8 (or 4) magnitudes with their sign bits -> codes; MAGC: magnitude -> code
#define LUTC_IQ2_CODE(mag) ((mag) == 8 ? 0 : (mag) == 25 ? 1 : 2)
template <typename C> static void lutc_repack_iq3_xxs(const block_iq3_xxs * x, int row_blocks, lutc_block<C> * out) {
    lutc_repack_with<C>(x, row_blocks, out, [](const block_iq3_xxs & xb, uint8_t * code, int8_t * sc) {
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t aux; memcpy(&aux, xb.qs + QK_K / 4 + 4 * ib, 4);
            sc[ib] = (int8_t) (aux >> 28);
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs[(aux >> 7 * l) & 127];
                for (int j = 0; j < 8; ++j) {
                    const int mag = (iq3xxs_grid[xb.qs[8 * ib + 2 * l + j / 4]] >> (8 * (j % 4))) & 255;
                    code[32 * ib + 8 * l + j] = (uint8_t) (mag >> 3 | ((signs >> j) & 1) << 3);
                }
            }
        }
    });
}
template <typename C> static void lutc_repack_iq2_xxs(const block_iq2_xxs * x, int row_blocks, lutc_block<C> * out) {
    lutc_repack_with<C>(x, row_blocks, out, [](const block_iq2_xxs & xb, uint8_t * code, int8_t * sc) {
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t aux[2]; memcpy(aux, xb.qs + 4 * ib, 8);
            for (int i = 0; i < C::NS / 8; ++i) { sc[ib * (C::NS / 8) + i] = (int8_t) (aux[1] >> 28); }
            for (int l = 0; l < 4; ++l) {
                const uint64_t grid = iq2xxs_grid[(aux[0] >> 8 * l) & 255];
                const uint8_t signs = ksigns_iq2xs[(aux[1] >> 7 * l) & 127];
                for (int j = 0; j < 8; ++j) { const int mag = (int) ((grid >> 8 * j) & 255); code[32 * ib + 8 * l + j] = (uint8_t) (LUTC_IQ2_CODE(mag) | ((signs >> j) & 1) << 3); }
            }
        }
    });
}
template <typename C> static void lutc_repack_iq2_xs(const block_iq2_xs * x, int row_blocks, lutc_block<C> * out) {
    lutc_repack_with<C>(x, row_blocks, out, [](const block_iq2_xs & xb, uint8_t * code, int8_t * sc) {
        for (int ib = 0; ib < 8; ++ib) {
            sc[2 * ib] = (int8_t) (xb.scales[ib] & 15); sc[2 * ib + 1] = (int8_t) (xb.scales[ib] >> 4);
            for (int l = 0; l < 4; ++l) {
                const uint64_t grid = iq2xs_grid[xb.qs[4 * ib + l] & 511];
                const uint8_t signs = ksigns_iq2xs[xb.qs[4 * ib + l] >> 9];
                for (int j = 0; j < 8; ++j) { const int mag = (int) ((grid >> 8 * j) & 255); code[32 * ib + 8 * l + j] = (uint8_t) (LUTC_IQ2_CODE(mag) | ((signs >> j) & 1) << 3); }
            }
        }
    });
}
template <typename C> static void lutc_repack_iq2_s(const block_iq2_s * x, int row_blocks, lutc_block<C> * out) {
    lutc_repack_with<C>(x, row_blocks, out, [](const block_iq2_s & xb, uint8_t * code, int8_t * sc) {
        for (int ib = 0; ib < 8; ++ib) {
            sc[2 * ib] = (int8_t) (xb.scales[ib] & 15); sc[2 * ib + 1] = (int8_t) (xb.scales[ib] >> 4);
            for (int l = 0; l < 4; ++l) {
                const uint64_t grid = iq2s_grid[xb.qs[4 * ib + l] | ((xb.qh[ib] << (8 - 2 * l)) & 0x300)];
                const uint8_t signs = xb.qs[QK_K / 8 + 4 * ib + l];
                for (int j = 0; j < 8; ++j) { const int mag = (int) ((grid >> 8 * j) & 255); code[32 * ib + 8 * l + j] = (uint8_t) (LUTC_IQ2_CODE(mag) | ((signs >> j) & 1) << 3); }
            }
        }
    });
}
template <typename C> static void lutc_repack_iq4_xs(const block_iq4_xs * x, int row_blocks, lutc_block<C> * out) {
    lutc_repack_with<C>(x, row_blocks, out, [](const block_iq4_xs & xb, uint8_t * code, int8_t * sc) {
        for (int k = 0; k < QK_K; ++k) { code[k] = (uint8_t) ((xb.qs[16 * (k / 32) + k % 16] >> (4 * ((k / 16) % 2))) & 15); }   // low nibbles: the first 16 weights of 32
        for (int ib = 0; ib < 8; ++ib) { sc[ib] = (int8_t) ((((xb.scales_l[ib / 2] >> (4 * (ib % 2))) & 15) | (((xb.scales_h >> (2 * ib)) & 3) << 4)) - 32); }
    });
}
template <typename C> static void lutc_repack_q3_K(const block_q3_K * x, int row_blocks, lutc_block<C> * out) {
    lutc_repack_with<C>(x, row_blocks, out, [](const block_q3_K & xb, uint8_t * code, int8_t * sc) {
        for (int k = 0; k < QK_K; ++k) {   // as dequantize_row_q3_K: 2 bits of qs byte 32 * (k / 128) + k % 32, the high bit is bit k / 32 of hmask byte k % 32
            const int q = (xb.qs[32 * (k / 128) + k % 32] >> (2 * ((k / 32) % 4))) & 3, h = (xb.hmask[k % 32] >> (k / 32)) & 1;
            code[k] = (uint8_t) (q | h << 2);
        }
        uint32_t aux[4];
        memcpy(aux, xb.scales, 12);
        const uint32_t tmp = aux[2], kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        for (int i = 0; i < 16; ++i) { sc[i] = (int8_t) (((const uint8_t *) aux)[i] - 32); }
    });
}
template <typename C> static void lutc_q2k_min(const block_q2_K * x, int row_blocks, lutc_block<C> * out) {
    for (int b = 0; b < row_blocks; ++b) {
        for (int r = 0; r < 32; ++r) { for (int i = 0; i < 16; ++i) { out[b].mn[i][r] = (uint8_t) (x[(size_t) r * row_blocks + b].scales[i] >> 4); } }
        for (int l = 0; l < 32; ++l) { out[b].dmin[l] = x[(size_t) lane_row[l] * row_blocks + b].data.data.dmin; }
    }
}
template <typename C> static void lutc_repack_q2_K(const block_q2_K * x, int row_blocks, lutc_block<C> * out) {
    lutc_repack_with<C>(x, row_blocks, out, [](const block_q2_K & xb, uint8_t * code, int8_t * sc) {
        for (int k = 0; k < QK_K; ++k) { code[k] = (uint8_t) ((xb.qs[32 * (k / 128) + k % 32] >> (2 * ((k / 32) % 4))) & 3); }
        for (int i = 0; i < 16; ++i) { sc[i] = (int8_t) (xb.scales[i] & 15); }
    });
    lutc_q2k_min(x, row_blocks, out);
}

// The codebook repacks by table / by vector: dec(block, pk[128], sc[NS]) gives a row's 128 index bytes (two codes each) at once.
template <typename C, typename BLK, typename DEC> static inline void lutc_repack_pk(const BLK * x, int row_blocks, lutc_block<C> * out, DEC dec) {
    for (int b = 0; b < row_blocks; ++b) {
        lutc_block<C> & o = out[b];
        memset(o.sc, 0, sizeof(o.sc));
        for (int r = 0; r < 32; ++r) {
            const BLK & xb = x[(size_t) r * row_blocks + b];
            uint8_t pk[128]; int8_t sc[16];
            dec(xb, pk, sc);
            for (int p = 0; p < 128; ++p) { o.idx[p][r] = pk[p]; }
            for (int i = 0; i < C::NS; ++i) {
                if (C::SCB == 4) { o.sc[i][r / 2] |= (uint8_t) (sc[i] << (4 * (r % 2))); } else { o.sc[i][r] = (uint8_t) sc[i]; }
            }
        }
        for (int l = 0; l < 32; ++l) { o.d[l] = lutc_d(x[(size_t) lane_row[l] * row_blocks + b]); }
    }
}
static inline int lutc_iq2_code(int mag) { return LUTC_IQ2_CODE(mag); }
template <typename C> static void lutc_repack_iq3_xxs_fast(const block_iq3_xxs * x, int row_blocks, lutc_block<C> * out) {
    static uint16_t tg[256];
    static const uint16_t * const T = lut_grid_tab(tg, iq3xxs_grid, 256, [](int mag) { return mag >> 3; });
    static const uint32_t * const S = lut_sign_tab();
    lutc_repack_pk<C>(x, row_blocks, out, [](const block_iq3_xxs & xb, uint8_t * pk, int8_t * sc) {
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t aux; memcpy(&aux, xb.qs + QK_K / 4 + 4 * ib, 4);
            sc[ib] = (int8_t) (aux >> 28);
            for (int l = 0; l < 4; ++l) {
                const uint32_t v = (uint32_t) T[xb.qs[8 * ib + 2 * l]] | (uint32_t) T[xb.qs[8 * ib + 2 * l + 1]] << 16 | S[ksigns_iq2xs[(aux >> 7 * l) & 127]];
                memcpy(pk + 16 * ib + 4 * l, &v, 4);
            }
        }
    });
}
template <typename C> static void lutc_repack_iq2_xxs_fast(const block_iq2_xxs * x, int row_blocks, lutc_block<C> * out) {
    static uint32_t tg[256];
    static const uint32_t * const T = lut_grid_tab(tg, iq2xxs_grid, 256, lutc_iq2_code);
    static const uint32_t * const S = lut_sign_tab();
    lutc_repack_pk<C>(x, row_blocks, out, [](const block_iq2_xxs & xb, uint8_t * pk, int8_t * sc) {
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t aux[2]; memcpy(aux, xb.qs + 4 * ib, 8);
            for (int i = 0; i < C::NS / 8; ++i) { sc[ib * (C::NS / 8) + i] = (int8_t) (aux[1] >> 28); }
            for (int l = 0; l < 4; ++l) { const uint32_t v = T[(aux[0] >> 8 * l) & 255] | S[ksigns_iq2xs[(aux[1] >> 7 * l) & 127]]; memcpy(pk + 16 * ib + 4 * l, &v, 4); }
        }
    });
}
template <typename C> static void lutc_repack_iq2_xs_fast(const block_iq2_xs * x, int row_blocks, lutc_block<C> * out) {
    static uint32_t tg[512];
    static const uint32_t * const T = lut_grid_tab(tg, iq2xs_grid, 512, lutc_iq2_code);
    static const uint32_t * const S = lut_sign_tab();
    lutc_repack_pk<C>(x, row_blocks, out, [](const block_iq2_xs & xb, uint8_t * pk, int8_t * sc) {
        for (int ib = 0; ib < 8; ++ib) {
            sc[2 * ib] = (int8_t) (xb.scales[ib] & 15); sc[2 * ib + 1] = (int8_t) (xb.scales[ib] >> 4);
            for (int l = 0; l < 4; ++l) { const uint32_t v = T[xb.qs[4 * ib + l] & 511] | S[ksigns_iq2xs[xb.qs[4 * ib + l] >> 9]]; memcpy(pk + 16 * ib + 4 * l, &v, 4); }
        }
    });
}
template <typename C> static void lutc_repack_iq2_s_fast(const block_iq2_s * x, int row_blocks, lutc_block<C> * out) {
    static uint32_t tg[1024];
    static const uint32_t * const T = lut_grid_tab(tg, iq2s_grid, 1024, lutc_iq2_code);
    static const uint32_t * const S = lut_sign_tab();
    lutc_repack_pk<C>(x, row_blocks, out, [](const block_iq2_s & xb, uint8_t * pk, int8_t * sc) {
        for (int ib = 0; ib < 8; ++ib) {
            sc[2 * ib] = (int8_t) (xb.scales[ib] & 15); sc[2 * ib + 1] = (int8_t) (xb.scales[ib] >> 4);
            for (int l = 0; l < 4; ++l) {
                const uint32_t v = T[xb.qs[4 * ib + l] | ((xb.qh[ib] << (8 - 2 * l)) & 0x300)] | S[xb.qs[QK_K / 8 + 4 * ib + l]];
                memcpy(pk + 16 * ib + 4 * l, &v, 4);
            }
        }
    });
}
// 32 code bytes (values 0..15) -> their 16 index bytes
static inline void lutc_pair32(__m256i code, uint8_t * pk) {
    const __m256i w = _mm256_maddubs_epi16(code, _mm256_set1_epi16(0x1001));   // code[2i] + 16 * code[2i + 1]
    const __m256i b = _mm256_permute4x64_epi64(_mm256_packus_epi16(w, w), 0xD8);
    _mm_storeu_si128((__m128i *) pk, _mm256_castsi256_si128(b));
}
template <typename C> static void lutc_repack_iq4_xs_fast(const block_iq4_xs * x, int row_blocks, lutc_block<C> * out) {
    lutc_repack_pk<C>(x, row_blocks, out, [](const block_iq4_xs & xb, uint8_t * pk, int8_t * sc) {
        const __m128i m = _mm_set1_epi8(15);
        for (int ib = 0; ib < 8; ++ib) {   // low nibbles: the first 16 weights of 32
            const __m128i q = _mm_loadu_si128((const __m128i *) (xb.qs + 16 * ib));
            lutc_pair32(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q, 4), m), _mm_and_si128(q, m)), pk + 16 * ib);
            sc[ib] = (int8_t) ((((xb.scales_l[ib / 2] >> (4 * (ib % 2))) & 15) | (((xb.scales_h >> (2 * ib)) & 3) << 4)) - 32);
        }
    });
}
// the 2-bit fields j (0..7) of the 64 qs bytes of a Q3_K / Q2_K block: the 32 weights 32j..32j+31
static inline __m256i lutc_k_q2(const uint8_t * qs, int j) {
    return _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *) (qs + 32 * (j / 4))), 2 * (j % 4)), _mm256_set1_epi8(3));
}
template <typename C> static void lutc_repack_q3_K_fast(const block_q3_K * x, int row_blocks, lutc_block<C> * out) {
    lutc_repack_pk<C>(x, row_blocks, out, [](const block_q3_K & xb, uint8_t * pk, int8_t * sc) {
        const __m256i hm = _mm256_loadu_si256((const __m256i *) xb.hmask);
        for (int j = 0; j < 8; ++j) {
            const __m256i h = _mm256_and_si256(_mm256_srli_epi16(hm, j), _mm256_set1_epi8(1));
            lutc_pair32(_mm256_or_si256(lutc_k_q2(xb.qs, j), _mm256_slli_epi16(h, 2)), pk + 16 * j);
        }
        uint32_t aux[4];
        memcpy(aux, xb.scales, 12);
        const uint32_t tmp = aux[2], kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        for (int i = 0; i < 16; ++i) { sc[i] = (int8_t) (((const uint8_t *) aux)[i] - 32); }
    });
}
template <typename C> static void lutc_repack_q2_K_fast(const block_q2_K * x, int row_blocks, lutc_block<C> * out) {
    lutc_repack_pk<C>(x, row_blocks, out, [](const block_q2_K & xb, uint8_t * pk, int8_t * sc) {
        for (int j = 0; j < 8; ++j) { lutc_pair32(lutc_k_q2(xb.qs, j), pk + 16 * j); }
        for (int i = 0; i < 16; ++i) { sc[i] = (int8_t) (xb.scales[i] & 15); }
    });
    lutc_q2k_min(x, row_blocks, out);
}

// NT batches of 32 rows at once (batch k at w + k * nb); PF: the index rows of the next block are prefetched
template <typename C, int NT, bool PF>
static inline void lutc_dot(const lutc_block<C> * w, int nb, const block_q8_K * y, const uint8_t * tab, float * out) {
    static_assert(lutc_fits<C>(), "a byte or int16 sum of this config can overflow");
    enum { P = C::P, B = C::B, TS = C::DUP ? 32 : 16, TB = P * TS, X01 = C::S01 == 8, XH = C::SH == 8, HSC = C::NS == 16 };
    const __m256i nib = _mm256_set1_epi8(15), z = _mm256_setzero_si256();
    const __m256i t_ls = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31));
    __m256 accf[NT][4];
    for (int k = 0; k < NT; ++k) { for (int j = 0; j < 4; ++j) { accf[k][j] = _mm256_setzero_ps(); } }
    for (int b = 0; b < nb; ++b) {
        __m256i acc[NT][4];
        for (int k = 0; k < NT; ++k) { for (int j = 0; j < 4; ++j) { acc[k][j] = z; } }
        for (int sb = 0; sb < 8; ++sb) {
            __m256i L[NT][2], H[NT][2];   // int16 per row: [0] rows 0-7,16-23, [1] rows 8-15,24-31
            for (int h = 0; h < 2; ++h) {
                __m256i a[NT][P][2];      // byte sums per part; [1]: the second weight of an index byte where a sum takes only 8 weights
                for (int k = 0; k < NT; ++k) {
                    for (int j = 0; j < P; ++j) { a[k][j][0] = a[k][j][1] = z; }
                    if (PF && b + 1 < nb) {
                        const char * nx = (const char *) w[(size_t) k * nb + b + 1].idx[16 * sb + 8 * h];
                        _mm_prefetch(nx, _MM_HINT_T0); _mm_prefetch(nx + 64, _MM_HINT_T0); _mm_prefetch(nx + 128, _MM_HINT_T0); _mm_prefetch(nx + 192, _MM_HINT_T0);
                    }
                }
                for (int p = 0; p < 8; ++p) {
                    const int pp = 16 * sb + 8 * h + p;
                    const uint8_t * t = tab + (size_t) TB * ((size_t) QK_K * b + 2 * pp);
                    __m256i tt[2][P];
                    for (int i = 0; i < 2; ++i) {
                        for (int j = 0; j < P; ++j) {
                            tt[i][j] = C::DUP ? _mm256_loadu_si256((const __m256i *) (t + TB * i + TS * j))
                                              : _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (t + TB * i + TS * j)));
                        }
                    }
                    for (int k = 0; k < NT; ++k) {
                        const __m256i ix = _mm256_loadu_si256((const __m256i *) w[(size_t) k * nb + b].idx[pp]);
                        const __m256i c0 = _mm256_and_si256(ix, nib), c1 = _mm256_and_si256(_mm256_srli_epi16(ix, 4), nib);
                        for (int j = 0; j < P; ++j) {
                            const int y1 = j < P - 1 ? X01 : XH;
                            a[k][j][0]  = _mm256_add_epi8(a[k][j][0],  _mm256_shuffle_epi8(tt[0][j], c0));
                            a[k][j][y1] = _mm256_add_epi8(a[k][j][y1], _mm256_shuffle_epi8(tt[1][j], c1));
                        }
                    }
                }
                for (int k = 0; k < NT; ++k) {
                    for (int hl = 0; hl < 2; ++hl) {
                        __m256i u[P];   // the parts as int16
                        for (int j = 0; j < P; ++j) {
                            const bool sg = j == P - 1, two = sg ? XH : X01;
                            __m256i v = z;
                            for (int i = 0; i <= (two ? 1 : 0); ++i) {
                                const __m256i e = sg ? _mm256_srai_epi16(hl ? _mm256_unpackhi_epi8(z, a[k][j][i]) : _mm256_unpacklo_epi8(z, a[k][j][i]), 8)
                                                     : (hl ? _mm256_unpackhi_epi8(a[k][j][i], z) : _mm256_unpacklo_epi8(a[k][j][i], z));
                                v = _mm256_add_epi16(v, e);
                            }
                            u[j] = v;
                        }
                        const __m256i l = P == 2 ? u[0] : _mm256_add_epi16(u[0], _mm256_slli_epi16(u[1], B));
                        const __m256i hh = P == 2 ? u[1] : P == 3 ? u[2] : _mm256_add_epi16(u[2], _mm256_slli_epi16(u[P - 1], B));
                        if (!HSC && h == 1) { L[k][hl] = _mm256_add_epi16(L[k][hl], l); H[k][hl] = _mm256_add_epi16(H[k][hl], hh); }
                        else                { L[k][hl] = l; H[k][hl] = hh; }
                    }
                }
                if (HSC || h == 1) {
                    for (int k = 0; k < NT; ++k) {
                        const uint8_t * scp = w[(size_t) k * nb + b].sc[HSC ? 2 * sb + h : sb];
                        __m256i s[2];
                        if (C::SCB == 4) {
                            const __m256i s8 = _mm256_shuffle_epi8(t_ls, lut_nibbles32(scp));
                            s[0] = _mm256_unpacklo_epi8(s8, z); s[1] = _mm256_unpackhi_epi8(s8, z);
                        } else {
                            const __m256i s8 = _mm256_loadu_si256((const __m256i *) scp);
                            s[0] = _mm256_srai_epi16(_mm256_unpacklo_epi8(z, s8), 8); s[1] = _mm256_srai_epi16(_mm256_unpackhi_epi8(z, s8), 8);
                        }
                        for (int hl = 0; hl < 2; ++hl) {
                            const __m256i sH = _mm256_slli_epi16(s[hl], P == 2 ? B : 2 * B);
                            acc[k][2 * hl]     = _mm256_add_epi32(acc[k][2 * hl],     _mm256_madd_epi16(_mm256_unpacklo_epi16(L[k][hl], H[k][hl]), _mm256_unpacklo_epi16(s[hl], sH)));
                            acc[k][2 * hl + 1] = _mm256_add_epi32(acc[k][2 * hl + 1], _mm256_madd_epi16(_mm256_unpackhi_epi16(L[k][hl], H[k][hl]), _mm256_unpackhi_epi16(s[hl], sH)));
                        }
                    }
                }
            }
        }
        if constexpr (C::MIN) {
            for (int k = 0; k < NT; ++k) {
                const lutc_block<C> & wb = w[(size_t) k * nb + b];
                __m256i am[4] = { z, z, z, z };
                for (int i = 0; i < 16; ++i) {
                    const __m256i mb = _mm256_loadu_si256((const __m256i *) wb.mn[i]), bs = _mm256_set1_epi16(y[b].bsums[i]);
                    const __m256i m0 = _mm256_unpacklo_epi8(mb, z), m1 = _mm256_unpackhi_epi8(mb, z);
                    am[0] = _mm256_add_epi32(am[0], _mm256_madd_epi16(_mm256_unpacklo_epi16(m0, z), bs));
                    am[1] = _mm256_add_epi32(am[1], _mm256_madd_epi16(_mm256_unpackhi_epi16(m0, z), bs));
                    am[2] = _mm256_add_epi32(am[2], _mm256_madd_epi16(_mm256_unpacklo_epi16(m1, z), bs));
                    am[3] = _mm256_add_epi32(am[3], _mm256_madd_epi16(_mm256_unpackhi_epi16(m1, z), bs));
                }
                for (int j = 0; j < 4; ++j) {
                    const __m256 dm = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (wb.dmin + 8 * j)));
                    accf[k][j] = _mm256_fnmadd_ps(_mm256_mul_ps(dm, _mm256_set1_ps(y[b].d)), _mm256_cvtepi32_ps(am[j]), accf[k][j]);
                }
            }
        }
        const __m256 dy = _mm256_set1_ps(y[b].d * C::mult);
        for (int k = 0; k < NT; ++k) {
            for (int j = 0; j < 4; ++j) {
                const __m256 dx = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (w[(size_t) k * nb + b].d + 8 * j)));
                accf[k][j] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dy), _mm256_cvtepi32_ps(acc[k][j]), accf[k][j]);
            }
        }
    }
    for (int k = 0; k < NT; ++k) { lut_out32(accf[k], out + 32 * k); }
}

// ================= IQ1_M: the planes and the subset-sum tables of IQ1_S (lut1_tables), but a 3-bit scale per 16 weights, a shift sign per 8 weights and
// no d (an fp16 scale per block in the top nibbles of scales). The shift term of 16 weights is +-sum8 +-sum8 of its two 8-activation sums: a row's four
// shift signs of a sub-block are one nibble, and per 16 activations a 16-entry table (low byte, high byte: -2048..2032) gives the term from that nibble.
// Per block 64 * 32 bytes of lut1_tables and then 16 * 32 bytes of shift tables. Repacked 2.31 bits per weight (IQ1_M 1.75).
static const size_t lut1m_tab_bytes = 64 * 32 + 16 * 32;
static void lut1m_tables(const block_q8_K * y, int b0, int b1, uint8_t * tab) {
    for (int b = b0; b < b1; ++b) {
        uint8_t * tb = tab + lut1m_tab_bytes * b;
        uint8_t tmp[64 * 32];
        lut1_tables(y + b, 0, 1, tmp);
        memcpy(tb, tmp, sizeof(tmp));
        for (int h = 0; h < 16; ++h) {
            int s8[2] = { 0, 0 };
            for (int k = 0; k < 16; ++k) { s8[k / 8] += y[b].qs[16 * h + k]; }
            for (int c = 0; c < 16; ++c) {   // nibble: bit l = the shift of octet l of the sub-block is negative; this half's octets are 2 * (h % 2) and the next
                const int c2 = (c >> (2 * (h % 2))) & 3;
                const int v = (c2 & 1 ? -s8[0] : s8[0]) + (c2 & 2 ? -s8[1] : s8[1]);
                tb[64 * 32 + 32 * h + c] = (uint8_t) (v & 255); tb[64 * 32 + 32 * h + 16 + c] = (uint8_t) (v >> 8);
            }
        }
    }
}
struct lut1m_block {
    uint8_t  idx[64][32];   // group g, row r: plane +1 in the low nibble, plane -1 in the high one
    uint8_t  sc[16][16];    // 16 weights, row r: nibble = 3-bit scale
    uint8_t  dl[8][16];     // sub-block, row r: nibble = the four shift signs
    uint16_t d[32];         // lane l: fp16 scale of row lane_row[l]
};
static inline uint16_t lut1m_d(const block_iq1_m & xb) {
    uint16_t sc[4]; memcpy(sc, xb.scales, 8);
    return (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
}
static void lut1m_repack(const block_iq1_m * x, int row_blocks, lut1m_block * out) {
    for (int b = 0; b < row_blocks; ++b) {
        lut1m_block & o = out[b];
        memset(o.sc, 0, sizeof(o.sc)); memset(o.dl, 0, sizeof(o.dl));
        for (int r = 0; r < 32; ++r) {
            const block_iq1_m & xb = x[(size_t) r * row_blocks + b];
            uint16_t sc[4]; memcpy(sc, xb.scales, 8);
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t * qh = xb.qh + 2 * ib;
                for (int h = 0; h < 2; ++h) { o.sc[2 * ib + h][r / 2] |= (uint8_t) (((sc[ib / 2] >> (6 * (ib % 2) + 3 * h)) & 7) << (4 * (r % 2))); }
                const int dn = ((qh[0] >> 3) & 1) | ((qh[0] >> 7) & 1) << 1 | ((qh[1] >> 3) & 1) << 2 | ((qh[1] >> 7) & 1) << 3;
                o.dl[ib][r / 2] |= (uint8_t) (dn << (4 * (r % 2)));
                for (int l = 0; l < 4; ++l) {
                    const int8_t * grid = (const int8_t *) (iq1s_grid + (xb.qs[4 * ib + l] | (((uint16_t) qh[l / 2] << (8 - 4 * (l % 2))) & 0x700)));
                    for (int h = 0; h < 2; ++h) {
                        int pos = 0, neg = 0;
                        for (int j = 0; j < 4; ++j) { pos |= (grid[4 * h + j] == 1) << j; neg |= (grid[4 * h + j] == -1) << j; }
                        o.idx[8 * ib + 2 * l + h][r] = (uint8_t) (pos | neg << 4);
                    }
                }
            }
        }
        for (int l = 0; l < 32; ++l) { o.d[l] = lut1m_d(x[(size_t) lane_row[l] * row_blocks + b]); }
    }
}
static void lut1m_repack_fast(const block_iq1_m * x, int row_blocks, lut1m_block * out) {
    const uint16_t * T = lut1_code_tab();
    for (int b = 0; b < row_blocks; ++b) {
        lut1m_block & o = out[b];
        memset(o.sc, 0, sizeof(o.sc)); memset(o.dl, 0, sizeof(o.dl));
        for (int r = 0; r < 32; ++r) {
            const block_iq1_m & xb = x[(size_t) r * row_blocks + b];
            uint16_t sc[4]; memcpy(sc, xb.scales, 8);
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t * qh = xb.qh + 2 * ib;
                for (int h = 0; h < 2; ++h) { o.sc[2 * ib + h][r / 2] |= (uint8_t) (((sc[ib / 2] >> (6 * (ib % 2) + 3 * h)) & 7) << (4 * (r % 2))); }
                const int dn = ((qh[0] >> 3) & 1) | ((qh[0] >> 7) & 1) << 1 | ((qh[1] >> 3) & 1) << 2 | ((qh[1] >> 7) & 1) << 3;
                o.dl[ib][r / 2] |= (uint8_t) (dn << (4 * (r % 2)));
                for (int l = 0; l < 4; ++l) {
                    const uint16_t c = T[xb.qs[4 * ib + l] | (((uint16_t) qh[l / 2] << (8 - 4 * (l % 2))) & 0x700)];
                    uint8_t * p = o.idx[8 * ib + 2 * l];
                    p[r] = (uint8_t) c; p[32 + r] = (uint8_t) (c >> 8);
                }
            }
        }
        for (int l = 0; l < 32; ++l) { o.d[l] = lut1m_d(x[(size_t) lane_row[l] * row_blocks + b]); }
    }
}
template <int NT, bool PF>
static inline void lut1m_dot(const lut1m_block * w, int nb, const block_q8_K * y, const uint8_t * tab, float * out) {
    const __m256i nib = _mm256_set1_epi8(15), z = _mm256_setzero_si256();
    // scale code -> 8 * (2s+1) and 2s+1
    const __m256i t_ls8 = _mm256_broadcastsi128_si256(_mm_setr_epi8(8, 24, 40, 56, 72, 88, 104, 120, 0, 0, 0, 0, 0, 0, 0, 0));
    const __m256i t_ls  = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, 0, 0, 0, 0, 0, 0, 0, 0));
    __m256 accf[NT][4];
    for (int k = 0; k < NT; ++k) { for (int j = 0; j < 4; ++j) { accf[k][j] = _mm256_setzero_ps(); } }
    for (int b = 0; b < nb; ++b) {
        const uint8_t * tb = tab + lut1m_tab_bytes * b;
        __m256i acc[NT][4];
        for (int k = 0; k < NT; ++k) { for (int j = 0; j < 4; ++j) { acc[k][j] = z; } }
        for (int h = 0; h < 16; ++h) {   // 16 weights
            __m256i p0[NT], p1[NT], n0[NT], n1[NT];
            for (int k = 0; k < NT; ++k) {
                p0[k] = p1[k] = n0[k] = n1[k] = z;
                if (PF && b + 1 < nb) {
                    const char * nx = (const char *) w[(size_t) k * nb + b + 1].idx[4 * h];
                    _mm_prefetch(nx, _MM_HINT_T0); _mm_prefetch(nx + 64, _MM_HINT_T0);
                }
            }
            for (int g = 0; g < 4; ++g) {
                const uint8_t * t = tb + 32 * (4 * h + g);
                const __m256i t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) t));
                const __m256i t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (t + 16)));
                for (int k = 0; k < NT; ++k) {
                    const __m256i ix = _mm256_loadu_si256((const __m256i *) w[(size_t) k * nb + b].idx[4 * h + g]);
                    const __m256i ip = _mm256_and_si256(ix, nib), in = _mm256_and_si256(_mm256_srli_epi16(ix, 4), nib);
                    p0[k] = _mm256_add_epi8(p0[k], _mm256_shuffle_epi8(t0, ip));
                    p1[k] = _mm256_add_epi8(p1[k], _mm256_shuffle_epi8(t1, ip));
                    n0[k] = _mm256_add_epi8(n0[k], _mm256_shuffle_epi8(t0, in));
                    n1[k] = _mm256_add_epi8(n1[k], _mm256_shuffle_epi8(t1, in));
                }
            }
            const __m256i td0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (tb + 64 * 32 + 32 * h)));
            const __m256i td1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (tb + 64 * 32 + 32 * h + 16)));
            for (int k = 0; k < NT; ++k) {
                const lut1m_block & wb = w[(size_t) k * nb + b];
                const __m256i lo  = _mm256_sub_epi16(_mm256_unpacklo_epi8(p0[k], z), _mm256_unpacklo_epi8(n0[k], z));
                const __m256i hi  = _mm256_sub_epi16(_mm256_unpackhi_epi8(p0[k], z), _mm256_unpackhi_epi8(n0[k], z));
                const __m256i lo1 = _mm256_sub_epi16(_mm256_srai_epi16(_mm256_unpacklo_epi8(z, p1[k]), 8), _mm256_srai_epi16(_mm256_unpacklo_epi8(z, n1[k]), 8));
                const __m256i hi1 = _mm256_sub_epi16(_mm256_srai_epi16(_mm256_unpackhi_epi8(z, p1[k]), 8), _mm256_srai_epi16(_mm256_unpackhi_epi8(z, n1[k]), 8));
                const __m256i sl = _mm256_add_epi16(lo, _mm256_slli_epi16(lo1, 5));
                const __m256i sh = _mm256_add_epi16(hi, _mm256_slli_epi16(hi1, 5));
                const __m256i dn = lut_nibbles32(wb.dl[h / 2]);
                const __m256i d0 = _mm256_shuffle_epi8(td0, dn), d1 = _mm256_shuffle_epi8(td1, dn);
                const __m256i dlo = _mm256_unpacklo_epi8(d0, d1), dhi = _mm256_unpackhi_epi8(d0, d1);   // the shift term as int16
                const __m256i code = lut_nibbles32(wb.sc[h]);
                const __m256i a8 = _mm256_shuffle_epi8(t_ls8, code), s8 = _mm256_shuffle_epi8(t_ls, code);
                const __m256i al = _mm256_unpacklo_epi8(a8, z), ah = _mm256_unpackhi_epi8(a8, z), ml = _mm256_unpacklo_epi8(s8, z), mh = _mm256_unpackhi_epi8(s8, z);
                acc[k][0] = _mm256_add_epi32(acc[k][0], _mm256_madd_epi16(_mm256_unpacklo_epi16(sl, dlo), _mm256_unpacklo_epi16(al, ml)));
                acc[k][1] = _mm256_add_epi32(acc[k][1], _mm256_madd_epi16(_mm256_unpackhi_epi16(sl, dlo), _mm256_unpackhi_epi16(al, ml)));
                acc[k][2] = _mm256_add_epi32(acc[k][2], _mm256_madd_epi16(_mm256_unpacklo_epi16(sh, dhi), _mm256_unpacklo_epi16(ah, mh)));
                acc[k][3] = _mm256_add_epi32(acc[k][3], _mm256_madd_epi16(_mm256_unpackhi_epi16(sh, dhi), _mm256_unpackhi_epi16(ah, mh)));
            }
        }
        const __m256 dy = _mm256_set1_ps(y[b].d * 0.125f);
        for (int k = 0; k < NT; ++k) {
            for (int j = 0; j < 4; ++j) {
                const __m256 dx = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (w[(size_t) k * nb + b].d + 8 * j)));
                accf[k][j] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dy), _mm256_cvtepi32_ps(acc[k][j]), accf[k][j]);
            }
        }
    }
    for (int k = 0; k < NT; ++k) { lut_out32(accf[k], out + 32 * k); }
}

// ================= IQ4_NL x Q8_0: the codebook of IQ4_XS, but blocks of 32 weights with their own d on both sides and no sub-block scale: the int32
// sum of every 32 weights goes to float with d_weights[row] * d_activations. C: a lutc_iq4xs config (parts and spans as above).
struct lutn_block {
    uint8_t  idx[16][32];   // weights 2p and 2p+1 of row r
    uint16_t d[32];         // lane l: fp16 d of row lane_row[l]
};
template <typename C> static constexpr size_t lutn_tab_bytes = (size_t) QK4_NL * 16 * C::P * (C::DUP ? 2 : 1);   // per block of 32 activations
template <typename C> static void lutn_tables(const block_q8_0 * y, int b0, int b1, uint8_t * tab) {
    const __m256i w = _mm256_loadu_si256((const __m256i *) C::cb), m = _mm256_set1_epi16((1 << C::B) - 1);
    const int ts = C::DUP ? 32 : 16;
    for (int b = b0; b < b1; ++b) {
        for (int k = 0; k < QK4_NL; ++k) {
            const __m256i v = _mm256_mullo_epi16(w, _mm256_set1_epi16(y[b].qs[k]));
            uint8_t * t = tab + (size_t) ts * C::P * ((size_t) QK4_NL * b + k);
            for (int j = 0; j < C::P; ++j) {
                const __m256i part = j < C::P - 1 ? _mm256_and_si256(_mm256_srli_epi16(v, C::B * j), m) : _mm256_srai_epi16(v, C::B * j);
                const __m128i p8 = _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_packs_epi16(part, part), 0xD8));
                _mm_storeu_si128((__m128i *) (t + ts * j), p8);
                if (C::DUP) { _mm_storeu_si128((__m128i *) (t + ts * j + 16), p8); }
            }
        }
    }
}
static void lutn_repack(const block_iq4_nl * x, int row_blocks, lutn_block * out) {
    for (int b = 0; b < row_blocks; ++b) {
        for (int r = 0; r < 32; ++r) {
            const block_iq4_nl & xb = x[(size_t) r * row_blocks + b];
            for (int p = 0; p < 16; ++p) {   // weight k: low nibbles are the first 16 weights
                const int k0 = 2 * p, k1 = 2 * p + 1;
                out[b].idx[p][r] = (uint8_t) (((xb.qs[k0 % 16] >> (4 * (k0 / 16))) & 15) | ((xb.qs[k1 % 16] >> (4 * (k1 / 16))) & 15) << 4);
            }
        }
        for (int l = 0; l < 32; ++l) { out[b].d[l] = x[(size_t) lane_row[l] * row_blocks + b].d; }
    }
}
template <typename C, int NT, bool PF>
static inline void lutn_dot(const lutn_block * w, int nb, const block_q8_0 * y, const uint8_t * tab, float * out) {
    static_assert(lutc_fits<C>(), "a byte or int16 sum of this config can overflow");
    enum { P = C::P, B = C::B, TS = C::DUP ? 32 : 16, TB = P * TS, X01 = C::S01 == 8, XH = C::SH == 8 };
    const __m256i nib = _mm256_set1_epi8(15), z = _mm256_setzero_si256(), one_h = _mm256_set1_epi32(1 | (1 << 2 * B) << 16);
    __m256 accf[NT][4];
    for (int k = 0; k < NT; ++k) { for (int j = 0; j < 4; ++j) { accf[k][j] = _mm256_setzero_ps(); } }
    for (int b = 0; b < nb; ++b) {
        __m256i L[NT][2], H[NT][2];
        for (int h = 0; h < 2; ++h) {
            __m256i a[NT][P][2];
            for (int k = 0; k < NT; ++k) {
                for (int j = 0; j < P; ++j) { a[k][j][0] = a[k][j][1] = z; }
                if (PF && h == 0 && b + 1 < nb) {
                    const char * nx = (const char *) &w[(size_t) k * nb + b + 1];
                    for (int i = 0; i < 9; ++i) { _mm_prefetch(nx + 64 * i, _MM_HINT_T0); }
                }
            }
            for (int p = 0; p < 8; ++p) {
                const int pp = 8 * h + p;
                const uint8_t * t = tab + (size_t) TB * ((size_t) QK4_NL * b + 2 * pp);
                __m256i tt[2][P];
                for (int i = 0; i < 2; ++i) {
                    for (int j = 0; j < P; ++j) {
                        tt[i][j] = C::DUP ? _mm256_loadu_si256((const __m256i *) (t + TB * i + TS * j))
                                          : _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (t + TB * i + TS * j)));
                    }
                }
                for (int k = 0; k < NT; ++k) {
                    const __m256i ix = _mm256_loadu_si256((const __m256i *) w[(size_t) k * nb + b].idx[pp]);
                    const __m256i c0 = _mm256_and_si256(ix, nib), c1 = _mm256_and_si256(_mm256_srli_epi16(ix, 4), nib);
                    for (int j = 0; j < P; ++j) {
                        const int y1 = j < P - 1 ? X01 : XH;
                        a[k][j][0]  = _mm256_add_epi8(a[k][j][0],  _mm256_shuffle_epi8(tt[0][j], c0));
                        a[k][j][y1] = _mm256_add_epi8(a[k][j][y1], _mm256_shuffle_epi8(tt[1][j], c1));
                    }
                }
            }
            for (int k = 0; k < NT; ++k) {
                for (int hl = 0; hl < 2; ++hl) {
                    __m256i u[P];
                    for (int j = 0; j < P; ++j) {
                        const bool sg = j == P - 1, two = sg ? XH : X01;
                        __m256i v = z;
                        for (int i = 0; i <= (two ? 1 : 0); ++i) {
                            const __m256i e = sg ? _mm256_srai_epi16(hl ? _mm256_unpackhi_epi8(z, a[k][j][i]) : _mm256_unpacklo_epi8(z, a[k][j][i]), 8)
                                                 : (hl ? _mm256_unpackhi_epi8(a[k][j][i], z) : _mm256_unpacklo_epi8(a[k][j][i], z));
                            v = _mm256_add_epi16(v, e);
                        }
                        u[j] = v;
                    }
                    const __m256i l = _mm256_add_epi16(u[0], _mm256_slli_epi16(u[1], B));
                    const __m256i hh = P == 3 ? u[2] : _mm256_add_epi16(u[2], _mm256_slli_epi16(u[P - 1], B));
                    if (h == 1) { L[k][hl] = _mm256_add_epi16(L[k][hl], l); H[k][hl] = _mm256_add_epi16(H[k][hl], hh); } else { L[k][hl] = l; H[k][hl] = hh; }
                }
            }
        }
        const __m256 dy = _mm256_set1_ps(_cvtsh_ss(y[b].d));
        for (int k = 0; k < NT; ++k) {
            for (int j = 0; j < 4; ++j) {
                const __m256i li = j % 2 ? _mm256_unpackhi_epi16(L[k][j / 2], H[k][j / 2]) : _mm256_unpacklo_epi16(L[k][j / 2], H[k][j / 2]);
                const __m256 dx = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (w[(size_t) k * nb + b].d + 8 * j)));
                accf[k][j] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dy), _mm256_cvtepi32_ps(_mm256_madd_epi16(li, one_h)), accf[k][j]);
            }
        }
    }
    for (int k = 0; k < NT; ++k) { lut_out32(accf[k], out + 32 * k); }
}

#endif // __AVX2__
