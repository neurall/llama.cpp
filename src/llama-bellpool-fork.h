// fork: the decode bell's CPU experts on a pool of its own.
//
// The bell (src/llama-moecache-fork.cpp, bell_serve) computes a layer's missing experts on the host while the card computes the cached ones. Through
// ggml_backend_graph_compute that host chain (up, gate, swiglu, down) took ~100 us for 1.7 experts on Qwen3.8 IQ3_S (2026-11-19), the card waited in
// 19 of 48 layers a token (1.49 ms); the bytes alone are ~25 us at 127 GB/s. The time is the pool's wake-up and the op-by-op barriers.
//
// Here: workers stay up (spin, then sleep after spin_us idle), the input is quantized once, the rows of all missing experts are split over all
// workers in one phase (up, gate and swiglu of a row by one worker), the down rows in a second phase (each worker quantizes the hidden vectors it
// reads). Two waits a layer; the single-thread swiglu + quantize step (9-14 us a layer, 2026-11-19) is gone.
//
// Pure: no ggml backend calls. The dot and quantize functions come in as pointers (ggml's CPU type traits in the engine; plain float in the test,
// tests/test-bellpool-fork.cpp).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

// 64-byte aligned bytes for the lookup tables and the repacked copies: a table kernel's 32- and 64-byte loads then never cross a cache line
// (operator new's 16 bytes made most of them do; the AVX-512 copy is laid out a cache line a group)
template <typename T> struct bell_al64 {
    typedef T value_type;
    bell_al64() = default;
    template <typename U> bell_al64(const bell_al64<U> &) {}
    T * allocate(size_t n) { return (T *) ::operator new(n * sizeof(T), std::align_val_t(64)); }
    void deallocate(T * p, size_t) { ::operator delete(p, std::align_val_t(64)); }
    template <typename U> bool operator==(const bell_al64<U> &) const { return true; }
    template <typename U> bool operator!=(const bell_al64<U> &) const { return false; }
};
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#endif

// one check of a spin wait: the core's pipeline goes to its SMT sibling meanwhile (x86 pause, Arm yield). A bare spin that read the clock on every
// check took 57% of a worker's samples in clock_gettime (perf, Qwen3.8 MTP depth 2, 2026-11-29) and the issue slots of the sibling, where the
// decode thread may run
static inline void bellpool_pause() {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield");
#endif
}

typedef void (*bellpool_dot_t)(int n, float * s, size_t bs, const void * x, size_t bx, const void * y, size_t by, int nrc);
typedef void (*bellpool_quant_t)(const float * x, void * y, int64_t n);
typedef void (*bellpool_dot2_t)(int n, float * s_a, float * s_b, const void * xa, const void * xb, const void * y);   // two weight rows against one input

struct bellpool_type {   // one weight type: its dot with the quantized input, and how the input is quantized for it
    bellpool_dot_t   dot   = nullptr;
    bellpool_quant_t quant = nullptr;   // nullptr: the dot reads float input
    size_t           q_row = 0;         // bytes of a quantized input row of n_in elements (or of floats)
    size_t           w_row = 0;         // bytes of one weight row
};

// lookup-table rows (ggml/src/ggml-cpu/lut-matvec-fork.h): where every pick of a layer has a repacked copy of a matrix, its rows are computed 32 at a time
// from tables of the token's quantized input instead of one dot per row
struct bellpool_lut {
    void (*tables)(const void * q, int b0, int b1, uint8_t * tab) = nullptr;                              // the tables of blocks [b0, b1) of a quantized input
    void (*dot32)(const void * w, int nb, const void * q, const uint8_t * tab, float * out) = nullptr;   // `rows` repacked rows of nb blocks -> their products
    size_t tab_block = 0;   // table bytes per 256 inputs
    size_t w_block   = 0;   // bytes of 32 repacked rows per 256 inputs
    int    rows      = 32;  // rows per call: 32 to 512 (the batches of 32 are contiguous)
};

#define BELLPOOL_MAX_PICKS 272   // the picks of one bell exchange (ggml-bell-fork.h, GGML_BELL_MAX_PICKS)

// one layer's missing picks of one bell exchange: a decode token's, or those of the few tokens of a verify call (an MTP draft's). A pick is an expert
// for one token: two tokens that miss the same expert are two picks, each reads its own token's input
struct bellpool_layer {
    int n_embd = 0, n_ff = 0;
    bellpool_type up, gate, down;
    bellpool_dot2_t upgate2 = nullptr;            // an up row and a gate row against the same quantized input in one pass (the input's bytes loaded once)
    bellpool_dot2_t down2   = nullptr;            // two neighbouring down rows of an expert against its hidden vector in one pass
    int n = 0;                                    // missing picks
    const char * w_up[BELLPOOL_MAX_PICKS], * w_gate[BELLPOOL_MAX_PICKS], * w_down[BELLPOOL_MAX_PICKS];   // expert matrices: row r at w + r * w_row
    bellpool_lut lut_up, lut_gate;                // lookup-table rows for up / gate (dot32 nullptr: none)
    const char * p_up[BELLPOOL_MAX_PICKS] = {}, * p_gate[BELLPOOL_MAX_PICKS] = {};   // the picks' repacked copies: batch b (rows 32b..32b+31) at p + b * (n_embd / 256) * w_block; nullptr: none
    float * out[BELLPOOL_MAX_PICKS];              // n_embd floats each
    const float * x = nullptr;                    // n_x inputs of n_embd, token by token
    int n_x = 1;                                  // tokens of the exchange
    uint8_t xi[BELLPOOL_MAX_PICKS] = {};          // pick e reads input xi[e] (all 0: one token)
    float limit = 0.0f;                           // > 0: ggml_swiglu_clamp's (GLM 5.3 Flash, DeepSeek 4.1): min(gate, limit), clamp(up, -limit, limit) first
    int   act   = 0;                              // 0: SwiGLU (limit above); 2: no gate, ReLU squared (Ergo); 1: Kimi K3/K3.1's SITU, scales situ[0..3] (1/beta, beta, 1/lb, lb), situ_u: the up side's tanh
    float situ[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    bool  situ_u  = false;
    bool  scaled  = false;                        // per-expert scales (NVFP4's second scale, Inkling 2): up and gate before the activation, down on the output
    float s_up[BELLPOOL_MAX_PICKS], s_gate[BELLPOOL_MAX_PICKS], s_down[BELLPOOL_MAX_PICKS];   // read only when scaled, one per missing pick
    int threads = 0;                              // workers this layer runs on, the caller counted (0: all); the measured pick's (bell_pick_measure)
};

// the rows a worker claims at once in a phase of `total` rows over n workers: about 8 claims a worker, even (down's row pairs stay in one claim).
// Rows were split ahead (bellpool_split): one worker on a shared core (the decode thread's sync spin, an SMT sibling) held the layer at the phase
// wait: pinned with a free core, the caller's own up/gate share fell 128 -> 72 us a layer and the wait for the slowest rose 1 -> 26 us (Qwen3.8 MTP
// depth 2, 2026-11-29). Claimed in chunks, a slow worker holds only its last chunk
static inline int64_t bellpool_chunk(int64_t total, int n) {
    const int64_t c = total / ((int64_t) std::max(1, n) * 8);
    return std::max<int64_t>(2, (c + 1) & ~(int64_t) 1);
}

// the rows [lo, hi) of a phase of `total` rows split over n workers, worker w: contiguous, sizes differ by at most one
static inline void bellpool_split(int64_t total, int n, int w, int64_t & lo, int64_t & hi) {
    const int64_t base = total / n, extra = total % n;
    lo = (int64_t) w * base + std::min<int64_t>(w, extra);
    hi = lo + base + (w < extra ? 1 : 0);
}

// the calling thread on one CPU only; cpu < 0: left where the OS puts it. Linux and Windows (processor group 0), a no-op elsewhere
static inline void bellpool_pin_self(int cpu) {
    if (cpu < 0) { return; }
#if defined(__linux__)
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#elif defined(_WIN32)
    if (cpu < 64) { SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << cpu); }
#endif
}

struct bellpool {
    int n_workers = 1;   // worker 0 is the caller
    int active = 1;      // workers of the current layer (L.threads, set before gen moves): the others stay out of it and go to sleep after spin_us
    std::vector<int> cpus;   // the CPU of each thread, [0] the caller's; -1 or past the end: not pinned
    std::atomic<int64_t> spin_us{20000};   // idle spin before a worker sleeps (--moe bell-spin-us=N; not measured: spin against sleep, user 2026-12-10)
    std::vector<std::thread> th;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> arrived{0};
    std::atomic<int> phase_done[3];   // [1] unused
    std::atomic<int64_t> next_row[3];  // the next unclaimed row of a phase ([1] unused)
    int64_t chunk[3] = { 2, 2, 2 };
    std::vector<std::vector<uint64_t>> qh_gen;   // per worker: the layer (gen) whose hidden vector of pick e is in qh
    std::atomic<bool> stop{false};
    std::mutex mtx;
    std::condition_variable cv;
    std::atomic<int> sleeping{0};
    const bellpool_layer * job = nullptr;
    std::vector<uint8_t> qx_up, qx_gate;       // quantized inputs
    std::vector<uint8_t, bell_al64<uint8_t>> tab_up, tab_gate;   // lookup tables of the quantized inputs, token by token
    bool lut_u = false, lut_g = false, tab_g_shared = false;   // this layer: up / gate rows from lookup tables; gate reads tab_up
    int  lut_rows = 32;                        // this layer: rows per claim of the lookup-table path
    bool same_q = false;                       // gate reads qx_up
    std::vector<std::vector<uint8_t>> qh;      // per worker: quantized hidden vectors
    std::vector<float> hu;                     // swiglu outputs, n * n_ff

    // pin: the CPU each thread runs on only (bell_pool_cpus, llama-bellsize-fork.h); a worker pins itself as it starts, the caller at its first layer
    explicit bellpool(int n, std::vector<int> pin = {}) : n_workers(std::max(1, n)), cpus(std::move(pin)) {
        for (auto & p : phase_done) { p = 0; }
        for (auto & p : next_row) { p = 0; }
        for (int w = 1; w < n_workers; ++w) {
            th.emplace_back([this, w] { loop(w); });
        }
    }
    ~bellpool() {
        stop = true;
        { std::lock_guard<std::mutex> lk(mtx); gen.fetch_add(1); }
        cv.notify_all();
        for (auto & t : th) { t.join(); }
    }

    // the hidden value of a row from its up and gate products
    static float act(const bellpool_layer & L, int e, float u, float g) {
        if (L.act == 2) {   // no gate (Ergo): up, ReLU, square, as the CPU graph's RELU then SQR
            if (L.scaled) { u *= L.s_up[e]; }
            const float a = u > 0.0f ? u : 0.0f;
            return a * a;
        }
        if (L.scaled) { u *= L.s_up[e]; g *= L.s_gate[e]; }   // as build_lora_mm_id: the products scaled, then the activation
        if (L.act == 1) {   // SITU op by op as the CPU graph: scale, tanh, scale; sigmoid; mul; (up: scale, tanh, scale); mul
            const float a  = std::tanh(g * L.situ[0]) * L.situ[1];
            const float sg = 1.0f / (1.0f + std::exp(-g));
            const float uu = L.situ_u ? std::tanh(u * L.situ[2]) * L.situ[3] : u;
            return (a * sg) * uu;
        }
        if (L.limit > 0.0f) { g = std::min(g, L.limit); u = std::clamp(u, -L.limit, L.limit); }   // as ggml_compute_forward_swiglu_clamp_f32
        return g / (1.0f + std::exp(-g)) * u;
    }

    // two phases; worker w does its share. Up and gate of a row by the same worker, swiglu inline: no single-thread step between the phases
    void up_gate(int w) {
        const bellpool_layer & L = *job;
        const int64_t total = (int64_t) L.n * L.n_ff;
        (void) w;
        for (;;) {
        const int64_t lo = next_row[0].fetch_add(chunk[0], std::memory_order_relaxed);
        if (lo >= total) { break; }
        const int64_t hi = std::min(total, lo + chunk[0]);
        if (lut_u || lut_g) {   // a claim is one call's rows of one pick (chunk[0] is lut_rows, n_ff a multiple of it)
            const int e = (int) (lo / L.n_ff), r = (int) (lo % L.n_ff), nb = L.n_embd / 256;
            const size_t xo = L.xi[e];
            const void * qu = L.up.quant ? (const void *) (qx_up.data() + xo * L.up.q_row) : (const void *) (L.x + xo * (size_t) L.n_embd);
            const void * qg = L.gate.quant ? (const void *) ((same_q ? qx_up.data() : qx_gate.data()) + xo * L.gate.q_row) : (const void *) (L.x + xo * (size_t) L.n_embd);
            float u[512], g[512] = {};
            if (lut_u) {
                L.lut_up.dot32(L.p_up[e] + (size_t) (r / 32) * nb * L.lut_up.w_block, nb, qu, tab_up.data() + xo * nb * L.lut_up.tab_block, u);
            } else {
                for (int i = 0; i < lut_rows; ++i) { L.up.dot(L.n_embd, &u[i], 0, L.w_up[e] + (size_t) (r + i) * L.up.w_row, 0, qu, 0, 1); }
            }
            if (lut_g) {
                L.lut_gate.dot32(L.p_gate[e] + (size_t) (r / 32) * nb * L.lut_gate.w_block, nb, qg, (tab_g_shared ? tab_up.data() : tab_gate.data()) + xo * nb * L.lut_gate.tab_block, g);
            } else if (L.act != 2) {
                for (int i = 0; i < lut_rows; ++i) { L.gate.dot(L.n_embd, &g[i], 0, L.w_gate[e] + (size_t) (r + i) * L.gate.w_row, 0, qg, 0, 1); }
            }
            for (int i = 0; i < lut_rows; ++i) { hu[(size_t) (lo + i)] = act(L, e, u[i], g[i]); }
            continue;
        }
        for (int64_t t = lo; t < hi; ++t) {
            const int e = (int) (t / L.n_ff), r = (int) (t % L.n_ff);
            const size_t xo = L.xi[e];   // the pick's token
            const void * qu = L.up.quant ? (const void *) (qx_up.data() + xo * L.up.q_row) : (const void *) (L.x + xo * (size_t) L.n_embd);
            const void * qg = L.gate.quant ? (const void *) ((same_q ? qx_up.data() : qx_gate.data()) + xo * L.gate.q_row) : (const void *) (L.x + xo * (size_t) L.n_embd);
            float u = 0.0f, g = 0.0f;
            if (L.act == 2) {   // no gate (Ergo)
                L.up.dot(L.n_embd, &u, 0, L.w_up[e] + (size_t) r * L.up.w_row, 0, qu, 0, 1);
            } else if (L.upgate2 != nullptr && qu == qg) {
                L.upgate2(L.n_embd, &u, &g, L.w_up[e] + (size_t) r * L.up.w_row, L.w_gate[e] + (size_t) r * L.gate.w_row, qu);
            } else {
                L.up.dot(L.n_embd, &u, 0, L.w_up[e] + (size_t) r * L.up.w_row, 0, qu, 0, 1);
                L.gate.dot(L.n_embd, &g, 0, L.w_gate[e] + (size_t) r * L.gate.w_row, 0, qg, 0, 1);
            }
            hu[(size_t) t] = act(L, e, u, g);
        }
        }
    }
    void down(int w) {   // each worker quantizes the hidden vectors of the experts its rows touch, into its own buffer (n_ff values each: cheap)
        const bellpool_layer & L = *job;
        const int64_t total = (int64_t) L.n * L.n_embd;
        uint8_t * qb = L.down.quant ? qh[w].data() : nullptr;
        const uint64_t g_now = gen.load(std::memory_order_relaxed);
        for (;;) {
        const int64_t lo = next_row[2].fetch_add(chunk[2], std::memory_order_relaxed);
        if (lo >= total) { break; }
        const int64_t hi = std::min(total, lo + chunk[2]);
        if (L.down.quant) {   // the hidden vectors of the picks this claim touches, once a layer per worker
            for (int e = (int) (lo / L.n_embd); e <= (int) ((hi - 1) / L.n_embd); ++e) {
                if (qh_gen[w][e] == g_now) { continue; }
                L.down.quant(hu.data() + (size_t) e * L.n_ff, qb + (size_t) e * L.down.q_row, L.n_ff);
                qh_gen[w][e] = g_now;
            }
        }
        for (int64_t t = lo; t < hi; ) {
            const int e = (int) (t / L.n_embd), r = (int) (t % L.n_embd);
            const void * q = L.down.quant ? (const void *) (qb + (size_t) e * L.down.q_row) : (const void *) (hu.data() + (size_t) e * L.n_ff);
            const char * wr = L.w_down[e] + (size_t) r * L.down.w_row;
            if (L.down2 != nullptr && t + 1 < hi && r + 1 < L.n_embd) {   // the next row is this worker's and this expert's
                L.down2(L.n_ff, &L.out[e][r], &L.out[e][r + 1], wr, wr + L.down.w_row, q);
                if (L.scaled) { L.out[e][r] *= L.s_down[e]; L.out[e][r + 1] *= L.s_down[e]; }
                t += 2;
            } else {
                float s = 0.0f;
                L.down.dot(L.n_ff, &s, 0, wr, 0, q, 0, 1);
                L.out[e][r] = L.scaled ? s * L.s_down[e] : s;
                t += 1;
            }
        }
        }
    }

    void wait_phase(int k, int target) {
        while (phase_done[k].load(std::memory_order_acquire) < target) { bellpool_pause(); }   // a layer's phases are microseconds
    }

    void loop(int w) {
        if (w < (int) cpus.size()) { bellpool_pin_self(cpus[(size_t) w]); }
        uint64_t seen = 0;
        auto idle_from = std::chrono::steady_clock::now();
        uint32_t checks = 0;
        for (;;) {
            uint64_t g = gen.load(std::memory_order_acquire);
            if (g == seen) {
                if (stop) { return; }
                bellpool_pause();
                if ((++checks & 63u) != 0) { continue; }   // the clock once every 64 checks
                const int64_t idle = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - idle_from).count();
                // no yield before the sleep: rows are split ahead over the workers, a worker the scheduler parks holds the whole layer at the phase wait
                if (idle > spin_us.load(std::memory_order_relaxed)) {
                    std::unique_lock<std::mutex> lk(mtx);
                    sleeping++;
                    cv.wait(lk, [&] { return gen.load() != seen || stop; });
                    sleeping--;
                }
                continue;
            }
            checks = 0;
            seen = g;
            if (stop) { return; }
            if (w >= active) { continue; }   // not in this layer: idle_from stays, so a worker left out for spin_us sleeps
            up_gate(w);
            phase_done[0].fetch_add(1, std::memory_order_acq_rel);
            wait_phase(0, active);
            down(w);
            phase_done[2].fetch_add(1, std::memory_order_acq_rel);
            idle_from = std::chrono::steady_clock::now();
        }
    }

    // dev: LLAMA_BELL_TIME=1 sums the phases of the caller's view (ns) and logs every 2048 layers
    struct phase_time { int64_t quant = 0, upg = 0, wait0 = 0, dn = 0, wait2 = 0; int64_t n = 0, experts = 0; } pt;
    static int64_t now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    bool    time_upg = false;   // the kernel pick's measurement: upg_ns = this layer's time from its start to the end of the up / gate phase
    int64_t upg_ns   = 0;      // (quantize, table build, wake, rows, the wait for the slowest worker)
    int64_t run_ns   = 0;      // with time_upg: the whole layer (the thread count's measurement: down's rows run on the same workers)
    // one layer: returns when every out row is written
    void run(const bellpool_layer & L) {
        if (L.n <= 0) { return; }
        // shortcut: every thread that calls pins to cpus[0] (one bell thread a card: two cards' callers would share that CPU), upgrade to a CPU per caller
        if (!cpus.empty()) { static thread_local bool pinned = false; if (!pinned) { pinned = true; bellpool_pin_self(cpus[0]); } }
        static const bool timed = [] { const char * e = getenv("LLAMA_BELL_TIME"); return e && atoi(e) != 0; }();
        int64_t t0 = timed ? now_ns() : 0, t1 = 0;
        const int64_t tm0 = time_upg ? now_ns() : 0;
        job = &L;
        // each token's input quantized once (a token whose picks are all on the card costs its quantize here: ~1 us)
        if (L.up.quant) {
            qx_up.resize((size_t) L.n_x * L.up.q_row);
            for (int t = 0; t < L.n_x; ++t) { L.up.quant(L.x + (size_t) t * L.n_embd, qx_up.data() + (size_t) t * L.up.q_row, L.n_embd); }
        }
        same_q = L.up.quant && L.gate.quant == L.up.quant && L.gate.q_row == L.up.q_row;
        if (L.gate.quant && !same_q) {
            qx_gate.resize((size_t) L.n_x * L.gate.q_row);
            for (int t = 0; t < L.n_x; ++t) { L.gate.quant(L.x + (size_t) t * L.n_embd, qx_gate.data() + (size_t) t * L.gate.q_row, L.n_embd); }
        }
        {   // lookup-table rows: every pick repacked, whole 256-input blocks, rows in 32s
            const bool dims = L.n_ff % 32 == 0 && L.n_embd % 256 == 0;
            bool all_u = true, all_g = true;
            for (int e = 0; e < L.n; ++e) { all_u = all_u && L.p_up[e] != nullptr; all_g = all_g && L.p_gate[e] != nullptr; }
            lut_u = dims && all_u && L.up.quant && L.lut_up.dot32 && L.lut_up.tables;
            lut_g = dims && all_g && L.act != 2 && L.gate.quant && L.lut_gate.dot32 && L.lut_gate.tables;
            lut_rows = lut_u ? L.lut_up.rows : L.lut_gate.rows;
            if (lut_u && lut_g && L.lut_gate.rows != lut_rows) { lut_g = false; }   // one claim size a layer: the gate keeps its dots
            if ((lut_u || lut_g) && (L.n_ff % lut_rows != 0 || lut_rows > 512)) { lut_u = lut_g = false; }
            tab_g_shared = lut_g && lut_u && same_q && L.lut_gate.tables == L.lut_up.tables;
            const int nb = L.n_embd / 256;
            if (lut_u) {
                tab_up.resize((size_t) L.n_x * nb * L.lut_up.tab_block);
                for (int t = 0; t < L.n_x; ++t) { L.lut_up.tables(qx_up.data() + (size_t) t * L.up.q_row, 0, nb, tab_up.data() + (size_t) t * nb * L.lut_up.tab_block); }
            }
            if (lut_g && !tab_g_shared) {
                tab_gate.resize((size_t) L.n_x * nb * L.lut_gate.tab_block);
                const uint8_t * q = same_q ? qx_up.data() : qx_gate.data();
                for (int t = 0; t < L.n_x; ++t) { L.lut_gate.tables(q + (size_t) t * L.gate.q_row, 0, nb, tab_gate.data() + (size_t) t * nb * L.lut_gate.tab_block); }
            }
        }
        hu.resize((size_t) L.n * L.n_ff);
        active = L.threads > 0 && L.threads < n_workers ? L.threads : n_workers;
        if (L.down.quant) { qh.resize(n_workers); for (auto & b : qh) { if (b.size() < (size_t) L.n * L.down.q_row) { b.resize((size_t) L.n * L.down.q_row); } } }
        qh_gen.resize(n_workers);
        for (auto & q : qh_gen) { if (q.empty()) { q.assign(BELLPOOL_MAX_PICKS, 0); } }   // stamps are layer gens: never stale
        for (auto & p : phase_done) { p.store(0, std::memory_order_relaxed); }
        chunk[0] = lut_u || lut_g ? lut_rows : bellpool_chunk((int64_t) L.n * L.n_ff, active);
        chunk[2] = bellpool_chunk((int64_t) L.n * L.n_embd, active);
        for (auto & p : next_row) { p.store(0, std::memory_order_relaxed); }
        {
            std::lock_guard<std::mutex> lk(mtx);
            gen.fetch_add(1, std::memory_order_acq_rel);
        }
        if (sleeping.load() > 0) { cv.notify_all(); }
        if (timed) { t1 = now_ns(); pt.quant += t1 - t0; t0 = t1; }
        up_gate(0);
        if (timed) { t1 = now_ns(); pt.upg += t1 - t0; t0 = t1; }
        phase_done[0].fetch_add(1, std::memory_order_acq_rel);
        wait_phase(0, active);
        if (time_upg) { upg_ns = now_ns() - tm0; }
        if (timed) { t1 = now_ns(); pt.wait0 += t1 - t0; t0 = t1; }
        down(0);
        if (timed) { t1 = now_ns(); pt.dn += t1 - t0; t0 = t1; }
        phase_done[2].fetch_add(1, std::memory_order_acq_rel);
        wait_phase(2, active);
        if (time_upg) { run_ns = now_ns() - tm0; }
        if (timed) {
            t1 = now_ns(); pt.wait2 += t1 - t0; pt.n++; pt.experts += L.n;
            if (pt.n % 2048 == 0) {
                const double k = 1e-3 / (double) pt.n;
                fprintf(stderr, "bell pool time: %lld layers, %.2f experts a layer, us a layer: quantize+wake %.1f, up/gate+swiglu own %.1f, wait slowest %.1f, quant+down own %.1f, wait slowest %.1f (workers %d)\n",
                        (long long) pt.n, (double) pt.experts / pt.n, pt.quant * k, pt.upg * k, pt.wait0 * k, pt.dn * k, pt.wait2 * k, n_workers);
                pt = phase_time();
            }
        }
    }
};
