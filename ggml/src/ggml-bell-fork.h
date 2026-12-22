// The decode bell: a card and the host meet once per MoE layer without a driver call (fork/docs/decode-doorbell-plan-2026-11-18.md).
//
// A decode layer of the MoE cache needs the host for two things: to see the router's picks, and to compute the picks that have no block on the card. Through the
// scheduler that was two graph launches and two stream waits a layer (nsys, Qwen3.8 IQ3_S, build b15843: 104 launches and 122 waits a token, 5.1 ms of a 19.2 ms
// token with no card computing). With a bell the token is one launch per card:
//   card   ggml_bell_publish    the picks, and the block each has on the card (< 0: none), go into the layer's bell; the layer input too when a pick has no
//                               block; then seq counts up
//   host   ggml_bell_host_wait  spins until seq moved; ggml_bell_host_misses names the picks to compute (exactly those the card called missing, so the two
//                               never disagree, whatever a table update is doing); the host writes their rows and calls ggml_bell_host_done
//   card   ggml_bell_rows_take  nothing missing: returns at once, the host is not waited for. Else spins until the flag reaches seq and takes the rows
// A bell lives in host memory the card reads and writes by pointer (CUDA: mapped pinned memory); on the CPU backend it is plain memory. This header is the
// protocol and its CPU reference (tests/test-bell-fork.cpp); a backend's kernels do the card's two steps the same way.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define GGML_BELL_PAUSE() _mm_pause()
#else
#define GGML_BELL_PAUSE() ((void) 0)
#endif

#define GGML_BELL_MAX_USED  32   // picks per token (Qwen3.8 Next 10, Kimi K3 16)
#define GGML_BELL_MAX_PICKS 272  // picks of one exchange: n_used x the tokens of a call (a verify call rings once a layer); 17 tokens of 16 picks
#define GGML_BELL_MAX_TOK    8   // tokens of one exchange, and
#define GGML_BELL_STD_PICKS 64   // its picks, for a model draft (each of its drafts is a step of its own: deep ones do not pay)
#define GGML_BELL_WIDE_TOK  17   // tokens of one exchange where copies of the text are drafted: 16 cost no step, a long match nearly always holds

struct ggml_bell {
    volatile uint32_t seq;      // the card: counted up once the picks of a token are written
    uint32_t          pad0[15]; // seq and flag are written by different sides: a cache line each
    volatile uint32_t flag;     // the host: the seq whose rows are ready
    uint32_t          pad1[15];
    int32_t           n_used;   // set once (ggml_bell_init)
    int32_t           n_embd;
    volatile int32_t  n_miss;   // the card: picks of this token without a block
    volatile int32_t  rows_seq; // the card: the seq whose rows step is over (debugging: which layer a card stopped in)
    volatile int32_t  n_tok;    // the card: tokens of this exchange (1 for a decode token); pick i is token i / n_used's
    int32_t           n_xrows;  // set once: the most tokens an exchange takes (the x and rows areas are sized for it)
    int32_t           ids[GGML_BELL_MAX_PICKS];     // the card: the picks, token by token
    int32_t           slots[GGML_BELL_MAX_PICKS];   // the card: the block of each pick, < 0 when it has none
    // float x[n_xrows*n_embd]           the card: the layer input of each token, written when n_miss > 0
    // float rows[n_xrows*n_used*n_embd] the host: row i is pick i's output, written for the missing picks
};

// the most tokens one exchange of a layer with n_used picks a token can take
static inline int32_t ggml_bell_max_tok(int32_t n_used) {
    const int32_t t = n_used > 0 ? GGML_BELL_STD_PICKS / n_used : 0;
    return t < GGML_BELL_MAX_TOK ? t : GGML_BELL_MAX_TOK;
}
// the same where calls of `want` tokens are to run (a copy's drafts and the token before them): never under the model draft's room
static inline int32_t ggml_bell_wide_tok(int32_t n_used, int32_t want) {
    const int32_t std_tok = ggml_bell_max_tok(n_used), room = n_used > 0 ? GGML_BELL_MAX_PICKS / n_used : 0;
    const int32_t w = want < GGML_BELL_WIDE_TOK ? want : GGML_BELL_WIDE_TOK, t = w < room ? w : room;
    return t > std_tok ? t : std_tok;
}
static inline size_t ggml_bell_size_t(int32_t n_used, int32_t n_embd, int32_t n_tok) {
    return sizeof(struct ggml_bell) + sizeof(float) * (size_t) n_tok * ((size_t) n_embd + (size_t) n_used * (size_t) n_embd);
}
static inline size_t ggml_bell_size(int32_t n_used, int32_t n_embd) { return ggml_bell_size_t(n_used, n_embd, 1); }
static inline float * ggml_bell_x(struct ggml_bell * b)    { return (float *) (b + 1); }
static inline float * ggml_bell_rows(struct ggml_bell * b) { return (float *) (b + 1) + (size_t) b->n_xrows * (size_t) b->n_embd; }
static inline int32_t ggml_bell_picks(const struct ggml_bell * b) { return b->n_used * b->n_tok; }   // of the exchange the card published last

static inline struct ggml_bell * ggml_bell_init_t(void * mem, int32_t n_used, int32_t n_embd, int32_t n_tok) {
    struct ggml_bell * b = (struct ggml_bell *) mem;
    memset(mem, 0, ggml_bell_size_t(n_used, n_embd, n_tok));
    b->n_used  = n_used;
    b->n_embd  = n_embd;
    b->n_tok   = 1;
    b->n_xrows = n_tok;
    return b;
}
static inline struct ggml_bell * ggml_bell_init(void * mem, int32_t n_used, int32_t n_embd) { return ggml_bell_init_t(mem, n_used, n_embd, 1); }

// --- the card's side (CPU reference; a backend's kernel does the same) ---

// table[e]: expert e's block on this card, < 0 when it has none. A negative pick (deferred, skipped) is nobody's: no block, and not missing.
// slots_out gets each pick's block. Returns the number of missing picks.
// n_tok tokens (at most n_xrows): ids [n_tok][n_used], x [n_tok][n_embd]
static inline int ggml_bell_publish_t(struct ggml_bell * b, const int32_t * ids, const int32_t * table, const float * x, int32_t * slots_out, int32_t n_tok) {
    int n_miss = 0;
    b->n_tok = n_tok;
    for (int32_t i = 0; i < ggml_bell_picks(b); ++i) {
        const int32_t s = ids[i] >= 0 ? table[ids[i]] : -1;
        slots_out[i] = s < 0 ? -1 : s;
        b->ids[i]    = ids[i];
        b->slots[i]  = slots_out[i];
        n_miss += ids[i] >= 0 && s < 0;
    }
    if (n_miss > 0) { memcpy(ggml_bell_x(b), x, sizeof(float) * (size_t) n_tok * (size_t) b->n_embd); }
    b->n_miss = n_miss;
    b->seq    = b->seq + 1u;   // last: everything above is in place when the host sees it
    return n_miss;
}
static inline int ggml_bell_publish(struct ggml_bell * b, const int32_t * ids, const int32_t * table, const float * x, int32_t * slots_out) {
    return ggml_bell_publish_t(b, ids, table, x, slots_out, 1);
}

static inline int ggml_bell_rows_ready(const struct ggml_bell * b) { return b->n_miss == 0 || b->flag == b->seq; }

// down: [n_embd, n_used * n_tok], the card's own output; the rows of the missing picks are taken from the host. Returns how many.
static inline int ggml_bell_rows_take(struct ggml_bell * b, float * down) {
    if (b->n_miss == 0) { b->rows_seq = (int32_t) b->seq; return 0; }
    while (b->flag != b->seq) { GGML_BELL_PAUSE(); }
    int n = 0;
    for (int32_t i = 0; i < ggml_bell_picks(b); ++i) {
        if (b->ids[i] >= 0 && b->slots[i] < 0) {
            memcpy(down + (size_t) i * (size_t) b->n_embd, ggml_bell_rows(b) + (size_t) i * (size_t) b->n_embd, sizeof(float) * (size_t) b->n_embd);
            n++;
        }
    }
    b->rows_seq = (int32_t) b->seq;
    return n;
}

// --- the host's side ---

// spins until the card has written the next token's picks (seq differs from seen). 0: not within timeout_us (the card's graph died or never ran).
static inline int ggml_bell_host_wait(const struct ggml_bell * b, uint32_t seen, int64_t timeout_us) {
    struct timespec t0; int have_t0 = 0;
    for (uint32_t spins = 0; b->seq == seen; ++spins) {
        GGML_BELL_PAUSE();
        if ((spins & 0xffffu) == 0xffffu) {   // the clock only now and then: the wait is a few microseconds when all is well
            struct timespec t; timespec_get(&t, TIME_UTC);
            if (!have_t0) { t0 = t; have_t0 = 1; }
            if ((int64_t) (t.tv_sec - t0.tv_sec) * 1000000 + (t.tv_nsec - t0.tv_nsec) / 1000 > timeout_us) { return 0; }
        }
    }
    return 1;
}

// miss_ids[i]: pick i when the host has to compute it, else -1. Returns how many.
static inline int ggml_bell_host_misses(const struct ggml_bell * b, int32_t * miss_ids) {
    int n = 0;
    for (int32_t i = 0; i < ggml_bell_picks(b); ++i) {
        const int miss = b->ids[i] >= 0 && b->slots[i] < 0;
        miss_ids[i] = miss ? b->ids[i] : -1;
        n += miss;
    }
    return n;
}

// the rows of the token with this seq are written
static inline void ggml_bell_host_done(struct ggml_bell * b, uint32_t seq) { b->flag = seq; }
