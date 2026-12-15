#pragma once
// fork: the host's wait for a decode bell (ggml/src/ggml-bell-fork.h), with a way out when the bell will never ring.
// The bells of a card's graph are served on the scheduler's bell thread from before the graph is launched. A launch that fails before the layer's bell
// kernel ran (the CUDA backend found no room for a kernel that loads on its first use and gave the call back to run again with more room) left that
// thread waiting: 10 s later it aborted the process with "bell: a layer never rang" (Qwen3.8 Flash Next IQ4_XS with its MTP draft at depth 3, one
// RTX 3090, 2026-11-28; the same under run.py -ev kern). The scheduler now says so (ggml_backend_sched_bell_cancelled_fork) and the wait returns.
#include <cstdint>

// spins until *seq moves on from seen. poll() runs every spin (the prediction bells); now_us() is a clock; cancelled() says the launch of the graph this
// bell is in failed and what it had launched has ended: no bell of it rings any more. pause(): the spin's breath.
//  1: the bell rang (also when it rang just before the launch was given up: its layer ran, its rows are waited for)
//  0: not within timeout_us
// -1: cancelled
template <class Poll, class Now, class Cancelled, class Pause>
static inline int bell_wait_fork(const volatile uint32_t * seq, uint32_t seen, int64_t timeout_us, Poll && poll, Now && now_us, Cancelled && cancelled, Pause && pause) {
    int64_t t0 = -1;
    for (uint32_t spins = 0; *seq == seen; ++spins) {
        poll();
        pause();
        if ((spins & 0x3ffu) == 0x3ffu && cancelled()) {
            return *seq == seen ? -1 : 1;
        }
        if ((spins & 0xffffu) == 0xffffu) {   // the clock only now and then: the wait is a few microseconds when all is well
            const int64_t t = now_us();
            if (t0 < 0) { t0 = t; }
            if (t - t0 > timeout_us) { return 0; }
        }
    }
    return 1;
}

// the rings one layer owes the host in a split. A layer can ring several times a split (a looped layer's visits: Inkling 2's layers 6-17 three times a
// token), and the card does not wait at a ring without misses, so it can be a whole visit ahead of the host. The host took the card's newest seq as the
// one it served: a later node of the same layer then waited for a ring the card had already made, 10 s, and the process aborted ("bell: a layer never
// rang", W10 Inkling 12k request 2, on the builds before and after the pool series, 2026-12-15). Now each node waits for its own ring, counted from the
// split's start (bell_count_arm, on the scheduler thread before the launch: none of the split's bells has rung yet, and every bell of the splits before
// it was served), and serves the card's newest ring unless an earlier node of the split served it already.
struct bell_count_fork {
    uint32_t want = 0;   // the seq of the ring the node being served waits for
    uint32_t seen = 0;   // the seq the host served last
};
static inline void bell_count_arm(bell_count_fork & c, uint32_t seq) { c.want = seq; }
// the node's ring: the wait ends once the card's seq moved on from the value returned minus 1 (the node before waited for that ring)
static inline uint32_t bell_count_next(bell_count_fork & c) { return ++c.want; }
// after the wait, with the card's seq read once: true when the card's newest ring is still to serve. False: an earlier node served it, the rings between
// had no misses (the card would have waited at one) and need nothing
static inline bool bell_count_take(bell_count_fork & c, uint32_t seq) {
    if (seq == c.seen) { return false; }
    c.seen = seq;
    return true;
}
