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
