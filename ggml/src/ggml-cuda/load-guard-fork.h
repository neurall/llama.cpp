#pragma once
// fork: when the kernel-load guard stops a graph (ggml-cuda.cu ggml_cuda_kernel_load_guard_fork). Pure, unit-tested in tests/test-oomretry-fork.cpp.
// It stops a graph only before any non-CPU split of the call ran: the call then goes back as never run. Once a split ran, the call cannot be taken
// back on a memory that cannot remove part of a call (a recurrent or short-conv state): Inkling on W10, a 4-token call stopped at a later split
// failed with "Compute error" (HTTP 500). There the graph runs on; a real out-of-memory still comes back as CUDA's own memory (fit -1).
#include <cstddef>
#include <cstdint>
#include <vector>

static inline bool ggml_cuda_load_guard_trips(size_t free_b, size_t need_b, int trips_before, int splits_ran) {
    return free_b < need_b && trips_before < 4 && splits_ran == 0;
}

// The recorded CUDA graph to drop next while the card is short of memory: the one unused for the longest time. used_at: a time for each graph, -1: not to be
// dropped (the graph about to run, or one without executables). -1: enough is free, or none is left
static inline int ggml_cuda_graph_drop_pick(size_t free_b, size_t want_b, const std::vector<int64_t> & used_at) {
    if (free_b >= want_b) { return -1; }
    int best = -1;
    for (int i = 0; i < (int) used_at.size(); ++i) {
        if (used_at[i] >= 0 && (best < 0 || used_at[i] < used_at[best])) { best = i; }
    }
    return best;
}

// May a graph be recorded now? A recorded graph takes CUDA's own memory for good: dropping one gives nothing back to the card (353 of 353 drops, Inkling 2 Mini
// with its draft, 2026-12-23), the driver only uses it for the next one. Recorded without a limit they filled the room, and the next 2 MiB of scratch or the
// KV's conversion failed (HTTP 500, abort). So keep_b bytes stay free for kernels and scratch: with less a graph runs unrecorded, except in the place of a
// dropped one, down to three quarters of keep_b
static inline bool ggml_cuda_graph_may_record(size_t free_b, size_t keep_b, size_t n_dropped) {
    return free_b >= keep_b || (n_dropped > 0 && free_b >= keep_b / 4 * 3);
}

// Is the place of a recorded graph free in CUDA's own memory? A graph destroyed after its 10 s without use (a pause between two requests) gives its memory
// to the next recording, not back to the card, as a dropped one does: the next graph is recorded there without a drop, and without the card's free bytes
// rising. live: the nodes of the context's recorded graphs now, peak: the most they were, need: the nodes of the graph about to run (0: it records nothing)
static inline bool ggml_cuda_graph_has_place(size_t live_nodes, size_t peak_nodes, size_t need_nodes) {
    return live_nodes + need_nodes <= peak_nodes;
}

// Does a graph unused for upstream's 10 s go? Not a recorded one while the card is short: its memory does not come back to the card, and the next recording is
// refused below the kept bytes. Inkling 2 Mini with copying on, 2026-12-27: every copy length recorded, 33 MiB free; the next prompt took longer than 10 s, every
// recording went, none was made again: one-token rounds 27 ms instead of 13 for the rest of the run. The number kept is bounded by the card's memory; a graph
// without a recording always goes, and a recording still leaves for a new one (ggml_cuda_graph_drop_pick)
static inline bool ggml_cuda_graph_idle_goes(int64_t idle_us, bool recorded, bool card_short) {
    return idle_us >= 10000000 && !(recorded && card_short);
}

// A recorded graph counts as in use for this long after its last run: it is not dropped for another (ggml_cuda_graphs_trim_fork), and recordings refused for
// this long were offered the place of every graph that went idle meanwhile
static constexpr int64_t GGML_CUDA_GRAPH_BUSY_US = 1000000;

// When the refusals in turn started. since: their start so far (0: none, or a recording ended them), last: the last refusal. Refusals with no gap as long
// as a graph stays in use are one run of them; after a recording or a longer gap a new run starts now
static inline int64_t ggml_cuda_graph_short_since(int64_t since, int64_t last, int64_t now) {
    return since > 0 && last > 0 && now - last < GGML_CUDA_GRAPH_BUSY_US ? since : now;
}

// Do refused recordings ask the cache for CUDA's room (llama_moe_cache_vram_watch_fork lends the tail area once more)? A graph is recorded at its second
// run and asks for its recording at every run after that. After the room's give-back in between they find only the bytes the give-back leaves, which the rule
// above keeps for kernels and scratch, and with no recorded graph to take the place of none is recorded for the rest of the run (ERNIE 5.5, GLM 5.3, DeepSeek V4 Flash
// on 8 GB, 2026-12-24: 131072 graph runs unrecorded, answers 11 to 24 % slower than the release). Only a context with no recorded graph asks, once its
// recordings were refused for as long as a graph stays in use: with a recorded one the next takes its place when it goes idle, and graphs in turn beyond
// those run unrecorded as before (a draft's graphs of every length took 475 MiB of the room, Inkling 2 Mini, 2026-12-22)
static inline bool ggml_cuda_graph_asks_room(int64_t refused_for_us, size_t n_recorded) {
    return n_recorded == 0 && refused_for_us >= GGML_CUDA_GRAPH_BUSY_US;
}
