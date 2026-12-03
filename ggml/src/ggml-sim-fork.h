#pragma once

// fork: --moe sim-vram / sim-ram with several runs on one machine (GGML_SIM_SHARED=1, run.py slots: 3 simulated 8 GB cards on one 24 GB card, 6 simulated
// 32 GB machines in one 256 GB box, user 2026-12-03). The plain sim fixes the gap at the first reading (simulated free = real free - gap), so every sibling's
// later allocation came off this process's simulated card and RAM too: its pool, the out-of-memory fit and the layer-major default then planned for less than the
// simulated machine has. Shared: the simulated free memory is what was given at the first reading less what THIS process took since (its own bytes: NVML's
// per-process VRAM, its own resident set for the RAM, pinned pages included), never more than the real free memory.

#include <cstddef>
#include <cstdio>
#include <cstdlib>

static inline bool ggml_sim_shared_fork() {
    const char * e = getenv("GGML_SIM_SHARED");
    return e && atoi(e) != 0;
}

// keep: free bytes given at the first reading; own0, own_now: this process's bytes then and now; real_free: the machine's free bytes now
static inline size_t ggml_sim_shared_free_fork(size_t keep, size_t own0, size_t own_now, size_t real_free) {
    const size_t grew = own_now > own0 ? own_now - own0 : 0;
    const size_t f = keep > grew ? keep - grew : 0;
    return f < real_free ? f : real_free;
}

// this process's resident bytes (pinned host memory counts: cudaMallocHost and cudaHostRegister pages, checked 2026-12-03); 0 when unknown
static inline size_t ggml_sim_own_rss_fork() {
#if defined(__linux__)
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) { return 0; }
    char line[256];
    size_t kb = 0;
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "VmRSS: %zu kB", &kb) == 1) { break; }
    }
    fclose(f);
    return kb << 10;
#else
    return 0;   // shortcut: shared sim is Linux only (the slots run on PC1); other systems keep the plain sim
#endif
}

// RAM: the bytes an available-RAM reader takes off its reading `avail`. Plain sim: held (the gap at the first reading). Shared: so that what is left is the RAM given
// at the first reading (GGML_SIM_RAM_KEEP, set by common_hog) less this process's resident growth since (GGML_SIM_RAM_RSS0)
static inline size_t ggml_sim_ram_sub_fork(size_t avail, size_t held) {
    const char * k = getenv("GGML_SIM_RAM_KEEP");
    const char * r = getenv("GGML_SIM_RAM_RSS0");
    if (!ggml_sim_shared_fork() || !k || !r) { return held < avail ? held : avail; }
    const size_t rss = ggml_sim_own_rss_fork();
    if (rss == 0) { return held < avail ? held : avail; }
    return avail - ggml_sim_shared_free_fork((size_t) strtoull(k, nullptr, 10), (size_t) strtoull(r, nullptr, 10), rss, avail);
}
