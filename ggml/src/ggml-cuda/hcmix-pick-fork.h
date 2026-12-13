#pragma once
// test: tests/test-hcmix-pick-fork.cpp (no GPU)
#include <initializer_list>
// fork: the K slice of the hc mix down kernel (hcf2_down, hcmix-fork.cu), computed per shape and card instead of fixed (user 2026-12-12: "split count
// calculated ... lowest total latency"). Both kernels are bound by memory, so each is estimated in bytes moved by its busiest SM plus one memory latency
// per wave of blocks (a block's loads are issued once and waited for: the wave's latency is not hidden by another wave of the same kernel).
//   down: ceil(R/8) x K/KB blocks of 256 threads; a block moves 8 rows of KB/32 Q8_0 blocks (34 bytes each) and its x slice (KB x nt floats)
//   up:   n_up blocks; a block moves 32 Q6_K rows (210 bytes each) and reads the down kernel's sums: every slice's partial (det: K/KB x R x nt floats)
//         or one atomic sum a stream (n_sum x R x nt floats)
// Smaller slices give more blocks (fewer bytes a wave) but more waves and, in det mode, more partials for every up block to read.
// lat_bytes: one memory latency in bytes of one SM's share of the bandwidth (latency x bandwidth / SMs), from the caller's device numbers.

struct hcf2_pick_fork {
    int    kb;          // chosen K slice
    double est_down;    // bytes-equivalent on the busiest SM, down kernel
    double est_up;      // same, up kernel
};

// slots: the card's resident block slots for the kernel (SMs x blocks an SM, from the occupancy API): blocks past them run in a further wave
static inline double hcf2_est_down_fork(int K, int R, int nt, int kb, int slots, double lat_bytes) {
    const long blocks = (long) ((R + 7) / 8) * (K / kb);
    const long waves  = (blocks + slots - 1) / slots;
    return (double) waves * (8.0 * kb / 32 * 34 + (double) kb * nt * 4 + lat_bytes);
}

static inline double hcf2_est_up_fork(int K, int R, int nt, int kb, int n_up, int n_sum, bool det, int slots, double lat_bytes) {
    const long waves = (n_up + slots - 1) / slots;
    const double sums = (double) (det ? K / kb : n_sum) * R * nt * 4;
    return (double) waves * (32.0 * 210 + sums + lat_bytes);
}

// candidates: the slices the kernel is compiled for, that divide K (and n_embd when the norm is deferred: a slice inside one stream)
// slots_down, slots_up: per candidate slice (256, 512, 1024), each kernel's slots (shared memory and registers differ by slice; det up stages K/kb partials)
static inline hcf2_pick_fork hcf2_pick_kb_fork(int K, int R, int nt, int n_embd, bool norm, int n_up, int n_sum, bool det, const int slots_down[3], const int slots_up[3],
                                               double lat_bytes) {
    hcf2_pick_fork best = { 0, 0.0, 0.0 };
    int i = -1;
    for (int kb : { 256, 512, 1024 }) {
        ++i;
        if (K % kb != 0 || (norm && n_embd % kb != 0) || slots_up[i] <= 0) {   // slots_up 0: the up block's shared memory does not fit at this slice
            continue;
        }
        const double d = hcf2_est_down_fork(K, R, nt, kb, slots_down[i], lat_bytes), u = hcf2_est_up_fork(K, R, nt, kb, n_up, n_sum, det, slots_up[i], lat_bytes);
        if (best.kb == 0 || d + u < best.est_down + best.est_up) {
            best = { kb, d, u };
        }
    }
    return best;
}

// fork: the up kernel's block (hcf2_up_q6k): 8, 16 or 32 warps of rpw Q6_K rows each = D columns of every stream; n_embd / D blocks. Every block reads all
// the down kernel's sums (sums bytes) whatever its size, so fewer, larger blocks read them fewer times. Estimated as the down slice is: the bytes the
// busiest SM moves (the blocks it holds in a wave: the wave's blocks spread over the SMs, at most the kernel's slots) plus one memory latency a wave.
// slots[i]: the card's resident block slots at 8, 16, 32 warps (0: that block does not fit the shape). Returns warps 0 when none fits.
struct hcf2_pick_up_fork {
    int    warps;
    double est;   // bytes-equivalent on the busiest SM
};

static inline double hcf2_est_up_sm_fork(int n_up, int rows, double sums, int slots, int nsm, double lat_bytes) {
    double est = 0.0;
    for (int left = n_up; left > 0; left -= slots) {
        const int wave = left < slots ? left : slots;
        est += (double) ((wave + nsm - 1) / nsm) * (rows * 210.0 + sums) + lat_bytes;
    }
    return est;
}

static inline hcf2_pick_up_fork hcf2_pick_up_warps_fork(int n_embd, int hc, int rpw, double sums, const int slots[3], int nsm, double lat_bytes) {
    hcf2_pick_up_fork best = { 0, 0.0 };
    int i = -1;
    for (int warps : { 8, 16, 32 }) {
        ++i;
        const int rows = warps * rpw;
        if (slots[i] <= 0 || rows % hc != 0 || n_embd % (rows / hc) != 0) {
            continue;
        }
        const double e = hcf2_est_up_sm_fork(n_embd / (rows / hc), rows, sums, slots[i], nsm, lat_bytes);
        if (best.warps == 0 || e < best.est) {
            best = { warps, e };
        }
    }
    return best;
}

// fork: the down kernel's rows a block (hcf2_down: 8, 16 or 32, a warp a row), for the slice kb already picked: ceil(R / rows) x K / kb blocks, each
// moving its rows of the slice and staging the slice of x (kb x nt floats) whatever its rows. Estimated as the up block above.
struct hcf2_pick_down_fork {
    int    rows;
    double est;   // bytes-equivalent on the busiest SM
};

static inline double hcf2_est_down_sm_fork(int K, int R, int nt, int kb, int rows, int slots, int nsm, double lat_bytes) {
    double est = 0.0;
    for (long left = (long) ((R + rows - 1) / rows) * (K / kb); left > 0; left -= slots) {
        const long wave = left < slots ? left : slots;
        est += (double) ((wave + nsm - 1) / nsm) * ((double) rows * kb / 32 * 34 + (double) kb * nt * 4) + lat_bytes;
    }
    return est;
}

static inline hcf2_pick_down_fork hcf2_pick_down_rows_fork(int K, int R, int nt, int kb, const int slots[3], int nsm, double lat_bytes) {
    hcf2_pick_down_fork best = { 0, 0.0 };
    int i = -1;
    for (int rows : { 8, 16, 32 }) {
        ++i;
        if (slots[i] <= 0 || kb <= 0) {
            continue;
        }
        const double e = hcf2_est_down_sm_fork(K, R, nt, kb, rows, slots[i], nsm, lat_bytes);
        if (best.rows == 0 || e < best.est) {
            best = { rows, e };
        }
    }
    return best;
}
