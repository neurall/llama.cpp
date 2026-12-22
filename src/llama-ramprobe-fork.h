#pragma once
// fork: the RAM read rate, one code for the engine (llama-moecache-fork.cpp, measured at every start) and tests/test-bw-probe-fork.cpp
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

// one timed read of `buf` by nt threads, GB/s. The clock starts when every thread waits on the barrier (timed from before the threads started, the
// thread start-up counted as reading: PC1 read 106.7 of 120.2 GB/s at a fixed half of the threads, tests/test-bw-probe-fork.cpp failed the release
// build rel_sm86, 2026-12-16)
static inline double ram_read_pass_fork(const std::vector<uint64_t> & buf, unsigned nt) {
    std::atomic<unsigned> ready{0};
    std::atomic<bool> go{false};
    std::atomic<uint64_t> sink{0};
    std::vector<std::thread> th;
    for (unsigned i = 0; i < nt; ++i) {
        th.emplace_back([&, i]() {
            const size_t a = buf.size() / nt * i, b = i + 1 == nt ? buf.size() : buf.size() / nt * (i + 1);
            ready.fetch_add(1);
            while (!go.load(std::memory_order_acquire)) {}
            uint64_t x = 0;
            for (size_t k = a; k < b; ++k) { x += buf[k]; }
            sink += x;
        });
    }
    while (ready.load() < nt) {}
    const auto t1 = std::chrono::steady_clock::now();
    go.store(true, std::memory_order_release);
    for (auto & t : th) { t.join(); }
    return (double) (buf.size() * 8) / std::max(1e-9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count()) / 1e9;
}

// other work at start (the SSD probe, a model load, the OS) only slows a pass, never speeds it, so the fastest pass is the rate; one more round is
// worth it while it still raised the best by more than its own passes differ among themselves (user 2026-12-18: "measured pcie ssd or ram bw must
// be measured properly, it killed us many times"; W10 read 30-44 GB/s in 134 of 2311 starts against a median of 47.5)
static inline bool ram_probe_settled_fork(double best_before, double best_after, double round_spread) {
    return best_after - best_before <= round_spread;
}

// the RAM read rate: 1 GiB read by 1/4, 1/2, 3/4 and all hardware threads, 3 passes each, then rounds of 3 passes at the fastest count until a round
// no longer raises the best beyond its own spread (ram_probe_settled_fork), within `budget_s` (the start's few seconds). `nt_best`: the thread count
// that read fastest; `n_pass`: the passes it took
static inline double ram_read_probe_fork(unsigned * nt_best = nullptr, unsigned * n_pass = nullptr, double budget_s = 2.0) {
    const unsigned hw = std::max(2u, std::thread::hardware_concurrency());
    std::vector<uint64_t> buf(((size_t) 1 << 30) / 8, 1);   // touched here, so the passes read resident memory
    const auto t0 = std::chrono::steady_clock::now();
    double best = 0.0;
    unsigned nb = 1, np = 0;
    for (unsigned nt : { hw / 4, hw / 2, hw * 3 / 4, hw }) {
        nt = std::max(1u, nt);
        for (int pass = 0; pass < 3; ++pass, ++np) {
            const double g = ram_read_pass_fork(buf, nt);
            if (g > best) { best = g; nb = nt; }
        }
    }
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < budget_s) {
        double lo = 1e30, hi = 0.0;
        for (int pass = 0; pass < 3; ++pass, ++np) { const double g = ram_read_pass_fork(buf, nb); lo = std::min(lo, g); hi = std::max(hi, g); }
        const double before = best;
        best = std::max(best, hi);
        if (ram_probe_settled_fork(before, best, hi - lo)) { break; }
    }
    if (nt_best) { *nt_best = nb; }
    if (n_pass) { *n_pass = np; }
    return best;
}
