#pragma once
// fork: the RAM read rate, one code for the engine (llama-moecache-fork.cpp, measured at every start) and tests/test-bw-probe-fork.cpp
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

// the RAM read rate: 1 GiB read by 1/4, 1/2, 3/4 and all hardware threads, each count 3 times, the fastest; the clock starts when every thread
// waits on the barrier (timed from before the threads started, the thread start-up counted as reading: PC1 read 106.7 of 120.2 GB/s at a fixed
// half of the threads, tests/test-bw-probe-fork.cpp failed the release build rel_sm86, 2026-12-16). `nt_best`: the thread count that read fastest
static inline double ram_read_probe_fork(unsigned * nt_best = nullptr) {
    const unsigned hw = std::max(2u, std::thread::hardware_concurrency());
    std::vector<uint64_t> buf(((size_t) 1 << 30) / 8, 1);   // touched here, so the passes read resident memory
    double best = 0.0;
    for (unsigned nt : { hw / 4, hw / 2, hw * 3 / 4, hw }) {
        nt = std::max(1u, nt);
        for (int pass = 0; pass < 3; ++pass) {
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
            const double g = (double) (buf.size() * 8) / std::max(1e-9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count()) / 1e9;
            if (g > best) { best = g; if (nt_best) { *nt_best = nt; } }
        }
    }
    return best;
}
