// fork: a state copy (checkpoint, saved prompt) lands in fresh host memory, and the copying thread faulted its pages in one by one: 2.9 GB/s into new pages against
// 10.8 GB/s into touched ones (means of 681 and 147 stored copies, 2026-12-25; Gemma 4 31B takes two checkpoints of 800 MiB a request, 0.30 s each). Several threads
// touch them before the copy. Only bytes the copy writes are touched: what was written into the buffer before (the cells' data between the tensors' parts) stays.
#pragma once

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

// the parts (ascending, `data_offset` and `size` from the buffer's start) inside [lo, hi): fn(offset) at the first byte and at every page step after it
template <typename part, typename fn_t>
static inline void llama_touch_points_fork(const std::vector<part> & parts, size_t lo, size_t hi, size_t page, fn_t && fn) {
    auto it = std::lower_bound(parts.begin(), parts.end(), lo, [](const part & w, size_t at) { return w.data_offset + w.size <= at; });
    for (; it != parts.end() && it->data_offset < hi; ++it) {
        const size_t end = std::min(hi, it->data_offset + it->size);
        for (size_t at = std::max(lo, it->data_offset); at < end; at = (at / page + 1) * page) { fn(at); }
    }
}

template <typename part>
static inline void llama_touch_pages_fork(unsigned char * base, size_t bytes, const std::vector<part> & parts) {
    const size_t page = 4096;
    const size_t k = std::min<size_t>(std::thread::hardware_concurrency(), bytes / (256 * page));   // 256 faults take longer than a thread's start
    if (k < 2) { return; }
    const auto run = [&](size_t i) { llama_touch_points_fork(parts, bytes * i / k, bytes * (i + 1) / k, page, [&](size_t at) { base[at] = 0; }); };
    std::vector<std::thread> t;
    for (size_t i = 1; i < k; ++i) { t.emplace_back(run, i); }
    run(0);
    for (auto & x : t) { x.join(); }
}
