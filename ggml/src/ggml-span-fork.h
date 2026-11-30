// fork: copy a batch of small tensor parts that lie close together in one allocation as one span (ggml_backend_tensor_get_n / set_n).
//
// The KV state of the token-major layout (kv-token-major, kv-tail) is one part per cell, layer and K/V: Inkling 2 Mini's prompt save of 533 cells was 51264 parts
// of 2 KiB, in the reversed record (kv-tail: cell c in row size-1-c) whose device addresses fall as the host offsets rise, so they form no 2D runs, and it took
// 97.0 ms (1.12 GB/s, ~1.9 us a part) though the parts tile 533 whole record rows (rel_ernie4-ink24-ev.server.log, 2026-11-30). One copy of the covering span and
// a host memcpy of each part move the same bytes in a few large copies.
//
// The rule, from a part's cost: one call of its own costs CALL_S (the measured 1.9 us a part above, the bytes' own time included, so it is an upper bound), in a
// span its bytes and the gap before it cost (gap + size) / BW, the span's copy and the host memcpy each at least BW. A part joins the span before it when
// gap + size <= CALL_S * BW (CALL_BYTES): the bytes it adds take less time than the call it saves. BW 4 GB/s is the low end of a pageable device-to-host copy
// on PCIe 3/4 x16 and of one thread's memcpy, so the rule errs to the old part-by-part path. A part larger than CALL_BYTES never joins (its call is cheap next
// to its bytes), a span of one part is no span, and parts of different allocations (key) never share one.
// The load writes the span, so there a part joins only with no gap and no overlap: the span is then exactly the parts' bytes, nothing else is written.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

static constexpr double GGML_SPAN_CALL_S_FORK    = 1.9e-6;   // one part's own call (97.0 ms / 51264 parts)
static constexpr double GGML_SPAN_BW_FORK        = 4e9;      // bytes/s a span's copy and its host memcpy reach at least
static constexpr size_t GGML_SPAN_CALL_BYTES_FORK = (size_t) (GGML_SPAN_CALL_S_FORK * GGML_SPAN_BW_FORK);   // 7600 B
// the host landing buffer a span is copied through, in pieces (the fork's 32 MB landing cap)
static constexpr size_t GGML_SPAN_LANDING_FORK   = (size_t) 32 << 20;

struct ggml_span_part_fork {
    uintptr_t key;    // the allocation (the parts' root tensor)
    size_t    dev;    // offset in that allocation
    size_t    size;
};

struct ggml_span_fork {
    uintptr_t           key;
    size_t              begin, end;   // offsets in the allocation
    std::vector<size_t> parts;        // indices into the parts, by offset
};

// the spans worth one copy each; parts in none of them keep their own copies. exact: the load (no gap, no overlap between a span's parts).
static inline std::vector<ggml_span_fork> ggml_span_plan_fork(const std::vector<ggml_span_part_fork> & parts, size_t call_bytes, bool exact) {
    std::vector<size_t> order;
    order.reserve(parts.size());
    for (size_t i = 0; i < parts.size(); i++) {
        if (parts[i].size > 0 && parts[i].size <= call_bytes) { order.push_back(i); }
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return parts[a].key != parts[b].key ? parts[a].key < parts[b].key : parts[a].dev < parts[b].dev;
    });
    std::vector<ggml_span_fork> spans;
    ggml_span_fork cur;
    auto flush = [&]() { if (cur.parts.size() >= 2) { spans.push_back(cur); } cur.parts.clear(); };
    for (size_t i : order) {
        const ggml_span_part_fork & p = parts[i];
        const bool joins = !cur.parts.empty() && p.key == cur.key &&
            (exact ? p.dev == cur.end : (p.dev <= cur.end || p.dev - cur.end + p.size <= call_bytes));
        if (!joins) {
            flush();
            cur.key = p.key; cur.begin = p.dev; cur.end = p.dev;
        }
        cur.parts.push_back(i);
        cur.end = std::max(cur.end, p.dev + p.size);
    }
    flush();
    return spans;
}

// worth planning at all: the backends copy a 2D run (parts of one size a fixed stride apart in both memories) as one call, so a batch of n_runs such runs
// costs n_runs calls, and the spans pay off only when those calls cost more than the payload's extra pass through host memory (payload / BW).
static inline bool ggml_span_worth_fork(size_t n_runs, size_t payload, size_t call_bytes) {
    return n_runs * call_bytes > payload;
}
