#pragma once
// fork: the fence ledger. Every graph placement in a card's pool (a scheduler's external buffer range, ggml_backend_sched_set_external_buffer) is recorded with
// its owner and the owner's fence: the event recorded on the card's stream behind the owner's last graph there. A scheduler that starts a graph on bytes another
// owner used last waits for that owner's fence first, so two graphs never use the same bytes at the same time, whatever stream or host path writes them.
// Why: the MTP draft keeps one scheduler per call shape (draft_park), all placed in one draft area; with the micro-batch pipeline the decode scheduler's input
// copies (on the host, outside the card's stream, after a wait for its OWN events only) overwrote the catch-up graph's row ids while it still ran: k_set_rows
// "Out of range Address" on card 1 (Qwen3.8 + MTP on 2 x 3090 at the night cap, 2026-12-02). The pool's own records (owners per block, --moe ledger=1) say who
// owns bytes, not until when the GPU still uses them.
// Pure (no ggml types): ranges are absolute addresses per device, fences and owners opaque pointers; the scheduler waits and records (ggml-backend.cpp).
#include <cstdint>
#include "ggml-backend-fork.h"   // fork API
#include <vector>

struct fence_ledger {
    struct fence { void * ev = nullptr; void * be = nullptr; };   // the owner's event on that card, and its backend (synchronized when it has no events)
    struct entry { const void * dev; uintptr_t lo, hi; const void * owner; fence f; };
    struct hit   { const void * owner; uintptr_t lo, hi; fence f; };   // another owner's bytes under a claim (clipped to it): the caller waits for f
    std::vector<entry> e;   // disjoint per device

    // `owner` takes [lo, hi) on `dev`: the fences of OTHER owners whose ranges overlap it are appended to `wait` (each fence once, with the bytes it covers
    // under the claim; the caller waits for them before its graph writes there). The overlapping parts become the owner's with its fence; the parts of every
    // range outside [lo, hi) stay as they were. The owner's own earlier ranges need no wait: its own stream order and copy events order its graphs.
    void claim(const void * dev, uintptr_t lo, uintptr_t hi, const void * owner, fence f, std::vector<hit> & wait) {
        if (hi <= lo) { return; }
        std::vector<entry> out;
        out.reserve(e.size() + 3);
        for (const entry & x : e) {
            if (x.dev != dev || x.hi <= lo || x.lo >= hi) { out.push_back(x); continue; }
            if (x.owner != owner) {
                const uintptr_t a = x.lo > lo ? x.lo : lo, b = x.hi < hi ? x.hi : hi;
                bool seen = false;
                for (hit & w : wait) {
                    if (w.f.ev == x.f.ev && w.f.be == x.f.be) { seen = true; w.lo = w.lo < a ? w.lo : a; w.hi = w.hi > b ? w.hi : b; }
                }
                if (!seen) { wait.push_back({ x.owner, a, b, x.f }); }
            }
            if (x.lo < lo) { out.push_back({ x.dev, x.lo, lo, x.owner, x.f }); }
            if (x.hi > hi) { out.push_back({ x.dev, hi, x.hi, x.owner, x.f }); }
        }
        out.push_back({ dev, lo, hi, owner, f });
        e.swap(out);
    }

    // the owner is gone and its fences were waited for: its ranges hold nothing in flight
    void release(const void * owner) {
        size_t n = 0;
        for (const entry & x : e) { if (x.owner != owner) { e[n++] = x; } }
        e.resize(n);
    }

    // bytes of `dev` in [lo, hi) last used by `owner` (tests)
    uint64_t owned(const void * dev, uintptr_t lo, uintptr_t hi, const void * owner) const {
        uint64_t s = 0;
        for (const entry & x : e) {
            if (x.dev == dev && x.owner == owner && x.hi > lo && x.lo < hi) { s += (x.hi < hi ? x.hi : hi) - (x.lo > lo ? x.lo : lo); }
        }
        return s;
    }
};
