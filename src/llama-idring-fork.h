#pragma once
// fork: the expert ids of a layer's last `cap` tokens, oldest first, in buffers allocated once (cap x k ids).
// The cache counts each expert's uses in that window (win_count); every id that leaves the window goes to `leave`.
// A deque of one vector a token allocated 2-5 times a token and layer.
#include <cstdint>
#include <vector>

struct llama_id_ring_fork {
    std::vector<int32_t>  buf;   // token slot r holds its ids at buf[r * k ...]
    std::vector<uint16_t> n;     // ids of the token in slot r
    int32_t head = 0, size = 0, cap = 0, k = 0;

    void clear() { head = size = 0; }

    // window `c` tokens of up to `kk` ids: on a change every held id leaves, then the ring starts empty
    template <class F> void fit(int32_t c, int32_t kk, F && leave) {
        if (cap == c && k >= kk) { return; }
        for (int32_t q = 0; q < size; ++q) { const int32_t r = (head + q) % cap; for (int32_t j = 0; j < n[r]; ++j) { leave(buf[(size_t) r * k + j]); } }
        cap = c; k = kk;
        buf.assign((size_t) cap * k, 0); n.assign(cap, 0); clear();
    }
    // a new token: when full, the oldest token's ids leave; returns the new token's slot
    template <class F> int32_t push(F && leave) {
        if (size >= cap) {
            for (int32_t j = 0; j < n[head]; ++j) { leave(buf[(size_t) head * k + j]); }
            head = (head + 1) % cap; size--;
        }
        const int32_t r = (head + size) % cap;
        n[r] = 0; size++;
        return r;
    }
    void add(int32_t r, int32_t id) { buf[(size_t) r * k + n[r]++] = id; }   // at most k ids a token (fit)
};
