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

// The window's uses that repeat an earlier row of the same round. A round with drafts runs several rows at once and neighbouring tokens ask for the same experts: one
// round alone gave an expert the 2 uses that let it into the cache, rows of refused drafts included. Admission counts win_count - again: rounds, whatever the drafts are.
// The ring holds such a use as id | AGAIN. (A round's first row leaves the window a few rows before its last: the expert counts one use less for those rows.)
struct llama_round_uses_fork {
    static constexpr int32_t AGAIN = 1 << 30;
    std::vector<uint32_t> again, last;   // expert -> repeats in the window; the round of its last use
    uint32_t round = 0;

    void init(size_t n_expert) { again.assign(n_expert, 0); last.assign(n_expert, 0); round = 0; }
    int32_t use(int32_t id) {   // what the ring holds for this use
        const bool a = last[id] == round;
        last[id] = round;
        again[id] += a;
        return a ? id | AGAIN : id;
    }
    int32_t leave(int32_t v) {   // a use leaves the window; returns its id
        const int32_t id = v & ~AGAIN;
        again[id] -= (v & AGAIN) != 0;
        return id;
    }
};
