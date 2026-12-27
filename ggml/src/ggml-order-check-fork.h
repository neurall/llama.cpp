#pragma once
// fork: the order check. A race between two queues of a card shows only when the timing is right (Gemma 4 31B, 2026-12-27: 2 of 3 warm requests; the unit test of the bug before it,
// bug-log 65, checked one writer's rule and could not see another writer). This finds the missing fence itself: every queue, event and the host carry a vector clock, every access to
// bytes of a card is kept with its queue's tick, and a later access over the same bytes, one of the two a write, must know that tick.
// Pure (no ggml types): queues and events are opaque pointers, the host is the null queue. All threads count as one host: their own hand-overs are not modelled, so none is reported.
#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct order_check {
    using clock = std::map<const void *, uint64_t>;
    struct access { uintptr_t lo, hi; const void * q; uint64_t tick; bool write; std::string who; };
    std::map<const void *, clock> queues, events;
    std::vector<access> a;

    static void merge(clock & d, const clock & s) { for (const auto & k : s) { uint64_t & v = d[k.first]; if (v < k.second) { v = k.second; } } }
    // what queue q knows when its next piece of work starts: its own past, and what the host knew when it queued it
    clock & now(const void * q) { clock & c = queues[q]; if (q != nullptr) { merge(c, queues[nullptr]); } return c; }

    void record(const void * ev, const void * q) { events[ev] = now(q); }
    void wait(const void * q, const void * ev) { auto it = events.find(ev); if (it != events.end()) { merge(now(q), it->second); } }
    void join(const void * q, const void * other) { const clock c = now(other); merge(now(q), c); }   // q waits for all of other's work so far (q null: the host drains it)
    void forget_event(const void * ev) { events.erase(ev); }
    void forget(uintptr_t lo, size_t n) {   // the memory went back to the driver
        size_t k = 0;
        for (size_t i = 0; i < a.size(); i++) { if (a[i].hi <= lo || a[i].lo >= lo + n) { if (k != i) { a[k] = std::move(a[i]); } k++; } }
        a.resize(k);
    }
    // q reads or writes [lo, hi). true: an earlier access there conflicts and nothing orders q behind it (*old: the first such)
    bool touch(const void * q, uintptr_t lo, uintptr_t hi, bool write, const char * who, access * old = nullptr) {
        clock & c = now(q);
        const uint64_t t = ++c[q];
        bool bad = false;
        std::vector<access> keep;   // what sticks out of a range that is replaced
        size_t k = 0;
        for (size_t i = 0; i < a.size(); i++) {
            access & x = a[i];
            const bool over = x.lo < hi && x.hi > lo;
            if (over && x.q != q && (write || x.write)) {
                const auto it = c.find(x.q);
                if (it == c.end() || it->second < x.tick) { if (!bad && old) { *old = x; } bad = true; }
            }
            if (over && (write || (!x.write && x.q == q))) {   // this one stands for it from now on
                if (x.lo < lo) { keep.push_back(x); keep.back().hi = lo; }
                if (x.hi > hi) { keep.push_back(x); keep.back().lo = hi; }
                continue;
            }
            if (k != i) { a[k] = std::move(a[i]); }
            k++;
        }
        a.resize(k);
        a.insert(a.end(), keep.begin(), keep.end());
        a.push_back({ lo, hi, q, t, write, who ? who : "" });
        return bad;
    }
};
