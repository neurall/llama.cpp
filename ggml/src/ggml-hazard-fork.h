#pragma once
// fork: the host hazard map (bug-log 29 class: an async copy whose host bytes someone else touches before it ran; the same class as the fence ledger's 2026-12-02
// case). An async copy between host memory and a card is queued on the card's stream and touches its host bytes when the stream gets there, not at the call. This
// map knows every such copy still in flight, by host byte range: who queued it (the agent: a backend, its stream), read or write, and the fence it ends behind (a
// sequence number on the agent's timeline; the caller records one event per batch of copies, not one per copy). Whoever touches host bytes asks first and waits
// only for the fences of the copies that overlap them and conflict:
//   read after write, write after read, write after write: wait for the copy before; read with read, or no overlap: no wait.
//   the same agent's copies need no wait among themselves (one stream runs them in order).
// The copies register themselves inside the copy functions (ggml_backend_tensor_set_async / get_async / copy_async), so no caller can forget; a host thread that
// writes or reads bytes through a raw pointer asks with touch. Every wait for host bytes is a host wait: a copy from pageable memory reads its source at the call.
// Pure (no ggml types, no GPU): agents are opaque pointers, the caller waits for the fences this returns and tells the map what it recorded and what passed.
// check: every upload's source is summed at the call and again when its fence passed; a difference names a host write that did not ask (verify()).
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

struct hazard_map {
    // open: the batch being queued now; last: the batch of the copy armed last; rec: the last batch with the agent's event recorded behind it; done: the last
    // batch known to have run
    struct agent { const void * id; uint64_t open = 1, last = 0, rec = 0, done = 0; };
    struct ent   { uintptr_t lo, hi; const void * ag; uint64_t seq; bool w; uint64_t sum; };   // seq 0: its copy is being queued right now
    struct need  { const void * ag; uint64_t seq; };                                             // wait until the agent's batch seq has run
    struct bad   { uintptr_t lo, hi; const void * ag; };                                         // check: bytes rewritten under an upload still in flight
    std::mutex mu; std::condition_variable cv;
    std::vector<agent> ags; std::vector<ent> e; std::vector<bad> found;
    std::atomic<size_t> n{0};   // entries in the map: 0 is every caller's fast way out, without the lock
    std::atomic<size_t> peak{0};   // the most entries at once (the map is searched entry by entry: a peak in the thousands says copies are not retired)
    bool check = false;

    static uint64_t sum_of(const void * p, size_t len) {
        uint64_t h = 0x9E3779B97F4A7C15ull, v = 0; size_t i = 0;
        for (; i + 8 <= len; i += 8) { memcpy(&v, (const char *) p + i, 8); h = (h ^ v) * 0x100000001B3ull; h ^= h >> 29; }
        for (v = 0; i < len; i++) { v = v << 8 | ((const unsigned char *) p)[i]; }
        return (h ^ v ^ len) * 0x100000001B3ull;
    }

    // An agent's copy over host bytes [lo, hi) is about to be queued (self), or a host thread is about to touch them (self nullptr): the fences to wait for go
    // into out (one per agent, its latest). A copy's own entry goes in now, marked as being queued; armed() gives it its batch once the copy is on the stream.
    void begin(const void * self, uintptr_t lo, uintptr_t hi, bool w, std::vector<need> & out) {
        if (hi <= lo) { return; }
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&]() { for (const ent & x : e) { if (x.seq == 0 && hits(x, self, lo, hi, w)) { return false; } } return true; });
        for (const ent & x : e) {
            if (!hits(x, self, lo, hi, w) || x.seq <= ag_of(x.ag).done) { continue; }
            bool seen = false;
            for (need & d : out) { if (d.ag == x.ag) { seen = true; if (x.seq > d.seq) { d.seq = x.seq; } } }
            if (!seen) { out.push_back({ x.ag, x.seq }); }
        }
        if (self) {
            e.push_back({ lo, hi, self, 0, w, 0 });
            n.store(e.size(), std::memory_order_release);
            if (e.size() > peak.load(std::memory_order_relaxed)) { peak.store(e.size(), std::memory_order_relaxed); }
        }
    }
    // the copy is on the agent's stream: it belongs to the batch open now. An older entry of the same bytes by the same agent is covered by this one (one stream)
    void armed(const void * self, uintptr_t lo, uintptr_t hi, bool w, uint64_t sum = 0) {
        if (hi <= lo) { return; }
        {
            std::lock_guard<std::mutex> lk(mu);
            agent & a = ag_of(self);
            size_t k = 0;
            for (size_t i = 0; i < e.size(); i++) {
                ent & x = e[i];
                if (x.ag == self && x.lo == lo && x.hi == hi && x.w == w) {
                    if (x.seq == 0) { x.seq = a.open; x.sum = sum; a.last = a.open; }
                    else {   // the same bytes queued again while the copy before is in flight: with other content they were rewritten under it
                        if (check && !w && x.sum != sum && x.seq > a.done) { found.push_back({ lo, hi, self }); }
                        continue;
                    }
                }
                e[k++] = x;
            }
            e.resize(k); n.store(k, std::memory_order_release);
        }
        cv.notify_all();
    }
    // nothing was queued after all (the copy ran blocking, or not at all)
    void cancel(const void * self, uintptr_t lo, uintptr_t hi, bool w) {
        {
            std::lock_guard<std::mutex> lk(mu);
            for (size_t i = 0; i < e.size(); i++) {
                if (e[i].ag == self && e[i].seq == 0 && e[i].lo == lo && e[i].hi == hi && e[i].w == w) { e[i] = e.back(); e.pop_back(); break; }
            }
            n.store(e.size(), std::memory_order_release);
        }
        cv.notify_all();
    }
    // The agent's open batch ends here: the caller records an event (or drains the agent) AFTER this call. Its own event: recorded() with the value returned.
    // Any event or drain that passed later: passed() with it. A copy armed between this call and the record gets the next batch: later than its place, never earlier.
    uint64_t close(const void * ag) { std::lock_guard<std::mutex> lk(mu); return ag_of(ag).open++; }
    // copies armed that the agent's own event does not cover yet: an event behind them is due
    bool dirty(const void * ag) { std::lock_guard<std::mutex> lk(mu); const agent & a = ag_of(ag); return a.last > a.rec && a.last > a.done; }
    void recorded(const void * ag, uint64_t seq) { std::lock_guard<std::mutex> lk(mu); agent & a = ag_of(ag); if (seq > a.rec) { a.rec = seq; } }
    uint64_t rec_of(const void * ag) { std::lock_guard<std::mutex> lk(mu); return ag_of(ag).rec; }
    // 0: the batch has run; 1: an event is recorded behind it (wait for the agent's event); 2: still open (close it, record, then wait)
    int state(const void * ag, uint64_t seq) { std::lock_guard<std::mutex> lk(mu); const agent & a = ag_of(ag); return seq <= a.done ? 0 : seq <= a.rec ? 1 : 2; }
    // every batch of the agent up to seq has run: its copies leave the map. check: an upload's source must still hold what was queued
    void passed(const void * ag, uint64_t seq) {
        {
            std::lock_guard<std::mutex> lk(mu);
            agent & a = ag_of(ag);
            if (seq > a.done) { a.done = seq; }
            if (a.rec < a.done) { a.rec = a.done; }
            size_t k = 0;
            for (size_t i = 0; i < e.size(); i++) {
                const ent & x = e[i];
                if (x.ag == ag && x.seq != 0 && x.seq <= a.done) {
                    // shortcut: reads the source again; a source freed before its copy left the map is read after free. Upgrade: a free door for non-ggml sources.
                    if (check && !x.w && sum_of((const void *) x.lo, x.hi - x.lo) != x.sum) { found.push_back({ x.lo, x.hi, ag }); }
                    continue;
                }
                e[k++] = x;
            }
            e.resize(k); n.store(k, std::memory_order_release);
        }
        cv.notify_all();
    }
    // the agent is gone (its stream was drained by its owner): nothing of it is in flight
    void forget(const void * ag) {
        {
            std::lock_guard<std::mutex> lk(mu);
            size_t k = 0;
            for (size_t i = 0; i < e.size(); i++) { if (e[i].ag != ag) { e[k++] = e[i]; } }
            e.resize(k); n.store(k, std::memory_order_release);
            for (size_t i = 0; i < ags.size(); i++) { if (ags[i].id == ag) { ags[i] = ags.back(); ags.pop_back(); break; } }
        }
        cv.notify_all();
    }
    // check: the rewritten uploads found since the last call
    std::vector<bad> verify() { std::lock_guard<std::mutex> lk(mu); std::vector<bad> r; r.swap(found); return r; }

private:
    static bool hits(const ent & x, const void * self, uintptr_t lo, uintptr_t hi, bool w) { return x.ag != self && lo < x.hi && hi > x.lo && (x.w || w); }
    agent & ag_of(const void * id) {
        for (agent & a : ags) { if (a.id == id) { return a; } }
        ags.push_back({ id });
        return ags.back();
    }
};
