// Unit tests of the host hazard map (ggml/src/ggml-hazard-fork.h): an async copy touches its host bytes when its stream gets there, and whoever touches the
// same bytes before waits for exactly that copy. Streams are simulated (a queue of closures that run when someone waits); no GPU. bug-log 29 class.
#include "../ggml/src/ggml-hazard-fork.h"

#include <chrono>
#include <cstdio>
#include <deque>
#include <functional>
#include <thread>

static int g_fail = 0;
static void check(const char * what, bool ok) {
    if (!ok) { printf("FAIL %s\n", what); g_fail++; }
}

// a card's stream: work runs in queue order, and only when a waiter makes it run (the worst case: nothing ran by itself)
struct stream {
    std::deque<std::function<void()>> q;
    size_t queued = 0, ran = 0, ev_at = 0;   // ev_at: work queued when the event was recorded last
    void push(std::function<void()> f) { q.push_back(std::move(f)); queued++; }
    void record() { ev_at = queued; }
    void run_to(size_t k) { while (ran < k) { q.front()(); q.pop_front(); ran++; } }
    void sync_event() { run_to(ev_at); }
    void drain() { run_to(queued); }
};

// the glue of ggml-backend.cpp over simulated streams (ggml_hz_wait, ggml_backend_host_touch_fork, ggml_hz_op, ggml_hz_record, ggml_backend_synchronize)
struct sim {
    hazard_map m;
    int waits = 0;
    void wait(const hazard_map::need & nd) {
        stream & s = *(stream *) nd.ag;
        bool waited = false;
        for (int st; (st = m.state(nd.ag, nd.seq)) != 0; waited = true) {
            if (st == 2) { const uint64_t c = m.close(nd.ag); s.record(); m.recorded(nd.ag, c); }
            const uint64_t r = m.rec_of(nd.ag);
            s.sync_event();
            m.passed(nd.ag, r);
        }
        waits += waited;
    }
    void touch(const void * p, size_t len, bool w) {
        if (m.n.load() == 0) { return; }
        std::vector<hazard_map::need> nd;
        m.begin(nullptr, (uintptr_t) p, (uintptr_t) p + len, w, nd);
        for (const auto & d : nd) { wait(d); }
    }
    void upload(stream & s, const char * host, size_t len, char * dev) {
        std::vector<hazard_map::need> nd;
        m.begin(&s, (uintptr_t) host, (uintptr_t) host + len, false, nd);
        for (const auto & d : nd) { wait(d); }
        const uint64_t sum = m.check ? hazard_map::sum_of(host, len) : 0;
        s.push([=]() { memcpy(dev, host, len); });   // the source is read when the stream gets here
        m.armed(&s, (uintptr_t) host, (uintptr_t) host + len, false, sum);
    }
    void download(stream & s, const char * dev, char * host, size_t len) {
        std::vector<hazard_map::need> nd;
        m.begin(&s, (uintptr_t) host, (uintptr_t) host + len, true, nd);
        for (const auto & d : nd) { wait(d); }
        s.push([=]() { memcpy(host, dev, len); });
        m.armed(&s, (uintptr_t) host, (uintptr_t) host + len, true);
    }
    void record(stream & s) { if (m.n.load() != 0 && m.dirty(&s)) { const uint64_t c = m.close(&s); s.record(); m.recorded(&s, c); } }
    void synchronize(stream & s) { const uint64_t c = m.close(&s); s.drain(); m.passed(&s, c); }
};

static bool all(const char * p, size_t n, char v) { for (size_t i = 0; i < n; i++) { if (p[i] != v) { return false; } } return true; }

// layer-major's chunks: each writes the one host input buffer, queues its upload and its graph, and never drains the card (bug-log 29)
static void chunks(sim & x, stream & s, bool ask, char dev[3][64], size_t * graphs_run_at_touch) {
    static char host[64];
    for (int c = 0; c < 3; c++) {
        if (ask) { x.touch(host, sizeof(host), true); }
        if (c == 2 && graphs_run_at_touch) { *graphs_run_at_touch = s.ran; }
        memset(host, 'a' + c, sizeof(host));          // set_inputs
        x.upload(s, host, sizeof(host), dev[c]);
        x.record(s);                                  // the event behind the split's input copies
        s.push([]() {});                              // the chunk's graph
    }
}

int main() {
    {   // bug-log 29: the old rule (nobody asks) hands a chunk the next chunk's rows; with the map each chunk gets its own
        sim x; stream s; char dev[3][64];
        chunks(x, s, false, dev, nullptr);
        s.drain();
        check("old rule: chunk 1 ran on chunk 3's rows (the test sees the bug)", all(dev[0], 64, 'c') && all(dev[1], 64, 'c'));
    }
    {
        sim x; stream s; char dev[3][64]; size_t ran = 0;
        chunks(x, s, true, dev, &ran);
        s.drain();
        check("each chunk's upload read its own rows", all(dev[0], 64, 'a') && all(dev[1], 64, 'b') && all(dev[2], 64, 'c'));
        check("the writer waited once per chunk that had an upload in flight", x.waits == 2);
        // chunk 3's write waited for chunk 2's upload (work 1 graph, 2 upload): chunk 2's graph, queued behind the event, had not run: the overlap is kept
        check("the wait ended at the upload, the graph queued behind it kept running", ran == 3);
    }
    {   // check mode names the write that did not ask: at the next queue of the same bytes, or when the fence passed
        sim x; x.m.check = true; stream s; char dev[3][64];
        chunks(x, s, false, dev, nullptr);
        check("check: the same bytes queued again with other content under a copy in flight", x.m.verify().size() == 2);
        static char h2[32]; char d2[32];
        memset(h2, 1, sizeof(h2));
        x.upload(s, h2, sizeof(h2), d2);
        h2[7] = 9;                                     // a raw write, no touch
        x.synchronize(s);
        const auto bad = x.m.verify();
        check("check: a source rewritten before its fence passed is found, with its range", bad.size() == 1 && bad[0].lo == (uintptr_t) h2 && bad[0].hi == (uintptr_t) h2 + 32 && bad[0].ag == &s);
        memset(h2, 2, sizeof(h2));
        x.upload(s, h2, sizeof(h2), d2);
        x.touch(h2, sizeof(h2), true);
        h2[7] = 9;
        x.synchronize(s);
        check("check: a writer that asked is no hazard", x.m.verify().empty());
    }
    {   // only bytes that overlap and conflict order
        sim x; stream s; static char host[128]; char dev[64];
        memset(host, 5, sizeof(host));
        x.upload(s, host, 64, dev);
        x.touch(host + 64, 64, true);
        check("a write beside the upload's source does not wait", x.waits == 0 && s.ran == 0);
        x.touch(host, 64, false);
        check("a read of an upload's source does not wait (read with read)", x.waits == 0 && s.ran == 0);
        x.touch(host + 63, 2, true);
        check("a write of one shared byte waits", x.waits == 1 && s.ran == 1 && all(dev, 64, 5));
        check("the copy that ran left the map", x.m.n.load() == 0);
        x.touch(host, 64, true);
        check("an empty map costs no wait", x.waits == 1);
    }
    {   // a download in flight: its destination is neither read nor written before it landed, by the host or by another card's upload
        sim x; stream a, b; static char host[64]; char deva[64], devb[64];
        memset(deva, 7, sizeof(deva)); memset(host, 0, sizeof(host));
        x.download(a, deva, host, 64);
        x.touch(host, 64, false);
        check("a host read waits for the download (read after write)", x.waits == 1 && all(host, 64, 7));
        memset(deva, 8, sizeof(deva));
        x.download(a, deva, host, 64);
        x.upload(b, host, 64, devb);                  // card b uploads the rows card a downloads (the layer-major state rows)
        check("another card's upload waits for the download into its source", x.waits == 2 && all(host, 64, 8));
        x.synchronize(b);
        check("and reads what landed", all(devb, 64, 8));
        memset(deva, 9, sizeof(deva));
        x.download(a, deva, host, 64);
        x.upload(a, host, 64, devb);                  // the same card: its stream orders them, no host wait
        check("the same agent's copies do not wait for each other", x.waits == 2 && a.ran == 2);
        x.synchronize(a);
        check("one stream ran them in order", all(devb, 64, 9));
        x.upload(b, host, 64, devb);
        b.drain();                                    // a drain the map was not told of (a raw stream wait): safe, the copy only stays in the map longer
        x.download(a, deva, host, 64);
        check("a copy that ran without the map's knowing still orders (a wait that returns at once)", x.waits == 3);
        x.synchronize(a); x.synchronize(b);
        x.download(a, deva, host, 64);
        x.download(b, devb, host, 64);
        check("a second card's download into the same bytes waits (write after write)", x.waits == 4);
        x.synchronize(a); x.synchronize(b);
        check("drains empty the map", x.m.n.load() == 0);
    }
    {   // batches: a copy armed after its agent's batch closed belongs to the next one; the same bytes queued again are one entry
        sim x; stream s; static char host[64]; char dev[64];
        const uint64_t c = x.m.close(&s);
        x.upload(s, host, 64, dev);
        check("a copy armed after the close is in the next batch", x.m.state(&s, c) == 2 && x.m.e.size() == 1 && x.m.e[0].seq == c + 1);
        x.m.passed(&s, c);
        check("the batch before passing does not retire it", x.m.n.load() == 1);
        for (int i = 0; i < 5; i++) { x.upload(s, host, 64, dev); }
        check("the same bytes queued again by the same agent stay one entry", x.m.n.load() == 1);
        std::vector<hazard_map::need> nd;
        x.m.begin(&s, (uintptr_t) host, (uintptr_t) host + 64, false, nd);
        x.m.cancel(&s, (uintptr_t) host, (uintptr_t) host + 64, false);
        check("a cancelled copy leaves the copy in flight in the map", x.m.n.load() == 1);
        x.m.forget(&s);
        check("a freed agent's copies leave the map", x.m.n.load() == 0);
    }
    {   // a copy being queued by another thread: a toucher of its bytes waits until it is on the stream, then for its fence (no window between check and queue)
        sim x; stream s; static char host[64]; char dev[64];
        memset(host, 3, sizeof(host));
        std::vector<hazard_map::need> nd;
        x.m.begin(&s, (uintptr_t) host, (uintptr_t) host + 64, false, nd);   // thread 1: checked, not queued yet
        std::atomic<int> step{0};
        std::thread t([&]() { step = 1; x.touch(host, 64, true); step = 2; });
        while (step.load() != 1) { std::this_thread::yield(); }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        check("the toucher is held while the copy is being queued", step.load() == 1);
        s.push([&]() { memcpy(dev, host, 64); });
        x.m.armed(&s, (uintptr_t) host, (uintptr_t) host + 64, false);
        t.join();
        check("then it waited for the copy itself", step.load() == 2 && x.waits == 1 && all(dev, 64, 3));
    }
    if (g_fail == 0) { printf("ok\n"); }
    return g_fail != 0;
}
