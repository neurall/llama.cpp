// fork: lazy row tables read straight from the file instead of through the mapping.
// DeepSeek V4.1's Engram table holds 768M rows of 144 bytes (103 GiB). Each token reads 48 of them at hashed, random places. Through the mapping every row cost a
// 4 KiB page of page cache (28x its size) next to the RAM pool, read by madvise(WILLNEED) or by a page fault with readahead (DS 13.5k-token call: about 115k major
// faults of 24 KiB in its first 4 s). Here the rows a pass needs are read as O_DIRECT pages in one batch
// (ggml-read-fork.h sr_read_pages: kernel AIO on Linux, overlapped ReadFile on Windows) into a compact table that the graph gathers from. No page cache, nothing mapped is read.
// LLAMA_ROWREAD=0 keeps the mapping (A/B).

#include "llama-impl.h"
#include "llama-rowread-fork.h"
#include "../ggml/src/ggml-read-fork.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {
// a table read whole into RAM beside the runs (row_table_load): rows below `have` bytes are served from `rows`
struct row_table {
    uint8_t * buf = nullptr, * rows = nullptr;
    std::atomic<uint64_t> have{0};
    std::atomic<bool> stop{false};
    std::thread th;
    ~row_table();
};
struct row_src { int fd = -1; uint64_t off = 0; std::shared_ptr<row_table> tab; };
}  // namespace
extern "C" size_t ggml_backend_host_over_floor_fork(void);   // ggml-backend.cpp: RAM over the pool's floor, SIZE_MAX before the pool is there
extern "C" bool ggml_backend_host_ask_fork(size_t size);   // ggml-backend.cpp: the RAM pool's door for host memory taken outside a buffer
extern "C" void ggml_pheap_lent_fork(bool on);
namespace {
// a bounce buffer lives as long as its thread: asked of the RAM pool first, as every host allocation of a pool block or more (bug-log 40: 62 MiB outside the
// pool's account at the request's end, made inside request 1 under its graphs)
uint8_t * page_alloc(size_t n) {
    const bool asked = ggml_backend_host_ask_fork(n);
#ifdef _WIN32
    uint8_t * r = (uint8_t *) _aligned_malloc(n, direct_align());
#else
    void * p = nullptr;
    uint8_t * r = posix_memalign(&p, direct_align(), n) == 0 ? (uint8_t *) p : nullptr;
#endif
    if (asked) { ggml_pheap_lent_fork(false); }
    return r;
}
void page_free(uint8_t * p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}
row_table::~row_table() {
    stop = true;
    if (th.joinable()) { th.join(); }
    if (buf) { page_free(buf); }
}
std::mutex g_mu;
std::unordered_map<const ggml_tensor *, row_src> g_src;
std::shared_ptr<row_table> table_of(const ggml_tensor * t) {
    std::lock_guard<std::mutex> lk(g_mu);
    const auto it = g_src.find(t);
    return it == g_src.end() ? nullptr : it->second.tab;
}
}

// rows kept in the RAM pool by their histories (ggml-rampool-fork.cpp, rows part); declared where used, as in llama-moecache-fork.cpp
extern "C" void   ggml_rampool_rows_add_fork(const void * key, size_t rs);
extern "C" size_t ggml_rampool_rows_get_fork(const void * key, const int32_t * rows, size_t n, uint8_t * dst, uint8_t * hit);
extern "C" void   ggml_rampool_rows_put_fork(const void * key, const int32_t * rows, size_t n, const uint8_t * src);
extern "C" void   ggml_rampool_rows_has_fork(const void * key, const int32_t * rows, size_t n, uint8_t * in);
extern "C" void   ggml_rampool_rows_stats_fork(const void * key, uint64_t * v, double * turnover);

// the table t starts at byte `off` of the file open as fd_file (the loader's descriptor): opened once more past the page cache
bool llama_rowread_add_fork(const ggml_tensor * t, int fd_file, uint64_t off) {
    const char * e = getenv("LLAMA_ROWREAD");
    if (e && atoi(e) == 0) { return false; }
#ifdef _WIN32
    // Windows: buffered overlapped reads, not FILE_FLAG_NO_BUFFERING. While the file is mapped (the loader keeps the shard's view), NTFS runs a file's
    // unbuffered reads one at a time: the 8 GB laptop (Micron NVMe), random 4 KiB pages of Qwen3.8's PLE shard at 32 in flight: 61-65k reads/s unmapped, 5.2k mapped,
    // 73k buffered while mapped (a PowerShell test of 20000 reads each way). A 14k layer-major prompt read its 100k PLE rows at 3.2k/s: 20 s of a cold call.
    // LLAMA_ROWREAD_DIRECT=1: unbuffered again (A/B)
    static const bool direct = [] { const char * x = getenv("LLAMA_ROWREAD_DIRECT"); return x && atoi(x) != 0; }();
    const int fd = direct ? open_direct_fd(fd_file) : reopen_fd(fd_file, FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS);
#else
    const int fd = open_direct_fd(fd_file);
#endif
    if (fd < 0) { return false; }
    // the engine must work here: one page read now, or the caller keeps the mapping
    const size_t pg = direct_align();
    uint8_t * buf = page_alloc(pg);
    const uint64_t p0 = off / pg * pg;
    const bool ok = buf && sr_read_pages(fd, &p0, 1, pg, buf);
    page_free(buf);
    if (!ok) { LLAMA_LOG_WARN("%s: %s stays read through the mapping (no async page reads here)\n", __func__, ggml_get_name(t)); return false; }
    std::lock_guard<std::mutex> lk(g_mu);
    g_src[t] = { fd, off, nullptr };
    const char * ep = getenv("LLAMA_ROWREAD_POOL");   // =0: every pass reads all its rows (A/B)
    const bool pool = !ep || atoi(ep) != 0;
    if (pool) { ggml_rampool_rows_add_fork(t, ggml_row_size(t->type, t->ne[0])); }
    LLAMA_LOG_INFO("%s: %s read straight from the file (O_DIRECT pages, kernel AIO), not through the mapping%s\n", __func__, ggml_get_name(t),
            pool ? "; rows read again soon stay in RAM by their last-10 histories" : "");
    return true;
}

// the model of t goes: its table leaves the RAM and its file closes
void llama_rowread_drop_fork(const ggml_tensor * t) {
    row_src s;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        const auto it = g_src.find(t);
        if (it == g_src.end()) { return; }
        s = std::move(it->second);
        g_src.erase(it);
    }
    s.tab.reset();   // its reader stops before the file closes
#ifdef _WIN32
    _close(s.fd);
#else
    close(s.fd);
#endif
}

bool llama_rowread_has_fork(const ggml_tensor * t) {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_src.count(t) > 0;
}

// rows (sorted, unique) of t into dst, row i at dst + i*row size. False: no source or a read failed (dst incomplete).
constexpr size_t MAXP = 16384;   // pages per batch: 64 MiB of bounce buffer
static bool rowread_gather(const ggml_tensor * t, const int32_t * rows, size_t n, uint8_t * dst) {
    row_src s;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        const auto it = g_src.find(t);
        if (it == g_src.end()) { return false; }
        s = it->second;
    }
    const size_t rs = ggml_row_size(t->type, t->ne[0]);
    const uint64_t pg = direct_align();
    GGML_ASSERT(rs <= (MAXP - 1)*pg);
    thread_local uint8_t * buf = nullptr;
    if (!buf) { buf = page_alloc(MAXP*pg); if (!buf) { return false; } }   // one per gathering thread, kept
    std::vector<uint64_t> pages;
    pages.reserve(MAXP);
    size_t i0 = 0;
    while (i0 < n) {
        // the rows of this batch and their pages, in file order; a row's pages sit next to each other in the buffer as in the file (a page two rows share, once)
        pages.clear();
        size_t i1 = i0;
        while (i1 < n) {
            const uint64_t o = s.off + (uint64_t) rows[i1]*rs;
            const uint64_t a = o / pg * pg, b = (o + rs - 1) / pg * pg;
            const size_t add = (size_t) ((b - a) / pg) + 1 - (!pages.empty() && pages.back() == a ? 1 : 0);
            if (pages.size() + add > MAXP) { break; }
            for (uint64_t q = a; q <= b; q += pg) { if (pages.empty() || pages.back() < q) { pages.push_back(q); } }
            ++i1;
        }
        if (!sr_read_pages(s.fd, pages.data(), pages.size(), pg, buf)) { return false; }
        size_t j = 0;
        for (size_t i = i0; i < i1; ++i) {
            const uint64_t o = s.off + (uint64_t) rows[i]*rs;
            const uint64_t a = o / pg * pg;
            while (pages[j] != a) { ++j; }
            memcpy(dst + i*rs, buf + j*pg + (o - a), rs);
        }
        i0 = i1;
    }
    return true;
}

// The read-ahead: a pass's rows are read on one reader thread from the pass's start (llama_rowread_ahead_fork, right after the memory apply), beside its graph build,
// KV moves and copy fill; its fill takes them from RAM and reads only what the read-ahead lacks (qni4 12k pass: 402-455 ms of reads before layer 0, the SSD does
// 125-160k random 4 KiB reads a second, so more readers do not help; hiding them does).
namespace {
struct row_job {
    const ggml_tensor * t = nullptr;
    int part = 0;                 // which gather of the pass (DS: the Engram layer), read in the order asked
    std::vector<int32_t> u;       // the rows, sorted and distinct
    std::vector<uint8_t> data;    // their bytes, u.size() rows
    bool started = false, done = false, ok = false;
};
constexpr int ROW_CALL = -1;      // the part of a whole call's reads (llama_rowread_call_fork); a pass's own gathers count from 0
struct row_reader {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<row_job>> q;   // jobs in the order asked; a fill takes its table's newest
    bool stop = false;
    std::thread th;
    ~row_reader() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        cv.notify_all();
        if (th.joinable()) { th.join(); }
    }
};
std::atomic<bool> g_ahead_used{false};

void reader_loop(row_reader * r) {
    std::unique_lock<std::mutex> lk(r->mu);
    for (;;) {
        std::shared_ptr<row_job> j;
        r->cv.wait(lk, [&] {
            if (r->stop) { return true; }
            for (auto & x : r->q) { if (!x->started && (!j || (j->part == ROW_CALL && x->part != ROW_CALL))) { j = x; } }   // a pass's own rows before the call's next ones
            return j != nullptr;
        });
        if (r->stop) { return; }
        j->started = true;
        lk.unlock();
        j->data.resize(j->u.size()*ggml_row_size(j->t->type, j->t->ne[0]));
        const bool ok = rowread_gather(j->t, j->u.data(), j->u.size(), j->data.data());
        lk.lock();
        j->ok   = ok;
        j->done = true;
        r->cv.notify_all();
    }
}

row_reader & reader() {
    static row_reader r;
    static std::once_flag once;
    std::call_once(once, [] { r.th = std::thread(reader_loop, &r); });
    return r;
}

// The whole table into RAM while there is room for it over the pool's floor: a prompt needs about 6 distinct rows a token, and a drive of 90k reads a second gives them
// slower than two cards (one in a single pass) compute. In file order, 32 MiB at a time, and it stands back while a pass's rows are read. The pool gives
// nothing for it: the room must hold `first` (the experts) too, or the rows stay on the drive.
// shortcut: the table stays until its model goes; give it back to the pool when a long run on a small RAM is seen to miss it
void row_table_load(row_table * b, const ggml_tensor * t, int fd, uint64_t off, uint64_t first) {
    constexpr size_t BLK = (size_t) 1 << 20, N = 32;
    const uint64_t size = (uint64_t) t->ne[1]*ggml_row_size(t->type, t->ne[0]);
    size_t over = SIZE_MAX;
    while (!b->stop && (over = ggml_backend_host_over_floor_fork()) == SIZE_MAX) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); }   // the pool is not there yet
    const uint64_t a = off / BLK * BLK;
    const uint64_t room = off - a + (size + BLK - 1) / BLK * BLK + BLK;
    if (b->stop) { return; }
    if (over < room + first) {
        LLAMA_LOG_WARN("%s: %s (%.1f GiB) stays on the drive: %.1f GiB of RAM over the floor, %.1f GiB of experts go first\n", __func__, ggml_get_name(t),
                size / 1073741824.0, over / 1073741824.0, first / 1073741824.0);
        return;
    }
    b->buf = page_alloc(room + direct_align());
    if (!b->buf) { return; }
    b->rows = b->buf + (off - a);
    const int64_t t0 = ggml_time_us();
    for (uint64_t o = a; o < off + size && !b->stop; ) {
        {
            row_reader & r = reader();
            std::unique_lock<std::mutex> lk(r.mu);
            if (std::any_of(r.q.begin(), r.q.end(), [](const std::shared_ptr<row_job> & x) { return !x->done; })) {
                r.cv.wait_for(lk, std::chrono::milliseconds(5));
                continue;
            }
        }
        uint64_t at[N];
        size_t n = 0;
        for (; n < N && o + n*BLK < off + size; ++n) { at[n] = o + n*BLK; }
        // another owner took the room meanwhile, or a read failed: what is here stays, the other rows come from the drive
        if (ggml_backend_host_over_floor_fork() < n*BLK || !sr_read_pages(fd, at, n, BLK, b->buf + (o - a))) {
            LLAMA_LOG_WARN("%s: %s: %.1f of %.1f GiB in RAM, the rest stays on the drive\n", __func__, ggml_get_name(t), b->have / 1073741824.0, size / 1073741824.0);
            return;
        }
        o += n*BLK;
        b->have.store(std::min(o, off + size) - off, std::memory_order_release);
    }
    LLAMA_LOG_WARN("%s: %s: %.1f GiB in RAM after %.1f s, no row is read from the drive any more\n", __func__, ggml_get_name(t), b->have / 1073741824.0, (ggml_time_us() - t0) / 1e6);
}

// how many of u (ascending) the table in RAM holds from its first row on; *tab keeps it alive
size_t table_rows(const ggml_tensor * t, const int32_t * u, size_t n, std::shared_ptr<row_table> * tab) {
    *tab = table_of(t);
    return *tab ? rowread_loaded(u, n, ggml_row_size(t->type, t->ne[0]), (*tab)->have.load(std::memory_order_acquire)) : 0;
}

// u (ascending) without the rows in RAM: the table's, and the ones the pool keeps by their histories
void drop_rows_in_ram(const ggml_tensor * t, std::vector<int32_t> & u) {
    std::shared_ptr<row_table> tab;
    u.erase(u.begin(), u.begin() + (std::ptrdiff_t) table_rows(t, u.data(), u.size(), &tab));
    std::vector<uint8_t> in(u.size());
    ggml_rampool_rows_has_fork(t, u.data(), u.size(), in.data());
    size_t w = 0;
    for (size_t k = 0; k < u.size(); ++k) { if (!in[k]) { u[w++] = u[k]; } }
    u.resize(w);
}
}

// starts reading the table of t into RAM, on a thread of its own; called once its model is loaded
void llama_rowread_table_fork(const ggml_tensor * t, uint64_t first) {
    const char * e = getenv("LLAMA_ROWREAD_TABLE");   // =0: rows from the drive only (A/B)
    if (e && atoi(e) == 0) { return; }
    std::lock_guard<std::mutex> lk(g_mu);
    const auto it = g_src.find(t);
    if (it == g_src.end() || it->second.tab) { return; }
    it->second.tab = std::make_shared<row_table>();
    it->second.tab->th = std::thread(row_table_load, it->second.tab.get(), t, it->second.fd, it->second.off, first);
}

// the rows ids[0..n) of t for gather `part` of the next pass, read on the reader thread from now (parts in the order asked): the pass finds them in RAM. A job of
// the same t and part that has not started, or was read and never taken (its pass gathered nothing), gives way.
void llama_rowread_ahead_fork(const ggml_tensor * t, int part, const int32_t * ids, size_t n) {
    if (n == 0 || !llama_rowread_has_fork(t)) { return; }
    auto j = std::make_shared<row_job>();
    j->t = t;
    j->part = part;
    j->u.assign(ids, ids + n);
    std::sort(j->u.begin(), j->u.end());
    j->u.erase(std::unique(j->u.begin(), j->u.end()), j->u.end());
    drop_rows_in_ram(t, j->u);   // not read; the fill takes them from there (nothing evicts between: only a fill of t puts rows of t)
    row_reader & r = reader();
    {
        std::lock_guard<std::mutex> lk(r.mu);
        for (const auto & x : r.q) { if (x->t == t && x->part == ROW_CALL) { j->u = rowread_minus(j->u, x->u); } }   // the call reads them already
        r.q.erase(std::remove_if(r.q.begin(), r.q.end(), [&](const std::shared_ptr<row_job> & x) { return x->t == t && x->part == part && (!x->started || x->done); }), r.q.end());
        if (j->u.empty()) { return; }
        r.q.push_back(j);
    }
    g_ahead_used = true;
    r.cv.notify_all();
}

// The rows of every pass of a prompt call, ids in token order, asked for when the call starts. A pass asked for its own rows when the pass before it was launched, and the
// host waited for the drive in front of each one: two cards that overlap their passes stood still for it (Agnes 3.1 Flash, 14k tokens: 110-180 ms of every 330 ms).
// A row's bytes never change, so what an aborted call leaves is right for the next one too; the next call's reads take the place of those not started.
void llama_rowread_call_fork(const ggml_tensor * t, const int32_t * ids, size_t n) {
    if (n == 0 || !llama_rowread_has_fork(t)) { return; }
    auto reads = rowread_call_reads(ids, n, MAXP);
    row_reader & r = reader();
    {
        std::lock_guard<std::mutex> lk(r.mu);
        for (auto & x : r.q) { if (x->t == t && x->part == ROW_CALL && !x->started) { x->started = x->done = true; } }   // ok stays false: nobody waits for a read that never comes
        r.q.erase(std::remove_if(r.q.begin(), r.q.end(), [&](const std::shared_ptr<row_job> & x) { return x->t == t && x->part == ROW_CALL; }), r.q.end());
        for (auto & u : reads) {
            drop_rows_in_ram(t, u);
            if (u.empty()) { continue; }
            auto j = std::make_shared<row_job>();
            j->t = t;
            j->part = ROW_CALL;
            j->u = std::move(u);
            r.q.push_back(j);
        }
    }
    g_ahead_used = true;
    r.cv.notify_all();
}

// per model architecture: the function that names a ubatch's rows (the same hash its graph input uses) and asks for them (llama_rowread_ahead_fork). Registered by
// the model's source at start-up, called by llama_context::process_ubatch after the memory apply.
struct llama_model;
struct llama_memory_context_i;
struct llama_ubatch;
using llama_rowread_ahead_fn = void (*)(const llama_model & model, llama_memory_context_i * mctx, const llama_ubatch & ubatch);
static std::vector<std::pair<int, llama_rowread_ahead_fn>> & ahead_fns() { static std::vector<std::pair<int, llama_rowread_ahead_fn>> v; return v; }

bool llama_rowread_ahead_register_fork(int arch, llama_rowread_ahead_fn fn) {
    ahead_fns().emplace_back(arch, fn);
    return true;
}

void llama_rowread_ahead_ubatch_fork(int arch, const llama_model & model, llama_memory_context_i * mctx, const llama_ubatch & ubatch) {
    static const bool on = [] { const char * e = getenv("LLAMA_ROWREAD_AHEAD"); return !e || atoi(e) != 0; }();   // =0: the A/B arm without it
    if (!on) { return; }
    for (const auto & f : ahead_fns()) { if (f.first == arch) { f.second(model, mctx, ubatch); } }
}

// The same for tokens that are not decoded yet (the candidates of the next token; llama_context::synchronize asks while the caller samples). No pass, so no
// memory context: the architecture's function names the rows from the memory itself, with the hash its pass uses, and asks for them as gather part 0.
struct llama_memory_i;
using llama_rowread_next_fn = void (*)(const llama_model & model, llama_memory_i * mem, const llama_ubatch & nxt);
static std::vector<std::pair<int, llama_rowread_next_fn>> & next_fns() { static std::vector<std::pair<int, llama_rowread_next_fn>> v; return v; }

static std::vector<std::pair<int, llama_rowread_next_fn>> & call_fns() { static std::vector<std::pair<int, llama_rowread_next_fn>> v; return v; }

// a whole prompt call's tokens, in front of its first pass (llama_context::decode); the model's function asks for them with llama_rowread_call_fork
bool llama_rowread_call_register_fork(int arch, llama_rowread_next_fn fn) {
    call_fns().emplace_back(arch, fn);
    return true;
}

bool llama_rowread_call_has_fork(int arch) {
    static const bool on = [] { const char * e = getenv("LLAMA_ROWREAD_CALL"); return !e || atoi(e) != 0; }();   // =0: the A/B arm without it
    if (!on) { return false; }
    for (const auto & f : call_fns()) { if (f.first == arch) { return true; } }
    return false;
}

void llama_rowread_call_tokens_fork(int arch, const llama_model & model, llama_memory_i * mem, const llama_ubatch & call) {
    for (const auto & f : call_fns()) { if (f.first == arch) { f.second(model, mem, call); } }
}

bool llama_rowread_next_register_fork(int arch, llama_rowread_next_fn fn) {
    next_fns().emplace_back(arch, fn);
    return true;
}

void llama_rowread_next_fork(int arch, const llama_model & model, llama_memory_i * mem, const llama_ubatch & nxt) {
    for (const auto & f : next_fns()) { if (f.first == arch) { f.second(model, mem, nxt); } }
}

// Rows u[0..nu) of t (ascending, distinct) into dst, row k at dst + k*row size: each read from the file (a failed read: from the mapping, logged once). Rows in RAM
// come from the pool, rows a read-ahead of (t, part) holds from it (its newest job, waited for), the rest are read now. False: a read failed.
bool llama_rowread_fill_rows_fork(const ggml_tensor * t, int part, const int32_t * u, size_t nu, uint8_t * dst) {
    const size_t rs = ggml_row_size(t->type, t->ne[0]);
    {
        std::shared_ptr<row_table> tab;
        const size_t m = table_rows(t, u, nu, &tab);
        for (size_t k = 0; k < m; ++k) { memcpy(dst + k*rs, tab->rows + (size_t) u[k]*rs, rs); }
        if (m == nu) { return true; }
        u += m; nu -= m; dst += m*rs;
    }
    // rows in RAM first (each recall goes into its history), then the misses: from the read-ahead, else read now; the misses are handed to the pool, which keeps
    // the ones whose histories say they will be read again during a stay
    std::vector<uint8_t> hit(nu);
    const size_t n_ram = ggml_rampool_rows_get_fork(t, u, nu, dst, hit.data());
    std::vector<int32_t> mr;   // the misses, ascending
    std::vector<size_t>  mk;   // their places in u
    mr.reserve(nu - n_ram);
    mk.reserve(nu - n_ram);
    for (size_t k = 0; k < nu; ++k) { if (!hit[k]) { mr.push_back(u[k]); mk.push_back(k); } }
    std::vector<uint8_t> mb(mr.size()*rs);
    std::shared_ptr<row_job> j;
    std::vector<size_t> rest(mr.size());   // the misses no read-ahead brought, indexes into mr
    for (size_t i = 0; i < mr.size(); ++i) { rest[i] = i; }
    // takes from a finished read what it holds of them
    auto take = [&](const row_job & x) {
        std::vector<int32_t> want(rest.size());
        for (size_t i = 0; i < rest.size(); ++i) { want[i] = mr[rest[i]]; }
        std::vector<uint8_t> b(want.size()*rs);
        const std::vector<size_t> miss = rowread_take(x.u, x.data.data(), want, rs, b.data());
        std::vector<size_t> left;
        size_t m = 0;
        for (size_t i = 0; i < rest.size(); ++i) {
            if (m < miss.size() && miss[m] == i) { left.push_back(rest[i]); m++; } else { memcpy(mb.data() + rest[i]*rs, b.data() + i*rs, rs); }
        }
        rest.swap(left);
    };
    const int64_t t0 = ggml_time_us();
    if (g_ahead_used.load()) {
        row_reader & r = reader();
        std::unique_lock<std::mutex> lk(r.mu);
        for (auto it = r.q.rbegin(); it != r.q.rend() && !j; ++it) { if ((*it)->t == t && (*it)->part == part) { j = *it; } }
        if (j) {
            r.cv.wait(lk, [&] { return j->done; });
            const auto it = std::find(r.q.begin(), r.q.end(), j);   // a newer read-ahead of t may have dropped it already
            if (it != r.q.end()) { r.q.erase(it); }
            if (j->ok) { take(*j); }
        }
        // the call's reads in their order, waited for only when they hold a row of this pass; the ones before the last of those served earlier passes and go
        std::vector<std::shared_ptr<row_job>> call;
        for (const auto & x : r.q) { if (x->t == t && x->part == ROW_CALL) { call.push_back(x); } }
        size_t last = 0;
        for (size_t c = 0; c < call.size() && !rest.empty(); ++c) {
            std::vector<int32_t> want(rest.size());
            for (size_t i = 0; i < rest.size(); ++i) { want[i] = mr[rest[i]]; }
            if (rowread_minus(want, call[c]->u).size() == want.size()) { continue; }
            r.cv.wait(lk, [&] { return call[c]->done; });
            if (call[c]->ok) { take(*call[c]); }
            last = c;
        }
        for (size_t c = 0; c < last; ++c) {
            const auto it = std::find(r.q.begin(), r.q.end(), call[c]);
            if (it != r.q.end() && call[c]->done) { r.q.erase(it); }
        }
    }
    const int64_t t1 = ggml_time_us();
    bool ok = true;
    size_t n_miss = mr.size();
    if (!mr.empty()) {
        n_miss = rest.size();
        if (!rest.empty()) {
            std::vector<int32_t> rr(rest.size());
            for (size_t i = 0; i < rest.size(); ++i) { rr[i] = mr[rest[i]]; }
            std::vector<uint8_t> rb(rest.size()*rs);
            ok = rowread_gather(t, rr.data(), rr.size(), rb.data());
            for (size_t i = 0; ok && i < rest.size(); ++i) { memcpy(mb.data() + rest[i]*rs, rb.data() + i*rs, rs); }
        }
        if (ok) {
            for (size_t i = 0; i < mr.size(); ++i) { memcpy(dst + mk[i]*rs, mb.data() + i*rs, rs); }
            ggml_rampool_rows_put_fork(t, mr.data(), mr.size(), mb.data());
        }
    }
    static const bool st = getenv("LLAMA_STEP_TIME") != nullptr;   // dev: small calls (decode) summed, every 256
    if (st && nu < 512) {
        static size_t c_n = 0, c_rows = 0, c_ram = 0, c_ahead = 0, c_now = 0; static int64_t c_us = 0;
        c_n++; c_rows += nu; c_ram += n_ram; c_ahead += mr.size() - n_miss; c_now += n_miss; c_us += ggml_time_us() - t0;
        if (c_n == 256) {
            LLAMA_LOG_WARN("%s: %s: 256 small calls, rows %.1f a call: in RAM %.1f, read-ahead %.1f, read now %.1f; %.0f us a call after the RAM lookup\n", __func__,
                    ggml_get_name(t), c_rows / 256.0, c_ram / 256.0, c_ahead / 256.0, c_now / 256.0, c_us / 256.0);
            c_n = c_rows = c_ram = c_ahead = c_now = 0; c_us = 0;
        }
    }
    static const bool dbg = getenv("LLAMA_SPLIT_CTL_DEBUG") != nullptr;
    if (dbg && nu >= 512) {
        uint64_t v[10];
        double turn = 0;
        ggml_rampool_rows_stats_fork(t, v, &turn);
        LLAMA_LOG_WARN("%s: %s part %d: %zu rows, %zu in RAM, %zu from the read-ahead (waited %.1f ms for it), %zu read now; %.1f ms. Rows in RAM %llu of %llu, "
                "histories %llu, %.1f MiB, kept %llu, declined %llu, evicted %llu, forgotten %llu, a stay lasts %.0f rows recalled\n", __func__, ggml_get_name(t), part, nu,
                n_ram, mr.size() - n_miss, (t1 - t0) / 1e3, n_miss, (ggml_time_us() - t0) / 1e3, (unsigned long long) v[0], (unsigned long long) v[2],
                (unsigned long long) v[1], v[9] / 1048576.0, (unsigned long long) v[5], (unsigned long long) v[6], (unsigned long long) v[7],
                (unsigned long long) v[8], turn);
    }
    if (!ok) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) { LLAMA_LOG_WARN("%s: a row read of %s failed: this pass takes its rows from the mapping\n", __func__, ggml_get_name(t)); }
        for (size_t k = 0; k < nu; ++k) { memcpy(dst + k*rs, (const uint8_t *) t->data + (size_t) u[k]*rs, rs); }
    }
    return ok;
}

// A pass's rows for a graph that gathers from `tab` (an input of the pass: t's row size, at least as many rows as ids) instead of the mapped t: each distinct row
// among ids[0..n) once, ascending (llama_rowread_fill_rows_fork, gather part 0). Returns them: row k of tab holds row u[k] of t, so a caller maps its ids to tab's
// rows with lower_bound.
std::vector<int32_t> llama_rowread_fill_fork(const ggml_tensor * t, ggml_tensor * tab, const int32_t * ids, size_t n) {
    std::vector<int32_t> u(ids, ids + n);
    std::sort(u.begin(), u.end());
    u.erase(std::unique(u.begin(), u.end()), u.end());
    GGML_ASSERT((int64_t) u.size() <= tab->ne[1]);
    const size_t rs = ggml_row_size(tab->type, tab->ne[0]);
    const bool host = ggml_backend_buffer_is_host(tab->buffer);
    // kept per thread, never zeroed: a decode token stages 16 rows (0.5 to 0.6 MB on Qwen3.8) and a new vector was that many bytes of fresh, zero-filled pages
    // on the thread the card waits for; every byte sent below is written by the fill first
    static thread_local std::vector<uint8_t> tmp;
    if (!host && tmp.size() < u.size()*rs) { tmp.resize(u.size()*rs); }
    uint8_t * dst = host ? (uint8_t *) tab->data : tmp.data();
    llama_rowread_fill_rows_fork(t, 0, u.data(), u.size(), dst);
    if (!host) { ggml_backend_tensor_set(tab, tmp.data(), 0, u.size()*rs); }
    return u;
}
