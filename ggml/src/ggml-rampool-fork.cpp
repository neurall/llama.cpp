#include "ggml-fork-api.h"   // fork: GGML_FORK_API
// The RAM pool (--moe rampool=1): expert slices in pinned host memory chosen by heat, read straight from the SSD, no mmap read and no page cache.
//
// Why. A model that does not fit pinned RAM used to be pinned in tensor order: the first tensors pinned, the rest mapped. So cold experts of the first layers held RAM while hot
// experts of the last layers came from the SSD. Here the pool holds the experts expected back soonest (the caller's heat callback: the revisit ring of each expert), the GPU
// cache holds the hottest, and the rest stays on the SSD (fork/docs/rampool.md).
//
// What it is. A store of small equal fragments, one per expert slice (up, gate, down each their own): a class per (slice bytes, type), blocks of a class in pinned chunks, a table
// element -> block, and "free" is a change of owner. An element's record is its tensor's file handle and offset plus its index: a block can always be dropped, the bytes are on the SSD.
//
// Rules.
//   - One writer function, rp_read, and it writes only inside the block it owns.
//   - Check and load BEFORE the kernel (ggml_rampool_need_fork), never on a memory access.
//   - A block is taken from an element only when nobody can still read it: not asked by this graph or the one before it (a copy of the previous graph can still run), no holds.
//   - Eviction: of 64 sampled evictable blocks of the class the one expected back last, and every demanded element gets one. Refusing the newcomers expected back later than
//     that block (until 2026-11-08) refused every expert never seen before, and its caller read it from the mapping: GLM 3.5 12k, 4899 of 12871 cold misses per request,
//     16 GiB of page cache next to a 101 GiB pool, 1000 major faults per second and swapping through the decode. The read into the pool costs the same SSD bytes and leaves nothing behind.
//   - Elements of a class lie behind each other as the file has them after the fill, so one DMA serves a run. A matmul that reads past a slice needs the real next expert's
//     bytes there (llama-moecache-fork.cpp, expert_past): such tensors are not given to the pool.
#include "ggml-rampool-fork.h"
#include "ggml-hist-fork.h"
#include "ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-read-fork.h"
#include "../../src/llama-readruns-fork.h"
#include "ggml-rampool-tune-fork.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cerrno>
#include <cstddef>
#include <cmath>
#include <functional>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif
#endif
#ifdef _WIN32
#include <malloc.h>   // _aligned_malloc / _aligned_free (rp_bounce_new)
#include <windows.h>
#include <winioctl.h>  // IOCTL_STORAGE_QUERY_PROPERTY (rp_request_bytes)
#include <io.h>
#include <cwchar>
#include <cstddef>
#endif

namespace {

enum : uint8_t { RP_OUT = 0, RP_READING = 1, RP_IN = 2 };

// one tier per expert (user 2026-12-04, 2026-12-18 "make sure vram move works so ssd dont need to be revisited"): an element the run had in RAM or on a card is
// never read from the drive again. left = why it last left RAM; a drive read of an element with left != RP_LEFT_NEVER is a revisit, counted by that reason
enum { RP_LEFT_NEVER = 0, RP_LEFT_HERE, RP_LEFT_CARD, RP_LEFT_EVICTED, RP_LEFT_REHOT, RP_LEFT_N };
struct rp_rec {
    int32_t  slot    = -1;      // block of its class, -1: out
    uint32_t graph   = 0;       // the graph that last asked for it
    uint16_t holds   = 0;       // readers outside a graph (ggml_rampool_take_fork)
    uint8_t  state   = RP_OUT;
    bool     claimed = false;   // a reader has it (the queue can hold a second job for it)
    bool     prob    = false;   // on probation: it came in without passing the admission rule (rp_take_block), asked again in a later graph it stays (rp_promote)
    bool     ahead   = false;   // read ahead for a predicted later layer (ggml_rampool_ahead_fork), not asked for yet
    uint8_t  exit    = 0;       // diag: the card path that dropped it last (ggml_rampool_card_exit_fork), for a lost revisit's count
    uint8_t  left    = 0;       // why it last left RAM (RP_LEFT_*): a drive read after that is a revisit of bytes this run had (rp_revisit)
    uint16_t rd_ep   = 0;       // the epoch of its last drive read (ggml_rampool_epoch_fork): read again in the same epoch = evicted and revisited (churn)
    uint32_t hist    = 0;       // diag: its last 8 events (RH_*, 4 bits each, newest lowest), printed at a lost revisit (2026-12-18: 3 slices lost in Inkling request 2)
};
enum { RH_FREE_ASK = 1, RH_FREE_DONE, RH_PUT_IN, RH_PUT_READING, RH_PUT_TOOK, RH_PUT_OK, RH_PUT_FAIL, RH_READ, RH_EVICT, RH_REHOT, RH_CARD_EXIT, RH_FILL, RH_PUT_NOBLOCK };
static inline void rp_hist(rp_rec & r, int ev) { r.hist = (r.hist << 4) | (uint32_t) (ev & 15); }
static const char * const RH_NAME[16] = { "-", "free asked", "free done", "give-back: in RAM", "give-back: being read", "give-back: block taken", "give-back copied",
                                          "give-back failed", "drive read", "pool evicted", "reheat swap", "card dropped", "boot fill", "give-back: no block", "?", "?" };

struct rp_tensor {
    const void * key  = nullptr;
    int          fd   = -1, dfd = -1;   // the file; the same file opened O_DIRECT, -1: not possible here
    size_t       off  = 0, esz = 0;     // where element 0 lies, element bytes
    size_t       fst  = 0;              // file bytes from one element to the next: esz, or more for a half of a fused tensor (its other half lies between)
    size_t       pad  = 0;              // bytes a kernel reads past an element: its block is esz + pad and carries them (the next element's; zeros behind the last)
    int64_t      n    = 0;
    int          cls  = 0;
    int32_t      idx  = 0;
    int32_t      il   = -1;             // its layer in the walk that runs (ggml_rampool_walk_fork), -1: none
    bool         walked = false;        // the walk finished its layer: its blocks are in their class's walk list
    std::vector<rp_rec> rec;
    uint64_t     rd_b = 0;              // bytes read from the file on demand since ggml_rampool_key_read_fork last reset it (under the pool's lock)
    std::unique_ptr<std::atomic<const char *>[]> ptr;   // the table the readers use without the lock (see ggml_rampool_table_fork)
};

struct rp_owner { int32_t t = -1, e = -1; };
struct rp_walk_el { bool fresh; double h; int32_t t, e; bool operator<(const rp_walk_el & o) const { return fresh != o.fresh ? o.fresh : h < o.h; } };   // greatest: goes first
constexpr int32_t RP_HEAP = -2;   // owner.t of a block the pool heap took (rp_heap_take): never free, never evicted

struct rp_class {
    size_t   size  = 0;
    int32_t  kind  = 0;
    uint64_t elems = 0;                 // elements of this class in the model
    uint32_t n_slots = 0, per_chunk = 0;   // n_slots: blocks that exist (block numbers behind a short chunk do not)
    std::vector<char *>   chunks;       // capacity reserved at open for every chunk the class can get: a reader's at() outside the lock never sees it move (ggml_rampool_grow_fork)
    std::vector<uint32_t> chunk_n;      // blocks of each chunk: per_chunk, a short one less
    std::vector<rp_owner> owner;        // block -> element
    std::vector<uint32_t> free;         // blocks without an owner (a stack)
    uint32_t sample = 0;                // where the next eviction sample starts
    uint64_t cold   = 0;                // bytes this class read from the file since the last resize: where a new chunk pays most
    uint64_t lent   = 0;                // bytes prompt passes borrowed from this class (ggml_rampool_lend_fork) a repay has not given back: where a repay goes first
    std::deque<uint32_t> prob;          // probation blocks, oldest first: a declined newcomer takes the oldest one nobody reads
    std::vector<uint8_t> left;          // block -> 1 once an element left it (evicted): the blocks still 0 and owned hold what came in first and never left (ggml_rampool_map_fork)
    std::vector<rp_walk_el> walk;       // a heap: the slices of the layers the walk finished, the first to go on top (elements, not blocks: a shrink moves blocks)
    std::vector<int64_t> t_in;          // block -> when its element came (rp_now_us): the live map's churn split (ggml_rampool_live_fork); grown on first use
    char * at(uint32_t s) const { return chunks[s / per_chunk] + (size_t) (s % per_chunk) * size; }
};

struct rp_job { rp_tensor * t; int64_t e; };

static void (*g_rp_wait_hook)(void) = nullptr;   // ggml_rampool_wait_hook_fork
static std::atomic<bool> g_rp_dec_ahead{true};   // --moe rp-dec-ahead=0: no read ahead starts while decode runs (the A/B arm of the decode ledger)
struct rp_pool {
    std::vector<std::pair<struct rp_tensor *, int64_t>> on_card;   // elements a card took (ggml_rampool_free_fork): their blocks go free once no graph can read them
    std::vector<std::unique_ptr<rp_tensor>>      tensors;
    std::unordered_map<const void *, rp_tensor *> by_key;
    std::vector<rp_class> cls;
    ggml_rampool_heat_t heat = nullptr;
    void * ud = nullptr;
    std::map<int, int> dfd_of;          // file handle -> its O_DIRECT handle
    int    n_threads = 0;
    int    n_tuned = 0;   // the threads the fill settled on (rp_tune_step); the readers start with them

    std::mutex              mu;         // tables, queue and records; held for microseconds
    std::condition_variable work_cv, done_cv;
    std::deque<rp_job>      demand;     // what callers wait for
    std::deque<rp_job>      pf;         // reads ahead for predicted later layers: a reader takes one only when no demand waits
    // the bandwidth ledger of decode (rp_ahead_budget): the drive's rate, decode's demand rate now, the reads ahead of the running window
    double                  bw_total = 0;     // GB/s: the best saturated window of the readers' tune (the fill); 0: not measured, one read ahead at a time
    double                  bw_dem   = 0;     // GB/s: demand reads, smoothed over the windows
    uint64_t                bw_dem_b = 0, bw_ahead_b = 0;   // bytes of the running window
    int64_t                 bw_t0    = 0;
    int                     pf_busy  = 0;     // reads ahead in flight
    std::atomic<bool>       decode{false};    // the cache's last step was a decode step: the ledger holds (a prompt's reads ahead are its stream, no limit)
    std::vector<std::thread> readers;
    // the readers' own count (rp_tune_step on their rate): windows of >= 1 s and >= 1 GiB in which every take left work in the queue; a reader holds one
    // slice (about 5 reads in flight), a fill thread about 32, so the fill's count says little about theirs (K3.1: 8 readers 41 in flight, b15843's 16 86)
    rp_thread_tune rd_tune;
    uint64_t rd_win_b = 0;
    int64_t  rd_win_t0 = 0;
    bool     rd_win_ok = true;
    int      rd_cap = 64;
    int      rd_running = 0;   // readers in their loop; past the settled count the extra ones leave (the count the log names is the count that reads)
    std::string rd_steps;
    bool                    stop = false;
    std::atomic<uint32_t>   graph{ 2 };
    std::atomic<size_t>     memal{ 4 };  // memory alignment O_DIRECT takes here: 4 bytes on NVMe (queue/dma_alignment); an EINVAL raises it, the reader then goes through its bounce buffer
    size_t                  rq = 0;      // bytes of one read request (the device's own limit, see rp_request_bytes)
    bool                    evict = false;   // ggml_rampool_evict_fork: blocks change owner during the run; off: the fill's set stays, a slice out of it is read the old way

    std::atomic<uint64_t> st_rev_n[RP_LEFT_N] = {}, st_rev_b[RP_LEFT_N] = {};   // drive re-reads by why the element left (RP_LEFT_*); [RP_LEFT_HERE] unused
    uint8_t               drop_why = RP_LEFT_EVICTED;
    std::atomic<uint64_t> st_exit[16] = {};                                     // lost revisits (a card took them, none holds them) by the card exit that dropped them                          // what rp_drop_owner records (the caller sets it around the call, lock held)
    std::atomic<uint64_t> st_asked{0}, st_hit{0}, st_cold{0}, st_refused{0}, st_evicted{0}, st_cold_b{0}, st_wait_us{0}, st_pp_hit{0}, st_pp_miss{0}, st_on_card_freed{0}, st_from_card{0}, st_shrink_moved{0}, st_shrink_drop{0}, st_heap_b{0}, st_churn_b{0};
    std::atomic<uint32_t> ep{1};   // read epoch (ggml_rampool_epoch_fork; 0 in a record: never read)
    std::atomic<uint64_t> wait_total_us{0};   // st_wait_us without the per-request reset (ggml_rampool_wait_us_fork)
    std::atomic<uint64_t> rd_kept_b{0}, rd_hit_b{0}, rd_cold_b{0}, rd_ppmiss_b{0};   // bytes served since open, never reset (ggml_rampool_live_fork): hits on kept blocks, all hits, file reads, prompt-pass misses left to the SSD path
    bool (*admit)(const void * key, int64_t e, double victim, void * ud) = nullptr;   // ggml_rampool_admit_fork: may element e evict a block expected back at `victim`
    int     walk_lo = -1, walk_hi = -1;   // a layer-by-layer prompt runs these layers now (ggml_rampool_walk_fork), -1: none
    bool    walk_last = false;            // the layer's last chunk of tokens
    int64_t walk_t0 = 0;                  // when the walk began: a block filled since is fresh (rp_walk_victim)
    std::atomic<uint64_t> st_admitted{0}, st_declined{0};
    std::atomic<uint64_t> st_ahead{0}, st_ahead_used{0};   // reads ahead started; of those, asked for before their block left
    uint64_t pool_bytes = 0;
};

rp_pool * g_rp = nullptr;
extern "C" void ggml_pheap_take_fn_fork(size_t (*take)(char * at, size_t want, int * why));   // ggml-malloc-track-fork.cpp

// file offsets of an O_DIRECT read in whole units of this: 4096 is a multiple of every sector size in use
constexpr size_t RP_SECTOR = 4096;

int64_t rp_now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

rp_tensor * rp_find(const void * key) {
    if (g_rp == nullptr) { return nullptr; }
    const auto it = g_rp->by_key.find(key);
    return it == g_rp->by_key.end() ? nullptr : it->second;
}

// The size of one read request: what the device takes in one command (queue/max_sectors_kb). PC1, a Gen4 x4 SSD, 32 threads: 512 KiB requests 5.2 GB/s, 2.4 MB requests (an expert slice in
// one pread, split by the kernel anyway) 4.0 GB/s at any thread count. 0: not known, one request per read.
size_t rp_request_bytes(int fd) {
#ifdef __linux__
    struct stat st;
    if (fstat(fd, &st) != 0) { return 0; }
    const std::string d = "/sys/dev/block/" + std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev));
    for (const char * sub : { "/queue/max_sectors_kb", "/../queue/max_sectors_kb" }) {
        if (FILE * f = fopen((d + sub).c_str(), "r")) {
            unsigned long kb = 0;
            const int got = fscanf(f, "%lu", &kb);
            fclose(f);
            if (got == 1 && kb > 0) { return (size_t) kb << 10; }
        }
    }
#elif defined(_WIN32)
    // the adapter's largest transfer (IOCTL_STORAGE_QUERY_PROPERTY) of the volume holding the file. 0 here made the bounce buffer one 4 KiB sector: W10 filled
    // Inkling's pool through 532646 reads of 4 KiB (its IQ3_S slices start on 2-byte offsets, so most go through the bounce buffer), 0.09 GB/s (2026-12-01)
    const HANDLE h = (HANDLE) _get_osfhandle(fd);
    wchar_t path[MAX_PATH + 1];
    const DWORD n = h == INVALID_HANDLE_VALUE ? 0 : GetFinalPathNameByHandleW(h, path, MAX_PATH, VOLUME_NAME_GUID);   // \\?\Volume{...}\dir\file
    if (n > 4 && n < MAX_PATH) {
        if (wchar_t * e = wcschr(path + 4, L'\\')) { *e = 0; }
        const HANDLE v = CreateFileW(path, 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (v != INVALID_HANDLE_VALUE) {
            STORAGE_PROPERTY_QUERY q = {}; q.PropertyId = StorageAdapterProperty; q.QueryType = PropertyStandardQuery;
            STORAGE_ADAPTER_DESCRIPTOR d = {}; DWORD got = 0;
            const BOOL ok = DeviceIoControl(v, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof q, &d, sizeof d, &got, nullptr);
            CloseHandle(v);
            if (ok && got >= offsetof(STORAGE_ADAPTER_DESCRIPTOR, MaximumPhysicalPages) && d.MaximumTransferLength >= RP_SECTOR) { return d.MaximumTransferLength; }
        }
    }
#else
    (void) fd;
#endif
    return 0;
}

// The drives the pool reads from: the most any of its files is read from (--multissd, ggml-read-fork.h sr_srcs_of). Each drive wants its own depth, so the fill
// threads and the readers count them all: Kimi K3.1 2026-11-20, a second drive with one drive's 4 of each read 4.1 + 3.4 GB/s in the fill and 4.0 + 3.2 in
// the prompt stream where fio reads the files at 6.1 + 4.3 (one reader alone tops out near 2.7 GB/s, the read-direct probe)
static int rp_drives(const rp_pool * p) {
    int n = 1;
    for (const auto & t : p->tensors) { if (t->dfd >= 0) { n = std::max(n, sr_drives(t->dfd)); } }
    return n;
}

// THE WRITER: bytes [off, off + n) of the file into [dst, dst + n). Whole sectors go straight into dst; the sectors a slice shares with its neighbours (the slices of a tensor do not start on
// sector edges) go through the reader's bounce buffer so nothing is written outside dst. Requests of p->rq bytes each. Without O_DIRECT a plain pread.
// requests of rp_read by path (the fill line shows them): straight into the block through the async engine, one at a time straight in, through the bounce buffer
static std::atomic<uint64_t> g_rd_n[3], g_rd_b[3];
bool rp_read(rp_pool * p, int dfd, int fd, char * dst, size_t n, uint64_t off, char * bounce, size_t bounce_n) {
    if (dfd < 0) {
        for (size_t d = 0; d < n; ) {
            const ptrdiff_t r = sr_pread1(fd, dst + d, n - d, off + d);
            if (r <= 0) { return false; }
            d += (size_t) r;
        }
        return true;
    }
    const uint64_t end = off + n;
    uint64_t pos = off / RP_SECTOR * RP_SECTOR;
    while (pos < end) {
        const uint64_t edge = (pos + RP_SECTOR);
        size_t want;
        if (pos < off || end < edge) {
            want = RP_SECTOR;   // a sector shared with a neighbour
        } else {
            want = (size_t) ((end - pos) / RP_SECTOR * RP_SECTOR);   // the whole-sector middle in one go: sr_read splits it into the drive's measured shape (256 KiB blocks, 32 in flight)
        }
        const uint64_t u0 = std::max(pos, off), u1 = std::min(pos + want, end);   // the bytes of this request that belong to dst
        char * d = dst + (size_t) (u0 - off);
        const size_t ma = p->memal.load(std::memory_order_relaxed);
        const bool whole = u0 == pos && u1 == pos + want;
        const bool direct = whole && ((uintptr_t) d & (ma - 1)) == 0;
        if (!direct) { want = std::min(want, std::min(bounce_n, p->rq > 0 ? p->rq / RP_SECTOR * RP_SECTOR : bounce_n)); }
        // the platform's async engine (ggml-read-fork.h: kernel AIO, io_uring or overlapped I/O, the stored rd_blk_kb / rd_qd shape) for a whole-sector span straight into the block
        // (user 2026-11-08: the pool reads through the one reader wrapper, at the measured shape, not 512 KiB preads); one read at a time only for the sectors shared with a neighbour
        ptrdiff_t r = direct && want > RP_SECTOR ? (sr_read(dfd, d, pos, want, want) ? (ptrdiff_t) want : (ptrdiff_t) -1) : sr_pread1(dfd, direct ? d : bounce, want, pos);
        { const int k = direct && want > RP_SECTOR ? 0 : direct ? 1 : 2; g_rd_n[k].fetch_add(1, std::memory_order_relaxed); g_rd_b[k].fetch_add(want, std::memory_order_relaxed); }
        if (r < 0 && errno == EINVAL && direct) {   // this file system or device wants more alignment than dma_alignment says: the bounce buffer from now on
            p->memal.store(RP_SECTOR, std::memory_order_relaxed);
            continue;
        }
        if (r <= 0) { return false; }
        const uint64_t got = (uint64_t) r;
        if (!direct) {
            const uint64_t c1 = std::min(pos + got, end);
            if (c1 > u0) { memcpy(d, bounce + (size_t) (u0 - pos), (size_t) (c1 - u0)); }
        }
        if (pos + got >= end) { return true; }
        if (got % RP_SECTOR != 0) { return false; }   // a short read off a sector edge: only the end of the file does that, and that is past `end`
        pos += got;
    }
    return true;
}

void rp_thread_setup() {
#ifdef __linux__
    // a reader sleeps on the SSD: any core will do. It starts with the affinity of the thread that made it, which can be one compute core
    cpu_set_t cs;
    CPU_ZERO(&cs);
    const long nc = sysconf(_SC_NPROCESSORS_ONLN);
    for (long c = 0; c < nc && c < CPU_SETSIZE; ++c) { CPU_SET(c, &cs); }
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#endif
}

char * rp_bounce_new(size_t n) {   // sector-aligned: a direct read lands in it (Windows: FILE_FLAG_NO_BUFFERING wants it as O_DIRECT does)
#ifndef _WIN32
    void * b = nullptr;
    return posix_memalign(&b, RP_SECTOR, n) == 0 ? (char *) b : nullptr;
#else
    return (char *) _aligned_malloc(n, RP_SECTOR);   // was nullptr: every pool read on Windows failed (bounce != nullptr in the fill)
#endif
}

void rp_bounce_free(char * b) {
#ifndef _WIN32
    free(b);
#else
    _aligned_free(b);
#endif
}

// out of a graph's reach: not read by this graph or the one before it, and no reader outside a graph. force (a CPU kernel's demand): only this graph's are kept, the one
// before it has been synchronised (the counter moves after the sync); DS 12k relcand: the 13.5k stream call asked for every block, so the tail's demand found none
bool rp_evictable(const rp_pool * p, const rp_rec & r, bool force = false) {
    return r.state == RP_IN && r.holds == 0 && r.graph + (force ? 0u : 1u) < p->graph.load(std::memory_order_relaxed);
}

// block s of class c leaves its element. The caller holds the lock.
void rp_drop_owner(rp_pool * p, rp_class & c, uint32_t s) {
    const rp_owner o = c.owner[s];
    rp_tensor & t = *p->tensors[o.t];
    t.ptr[o.e].store(nullptr, std::memory_order_release);
    t.rec[o.e].slot  = -1;
    t.rec[o.e].state = RP_OUT;
    t.rec[o.e].ahead = false;   // read ahead and never asked for: a wasted read
    rp_hist(t.rec[o.e], p->drop_why == RP_LEFT_CARD ? RH_FREE_DONE : p->drop_why == RP_LEFT_REHOT ? RH_REHOT : RH_EVICT);
    if (t.rec[o.e].left == RP_LEFT_HERE) { t.rec[o.e].left = p->drop_why; }   // a free_fork already marked it RP_LEFT_CARD: keep that
    c.owner[s] = rp_owner();
    if (s < c.left.size()) { c.left[s] = 1; }
    p->st_evicted++;
}

// A block for element ne of tensor nt (class c), -1: none. The caller holds the lock. A free block first. Else the victim: of 64 sampled evictable blocks the one expected
// back last. With an admission rule (ggml_rampool_admit_fork, the VRAM cache's: uses in the last 64 tokens, expected back before the victim) a newcomer that fails it is on
// probation: it takes the oldest probation block nobody reads, so a one-off miss pushes out another one-off miss, not a resident that keeps coming back. Without such a
// block a CPU demand (cpu: its kernel reads the bytes from the pool) still takes the victim; an upload is refused and reads the file into its own buffer.
// Kimi K3.1 12k decode, every miss admitted (2026-11-10): 834k reads and 834k evictions in 432 tokens (1708 GiB), the pool served 21% of the misses.
// where a new block came from (decode diagnostic, 2026-12-04): 0 free, 1 a resident (admitted or sampled), 2 a probation block, 3 none (refused); [0] demand, [1] ahead
static thread_local int t_take_kind = 3;
static std::atomic<uint64_t> g_take[2][4];
void rp_take_stats(uint64_t * out8, bool reset) {
    for (int a = 0; a < 2; ++a) { for (int k = 0; k < 4; ++k) { out8[a * 4 + k] = g_take[a][k].load(); if (reset) { g_take[a][k] = 0; } } }
}
// --moe rp-ahead-res=0 (A/B, decode only): a read ahead takes a free or a probation block, never an admitted resident's (W10 Qwen3.8 decode bursts: reads ahead
// took 22-28k residents a request against 5-8k in the fast runs)
static thread_local bool t_take_ahead = false;
static std::atomic<bool> g_ahead_nores{false};   // set by the engine: decode only (ggml_rampool_ahead_nores_fork), a prompt's reads ahead keep the old rule
static bool rp_ahead_nores() { return g_ahead_nores.load(std::memory_order_relaxed); }
// --moe rp-ahead-wait=0 (A/B, decode only): a read ahead the admission declines gets no block, as an upload on probation. That rule (2026-12-05) was made for the uploads and took
// the reads ahead of the next layer's predicted picks with it: the CPU reads those from the pool, so without a block nothing was read. Kimi K3.1 12k, 2026-12-26: 253336 of 297098
// slices asked ahead were refused, 217 of a token's 401 ms waited for the drive. Now such a read takes the oldest probation block, never a resident's
static std::atomic<bool> g_ahead_wait{true};
static std::atomic<bool> g_ahead_qcap{false};   // --moe rp-ahead-q=1 (ggml_rampool_ahead_qcap_fork): decode's reads-ahead queue capped at 2 ledger windows
// the block a missing slice of tensor nt takes during a walk (rp_walk_victim), -1: none. The slice stays the owner: the caller drops it. The lock is held.
static int32_t rp_walk_pick(rp_pool * p, rp_class & c, const rp_tensor & nt) {
    std::vector<rp_walk_el> busy;   // an upload still reads it: back into the list
    int32_t s = -1;
    while (!c.walk.empty() && s < 0) {
        const rp_walk_el x = c.walk.front();
        const rp_tensor & t = *p->tensors[x.t];
        const rp_rec & r = t.rec[x.e];
        const bool in = r.state == RP_IN && r.slot >= 0;
        if (in && rp_walk_victim(p->walk_lo, p->walk_hi, p->walk_last, nt.il, t_take_ahead, t.il, x.fresh) == 0) { break; }   // the newcomer takes none
        if (in && rp_evictable(p, r)) { s = r.slot; break; }
        std::pop_heap(c.walk.begin(), c.walk.end()); c.walk.pop_back();
        if (in) { busy.push_back(x); }   // else it left since (a lend, a card's take)
    }
    for (const auto & x : busy) { c.walk.push_back(x); std::push_heap(c.walk.begin(), c.walk.end()); }
    // no finished layer has a block (the walk's first layers): the farthest next use goes, a resident of the last layer still to come. One read later, one read saved for
    // every remaining chunk. Without it each chunk read these layers again, their own residents went to the layers behind them, and with every prompt one more layer at
    // the front was empty (test-rampool-walk-fork, 2026-12-26: 1.2 layers over the need in walk 1, 10.9 in walk 6; with it 0.6 in all six)
    if (s >= 0) { return s; }
    int32_t il = -1;
    for (const auto & tp : p->tensors) {
        if (s >= 0 && tp->il <= il) { continue; }
        if (&p->cls[tp->cls] != &c || rp_walk_victim(p->walk_lo, p->walk_hi, p->walk_last, nt.il, t_take_ahead, tp->il, false) != -1) { continue; }
        for (const auto & r : tp->rec) { if (r.slot >= 0 && rp_evictable(p, r)) { s = r.slot; il = tp->il; break; } }
    }
    return s;
}
int32_t rp_take_block(rp_pool * p, rp_class & c, bool force, bool cpu, const rp_tensor & nt, int64_t ne, bool & prob) {
    prob = false;
    t_take_kind = 3;
    if (!c.free.empty()) {
        const uint32_t s = c.free.back();
        c.free.pop_back();
        t_take_kind = 0;
        return (int32_t) s;
    }
    if (!p->evict && !force) { return -1; }
    if (t_take_ahead && !force && rp_ahead_nores()) {   // only the oldest probation block, as a declined newcomer takes
        while (!c.prob.empty()) {
            const uint32_t s = c.prob.front();
            if (s >= c.owner.size() || c.owner[s].t < 0) { c.prob.pop_front(); continue; }
            const rp_owner o = c.owner[s];
            const rp_rec & r = p->tensors[o.t]->rec[o.e];
            if (!r.prob || r.slot != (int32_t) s) { c.prob.pop_front(); continue; }
            if (!rp_evictable(p, r, force)) { break; }
            c.prob.pop_front();
            rp_drop_owner(p, c, s);
            prob = true;
            t_take_kind = 2;
            return (int32_t) s;
        }
        return -1;
    }
    if (p->walk_lo >= 0) {   // a layer-by-layer prompt: only blocks of layers it has finished; the layers to come keep theirs
        const int32_t s = rp_walk_pick(p, c, nt);
        const bool cur = nt.il >= p->walk_lo && nt.il < p->walk_hi;   // another layer's read ahead still passes the admission
        if (s >= 0 && (cur || force || cpu || p->admit == nullptr || p->admit(nt.key, ne, p->heat(p->tensors[c.owner[s].t]->key, c.owner[s].e, p->ud), p->ud))) {
            rp_drop_owner(p, c, (uint32_t) s);
            t_take_kind = 1;
            return s;
        }
        if (!force && !cpu) { return -1; }   // straight to the card. A CPU kernel's demand and a card's give-back must have a block: the rule below
    }
    const uint32_t n = (uint32_t) c.owner.size();
    if (n == 0) { return -1; }
    int32_t best = -1;
    double  bh   = -1.0;
    int     seen = 0;
    for (uint32_t i = 0; i < n && seen < 64; ++i) {   // shortcut: a stride walk, not random; enough while the classes are big
        const uint32_t s = (c.sample + i * 7919u) % n;
        const rp_owner o = c.owner[s];
        if (o.t < 0) { continue; }
        rp_tensor & t = *p->tensors[o.t];
        if (!rp_evictable(p, t.rec[o.e], force)) { continue; }
        seen++;
        const double h = p->heat(t.key, o.e, p->ud);
        if (h > bh) { bh = h; best = (int32_t) s; }
    }
    c.sample = (c.sample + 1) % n;
    if (p->admit != nullptr) {
        if (best >= 0 && p->admit(nt.key, ne, bh, p->ud)) {
            p->st_admitted++;
        } else {
            prob = true;
            p->st_declined++;
            // an upload on probation reads straight from the drive into its own buffer and on to the card, no RAM block (user 2026-12-05: "direct ssd to vram are
            // moes in probation that didnt earn their ram hot place", "implement that way so ram is not churned"): its uses still count, the next admission check
            // can let it in. A CPU demand still takes a probation block (its kernel reads the pool). GGML_RAMPOOL_PROB_RAM=1: the old way, probation in RAM
            static const bool prob_ram = [] { const char * e = getenv("GGML_RAMPOOL_PROB_RAM"); return e && atoi(e) != 0; }();
            const bool ahead_wait = t_take_ahead && p->decode.load(std::memory_order_relaxed) && g_ahead_wait.load(std::memory_order_relaxed);
            if (!cpu && !force && !prob_ram && !ahead_wait) { return -1; }   // force: a VRAM victim swapping down (put_begin) or a CPU demand keeps its block (one tier, never dropped)
            while (!c.prob.empty()) {
                const uint32_t s = c.prob.front();
                if (s >= c.owner.size() || c.owner[s].t < 0) { c.prob.pop_front(); continue; }   // gone since: a shrink, the sampled rule, a failed read
                const rp_owner o = c.owner[s];
                const rp_rec & r = p->tensors[o.t]->rec[o.e];
                if (!r.prob || r.slot != (int32_t) s) { c.prob.pop_front(); continue; }   // asked again since (promoted), or the block changed hands
                if (!rp_evictable(p, r, force)) { break; }   // the oldest is still read: the newer ones were asked later
                c.prob.pop_front();
                rp_drop_owner(p, c, s);
                t_take_kind = 2;
                return (int32_t) s;
            }
            if (!cpu) { return -1; }
        }
    }
    if (best < 0) { return -1; }
    rp_drop_owner(p, c, (uint32_t) best);
    t_take_kind = 1;
    return best;
}

// block s of class c got a new element now (the caller holds the lock)
static void rp_tin(rp_class & c, int32_t s) {
    if (c.t_in.size() < c.owner.size()) { c.t_in.resize(c.owner.size(), 0); }
    c.t_in[s] = rp_now_us();
}
// a hit on element r of tensor t: its bytes, and whether its block still holds what came in first (the hot set that never left). The caller holds the lock.
// GGML_RAMPOOL_CHUNK_MB: the pool's chunk size (default 1024). A give-back frees whole chunks: on W10 (31 GiB) 1 GiB chunks gave 5.05 GiB for 2.30 asked over
// one request; smaller chunks give back closer to the ask at more register calls (the A/B switch)
static size_t rp_chunk_bytes() {
    static const size_t b = [] { const char * e = getenv("GGML_RAMPOOL_CHUNK_MB"); const long long m = e ? atoll(e) : 1024; return (size_t) std::max(16LL, m) << 20; }();
    return b;
}
static void rp_hit_bytes(rp_pool * p, const rp_tensor & t, const rp_rec & r) {
    p->rd_hit_b += t.esz;
    const rp_class & c = p->cls[t.cls];
    if (r.slot >= 0 && (size_t) r.slot < c.left.size() && !c.left[r.slot]) { p->rd_kept_b += t.esz; }
}

// asked again in a later graph than the one that read it in: off probation (the block stays when probation is evicted). The caller holds the lock.
void rp_promote(rp_rec & r, uint32_t last_graph, uint32_t g) {
    if (r.prob && last_graph != g) { r.prob = false; }
}

// element e leaves for a block and a reader. The caller holds the lock. false: no block (refused). force: a block is taken from the fill's set even with eviction
// off (a CPU kernel's demand: the only other source is the mapping, ggml_rampool_demand_fork)
bool rp_start(rp_pool * p, rp_tensor & t, int64_t e, bool force = false, bool cpu = false, bool ahead = false) {
    // a card holds it (the fill): a RAM copy pays nothing. Not for an upload of the walk's running layer: its block is named before the copy, and the next chunk uploads it again
    const bool walk_up = !ahead && p->walk_lo >= 0 && t.il >= p->walk_lo && t.il < p->walk_hi;
    if (!force && !walk_up && p->heat(t.key, e, p->ud) == HUGE_VAL) { return false; }
    rp_class & c = p->cls[t.cls];
    rp_rec & r = t.rec[e];
    bool prob = false;
    t_take_ahead = ahead;
    const int32_t s = rp_take_block(p, c, force, cpu, t, e, prob);
    t_take_ahead = false;
    g_take[ahead ? 1 : 0][t_take_kind].fetch_add(1, std::memory_order_relaxed);
    if (s < 0) { return false; }
    r.slot    = s;
    r.state   = RP_READING;
    r.claimed = false;
    r.prob    = prob;
    r.ahead   = ahead;
    c.owner[s] = { t.idx, (int32_t) e };
    rp_tin(c, s);
    if (prob) { c.prob.push_back((uint32_t) s); }
    (ahead ? p->pf : p->demand).push_back({ &t, e });
    return true;
}

// the read rp_start just queued is taken back: the lock has been held since, so no reader claimed it. The block goes to the free list (its evicted owner is gone: a rare loss).
void rp_unstart(rp_pool * p, rp_tensor & t, int64_t e) {
    rp_rec & r = t.rec[e];
    rp_class & c = p->cls[t.cls];
    auto & q = r.ahead ? p->pf : p->demand;
    for (auto it = q.rbegin(); it != q.rend(); ++it) {
        if (it->t == &t && it->e == e) { q.erase(std::next(it).base()); break; }
    }
    r.ahead = false;
    c.owner[r.slot] = rp_owner();
    c.free.push_back((uint32_t) r.slot);
    r.slot  = -1;
    r.state = RP_OUT;
}

// under the lock: decode's bandwidth window (0.1 s) rolls, decode's demand rate in, both counts start over. Called by the readers and by the reads-ahead queue cap
// (rp-ahead-q: with the queue empty no reader rolls it, and a demand rate frozen high would refuse every read ahead for the rest of decode)
static void rp_bw_roll(rp_pool * p) {
    const int64_t now = rp_now_us();
    if (now - p->bw_t0 < 100000) { return; }
    const double dt = (double) std::max<int64_t>(1, now - p->bw_t0) / 1e6;
    p->bw_dem = p->bw_t0 == 0 ? 0.0 : 0.5 * p->bw_dem + 0.5 * (double) p->bw_dem_b / dt / 1e9;
    p->bw_dem_b = p->bw_ahead_b = 0; p->bw_t0 = now;
}

// The drive's rate the decode ledger splits between demand reads and reads ahead: the larger of the fill's saturated windows and the machine probe's best shape.
// The fill reads 0.67 MiB slices a few at a time, so its windows show the reads' latency, not the drive (W10 Qwen3.8: fill 1.89 GB/s, probe 3.69): read-ahead got
// 0.9 x 1.89 - 0.84 demand = 0.86 GB/s while decode waited 158 ms a token on its own misses.
// the drive's rate at its best read shape (the machine probe, ggml_rampool_drive_gbs_fork), GB/s
static std::atomic<double> g_rp_drive_gbs{0.0};
static double rp_ahead_total(const rp_pool * p) { return std::max(p->bw_total, g_rp_drive_gbs.load(std::memory_order_relaxed)); }
GGML_FORK_API bool ggml_backend_host_ask_fork(size_t size);   // ggml-backend.cpp: the RAM pool's door for a kept host allocation
GGML_FORK_API void ggml_pheap_lent_fork(bool on);            // ggml-malloc-track-fork.cpp
void rp_reader(rp_pool * p) {
    rp_thread_setup();
    const size_t bn = std::max<size_t>(p->rq, RP_SECTOR);
    char * bounce = rp_bounce_new(bn);
    char * runbuf = nullptr;
    size_t run_off = 0, runbuf_cap = 0;   // runbuf holds runbuf_cap + 3 sectors (the shape it was made for)
    std::vector<rp_job> run;
    bool want_run = false;   // a direct read wanted the run buffer: it is made at the loop's top, where this thread holds no claim (bug-log 40)
    for (;;) {
        // The run buffer is RAM outside the pool's blocks: it asks the pool's door like every kept host allocation (bug-log 40: 23-39 MiB a reader, Kimi K3.1
        // 0.97 GiB in 31 readers, outside the account). Here, between reads, and not at the read: the ask shrinks the pool under its lock while this thread
        // holds no claimed block. Made again when the drive's measured shape wants a longer run; until then a read goes element by element (bounce buffer)
        if (want_run) {
            const size_t cap = rr_run_cap(sr_blk(), sr_qd());
            if (runbuf == nullptr || cap > runbuf_cap) {
                if (runbuf) { rp_bounce_free(runbuf); runbuf = nullptr; }
                const bool asked = ggml_backend_host_ask_fork(cap + 3 * RP_SECTOR);
                runbuf = rp_bounce_new(cap + 3 * RP_SECTOR);
                if (asked) { ggml_pheap_lent_fork(false); }
                runbuf_cap = runbuf ? cap : 0;
            }
            want_run = false;
        }
        rp_job j;
        struct pf_done {   // an ahead read leaves the flight
            rp_pool * p; bool on = false;
            ~pf_done() { if (!on) { return; } { std::lock_guard<std::mutex> g(p->mu); p->pf_busy--; } p->work_cv.notify_all(); }
        } pfd { p };
        {
            std::unique_lock<std::mutex> lk(p->mu);
            if (p->rd_tune.settled && p->rd_running > p->rd_tune.n) { p->rd_running--; break; }
            const auto ahead_ok = [p]() {   // under the lock: during decode a read ahead starts only inside the window's free bytes
                if (!p->decode.load(std::memory_order_relaxed)) { return true; }
                if (!g_rp_dec_ahead.load(std::memory_order_relaxed)) { return false; }
                rp_bw_roll(p);
                if (p->bw_total <= 0) { return p->pf_busy == 0; }   // the drive's rate unknown: one at a time
                return (double) p->bw_ahead_b < rp_ahead_budget(rp_ahead_total(p), p->bw_dem, 0.1, 0.1);
            };
            while (!(p->stop || !p->demand.empty() || (!p->pf.empty() && ahead_ok()))) {
                if (p->pf.empty() || !p->decode.load(std::memory_order_relaxed)) { p->work_cv.wait(lk); } else { p->work_cv.wait_for(lk, std::chrono::milliseconds(10)); }   // the next window frees bytes
            }
            if (p->stop) { break; }
            const bool from_pf = p->demand.empty();
            auto & q = from_pf ? p->pf : p->demand;
            j = q.front();
            q.pop_front();
            if (p->demand.empty() && p->pf.empty()) { p->rd_win_ok = false; }   // the readers kept up: this window says nothing about more of them
            rp_rec & r = j.t->rec[j.e];
            if (r.state != RP_READING || r.claimed) { continue; }
            r.claimed = true;
            if (from_pf) { p->pf_busy++; pfd.on = true; }
            // neighbours of this element queued within the next 64 jobs (the queue interleaves a layer's tensors: e of up, gate, down, then e + 1): ONE read of the run into the
            // reader's buffer, then a copy to each block, instead of one 0.7 MiB read each (W10 4060: 0.6 GB/s; the drive does 2.0 at 4 MiB blocks, 8 in flight)
            run.assign(1, j);
            const size_t cap_run = rr_run_cap(sr_blk(), sr_qd());   // one run fills the drive's measured queue (was one block: 0.7 MiB experts never joined, W10 filled at 0.89 GB/s of 3.7)
            rp_tensor & t0 = *j.t;
            if (t0.dfd >= 0 && t0.fst == t0.esz && (t0.esz + t0.pad) * 2 <= cap_run) {   // strided elements are not neighbours in the file: one read each
                std::vector<rr_cand> cand;
                for (size_t i = 0; i < q.size() && i < 64; ++i) { cand.push_back({ q[i].t->idx, q[i].e, q[i].t == &t0 && t0.rec[q[i].e].state == RP_READING && !t0.rec[q[i].e].claimed }); }
                const std::vector<size_t> pick = rr_pick_next(t0.idx, j.e, cand.data(), cand.size(), 64, t0.esz, (size_t) (t0.esz + t0.pad), cap_run, g_sr_hole);   // reads through a hole up to one drive block (the experts RAM holds are not queued)
                for (size_t k = 0; k < pick.size(); ++k) { t0.rec[q[pick[k]].e].claimed = true; run.push_back(q[pick[k]]); }
                for (size_t k = pick.size(); k-- > 0; ) { q.erase(q.begin() + (std::ptrdiff_t) pick[k]); }
            }
        }
        rp_tensor & t = *j.t;
        rp_class & c = p->cls[t.cls];
        // O_DIRECT: a buffered read leaves a second copy in the page cache, which then pushes out the slices the pool does not hold (rampool3, GLM 3.5 warm decode 13.0 -> 6.5 t/s)
        const auto pad_of = [&](int64_t e) { return e + 1 < t.n && t.fst == t.esz ? t.pad : (size_t) 0; };   // strided: the file holds the other half there, the block gets zeros   // the next element's first bytes come along; behind the last element zeros
        bool run_ok = false;
        if (t.dfd >= 0) {   // a lone slice too: one sector-aligned read and a copy (off the sector grid it went through the bounce buffer in pieces)
            if (runbuf == nullptr || rr_run_cap(sr_blk(), sr_qd()) > runbuf_cap) { want_run = true; }   // made at the loop's top (no claim held); this run goes element by element if it does not fit
            const uint64_t o0 = t.off + (uint64_t) run.front().e * t.fst, o1 = t.off + (uint64_t) run.back().e * t.fst + t.esz + pad_of(run.back().e);
            const uint64_t beg = o0 / RP_SECTOR * RP_SECTOR, end = (o1 + RP_SECTOR - 1) / RP_SECTOR * RP_SECTOR;
            run_ok = runbuf != nullptr && end - beg <= runbuf_cap + 2 * RP_SECTOR && sr_read(t.dfd, runbuf, beg, (size_t) (end - beg), (size_t) (o1 - beg));
            if (run_ok) { run_off = o0 - beg; g_rd_n[0].fetch_add(1, std::memory_order_relaxed); g_rd_b[0].fetch_add(end - beg, std::memory_order_relaxed); }
        }
        for (const rp_job & jj : run) {
        rp_rec & r = t.rec[jj.e];
        char * dst = c.at((uint32_t) r.slot);   // the block is ours: its owner changes only under RP_IN
        const size_t pad = pad_of(jj.e);
        if (t.pad > pad) { memset(dst + t.esz, 0, t.pad); }
        bool ok;
        if (run_ok) { memcpy(dst, runbuf + run_off + (size_t) (jj.e - run.front().e) * t.esz, t.esz + pad); ok = true; }
        else { ok = bounce != nullptr && rp_read(p, t.dfd, t.fd, dst, t.esz + pad, t.off + (uint64_t) jj.e * t.fst, bounce, bn); }
        {
            std::lock_guard<std::mutex> lk(p->mu);
            if (ok) {
                t.ptr[jj.e].store(dst, std::memory_order_release);
                r.state = RP_IN;
                if (r.left != RP_LEFT_NEVER) {   // read before: a revisit (rp_rec::left)
                    // a card took it: is it still on a card (the CPU read it beside the card's copy) or gone (lost on the card)? [RP_LEFT_HERE] holds the first
                    const bool on_card = r.left == RP_LEFT_CARD && p->heat && p->heat(t.key, jj.e, p->ud) == HUGE_VAL;
                    const int k = on_card ? RP_LEFT_HERE : r.left;
                    if (k == RP_LEFT_CARD) {
                        p->st_exit[r.exit & 15]++;
                        static int n_said = 0;
                        if (n_said < 24) {   // diag: the lost slice's story, oldest event first
                            n_said++;
                            std::string h;
                            for (int i = 7; i >= 0; --i) { const int ev = (r.hist >> (4 * i)) & 15; if (ev) { h += " > "; h += RH_NAME[ev]; } }
                            GGML_LOG_WARN("rampool: lost slice: tensor %d element %lld, card path %d; its events:%s\n", t.idx, (long long) jj.e, r.exit, h.c_str());
                        }
                    }
                    p->st_rev_n[k]++; p->st_rev_b[k] += t.esz;
                }
                r.left = RP_LEFT_HERE;
                rp_hist(r, RH_READ);
                (pfd.on ? p->bw_ahead_b : p->bw_dem_b) += t.esz;   // the decode ledger (ahead_ok)
                p->st_cold_b += t.esz;
                p->rd_cold_b += t.esz;
                {   // churn: an expert the drive read before in this epoch was evicted in between and is read again
                    const uint16_t ep = (uint16_t) p->ep.load(std::memory_order_relaxed);
                    if (r.rd_ep == ep) { p->st_churn_b += t.esz; }
                    r.rd_ep = ep;
                }
                t.rd_b += t.esz + pad;
                c.cold += t.esz;
                if (!p->rd_tune.settled) {
                    p->rd_win_b += t.esz;
                    const int64_t now = rp_now_us();
                    if (now - p->rd_win_t0 >= 1000000 && p->rd_win_b >= ((uint64_t) 1 << 30)) {
                        if (p->rd_win_ok) {
                            const double gbs = (double) p->rd_win_b / ((double) (now - p->rd_win_t0) / 1e6) / 1e9;
                            p->bw_total = std::max(p->bw_total, gbs);   // the drive's rate for the decode ledger: the queue never empty in this window
                            const int before = p->rd_tune.n;
                            p->rd_tune = rp_tune_step(p->rd_tune, gbs, p->rd_cap);
                            p->rd_steps += " " + std::to_string(before) + ":" + std::to_string(gbs).substr(0, 4);
                            for (; p->rd_running < p->rd_tune.n && !p->stop; p->rd_running++) { p->readers.emplace_back(rp_reader, p); }   // they wait for this lock
                            if (p->rd_tune.settled) { GGML_LOG_WARN("rampool: readers by window (readers:GB/s, the queue never empty):%s -> %d\n", p->rd_steps.c_str(), p->rd_tune.n); }
                        }
                        p->rd_win_b = 0; p->rd_win_t0 = now; p->rd_win_ok = true;
                    }
                }
            } else {
                GGML_LOG_WARN("rampool: a read of %zu bytes at %llu failed: %s\n", t.esz, (unsigned long long) (t.off + (uint64_t) jj.e * t.fst), strerror(errno));
                c.owner[r.slot] = rp_owner();
                c.free.push_back((uint32_t) r.slot);
                r.slot  = -1;
                r.state = RP_OUT;
            }
        }
        }
        p->done_cv.notify_all();
    }
    rp_bounce_free(bounce);
    if (runbuf) { rp_bounce_free(runbuf); }
}

} // namespace

extern "C" {

// as ggml_rampool_add_fork, element e at file_off + e * fst (fst >= esz): a half of a fused tensor, whose other half lies between (Inkling 2's gate_up experts,
// [gate | up] per expert in the file). Declared where it is called (llama-moecache-fork.cpp, test-rampool-fork.cpp), no header edit
GGML_API void ggml_rampool_add_stride_fork(const void * key, int fd, size_t file_off, int64_t n, size_t esz, size_t fst, size_t pad, int32_t kind) {
    if (g_rp == nullptr) { g_rp = new rp_pool(); }
    rp_pool * p = g_rp;
    auto t = std::make_unique<rp_tensor>();
    t->key = key; t->fd = fd; t->off = file_off; t->n = n; t->esz = esz; t->fst = std::max(fst, esz); t->pad = pad; t->idx = (int32_t) p->tensors.size();
    t->rec.resize((size_t) n);
    t->ptr.reset(new std::atomic<const char *>[(size_t) n]);
    for (int64_t e = 0; e < n; ++e) { t->ptr[e].store(nullptr, std::memory_order_relaxed); }
    int c = -1;
    for (size_t i = 0; i < p->cls.size(); ++i) { if (p->cls[i].size == esz + pad && p->cls[i].kind == kind) { c = (int) i; } }
    if (c < 0) {
        c = (int) p->cls.size();
        p->cls.emplace_back();
        p->cls.back().size = esz + pad;
        p->cls.back().kind = kind;
    }
    t->cls = c;
    p->cls[c].elems += (uint64_t) n;
    auto d = p->dfd_of.find(fd);
    if (d == p->dfd_of.end()) { d = p->dfd_of.emplace(fd, open_direct_fd(fd)).first; }
    t->dfd = d->second;
    if (p->rq == 0) { p->rq = rp_request_bytes(fd); }
    if (p->rq == 0) { p->rq = sr_blk(); }   // the device gave no limit: the measured read block
    p->by_key[key] = t.get();
    p->tensors.push_back(std::move(t));
}

void ggml_rampool_add_fork(const void * key, int fd, size_t file_off, int64_t n, size_t esz, size_t pad, int32_t kind) {
    ggml_rampool_add_stride_fork(key, fd, file_off, n, esz, esz, pad, kind);
}

bool ggml_rampool_open_fork(size_t bytes, ggml_rampool_alloc_t alloc, ggml_rampool_heat_t heat, void * ud, int n_threads) {
    rp_pool * p = g_rp;
    if (p == nullptr) { return false; }
    p->heat = heat; p->ud = ud; p->n_threads = std::max(1, n_threads);
    uint64_t total = 0;
    for (const auto & c : p->cls) { total += c.elems * c.size; }
    // a class gets at least a layer's worth (3 x its largest tensor: gate, up, down), the rest is shared: a layer-major prompt reads the running layer again for each
    // super-chunk, and a class of one layer at the common share (W10: 18.4 of 55.4 GiB, 33%) held a third of it: layer 2 came from the SSD 18 times a prompt (21 GiB of 59)
    std::vector<uint64_t> floor_e(p->cls.size(), 0);
    for (const auto & t : p->tensors) { if (t->cls >= 0 && (size_t) t->cls < floor_e.size()) { floor_e[(size_t) t->cls] = std::max<uint64_t>(floor_e[(size_t) t->cls], 3 * (uint64_t) t->n); } }
    double share = total > bytes ? (double) bytes / (double) total : 1.0;   // every class the same share of its elements
    if (share < 1.0) {
        uint64_t fixed = 0, rest = 0;   // bytes of the classes held at their floor, elements' bytes of the others
        for (size_t i = 0; i < p->cls.size(); ++i) {
            const rp_class & c = p->cls[i];
            floor_e[i] = std::min(floor_e[i], c.elems);
            if ((double) c.elems * share < (double) floor_e[i]) { fixed += floor_e[i] * c.size; } else { rest += c.elems * c.size; }
        }
        if (fixed < bytes && rest > 0) { share = std::min(share, (double) (bytes - fixed) / (double) rest); }
    } else {
        std::fill(floor_e.begin(), floor_e.end(), 0);
    }
    // blocks per class from the heat (rp_class_want): the cards' elements need none, the hottest others fill the bytes. The same share for all (above) only without heat
    std::vector<uint64_t> by_heat;
    if (heat != nullptr) {
        std::vector<rp_want_el> v;
        for (const auto & t : p->tensors) { for (int64_t e = 0; e < t->n; ++e) { v.push_back({ heat(t->key, e, ud), t->cls }); } }
        std::vector<size_t> sz;
        for (const auto & c : p->cls) { sz.push_back(c.size); }
        by_heat = rp_class_want(std::move(v), sz, bytes, floor_e);
        for (size_t i = 0; i < p->cls.size(); ++i) {
            GGML_LOG_WARN("rampool: class %zu (%zu B, %llu elements): %llu blocks by heat (the same share for all gave %llu)\n", i, p->cls[i].size,
                    (unsigned long long) p->cls[i].elems, (unsigned long long) by_heat[i],
                    (unsigned long long) std::min<uint64_t>(p->cls[i].elems, std::max<uint64_t>(floor_e[i], (uint64_t) ((double) p->cls[i].elems * share))));
        }
    }
    bool any = false;
    size_t ci = 0;
    for (auto & c : p->cls) {
        uint64_t want = std::min<uint64_t>(c.elems, by_heat.empty() ? std::max<uint64_t>(floor_e[ci], (uint64_t) ((double) c.elems * share)) : by_heat[ci]);
        ci++;
        // chunks of at most 1 GiB: an allocation unit, not a limit (a big register stalled at 25.9 GiB, project_ssd_reader_pinned_slots); a full chunk with its extra block
        // fits the caller's 1 GiB prepinned piece, which the CUDA host allocator pins through its fast path (>= 1 GiB: populate + register, not cudaMallocHost)
        c.per_chunk = (uint32_t) std::max<uint64_t>(1, std::min<uint64_t>(std::max<uint64_t>(want, 1), (rp_chunk_bytes() - std::min(rp_chunk_bytes() - 1, (size_t) c.size)) / c.size));
        if (share < 1.0) { want -= std::min(want, (want + c.per_chunk - 1) / c.per_chunk); }   // the extra block of every chunk counts against the share: the pool never pins more than `bytes`
        c.chunks.reserve((size_t) ((c.elems + c.per_chunk - 1) / c.per_chunk) + 2);
        uint64_t got = 0;
        while (got < want) {
            const uint64_t k = std::min<uint64_t>(c.per_chunk, want - got);   // the last chunk only as big as what is left
            // one block more than it hands out: what is read past the last block stays inside the registered range
            char * m = (char *) alloc((size_t) k * c.size + c.size, ud);
            if (m == nullptr) { GGML_LOG_WARN("rampool: no more pinned memory at class %zu bytes, %llu of %llu blocks\n", c.size, (unsigned long long) got, (unsigned long long) want); break; }
            memset(m + (size_t) k * c.size, 0, c.size);
            c.chunks.push_back(m);
            c.chunk_n.push_back((uint32_t) k);
            got += k;
        }
        c.n_slots = (uint32_t) std::min(got, c.elems);
        c.owner.assign(c.n_slots, rp_owner());
        c.left.assign(c.n_slots, 0);
        c.free.clear();
        for (uint32_t s = c.n_slots; s > 0; --s) { c.free.push_back(s - 1); }
        p->pool_bytes += (uint64_t) c.n_slots * c.size;
        any |= c.n_slots > 0;
    }
    if (!any) {
        ggml_rampool_close_fork();
        return false;
    }
    return true;
}

// the owner's hook for a chunk whose last fill read landed (on that reader's thread): it pins the chunk then, under the rest of the fill. Declared where it is set
// (llama-moecache-fork.cpp), no header edit. A chunk no fill read touches gets no call.
static void (*g_rp_chunk_done)(void * chunk, void * ud) = nullptr;
GGML_FORK_API void ggml_rampool_on_chunk_fork(void (*cb)(void * chunk, void * ud)) { g_rp_chunk_done = cb; }

// The first fill: the elements expected back soonest of each class (none a card holds), laid out in file order, read in jobs of one full queue of the async engine
// (sr_blk x sr_qd: 8 MiB) on n_threads threads, the jobs in spaced order (the even ones, then the odd ones: neighbours in the file are never in flight together,
// ggml-read-fork.h). Jobs of p->rq (512 KiB) before: 2 of the 32 blocks in flight per thread, DS 101 GiB at 3.36 GB/s against the loader's 4.9.
void ggml_rampool_fill_fork(void) {
    rp_pool * p = g_rp;
    if (p == nullptr) { return; }
    const int64_t t0 = rp_now_us();
    uint64_t n_card = 0, n_card_in = 0;
    for (auto & c : p->cls) {
        std::vector<rp_fill_el> v;
        v.reserve((size_t) c.elems);
        for (auto & t : p->tensors) {
            if (&p->cls[t->cls] != &c) { continue; }
            for (int64_t e = 0; e < t->n; ++e) {
                const double h = p->heat(t->key, e, p->ud);
                n_card += h == HUGE_VAL;   // a card holds it or takes it next: not read (rp_fill_pick; its eviction moves it to RAM)
                v.push_back({ h, t->idx, (int32_t) e });
            }
        }
        rp_fill_pick(v, c.free.size());
        for (const rp_fill_el & x : v) { n_card_in += x.h == HUGE_VAL; }   // 0: the check that no card's slice is read
        // by heat (user 2026-12-05: "keep heap at start but fill hottest moes from bottom", "no need to keep sorted"): the hottest take the highest blocks, the
        // coldest the lowest, where the front heap grows: it eats the coldest without a swap
        std::stable_sort(v.begin(), v.end(), [](const rp_fill_el & a, const rp_fill_el & b) { return a.h < b.h; });
        std::sort(c.free.begin(), c.free.end());   // pop_back: the highest block first
        for (const rp_fill_el & x : v) {
            const uint32_t s = c.free.back();
            c.free.pop_back();
            rp_tensor & t = *p->tensors[x.t];
            t.rec[x.e].slot  = (int32_t) s;
            t.rec[x.e].state = RP_READING;
            t.rec[x.e].claimed = true;
            c.owner[s] = { x.t, x.e };
            rp_tin(c, (int32_t) s);
        }
    }
    struct range { rp_tensor * t; char * dst; size_t n; uint64_t off; uint32_t ck; int64_t e0 = -1, e1 = -1; };   // e0 >= 0: a run read whole into the thread's buffer, its picked elements e0..e1 copied to their blocks
    std::vector<range> jobs;
    uint64_t bytes = 0;
    const size_t piece = std::max<size_t>(p->rq, sr_blk() * (size_t) sr_qd()) / RP_SECTOR * RP_SECTOR;
    std::vector<uint32_t> ck0(p->cls.size() + 1, 0);   // the first global chunk number of each class
    for (size_t i = 0; i < p->cls.size(); ++i) { ck0[i + 1] = ck0[i] + (uint32_t) p->cls[i].chunks.size(); }
    std::unique_ptr<std::atomic<uint32_t>[]> ck_left(new std::atomic<uint32_t>[ck0.back() + 1]);   // fill jobs not yet done per chunk
    for (uint32_t i = 0; i <= ck0.back(); ++i) { ck_left[i] = 0; }
    // the heat picks part of each tensor (W10 Qwen3.8: 18.8 of 55.4 GiB), so its picked experts have holes and a range ended at each: one 0.7 MiB read an expert,
    // 0.89 GB/s of the drive's 3.7. A range with holes of at most one drive block reads through them, up to the run cap, as the readers' runs do (rr_pick_next)
    const size_t cap_run = rr_run_cap(sr_blk(), sr_qd());
    size_t pad_max = 0, esz_max = 0;
    for (const auto & tp : p->tensors) { pad_max = std::max(pad_max, tp->pad); esz_max = std::max(esz_max, (size_t) tp->esz); }
    // a run holds at least one whole element: an element larger than the run cap (Ergo IQ2_XXS: 8.65 MB slices, cap 4 MiB) failed every read of the fill and the
    // pool dropped its blocks (decode then read them: SIGSEGV in bell_split_cb, 2026-12-04)
    const size_t cap_buf = std::max(cap_run, esz_max) + pad_max + 2 * RP_SECTOR;
    for (auto & tp : p->tensors) {
        rp_tensor & t = *tp;
        rp_class & c = p->cls[t.cls];
        // every element of a plain tensor goes through a run: ONE sector-aligned read of the run into the thread's buffer, then a copy per element. Slices that start off
        // the sector grid (IQ3_S: 2-byte offsets) could not go straight into their blocks and went through the bounce buffer one by one (W10 Inkling 0.67 GB/s of 3.03)
        const bool runs = t.esz > 0 && t.dfd >= 0, plain = t.fst == t.esz;   // strided elements (the file holds the other half between them): a run of one each
        const int64_t skip = runs && plain ? (int64_t) (g_sr_hole / t.esz) : 0;   // the hole a run reads through (rr_hole_bytes)
        for (int64_t e = 0; e < t.n; ) {
            if (t.rec[e].slot < 0) { ++e; continue; }
            if (runs) {
                int64_t f = e;
                bool hole = false;
                for (int64_t g = e + 1; plain && g < t.n && g - f - 1 <= skip; ++g) {
                    if (t.rec[g].slot < 0) { continue; }
                    if ((uint64_t) (g - e + 1) * t.esz + t.pad > cap_run) { break; }
                    hole = hole || g != f + 1;
                    f = g;
                }
                if (runs) {
                    (void) hole;
                    const uint64_t o0 = t.off + (uint64_t) e * t.fst, o1 = plain ? t.off + (uint64_t) (f + 1) * t.esz + (f + 1 < t.n ? t.pad : 0) : o0 + t.esz;
                    jobs.push_back({ &t, nullptr, (size_t) (o1 - o0), o0, 0, e, f });
                    for (int64_t g = e; g <= f; ++g) {
                        if (t.rec[g].slot < 0) { continue; }
                        ck_left[ck0[t.cls] + (uint32_t) t.rec[g].slot / c.per_chunk]++;
                        if ((g + 1 >= t.n || !plain) && t.pad > 0) { memset(c.at((uint32_t) t.rec[g].slot) + t.esz, 0, t.pad); }   // behind the last element (and a strided one) zeros
                    }
                    bytes += o1 - o0;
                    e = f + 1;
                    continue;
                }
            }
            int64_t b = e + 1;
            while (t.pad == 0 && t.fst == t.esz && b < t.n && t.rec[b].slot == t.rec[e].slot + (b - e) && (uint32_t) t.rec[b].slot / c.per_chunk == (uint32_t) t.rec[e].slot / c.per_chunk) { ++b; }   // padded blocks: one element per range (file neighbours are esz apart, their blocks esz + pad)
            const size_t pad = b < t.n && t.fst == t.esz ? t.pad : 0;   // the next element's first bytes come along; behind the last element (and for strided elements) zeros
            uint64_t off = t.off + (uint64_t) e * t.fst, end = t.off + (uint64_t) (b - 1) * t.fst + t.esz + pad;
            char * dst = c.at((uint32_t) t.rec[e].slot);
            const uint32_t ck = ck0[t.cls] + (uint32_t) t.rec[e].slot / c.per_chunk;   // a range never crosses a chunk (the run above stops at its edge)
            if (t.pad > pad) { memset(dst + t.esz, 0, t.pad); }
            while (off < end) {
                const uint64_t cut = std::min(end, (off / piece + 1) * piece);
                jobs.push_back({ &t, dst, (size_t) (cut - off), off, ck });
                ck_left[ck]++;
                dst += (size_t) (cut - off);
                off = cut;
            }
            bytes += end - (t.off + (uint64_t) e * t.fst);
            e = b;
        }
    }
    std::vector<range> spaced;
    spaced.reserve(jobs.size());
    // spaced in 16 segments of the file, each on its own: chunks complete through the whole fill and their pins run under it. One spacing over the whole
    // list completed every chunk in its second half, the pin threads fell behind (DS: 2.4 s of pins after the fill)
    const size_t seg = std::max<size_t>(2, (jobs.size() + 15) / 16);
    for (size_t s0 = 0; s0 < jobs.size(); s0 += seg) {
        const size_t s1 = std::min(jobs.size(), s0 + seg);
        for (size_t pass = 0; pass < 2; ++pass) { for (size_t i = s0 + pass; i < s1; i += 2) { spaced.push_back(jobs[i]); } }
    }
    std::atomic<size_t> next{ 0 };
    std::atomic<uint64_t> bad{ 0 }, done_b{ 0 };
    auto work = [&]() {
        rp_thread_setup();
        const size_t bn = std::max<size_t>(p->rq, RP_SECTOR);
        char * bounce = rp_bounce_new(bn);
        char * runbuf = nullptr;
        for (;;) {
            const size_t i = next.fetch_add(1);
            if (i >= spaced.size()) { break; }
            const range & r = spaced[i];
            if (r.e0 >= 0) {   // a run through holes: one read, then each picked element to its block (its pad = the next element's first bytes, read along)
                rp_tensor & t = *r.t;
                const rp_class & c = p->cls[t.cls];
                if (runbuf == nullptr) { runbuf = rp_bounce_new(cap_buf); }
                const uint64_t beg = r.off / RP_SECTOR * RP_SECTOR, end = (r.off + r.n + RP_SECTOR - 1) / RP_SECTOR * RP_SECTOR;   // the run's sectors: one aligned read
                const bool ok = runbuf != nullptr && end - beg <= cap_buf && sr_read(t.dfd, runbuf, beg, (size_t) (end - beg), (size_t) (r.off + r.n - beg));
                const size_t r0 = (size_t) (r.off - beg);
                { g_rd_n[0].fetch_add(1, std::memory_order_relaxed); g_rd_b[0].fetch_add(end - beg, std::memory_order_relaxed); }
                if (!ok) {
                    if (bad.fetch_add(1) < 3) {   // the first few: what failed (a whole fill failing at once named nothing)
                        GGML_LOG_ERROR("rampool: fill read failed: fd %d, sectors %llu..%llu (%llu B), need %llu, run buffer %s (cap %llu), errno %d\n", t.dfd, (unsigned long long) beg,
                                (unsigned long long) end, (unsigned long long) (end - beg), (unsigned long long) (r.off + r.n - beg), runbuf ? "ok" : "none",
                                (unsigned long long) cap_buf, errno);
                    }
                }
                done_b.fetch_add(r.n, std::memory_order_relaxed);
                for (int64_t g = r.e0; g <= r.e1; ++g) {
                    if (t.rec[g].slot < 0) { continue; }
                    if (ok) { memcpy(c.at((uint32_t) t.rec[g].slot), runbuf + r0 + (size_t) (g - r.e0) * t.esz, t.esz + (g + 1 < t.n && t.fst == t.esz ? t.pad : 0)); }
                    const uint32_t ck = ck0[t.cls] + (uint32_t) t.rec[g].slot / c.per_chunk;
                    if (ck_left[ck].fetch_sub(1) == 1 && g_rp_chunk_done) { g_rp_chunk_done(c.chunks[ck - ck0[t.cls]], p->ud); }
                }
                continue;
            }
            if (bounce == nullptr || !rp_read(p, r.t->dfd, r.t->fd, r.dst, r.n, r.off, bounce, bn)) {
                if (bad.fetch_add(1) < 3) {
                    GGML_LOG_ERROR("rampool: fill read failed: dfd %d fd %d, off %llu, %llu B, bounce %s, errno %d\n", r.t->dfd, r.t->fd, (unsigned long long) r.off,
                            (unsigned long long) r.n, bounce ? "ok" : "none", errno);
                }
            }
            done_b.fetch_add(r.n, std::memory_order_relaxed);
            if (ck_left[r.ck].fetch_sub(1) == 1 && g_rp_chunk_done) {   // the chunk's last read: a failed one too (a failed fill drops the blocks below, the pin is harmless)
                const rp_class & c = p->cls[r.t->cls];
                g_rp_chunk_done(c.chunks[r.ck - ck0[r.t->cls]], p->ud);
            }
        }
        rp_bounce_free(bounce);
        if (runbuf) { rp_bounce_free(runbuf); }
    };
    std::vector<std::thread> th;
    // the thread count from the fill's own rate (ggml-rampool-tune-fork.h): windows of at least 1 s and 1 GiB, doubled while it reads more than 5% faster
    rp_thread_tune tune;
    tune.n = p->n_threads * rp_drives(p);
    for (int i = 0; i < tune.n; ++i) { th.emplace_back(work); }
    std::string steps;
    while (!tune.settled && next.load() < spaced.size()) {
        const uint64_t b0 = done_b.load();
        const double w0 = rp_now_us();
        while (next.load() < spaced.size() && (rp_now_us() - w0 < 1e6 || done_b.load() - b0 < ((uint64_t) 1 << 30))) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); }
        if (next.load() >= spaced.size()) { break; }   // the fill ran out before the window closed: its rate is no window's
        const double gbs = (double) (done_b.load() - b0) / ((rp_now_us() - w0) / 1e6) / 1e9;
        const int before = tune.n;
        tune = rp_tune_step(tune, gbs, 64);
        steps += " " + std::to_string(before) + ":" + std::to_string(gbs).substr(0, 4);
        for (int i = before; i < tune.n; ++i) { th.emplace_back(work); }
    }
    const int n_fill = (int) th.size();
    p->n_tuned = tune.n;
    for (auto & x : th) { x.join(); }
    if (!steps.empty()) { GGML_LOG_WARN("rampool: fill threads by window (threads:GB/s):%s -> %d for the readers\n", steps.c_str(), tune.n); }
    if (bad.load() > 0) { GGML_LOG_ERROR("rampool: %llu reads of the fill failed, those blocks are dropped\n", (unsigned long long) bad.load()); }
    for (auto & tp : p->tensors) {
        rp_tensor & t = *tp;
        rp_class & c = p->cls[t.cls];
        for (int64_t e = 0; e < t.n; ++e) {
            rp_rec & r = t.rec[e];
            if (r.slot < 0) { continue; }
            r.claimed = false;
            if (bad.load() > 0) {   // shortcut: which range failed is not kept, so a failed fill drops every block (the pool then fills by demand)
                c.owner[r.slot] = rp_owner();
                c.free.push_back((uint32_t) r.slot);
                r.slot = -1; r.state = RP_OUT;
                continue;
            }
            r.state = RP_IN;
            r.left = RP_LEFT_HERE;
            rp_hist(r, RH_FILL);
            t.ptr[e].store(c.at((uint32_t) r.slot), std::memory_order_release);
        }
    }
    const double s = std::max(1e-3, (rp_now_us() - t0) / 1e6);
    GGML_LOG_WARN("rampool: fill %.1f GiB read in %.1f s (%.2f GB/s, %d threads, the async engine at %zu KiB blocks x %d in flight, edge sectors in %zu KiB reads%s), %llu of %llu slices a card holds also in RAM (the blocks left after all others)\n", bytes / 1073741824.0, s, bytes / 1e9 / s,
            n_fill, sr_blk() >> 10, sr_qd(), p->rq >> 10, p->tensors.empty() || p->tensors[0]->dfd >= 0 ? "" : ", no O_DIRECT here", (unsigned long long) n_card_in, (unsigned long long) n_card);
    // readers: a reader reads one slice at a time, its pieces in flight together, so the drive's measured depth (sr_qd blocks of sr_blk) needs depth / pieces
    // readers. Qwen3.6 slices of about 0.5 MiB on the 4 stored read threads kept 8 blocks in flight: stream passes read 1.5-1.9 GB/s where fio read the same file
    // at 5.2-5.4 (2026-11-13); K3's slices of several MiB keep 4
    size_t esz_min = SIZE_MAX;
    for (const auto & t : p->tensors) { esz_min = std::min(esz_min, t->esz); }
    const size_t pieces = esz_min == SIZE_MAX ? 1 : std::max<size_t>(1, (esz_min + sr_blk() - 1) / sr_blk());
    const int drives = rp_drives(p);
    const int n_rd = std::max({ p->n_threads * drives, p->n_tuned, (int) std::min<size_t>(64, ((size_t) drives * sr_qd() + pieces - 1) / pieces) });
    GGML_LOG_WARN("rampool: fill requests: %llu straight in (%.2f GiB), %llu one at a time straight in (%.2f GiB), %llu through the %zu KiB bounce buffer (%.2f GiB)\n",
            (unsigned long long) g_rd_n[0].load(), g_rd_b[0].load() / 1073741824.0, (unsigned long long) g_rd_n[1].load(), g_rd_b[1].load() / 1073741824.0,
            (unsigned long long) g_rd_n[2].load(), std::max<size_t>(p->rq, RP_SECTOR) >> 10, g_rd_b[2].load() / 1073741824.0);
    GGML_LOG_WARN("rampool: %d readers (slices from %.2f MiB: %zu blocks of %zu KiB each, %d in flight wanted%s)\n", n_rd, esz_min == SIZE_MAX ? 0.0 : esz_min / 1048576.0,
            pieces, sr_blk() >> 10, sr_qd(), drives > 1 ? " on each of two drives" : "");
    {
        std::lock_guard<std::mutex> lk(p->mu);
        // the first window starts now and may hold idle time before the first prompt: it is never counted
        p->rd_tune.n = n_rd; p->rd_cap = std::min(128, 64 * drives); p->rd_win_t0 = rp_now_us(); p->rd_win_ok = false;
        for (; p->rd_running < n_rd; p->rd_running++) { p->readers.emplace_back(rp_reader, p); }
    }
}

void ggml_rampool_close_fork(void) {
    rp_pool * p = g_rp;
    if (p == nullptr) { return; }
    {
        std::lock_guard<std::mutex> lk(p->mu);
        p->stop = true;
    }
    p->work_cv.notify_all();
    for (auto & t : p->readers) { t.join(); }
#ifndef _WIN32
    for (const auto & kv : p->dfd_of) { if (kv.second >= 0) { close(kv.second); } }
#endif
    ggml_pheap_take_fn_fork(nullptr);   // before the pool goes: no heap growth reads it
    delete p;
    g_rp = nullptr;
}

const char * const * ggml_rampool_table_fork(const void * key) {
    rp_tensor * t = rp_find(key);
    return t ? reinterpret_cast<const char * const *>(t->ptr.get()) : nullptr;
}
static_assert(sizeof(std::atomic<const char *>) == sizeof(const char *), "the table is read as plain pointers");

void ggml_rampool_evict_fork(bool on) {
    if (g_rp) { g_rp->evict = on; }
}

// declared where they are used (llama-moecache-fork.cpp): no header edit
GGML_API void ggml_rampool_admit_fork(bool (*admit)(const void * key, int64_t e, double victim, void * ud)) {
    if (g_rp) { std::lock_guard<std::mutex> lk(g_rp->mu); g_rp->admit = admit; }
}
// A layer-by-layer prompt (the walk) runs the layers [lo, hi) from now on, last: its last chunk of tokens; lo < 0: no walk. layer_of: a tensor's layer (-1: none), asked
// once a walk. The caller has synchronized the graphs before a new lo and reaped their uploads' holds. The finished layers' blocks may go then whatever their stamp says:
// the graph counter does not move inside a walk (the call is one step), so a layer's blocks stayed stamped to the call's end, after about 60 % of the layers no block
// was evictable, and every later layer was read from the drive in full by each of its chunks (Kimi K3.1 2026-12-26: layers 59-91 at 3.0 x their bytes, 817 GiB a prompt)
GGML_API void ggml_rampool_walk_fork(int lo, int hi, bool last, int (*layer_of)(const void * key, void * ud)) {
    rp_pool * p = g_rp;
    if (p == nullptr) { return; }
    std::lock_guard<std::mutex> lk(p->mu);
    if (lo < 0 || p->walk_lo < 0 || lo < p->walk_lo) {   // it ends, begins, or a looped model starts its layers again
        for (auto & c : p->cls) { c.walk.clear(); }
        for (auto & t : p->tensors) { t->il = lo < 0 ? -1 : layer_of(t->key, p->ud); t->walked = false; }
        p->walk_t0 = rp_now_us();
    }
    p->walk_lo = lo; p->walk_hi = hi; p->walk_last = last;
    for (auto & tp : p->tensors) {
        rp_tensor & t = *tp;
        if (t.walked || t.il < 0 || t.il >= lo) { continue; }
        t.walked = true;
        rp_class & c = p->cls[t.cls];
        for (int64_t e = 0; e < t.n; ++e) {
            rp_rec & r = t.rec[e];
            if (r.state != RP_IN) { continue; }
            r.graph = 0;
            const bool fresh = (size_t) r.slot < c.t_in.size() && c.t_in[r.slot] >= p->walk_t0;
            c.walk.push_back({ fresh, p->heat(t.key, e, p->ud), t.idx, (int32_t) e });
            std::push_heap(c.walk.begin(), c.walk.end());
        }
    }
}
GGML_API void ggml_rampool_admit_stats_fork(uint64_t * admitted, uint64_t * declined, bool reset) {
    *admitted = g_rp ? g_rp->st_admitted.load() : 0;
    *declined = g_rp ? g_rp->st_declined.load() : 0;
    if (reset && g_rp) { g_rp->st_admitted = 0; g_rp->st_declined = 0; }
}

// Reads ahead for a later layer the predictor expects (--moe pred-top): queued behind every demand, no wait (user 2026-11-10: the SSD reads layer after layer, nonstop;
// the step waits only for what its own layer still lacks). A block only as the admission allows (else a probation block), never a resident's for a guess; an element
// starts in all of its tensors or in none, as in rp_need. Returns the elements refused (no block). upto: stop at the first refusal (the stream's reads ahead,
// one class: the rest would be refused too, and each refusal samples 64 victims under the lock while the scheduler thread waits; 30% slower passes, rdahead rd2)
GGML_API int ggml_rampool_ahead_fork(const void * const * keys, int nk, const int32_t * ids, int n, bool upto) {
    rp_pool * p = g_rp;
    if (p == nullptr || n <= 0 || !p->evict) { return 0; }
    rp_tensor * ts[8];
    int nt = 0;
    for (int k = 0; k < nk && nt < 8; ++k) { if (rp_tensor * t = rp_find(keys[k])) { ts[nt++] = t; } }
    if (nt == 0) { return 0; }
    const uint32_t g = p->graph.load(std::memory_order_relaxed);
    int started = 0, refused = 0;
    std::lock_guard<std::mutex> lk(p->mu);
    // --moe rp-ahead-q=1 (A/B): during decode the queue of reads ahead holds at most what the ledger lets read in 2 windows. A queued read takes its block (a
    // resident's, stamped unevictable) now, its read starts only inside the budget: W10 Qwen3.8 decode bursts queued 13-28k reads ahead per 100 tokens, 2-4k normally
    // --moe rp-dec-ahead=0: no read ahead during decode, refused before it takes a block (the reader's gate alone left them queued: their blocks taken, residents
    // evicted, the reads never ran; W10 Qwen3.8 rel_lm15 noahead run 2: 15k free and 33k resident blocks). Here, not in rp_start: the decode start's re-hot reads stay
    if (p->decode.load(std::memory_order_relaxed) && !g_rp_dec_ahead.load(std::memory_order_relaxed)) { return n; }
    const bool qon = g_ahead_qcap.load(std::memory_order_relaxed) && p->decode.load(std::memory_order_relaxed) && p->bw_total > 0;
    if (qon) { rp_bw_roll(p); }
    const double qcap = qon ? 2.0 * rp_ahead_budget(rp_ahead_total(p), p->bw_dem, 0.1, 0.1) : -1.0;
    for (int i = 0; i < n; ++i) {
        if (qcap >= 0.0 && (double) p->pf.size() * (double) p->cls[ts[0]->cls].size >= qcap) { refused += n - i; break; }
        const int64_t e = ids[i];
        int begun[8]; int nb = 0; bool fail = false;
        for (int k = 0; k < nt && !fail; ++k) {
            rp_tensor * t = ts[k];
            if (e < 0 || e >= t->n || t->rec[e].state != RP_OUT) { continue; }
            if (rp_start(p, *t, e, false, false, true)) { t->rec[e].graph = g; begun[nb++] = k; } else { fail = true; }   // stamped: not evicted before its layer asks
        }
        if (fail) {
            for (int j = 0; j < nb; ++j) { rp_unstart(p, *ts[begun[j]], e); }
            refused++;
            if (upto) { refused += n - i - 1; break; }
        } else { started += nb; }
    }
    p->st_ahead += (uint64_t) started;
    if (started > 0) { p->work_cv.notify_all(); }
    return refused;
}

// The copies of these elements have landed (a stream layer's uploads, their event synchronized by the caller): their blocks may go now, inside the graph that asked
// for them. Without it a pass larger than the pool found every block stamped by its own earlier layers, and the pool refused the rest (cs_copy then read the
// mapping: Qwen3.6 4k-token stream at a 2-3 GiB pool, 60-70k refused a request). The pool's own rules pick among them; a later ask stamps them again.
GGML_API void ggml_rampool_done_fork(const void * const * keys, int nk, const int32_t * ids, int n) {
    rp_pool * p = g_rp;
    if (p == nullptr || n <= 0) { return; }
    rp_tensor * ts[8];
    int nt = 0;
    for (int k = 0; k < nk && nt < 8; ++k) { if (rp_tensor * t = rp_find(keys[k])) { ts[nt++] = t; } }
    std::lock_guard<std::mutex> lk(p->mu);
    for (int k = 0; k < nt; ++k) {
        for (int i = 0; i < n; ++i) {
            const int64_t e = ids[i];
            if (e >= 0 && e < ts[k]->n && ts[k]->rec[e].state == RP_IN && ts[k]->rec[e].holds == 0) { ts[k]->rec[e].graph = 0; }
        }
    }
}

GGML_API void ggml_rampool_ahead_stats_fork(uint64_t * started, uint64_t * used, bool reset) {
    *started = g_rp ? g_rp->st_ahead.load() : 0;
    *used    = g_rp ? g_rp->st_ahead_used.load() : 0;
    if (reset && g_rp) { g_rp->st_ahead = 0; g_rp->st_ahead_used = 0; }
}

// the blocks of elements a card took, once no graph can read them any more (rp_evictable's window): one tier per expert, the RAM copy is dead weight (user 2026-12-04)
static void rp_free_on_card(rp_pool * p) {
    auto & v = p->on_card;
    size_t k = 0;
    for (auto & x : v) {
        rp_tensor & t = *x.first;
        rp_rec & r = t.rec[x.second];
        if (r.slot < 0 || r.state == RP_OUT) { continue; }                    // gone already
        if (!rp_evictable(p, r)) { v[k++] = x; continue; }                     // a graph may still read it: next time
        rp_class & c = p->cls[t.cls];
        const uint32_t s = (uint32_t) r.slot;
        p->drop_why = RP_LEFT_CARD;
        rp_drop_owner(p, c, s);
        p->drop_why = RP_LEFT_EVICTED;
        c.free.push_back(s);
        p->st_on_card_freed++;
    }
    v.resize(k);
}
void ggml_rampool_free_fork(const void * key, int64_t e) {
    rp_tensor * t = rp_find(key);
    if (t == nullptr || e < 0 || e >= t->n || g_rp == nullptr) { return; }
    std::lock_guard<std::mutex> lk(g_rp->mu);
    rp_hist(t->rec[e], RH_FREE_ASK);
    t->rec[e].left = RP_LEFT_CARD;   // a card holds it now: its eviction must bring it back (evict_to_ram), a drive read of it later is a lost copy
    g_rp->on_card.emplace_back(t, e);
    rp_free_on_card(g_rp);
}
// a card gives an element back (its VRAM block goes to another expert): the bytes move into a RAM block, never dropped (one tier per expert, user 2026-12-04).
// begin: a block for it (a free one, else the coldest evictable), NULL when it is in already or no block can be had; the caller copies esz bytes in, then end.
// diag: a card dropped element e (site: the moe-cache path); a later drive read of it is counted by this site when no card holds it then
GGML_FORK_API void ggml_rampool_card_exit_fork(const void * key, int64_t e, int site) {
    rp_tensor * t = rp_find(key);
    if (t == nullptr || e < 0 || e >= t->n || g_rp == nullptr) { return; }
    std::lock_guard<std::mutex> lk(g_rp->mu);
    t->rec[e].exit = (uint8_t) (site & 15);
    rp_hist(t->rec[e], RH_CARD_EXIT);
}
GGML_FORK_API void ggml_rampool_exit_stats_fork(uint64_t * out16, bool reset) {
    if (g_rp == nullptr) { return; }
    for (int i = 0; i < 16; ++i) { out16[i] = reset ? g_rp->st_exit[i].exchange(0) : g_rp->st_exit[i].load(); }
}
// diag: an element's pool state (0 out, 1 reading, 2 in, -1 unknown), for the card -> RAM moves' refusal reasons (2026-12-18)
GGML_FORK_API int ggml_rampool_state_fork(const void * key, int64_t e) {
    rp_tensor * t = rp_find(key);
    if (t == nullptr || e < 0 || e >= t->n || g_rp == nullptr) { return -1; }
    std::lock_guard<std::mutex> lk(g_rp->mu);
    const rp_rec & r = t->rec[e];
    return r.state == RP_OUT ? 0 : r.state == RP_IN ? 2 : 1;
}
char * ggml_rampool_put_begin_fork(const void * key, int64_t e) {
    rp_tensor * t = rp_find(key);
    if (t == nullptr || e < 0 || e >= t->n || g_rp == nullptr) { return nullptr; }
    std::lock_guard<std::mutex> lk(g_rp->mu);
    rp_rec & r = t->rec[e];
    if (r.state != RP_OUT) {
        // in RAM still because its free after the upload waits for the graphs reading it (ggml_rampool_free_fork, on_card): the card gives it back now, so the
        // free is cancelled and RAM keeps it. Kept pending, it went free after this eviction and the expert was nowhere (W10 Inkling 2026-12-18: 84 slices in request 2)
        auto & v = g_rp->on_card;
        v.erase(std::remove_if(v.begin(), v.end(), [&](const std::pair<rp_tensor *, int64_t> & x) { return x.first == t && x.second == e; }), v.end());
        if (r.state == RP_IN) { r.left = RP_LEFT_HERE; }
        rp_hist(r, r.state == RP_IN ? RH_PUT_IN : RH_PUT_READING);
        return nullptr;
    }
    rp_class & c = g_rp->cls[t->cls];
    bool prob = false;
    const int32_t s = rp_take_block(g_rp, c, true, false, *t, e, prob);
    if (s < 0) { rp_hist(r, RH_PUT_NOBLOCK); return nullptr; }
    rp_hist(r, RH_PUT_TOOK);
    r.slot = s; r.state = RP_READING; r.claimed = true; r.prob = false; r.ahead = false;
    c.owner[s] = { t->idx, (int32_t) e };
    rp_tin(c, s);
    char * dst = c.at((uint32_t) s);
    if (t->pad) { memset(dst + t->esz, 0, t->pad); }
    return dst;
}
void ggml_rampool_put_end_fork(const void * key, int64_t e, bool ok) {
    rp_tensor * t = rp_find(key);
    if (t == nullptr || e < 0 || e >= t->n || g_rp == nullptr) { return; }
    std::lock_guard<std::mutex> lk(g_rp->mu);
    rp_rec & r = t->rec[e];
    if (r.state != RP_READING || r.slot < 0) { return; }
    rp_class & c = g_rp->cls[t->cls];
    if (ok) {
        t->ptr[e].store(c.at((uint32_t) r.slot), std::memory_order_release);
        r.state = RP_IN; r.claimed = false; r.left = RP_LEFT_HERE;
        rp_hist(r, RH_PUT_OK);
        r.graph = g_rp->graph.load(std::memory_order_relaxed);
        g_rp->st_from_card++;
        g_rp->done_cv.notify_all();   // a reader may wait for it (rp_need)
    } else {
        const uint32_t s = (uint32_t) r.slot;
        c.owner[s] = rp_owner(); c.free.push_back(s);
        r.slot = -1; r.state = RP_OUT; r.claimed = false;
        rp_hist(r, RH_PUT_FAIL);
    }
}
uint64_t ggml_rampool_from_card_fork(bool reset) { return !g_rp ? 0 : reset ? g_rp->st_from_card.exchange(0) : g_rp->st_from_card.load(); }
uint64_t ggml_rampool_on_card_freed_fork(bool reset) {
    if (!g_rp) { return 0; }
    return reset ? g_rp->st_on_card_freed.exchange(0) : g_rp->st_on_card_freed.load();
}
void ggml_rampool_graph_fork(void) {
    if (g_rp) {
        g_rp->graph.fetch_add(1, std::memory_order_relaxed);
        if (!g_rp->on_card.empty()) { std::lock_guard<std::mutex> lk(g_rp->mu); rp_free_on_card(g_rp); }
    }
}

static int rp_need(const void * const * keys, int nk, const int32_t * ids, int n, bool force, bool cpu = true, bool wait = true);
void ggml_rampool_need_fork(const void * const * keys, int nk, const int32_t * ids, int n) { rp_need(keys, nk, ids, n, false); }
// The stream's misses are uploads: one the admission declines takes no RAM block (the caller reads it from the drive straight to the card). As a CPU demand it took a
// resident's block, and a pass that uses every expert once read that resident again later (Kimi K3.1 4k edit, 2026-12-22: 130 GB read on top of the 305 it needs)
GGML_API void ggml_rampool_need_up_fork(const void * const * keys, int nk, const int32_t * ids, int n) { rp_need(keys, nk, ids, n, false, false); }   // declared where it is used, no header edit
// A CPU kernel's demand: the element is read into the pool whatever the fill's set or the eviction switch (DeepSeek 12k map-guard, build short-paths 2026-11-08:
// the tail call's missed experts found no VRAM block, the CPU computed them, and 22 of 123 GiB of experts were out of the pool with eviction off, so
// ggml_vec_dot_iq1_m read blk.3's down tensor through the mapping). The block comes from the sampled coldest of the class.
void ggml_rampool_demand_fork(const void * const * keys, int nk, const int32_t * ids, int n) { rp_need(keys, nk, ids, n, true); }
// A CPU demand without the wait: the reads are queued and the caller computes the elements already in RAM meanwhile (bell_serve_landing, llama-bellfetch-fork.h). Returns the
// slices still being read (0: everything is in, or refused: the kernel's own read as before)
GGML_FORK_API int ggml_rampool_need_start_fork(const void * const * keys, int nk, const int32_t * ids, int n) { return rp_need(keys, nk, ids, n, false, true, false); }
// Behind it: waits until one of these elements is no longer being read in any of its tensors; the landed ones move to the front of ids, their number returned
GGML_FORK_API int ggml_rampool_need_next_fork(const void * const * keys, int nk, int32_t * ids, int n) {
    rp_pool * p = g_rp;
    if (p == nullptr || n <= 0) { return n; }
    rp_tensor * ts[8];
    int nt = 0;
    for (int k = 0; k < nk && nt < 8; ++k) { if (rp_tensor * t = rp_find(keys[k])) { ts[nt++] = t; } }
    std::unique_lock<std::mutex> lk(p->mu);
    const auto landed = [&]() {
        return (int) (std::stable_partition(ids, ids + n, [&](int32_t e) {
            for (int k = 0; k < nt; ++k) { if (e >= 0 && e < ts[k]->n && ts[k]->rec[e].state == RP_READING) { return false; } }
            return true;
        }) - ids);
    };
    int m = landed();
    if (m > 0) { return m; }
    const int64_t t0 = rp_now_us();
    while (m == 0) {
        if (g_rp_wait_hook) { lk.unlock(); g_rp_wait_hook(); lk.lock(); if ((m = landed()) > 0) { break; } }   // an element a card puts back: as in rp_need
        p->done_cv.wait_for(lk, std::chrono::milliseconds(20));
        m = landed();
    }
    const uint64_t w = (uint64_t) (rp_now_us() - t0);
    p->st_wait_us += w; p->wait_total_us += w;
    return m;
}
static int rp_need(const void * const * keys, int nk, const int32_t * ids, int n, bool force, bool cpu, bool wait) {
    rp_pool * p = g_rp;
    if (p == nullptr || n <= 0) { return 0; }
    rp_tensor * ts[8];
    int nt = 0;
    for (int k = 0; k < nk && nt < 8; ++k) { if (rp_tensor * t = rp_find(keys[k])) { ts[nt++] = t; } }
    if (nt == 0) { return 0; }
    const uint32_t g = p->graph.load(std::memory_order_relaxed);
    int reading = 0, started = 0, hit = 0, refused = 0, bumped = 0;
    std::unique_lock<std::mutex> lk(p->mu);
    // An element is in RAM in all of its tensors or in none: with one tensor out (its class found no colder victim while the others did) the caller takes the
    // element as held and the CPU kernel reads the missing tensor through the mapping (DS 12k, build past-in-pool: all major faults in the down tensor's vec_dot,
    // 1000/s). So one element's reads start together, and when one of them finds no block the ones started are taken back and the element stays out whole.
    for (int i = 0; i < n; ++i) {
        const int64_t e = ids[i];
        int begun[8]; int nb = 0, n_out = 0; bool fail = false;
        for (int k = 0; k < nt; ++k) {
            rp_tensor * t = ts[k];
            if (e < 0 || e >= t->n) { continue; }
            rp_rec & r = t->rec[e];
            const uint32_t g0 = r.graph;
            r.graph = g;
            const bool was_ahead = r.ahead;
            if (was_ahead) { r.ahead = false; p->st_ahead_used++; }
            if (r.state == RP_IN) { rp_promote(r, g0, g); hit++; rp_hit_bytes(p, *t, r); continue; }
            if (r.state == RP_READING) {   // a read ahead still queued behind other reads ahead goes into the demand queue too: the first reader to come claims it
                reading++;
                if (was_ahead && !r.claimed) { p->demand.push_back({ t, e }); bumped++; }
                continue;
            }
            n_out++;
            if (!fail && rp_start(p, *t, e, force, cpu)) { begun[nb++] = k; } else { fail = true; }
        }
        if (fail) { for (int j = 0; j < nb; ++j) { rp_unstart(p, *ts[begun[j]], e); } refused += n_out; }
        else { started += nb; reading += nb; }
    }
    p->st_asked += (uint64_t) n * nt; p->st_hit += (uint64_t) hit; p->st_cold += (uint64_t) started; p->st_refused += (uint64_t) refused;
    if (started + bumped > 0) { if (started + bumped > 1) { p->work_cv.notify_all(); } else { p->work_cv.notify_one(); } }
    if (reading > 0 && wait) {
        const int64_t t0 = rp_now_us();
        int k = 0, i = 0;
        auto done = [&]() {
            for (; k < nt; ++k, i = 0) {
                const rp_tensor * t = ts[k];
                while (i < n && (ids[i] < 0 || ids[i] >= t->n || t->rec[ids[i]].state != RP_READING)) { ++i; }
                if (i < n) { return false; }
            }
            return true;
        };
        // an element a card is putting back (put_begin, its copy in flight) is RP_READING until its put_end, which the evicting side calls once its copy landed: the
        // hook lands those here. Without it the cstream worker waited for an expert whose put_end only the main thread's next step would call, and the main thread
        // waited for the worker (Ergo 12k / Paris 2nd request, rel_q4q..rel_q4w: log silent, GPUs idle)
        while (!done()) {
            if (g_rp_wait_hook) { lk.unlock(); g_rp_wait_hook(); lk.lock(); if (done()) { break; } }
            p->done_cv.wait_for(lk, std::chrono::milliseconds(20));
        }
        const uint64_t w = (uint64_t) (rp_now_us() - t0);
        p->st_wait_us += w; p->wait_total_us += w;
    }
    return reading;
}

const char * ggml_rampool_get_fork(const void * key, int64_t e) {
    rp_tensor * t = rp_find(key);
    if (t == nullptr || e < 0 || e >= t->n) { return nullptr; }
    const rp_rec & r = t->rec[e];
    // asked by this graph or the one before it: no eviction before the graph after next (the graph counter moves only between graphs). Without eviction a block in stays in, so
    // no stamp is needed: a prompt pass's CPU op (no need before it) reads the pool too, not the mapping (rampool3: first 1938-token pass 46.8 s vs 16.7 s without the pool)
    const uint32_t g = g_rp->graph.load(std::memory_order_relaxed);
    if (g_rp->evict && r.graph + 1 < g) { return nullptr; }
    // eviction off: a CPU kernel's read is stamped, so a forced demand in this graph (another thread, another expert) never takes the block it reads
    // shortcut: no lock, so a demand that checked the stamp just before this store can still take the block; nanoseconds wide, forced demands only; a hazard flag if it shows
    if (!g_rp->evict && r.graph != g) { __atomic_store_n(const_cast<uint32_t *>(&r.graph), g, __ATOMIC_SEQ_CST); }
    return t->ptr[e].load(std::memory_order_acquire);
}

const char * ggml_rampool_use_fork(const void * key, int64_t e) {
    rp_tensor * t = rp_find(key);
    if (t == nullptr || e < 0 || e >= t->n) { return nullptr; }
    rp_pool * p = g_rp;
    std::lock_guard<std::mutex> lk(p->mu);
    rp_rec & r = t->rec[e];
    if (r.state != RP_IN) { p->st_pp_miss++; p->rd_ppmiss_b += t->esz; return nullptr; }
    const uint32_t g = p->graph.load(std::memory_order_relaxed);
    rp_promote(r, r.graph, g);
    r.graph = g;
    p->st_pp_hit++;
    rp_hit_bytes(p, *t, r);
    return t->ptr[e].load(std::memory_order_relaxed);
}

const char * ggml_rampool_take_fork(const void * key, int64_t e) {
    rp_tensor * t = rp_find(key);
    if (t == nullptr || e < 0 || e >= t->n) { return nullptr; }
    rp_pool * p = g_rp;
    rp_rec & r = t->rec[e];
    std::unique_lock<std::mutex> lk(p->mu);
    r.holds++;
    p->st_asked++;
    if (r.state == RP_IN) { rp_promote(r, r.graph, p->graph.load(std::memory_order_relaxed)); p->st_hit++; rp_hit_bytes(p, *t, r); return t->ptr[e].load(std::memory_order_relaxed); }
    if (r.state == RP_OUT) {
        if (!rp_start(p, *t, e)) {
            r.holds--;
            p->st_refused++;
            return nullptr;
        }
        p->st_cold++;
        p->work_cv.notify_one();
    } else if (r.state == RP_READING && r.ahead && !r.claimed) {   // a read ahead still queued: into the demand queue too (rp_need does the same)
        r.ahead = false;
        p->st_ahead_used++;
        p->demand.push_back({ t, e });
        p->work_cv.notify_one();
    }
    const int64_t t0 = rp_now_us();
    p->done_cv.wait(lk, [&]() { return r.state != RP_READING; });
    const uint64_t w = (uint64_t) (rp_now_us() - t0);
    p->st_wait_us += w; p->wait_total_us += w;
    if (r.state == RP_IN) { return t->ptr[e].load(std::memory_order_relaxed); }
    r.holds--;
    return nullptr;
}

void ggml_rampool_drop_fork(const void * key, int64_t e) {
    rp_tensor * t = rp_find(key);
    if (t == nullptr || e < 0 || e >= t->n) { return; }
    std::lock_guard<std::mutex> lk(g_rp->mu);
    t->rec[e].holds--;
}

// a blocking reader's hold on an element already in RAM (no read started, unlike take_fork): nullptr when it is not in; ggml_rampool_drop_fork ends it.
// Stamped like a use (the block was just wanted: as the demand a get_fork miss went through), not promoted, not counted.
GGML_FORK_API const char * ggml_rampool_hold_fork(const void * key, int64_t e) {
    rp_pool * p = g_rp;
    rp_tensor * t = p ? rp_find(key) : nullptr;
    if (t == nullptr || e < 0 || e >= t->n) { return nullptr; }
    std::lock_guard<std::mutex> lk(p->mu);
    rp_rec & r = t->rec[e];
    if (r.state != RP_IN) { return nullptr; }
    r.graph = std::max(r.graph, p->graph.load(std::memory_order_relaxed));
    r.holds++;
    return t->ptr[e].load(std::memory_order_relaxed);
}

// ---- async readers: the RAM side of the pool's one door (bug-log class "uncoordinated access to pool memory", G2; user 2026-12-08: "do it properly then we
// will solve the bugs we didnt even found yet"). A copy queued on a backend's stream (a ring upload, a JIT or chain upload on the compute stream, the
// scheduler's weight upload) reads its element's block after the call returns. The graph stamp did not cover it: the counter moves at launches and at the
// double ticks between requests and lends, not when a copy lands, so a reader could refill the block (a shrink move it, a lend free it) under a DMA still
// queued, and the card got another expert's bytes. Such a reader holds the block like take_fork (every eviction, shrink, lend and free checks holds) until
// one event recorded behind its copies has passed: async_src holds and notes the element for its thread and backend; the event goes behind the copies at
// async_seal (a stream no graph runs on: the ring, one event per job, off the compute thread) or at async_flush (the scheduler calls it after each graph:
// one event per card covers every copy the graph's hooks queued, so a compute-stream upload costs no event of its own); async_reap drops the holds of the
// passed events (no wait: the backend's event query, in stream order; wait: synchronized, for a request's end).
namespace {
typedef bool (*rp_ev_query_t)(ggml_backend_event_t);
struct rp_async_rec { ggml_backend_event_t ev; ggml_backend_dev_t dev; ggml_backend_t be; rp_ev_query_t q; std::vector<std::pair<rp_tensor *, int64_t>> els; uint32_t saved = 0; uint32_t reaps = 0; };   // reaps: reaps it stayed through (the head-of-line diagnostic)
std::mutex g_rp_async_mu;
// per thread and backend: held, the copies being queued (per thread: a seal never takes another thread's holds whose copies are not queued yet, and an
// event is recorded only by the thread that queued the copies on that backend)
thread_local std::vector<std::pair<ggml_backend_t, std::vector<std::pair<rp_tensor *, int64_t>>>> t_rp_async_pend;
std::atomic<uint64_t> g_rp_async_pend_n{0};   // held, not sealed yet (all threads)
std::vector<rp_async_rec> g_rp_async_fly;                                                             // sealed: an event behind the copies
std::vector<std::pair<ggml_backend_dev_t, ggml_backend_event_t>> g_rp_async_free;                     // events to reuse, per device
// measuring: reads held; reads whose event had not passed while the old rule (graph + 1 < counter) would already have let the block go (each one a refill
// under a DMA the door prevented); events recorded; events reaped
std::atomic<uint64_t> g_rp_async_n{0}, g_rp_async_saved{0}, g_rp_async_ev{0}, g_rp_async_reaped{0};
std::atomic<uint64_t> g_rp_async_reap_calls{0};   // reaps without wait that asked (the diagnostic: a stall with reaps running is a record that never passes)
rp_ev_query_t rp_ev_query(ggml_backend_dev_t dev) {   // the backend's non-blocking event query (ggml_backend_fork_event_query_fork), nullptr: none (holds go at a wait)
    static std::mutex mu;
    static std::vector<std::pair<ggml_backend_dev_t, rp_ev_query_t>> m;
    std::lock_guard<std::mutex> lk(mu);
    for (const auto & x : m) { if (x.first == dev) { return x.second; } }
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    const rp_ev_query_t q = reg ? (rp_ev_query_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fork_event_query_fork") : nullptr;
    if (!q && dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {   // bug-log 44: an absent hook was silent and no hold went without a wait
        GGML_LOG_WARN("rampool: %s has no event query hook: RAM blocks held for its async copies are released only at waits (between requests, at lends)\n",
                      ggml_backend_dev_name(dev));
    }
    m.push_back({ dev, q });
    return q;
}
void rp_drop_holds(const std::vector<std::pair<rp_tensor *, int64_t>> & els) {   // g_rp->mu held
    for (const auto & x : els) { rp_rec & r = x.first->rec[x.second]; if (r.holds > 0) { r.holds--; } }
}
void rp_async_release(const std::vector<rp_async_rec> & done) {
    if (done.empty()) { return; }
    {
        std::lock_guard<std::mutex> lk(g_rp->mu);
        for (const auto & d : done) { rp_drop_holds(d.els); }
    }
    std::lock_guard<std::mutex> lk(g_rp_async_mu);
    for (const auto & d : done) { g_rp_async_free.push_back({ d.dev, d.ev }); g_rp_async_reaped++; }
}
// one event behind the copies of els on backend (this thread queued them). No event on this backend: the copies are waited for here.
void rp_async_seal_els(ggml_backend_t backend, std::vector<std::pair<rp_tensor *, int64_t>> && els) {
    if (els.empty()) { return; }
    g_rp_async_pend_n -= els.size();
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_event_t ev = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_rp_async_mu);
        for (size_t i = 0; i < g_rp_async_free.size(); ++i) {
            if (g_rp_async_free[i].first == dev) { ev = g_rp_async_free[i].second; g_rp_async_free.erase(g_rp_async_free.begin() + (std::ptrdiff_t) i); break; }
        }
    }
    if (!ev && dev) { ev = ggml_backend_event_new(dev); }
    if (!ev) {
        ggml_backend_synchronize(backend);
        std::lock_guard<std::mutex> lk(g_rp->mu);
        rp_drop_holds(els);
        return;
    }
    ggml_backend_event_record(ev, backend);
    g_rp_async_ev++;
    const rp_ev_query_t q = rp_ev_query(dev);
    std::lock_guard<std::mutex> lk(g_rp_async_mu);
    g_rp_async_fly.push_back({ ev, dev, backend, q, std::move(els) });
}
} // namespace

// use: a use (promoted, stamped, counted as use_fork); else a hold of a block already asked for (as get_fork after a demand: stamped, not promoted, not counted)
GGML_FORK_API const char * ggml_rampool_async_src_fork(const void * key, int64_t e, ggml_backend_t backend, bool use) {
    rp_pool * p = g_rp;
    rp_tensor * t = p ? rp_find(key) : nullptr;
    if (t == nullptr || e < 0 || e >= t->n || backend == nullptr) { return nullptr; }
    const char * ptr = nullptr;
    {
        std::lock_guard<std::mutex> lk(p->mu);
        rp_rec & r = t->rec[e];
        if (r.state != RP_IN) {
            if (use) { p->st_pp_miss++; p->rd_ppmiss_b += t->esz; }
            return nullptr;
        }
        const uint32_t g = p->graph.load(std::memory_order_relaxed);
        if (use) {
            rp_promote(r, r.graph, g);
            p->st_pp_hit++;
            rp_hit_bytes(p, *t, r);
        }
        r.graph = std::max(r.graph, g);
        r.holds++;
        ptr = t->ptr[e].load(std::memory_order_relaxed);
    }
    g_rp_async_n++;
    g_rp_async_pend_n++;
    for (auto & x : t_rp_async_pend) { if (x.first == backend) { x.second.push_back({ t, e }); return ptr; } }
    t_rp_async_pend.push_back({ backend, { { t, e } } });
    return ptr;
}

// after the caller queued the copies of its held elements on backend: one event behind them (a stream no graph runs on: the ring)
GGML_FORK_API void ggml_rampool_async_seal_fork(ggml_backend_t backend) {
    for (auto & x : t_rp_async_pend) {
        if (x.first != backend || x.second.empty()) { continue; }
        std::vector<std::pair<rp_tensor *, int64_t>> els;
        els.swap(x.second);
        rp_async_seal_els(backend, std::move(els));
        return;
    }
}

// every backend this thread queued held copies on: one event each (the scheduler, after each graph: behind everything its hooks queued)
GGML_FORK_API void ggml_rampool_async_flush_fork(void) {
    for (auto & x : t_rp_async_pend) {
        if (x.second.empty()) { continue; }
        std::vector<std::pair<rp_tensor *, int64_t>> els;
        els.swap(x.second);
        rp_async_seal_els(x.first, std::move(els));
    }
}

// the holds of every passed event go (wait: every event synchronized first: a request's end, nothing queued any more). This thread's unsealed holds get
// their event first. Called at each graph launch, layer boundary and step (no wait), and before the pool shrinks or lends (wait).
GGML_FORK_API void ggml_rampool_async_reap_fork(bool wait) {
    if (!g_rp) { return; }
    // no wait (each graph launch and layer boundary): only what is sealed is asked. Sealing here would put an event on the compute stream at every layer
    // boundary of a graph whose hooks upload (one record and one query a layer, a card: about 0.2 ms of a 10 ms token); the scheduler seals once per graph.
    if (wait) { ggml_rampool_async_flush_fork(); }
    if (g_rp_async_ev.load(std::memory_order_relaxed) == g_rp_async_reaped.load(std::memory_order_relaxed)) { return; }   // nothing sealed in flight: no lock
    std::vector<rp_async_rec> fly;
    {
        std::lock_guard<std::mutex> lk(g_rp_async_mu);
        if (g_rp_async_fly.empty()) { return; }
        fly.swap(g_rp_async_fly);
    }
    if (!wait) { g_rp_async_reap_calls++; }
    std::vector<rp_async_rec> done, left;
    std::vector<ggml_backend_t> busy;   // a stream's events pass in order (sealed in order): after its first one not passed, its later ones are not asked
    for (auto & r : fly) {
        const bool later = !wait && std::find(busy.begin(), busy.end(), r.be) != busy.end();
        if (wait || (!later && r.q && r.q(r.ev))) {
            ggml_backend_event_synchronize(r.ev);   // passed: returns at once; a backend recycles its event's resources here (Vulkan)
            done.push_back(std::move(r));
            continue;
        }
        if (!later) { busy.push_back(r.be); }
        r.reaps++;
        left.push_back(std::move(r));
    }
    if (!left.empty()) {   // measuring: reads still in flight whose block the old rule (graph + 1 < counter, no hold) would already have let go
        std::lock_guard<std::mutex> lk(g_rp->mu);
        const uint32_t g = g_rp->graph.load(std::memory_order_relaxed);
        for (auto & r : left) {
            uint32_t n = 0;
            for (const auto & x : r.els) { if (x.first->rec[x.second].graph + 1u < g) { n++; } }
            if (n > r.saved) { g_rp_async_saved += n - r.saved; r.saved = n; }
        }
    }
    if (!left.empty()) {
        std::lock_guard<std::mutex> lk(g_rp_async_mu);
        // back in front of what was sealed meanwhile: a stream's records stay in seal order (the order the walk above relies on)
        g_rp_async_fly.insert(g_rp_async_fly.begin(), std::make_move_iterator(left.begin()), std::make_move_iterator(left.end()));
    }
    rp_async_release(done);
}

// the head-of-line diagnostic (bug-log 44): per backend with sealed records in flight, its oldest one: device, query hook present, the query's answer now,
// reaps it stayed through, records and reads behind it; plus the reaps that asked since start and the holds not sealed yet (all threads). One line, no wait.
GGML_FORK_API void ggml_rampool_async_head_fork(char * buf, size_t n) {
    if (!buf || n == 0) { return; }
    buf[0] = 0;
    std::lock_guard<std::mutex> lk(g_rp_async_mu);
    size_t o = (size_t) snprintf(buf, n, "%llu reaps asked, %llu holds not sealed;", (unsigned long long) g_rp_async_reap_calls.load(), (unsigned long long) g_rp_async_pend_n.load());
    std::vector<ggml_backend_t> seen;
    for (size_t i = 0; i < g_rp_async_fly.size() && o < n; ++i) {
        const rp_async_rec & r = g_rp_async_fly[i];
        if (std::find(seen.begin(), seen.end(), r.be) != seen.end()) { continue; }
        seen.push_back(r.be);
        size_t nrec = 0, nels = 0;
        for (size_t j = i; j < g_rp_async_fly.size(); ++j) { if (g_rp_async_fly[j].be == r.be) { nrec++; nels += g_rp_async_fly[j].els.size(); } }
        const char * q = !r.q ? "no query hook" : r.q(r.ev) ? "passed" : "not passed";
        o += (size_t) snprintf(buf + o, n - o, " %s %s (%p): oldest %s, through %u reaps, %zu records / %zu reads on it;", r.dev ? ggml_backend_dev_name(r.dev) : "?",
                               ggml_backend_name(r.be), (void *) r.be, q, r.reaps, nrec, nels);
    }
}

// out: [0] reads held, [1] reads the old rule would have let go under a DMA, [2] events recorded, [3] events reaped, [4] reads still held (sealed or not)
GGML_FORK_API void ggml_rampool_async_stats_fork(uint64_t * out5) {
    out5[0] = g_rp_async_n.load(); out5[1] = g_rp_async_saved.load(); out5[2] = g_rp_async_ev.load(); out5[3] = g_rp_async_reaped.load();
    std::lock_guard<std::mutex> lk(g_rp_async_mu);
    uint64_t live = g_rp_async_pend_n.load();
    for (const auto & r : g_rp_async_fly) { live += r.els.size(); }
    out5[4] = live;
}

// The pool's size follows the RAM the system leaves (llama-moecache-fork.cpp rp_resize, between requests; user 2026-11-02: grow while the floor holds, give back when pressure
// shows). A class's pressure: bytes it read from the file since the last resize per byte it holds.
static double rp_pressure(const rp_class & c) { return (double) c.cold / (double) std::max<uint64_t>(c.size, (uint64_t) c.n_slots * c.size); }

// repay: the bytes a prompt pass borrowed come back at decode start (ggml_rampool_repay_fork). The give's shrink zeroed every class's cold count and a grow adds one
// chunk per class, so the grow's own rule gave back nothing or one chunk; a repay takes as many chunks as the loan needs, to the classes it came from first
// (rp_class::lent: with several size classes the pressure alone could put it in a class that lent nothing, the lender's experts stayed out), then by pressure,
// from classes without file reads too (the most elements outside the pool first when no class read any). Its cold counts stay for the resize after the request.
// done_ext: the classes already grown, kept by the caller across steps (one chunk per class and grow either way); one: stop after the first chunk (a step:
// the caller's lock is held for one chunk's pin at a time, so a prompt pass's give waits at most that long)
static size_t rp_grow(size_t bytes, ggml_rampool_alloc_t alloc, bool repay, uint8_t * done_ext = nullptr, size_t n_done = 0, bool one = false) {
    rp_pool * p = g_rp;
    if (p == nullptr || alloc == nullptr) { return 0; }
    if (done_ext && n_done < p->cls.size()) { return 0; }
    size_t added = 0;
    std::vector<uint8_t> done_own(done_ext ? 0 : p->cls.size(), 0);   // one chunk per class and call: the next request shows where reads still go
    uint8_t * done = done_ext ? done_ext : done_own.data();
    for (;;) {
        int best = -1;
        {
            std::lock_guard<std::mutex> lk(p->mu);
            for (size_t i = 0; i < p->cls.size(); ++i) {
                const rp_class & c = p->cls[i];
                if (done[i] || (c.cold == 0 && !repay) || c.n_slots >= c.elems) { continue; }
                const rp_class & b = p->cls[best < 0 ? 0 : best];
                const bool lc = repay && c.lent >= c.size, lb = repay && b.lent >= b.size;
                if (best < 0 || lc > lb || (lc == lb && (rp_pressure(c) > rp_pressure(b) || (rp_pressure(c) == rp_pressure(b) && c.elems - c.n_slots > b.elems - b.n_slots)))) { best = (int) i; }
            }
        }
        if (best < 0) { break; }
        rp_class & c = p->cls[best];
        done[best] = !repay || (bytes - added) / c.size == 0;
        if (c.chunks.empty()) {   // the open gave it nothing: chunks of up to 1 GiB, as there (no block exists, no reader can look at the vector)
            c.per_chunk = (uint32_t) std::max<size_t>(1, (rp_chunk_bytes() - std::min(rp_chunk_bytes() - 1, (size_t) c.size)) / c.size);
            c.chunks.reserve((size_t) ((c.elems + c.per_chunk - 1) / c.per_chunk) + 2);
        }
        uint64_t k = std::min<uint64_t>({ (uint64_t) c.per_chunk, c.elems - c.n_slots, (uint64_t) ((bytes - added) / c.size),
                                          repay && c.lent >= c.size ? c.lent / c.size : UINT64_MAX });
        if (k == 0 || c.chunks.size() >= c.chunks.capacity()) { done[best] = 1; continue; }
        char * m = (char *) alloc((size_t) k * c.size + c.size, p->ud);   // one block more, as at open: what is read past the last block stays inside the range
        // bug-log 48: the ask is RAM room in bytes, the chunk is k blocks plus that pad block: an ask of exactly the room was refused by the allocator's
        // floor guard, and the refusal ended the whole repay (0.00 of 0.53 GiB asked). One block less is the chunk the room holds
        if (m == nullptr && k > 1) { k -= 1; m = (char *) alloc((size_t) k * c.size + c.size, p->ud); }
        if (m == nullptr) { done[best] = 1; continue; }   // this class's chunk does not fit: the other classes (smaller blocks) may
        memset(m + (size_t) k * c.size, 0, c.size);
        {
            std::lock_guard<std::mutex> lk(p->mu);
            const uint32_t base = (uint32_t) c.chunks.size() * c.per_chunk;
            c.chunks.push_back(m);
            c.chunk_n.push_back((uint32_t) k);
            c.owner.resize((size_t) base + k);
            c.left.resize((size_t) base + k, 0);
            for (uint32_t s = (uint32_t) k; s > 0; --s) { c.free.push_back(base + s - 1); }   // empty: the next misses of the class land here before anything is evicted
            c.n_slots += (uint32_t) k;
            p->pool_bytes += k * c.size;
            if (repay) { c.lent -= std::min<uint64_t>(c.lent, k * c.size); }
        }
        added += (size_t) k * c.size;
        if (one) { return added; }   // a step: the cold counts are reset by ggml_rampool_grow_end_fork once the grow ends
    }
    std::lock_guard<std::mutex> lk(p->mu);
    for (auto & c : p->cls) { c.cold = repay ? c.cold : 0; }
    return added;
}
GGML_API size_t ggml_rampool_grow_fork(size_t bytes, ggml_rampool_alloc_t alloc) { return rp_grow(bytes, alloc, false); }
// a grow in steps (llama-moecache-fork.cpp, the resize's thread): one chunk a call, done[] kept across the calls (at least the pool's class count, else 0)
GGML_API size_t ggml_rampool_grow_step_fork(size_t bytes, ggml_rampool_alloc_t alloc, uint8_t * done, size_t n_done) { return rp_grow(bytes, alloc, false, done, n_done, true); }
GGML_API void ggml_rampool_grow_end_fork(void) {   // a grow in steps ended: the classes' cold counts start again, as after one call
    rp_pool * p = g_rp;
    if (p == nullptr) { return; }
    std::lock_guard<std::mutex> lk(p->mu);
    for (auto & c : p->cls) { c.cold = 0; }
}   // declared where it is used (llama-moecache-fork.cpp), no header edit

// The loan of a prompt pass back before decode (llama-moecache-fork.cpp rp_repay): the chunks as rp_grow(repay), then their empty blocks queued as reads ahead of the
// elements expected back soonest (the heat, as the first fill picks them; none a card holds). Readers take them behind every demand, and a demand for one still
// queued moves it to the front (ggml_rampool_need_fork): decode never waits for the refill, its misses find the given-away experts in RAM again instead of on the
// SSD (W10 Inkling 12k with the loan kept: 27% of decode misses from the SSD). *queued: elements queued.
// queued == nullptr: the chunks come back empty, no refill: a prompt pass about to borrow again takes them at once (a queued read holds its block, RP_READING,
// so the borrow found nothing to give: W10 Qwen3.8 14k 2026-12-15, the repay at request start then 0.00 of 0.21 GiB given, the pass cut from 3776 to 32 tokens)
GGML_API size_t ggml_rampool_repay_fork(size_t bytes, ggml_rampool_alloc_t alloc, uint64_t * queued) {   // declared where it is used, no header edit
    if (queued) { *queued = 0; }
    const size_t added = rp_grow(bytes, alloc, true);
    rp_pool * p = g_rp;
    if (p == nullptr || added == 0 || !p->evict || queued == nullptr) { return added; }
    std::lock_guard<std::mutex> lk(p->mu);
    for (size_t ci = 0; ci < p->cls.size(); ++ci) {
        rp_class & c = p->cls[ci];
        if (c.free.empty()) { continue; }
        struct el { double h; rp_tensor * t; int64_t e; };
        std::vector<el> v;
        for (auto & tp : p->tensors) {
            if ((size_t) tp->cls != ci) { continue; }
            for (int64_t e = 0; e < tp->n; ++e) {
                if (tp->rec[e].state != RP_OUT) { continue; }
                const double h = p->heat(tp->key, e, p->ud);
                if (h != HUGE_VAL) { v.push_back({ h, tp.get(), e }); }
            }
        }
        const size_t n = std::min(v.size(), c.free.size());
        std::partial_sort(v.begin(), v.begin() + (ptrdiff_t) n, v.end(), [](const el & a, const el & b) { return a.h < b.h; });
        for (size_t i = 0; i < n; ++i) { *queued += rp_start(p, *v[i].t, v[i].e, false, false, true) ? 1 : 0; }
    }
    p->st_ahead += *queued;   // reads ahead: a demand that finds one counts it used
    if (*queued > 0) { p->work_cv.notify_all(); }
    return added;
}

// Decode start after a layer-major prompt (fork, 2026-12-03): decode's experts the cards do not hold (score below 0; HUGE_VAL: a card holds it) replace the pool's
// coldest evictable residents (rp_rehot_pairs), queued as reads ahead behind decode's own demands. *queued: reads queued.
GGML_API size_t ggml_rampool_rehot_fork(double (*score)(const void * key, int64_t e, void * ud), void * ud, uint64_t * queued) {   // declared where it is used, no header edit
    *queued = 0;
    rp_pool * p = g_rp;
    if (p == nullptr || !p->evict) { return 0; }
    std::lock_guard<std::mutex> lk(p->mu);
    size_t swaps = 0;
    for (size_t ci = 0; ci < p->cls.size(); ++ci) {
        rp_class & c = p->cls[ci];
        struct el { double h, heat; rp_tensor * t; int64_t e; };
        std::vector<el> out, in;
        for (auto & tp : p->tensors) {
            if ((size_t) tp->cls != ci) { continue; }
            for (int64_t e = 0; e < tp->n; ++e) {
                const rp_rec & r = tp->rec[e];
                const double h = score(tp->key, e, ud);   // the caller's order (decode counts), not the pool's heat: the prompt's recent experts look hot to it
                if (r.state == RP_OUT) { if (h < 0) { out.push_back({ h, 0, tp.get(), e }); } }   // decode experts only
                else if (rp_evictable(p, r, true)) { in.push_back({ h, h == HUGE_VAL ? 0 : p->heat(tp->key, e, p->ud), tp.get(), e }); }
            }
        }
        if (out.empty() || in.empty()) { continue; }
        std::sort(out.begin(), out.end(), [](const el & a, const el & b) { return a.h < b.h; });
        // equal decode rank (the prompt's experts: 0): the pool's coldest (expected back last) leaves first
        std::sort(in.begin(),  in.end(),  [](const el & a, const el & b) { return a.h != b.h ? a.h > b.h : a.heat > b.heat; });
        std::vector<double> oh(out.size()), ih(in.size());
        for (size_t i = 0; i < out.size(); ++i) { oh[i] = out[i].h; }
        for (size_t i = 0; i < in.size();  ++i) { ih[i] = in[i].h; }
        const size_t n = rp_rehot_pairs(oh.data(), oh.size(), ih.data(), ih.size());
        for (size_t i = 0; i < n; ++i) {
            const uint32_t s = (uint32_t) in[i].t->rec[in[i].e].slot;
            p->drop_why = RP_LEFT_REHOT;
            rp_drop_owner(p, c, s);
            p->drop_why = RP_LEFT_EVICTED;
            c.free.push_back(s);
            *queued += rp_start(p, *out[i].t, out[i].e, true, false, true) ? 1 : 0;   // force: the pool's heat gate would refuse what the decode order wants
        }
        swaps += n;
    }
    p->st_ahead += *queued;
    if (*queued > 0) { p->work_cv.notify_all(); }
    return swaps;
}

// The reads ahead still queued (no reader took them) are dropped, their blocks freed (user 2026-12-03: "stop lm read-ahead on decode start"): a layer-major walk
// queues the next layers' experts by the thousand, decode's demands then wait behind them and its hot experts lose their blocks to them. Returns the count.
GGML_API void ggml_rampool_dec_ahead_set_fork(bool on) { g_rp_dec_ahead.store(on); }   // declared where it is used, no header edit
GGML_API void ggml_rampool_phase_fork(bool decode) {   // declared where it is used, no header edit: the cache's step says which phase runs
    rp_pool * p = g_rp;
    if (p == nullptr || p->decode.load(std::memory_order_relaxed) == decode) { return; }
    p->decode.store(decode, std::memory_order_relaxed);
    if (!decode) { p->work_cv.notify_all(); }   // the readers held back by the cap may go
}

// The decode refill pass (user 2026-12-04: "decode needs refill pass"): the reads the re-hot queued run at the drive's rate with the decode cap lifted, and
// the caller waits for them before decode goes on; returns the reads still in flight at the timeout (0: all landed)
GGML_API size_t ggml_rampool_reads_wait_fork(int64_t timeout_us) {   // declared where it is used, no header edit
    rp_pool * p = g_rp;
    if (p == nullptr) { return 0; }
    const bool dec = p->decode.load(std::memory_order_relaxed);
    p->decode.store(false, std::memory_order_relaxed);
    p->work_cv.notify_all();
    const int64_t t0 = ggml_time_us();
    size_t n = 0;
    for (;;) {
        n = 0;
        {
            std::lock_guard<std::mutex> lk(p->mu);
            for (auto & tp : p->tensors) { for (int64_t e = 0; e < tp->n; ++e) { n += tp->rec[e].state == RP_READING ? 1 : 0; } }
        }
        if (n == 0 || ggml_time_us() - t0 > timeout_us) { break; }
        if (g_rp_wait_hook) { g_rp_wait_hook(); }   // a card's eviction into RAM (put_begin) stays RP_READING until the moecache drains it: the same wait as rp_need's (Ergo lm 12k stall 2026-12-05)
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    p->decode.store(dec, std::memory_order_relaxed);
    return n;
}

GGML_API size_t ggml_rampool_ahead_drop_fork(void) {   // declared where it is used, no header edit
    rp_pool * p = g_rp;
    if (p == nullptr) { return 0; }
    std::lock_guard<std::mutex> lk(p->mu);
    size_t n = 0;
    for (const rp_job & j : p->pf) {
        rp_rec & r = j.t->rec[j.e];
        if (r.state != RP_READING || r.claimed || !r.ahead || r.slot < 0) { continue; }
        rp_class & c = p->cls[j.t->cls];
        c.owner[r.slot] = rp_owner();
        c.free.push_back((uint32_t) r.slot);
        r.ahead = false; r.slot = -1; r.state = RP_OUT;
        n++;
    }
    p->pf.clear();
    return n;
}

// A chunk goes back whole: its experts first move into free blocks of their class below it (a RAM copy), so a shrink with free blocks drops nothing (one tier per
// expert, user 2026-12-04: "all must be swapped to ram", "otherwise they go from ssd next time"; rel_q4t Ergo: the guard and a resize dropped 2.8 GiB while the pool had
// 25.7 GiB free, the next request read them from the SSD). Pass 0 takes only chunks whose experts all find a free block below; pass 1 (still short) drops the rest of
// a chunk as before. shortcut: pass 1 drops the chunk's experts, not the class's coldest; upgrade: evict the coldest below (rp_take_block's sample) and move into them.
// idle: no graph ran yet and no reader holds a block (the trim after the fill): every block in RAM may move.
static size_t rp_shrink(size_t bytes, void (*free_chunk)(void * chunk, void * ud), bool lend, bool force = false, bool idle = false) {
    rp_pool * p = g_rp;
    if (p == nullptr || free_chunk == nullptr || bytes == 0) { return 0; }
    size_t freed = 0;
    std::vector<char *> gone;
    {
        std::lock_guard<std::mutex> lk(p->mu);
        for (int pass = 0; pass < 2 && freed < bytes; ++pass) {
          std::vector<uint8_t> skip(p->cls.size(), 0);
          while (freed < bytes) {
            std::vector<std::pair<size_t, double>> cand(p->cls.size(), { (size_t) 0, 0.0 });   // the smallest last chunk that covers the rest, else the lowest pressure
            for (size_t i = 0; i < p->cls.size(); ++i) {
                const rp_class & c = p->cls[i];
                if (skip[i] || c.chunks.empty()) { continue; }
                cand[i] = { (size_t) c.chunk_n.back() * c.size, rp_pressure(c) };
            }
            const int best = rp_pick_shrink(cand, bytes - freed);
            if (best < 0) { break; }
            rp_class & c = p->cls[best];
            const uint32_t base = (uint32_t) (c.chunks.size() - 1) * c.per_chunk, k = c.chunk_n.back();
            bool ok = true;
            uint32_t nres = 0;
            for (uint32_t s = base; s < base + k && ok; ++s) {   // the last chunk goes whole or not at all: no block of it read by this graph or the one before, held or being read
                const rp_owner o = c.owner[s];
                if (o.t == RP_HEAP) { ok = false; break; }   // the pool heap holds this block: the chunk stays
                if (o.t < 0) { continue; }
                const rp_rec & r = p->tensors[o.t]->rec[o.e];
                ok = idle ? r.state == RP_IN && r.holds == 0 : rp_evictable(p, r, force);
                nres++;
            }
            if (!ok) { skip[best] = 1; continue; }
            std::vector<uint32_t> below;
            for (const uint32_t f : c.free) { if (f < base) { below.push_back(f); } }
            if (pass == 0 && below.size() < nres) { skip[best] = 1; continue; }
            std::sort(below.begin(), below.end());   // the lowest first: the experts pack down, the next shrink finds its top chunk emptier
            std::vector<uint8_t> took(nres ? base : 0, 0);
            size_t bi = 0;
            // no free block left below: the coldest experts below give their blocks to hotter ones of the top chunk (user 2026-12-05: the fill puts the hottest
            // at the top, a shrink dropped them; "replacing coldest moes ... prior eating them")
            std::vector<std::pair<double, uint32_t>> cold;
            if (pass == 1 && below.size() < nres) {
                for (uint32_t s = 0; s < base; ++s) {
                    const rp_owner o = c.owner[s];
                    if (o.t < 0) { continue; }
                    rp_tensor & t = *p->tensors[o.t];
                    if (!rp_evictable(p, t.rec[o.e], force)) { continue; }
                    cold.push_back({ p->heat(t.key, o.e, p->ud), s });
                }
                std::sort(cold.begin(), cold.end(), [](const auto & x, const auto & y) { return x.first < y.first; });   // the coldest (largest) at the back
            }
            for (uint32_t s = base; s < base + k; ++s) {
                const rp_owner o = c.owner[s];
                if (o.t < 0) { continue; }
                rp_tensor & t = *p->tensors[o.t];
                rp_rec & r = t.rec[o.e];
                if (bi < below.size()) {
                    const uint32_t f = below[bi++];
                    took[f] = 1;
                    memcpy(c.at(f), c.at(s), c.size);
                    c.owner[f] = o;
                    if (f < c.left.size() && s < c.left.size()) { c.left[f] = c.left[s]; }
                    if (f < c.t_in.size() && s < c.t_in.size()) { c.t_in[f] = c.t_in[s]; }
                    if (r.prob) { for (auto & q : c.prob) { if (q == s) { q = f; } } }
                    r.slot = (int32_t) f;
                    t.ptr[o.e].store(c.at(f), std::memory_order_release);
                    p->st_shrink_moved++;
                    continue;
                }
                const double hr = cold.empty() ? 0 : p->heat(t.key, o.e, p->ud);
                if (!cold.empty() && cold.back().first > hr) {   // a colder expert below: it goes, this one takes its block
                    const uint32_t f = cold.back().second;
                    cold.pop_back();
                    const rp_owner v = c.owner[f];
                    rp_tensor & vt = *p->tensors[v.t];
                    rp_rec & vr = vt.rec[v.e];
                    vt.ptr[v.e].store(nullptr, std::memory_order_release);
                    vr.slot = -1; vr.state = RP_OUT; vr.prob = false;
                    for (auto & q : c.prob) { if (q == f) { q = s; } }   // shortcut: a probation entry of the dropped one now names a block the shrink frees; the queue skips stale ones
                    memcpy(c.at(f), c.at(s), c.size);
                    c.owner[f] = o;
                    if (f < c.left.size()) { c.left[f] = 1; }
                    if (f < c.t_in.size() && s < c.t_in.size()) { c.t_in[f] = c.t_in[s]; }
                    if (r.prob) { for (auto & q : c.prob) { if (q == s) { q = f; } } }
                    r.slot = (int32_t) f;
                    t.ptr[o.e].store(c.at(f), std::memory_order_release);
                    p->st_evicted++;
                    p->st_shrink_drop++;
                    p->st_shrink_moved++;
                    continue;
                }
                t.ptr[o.e].store(nullptr, std::memory_order_release);
                r.slot  = -1;
                r.state = RP_OUT;
                p->st_evicted++;
                p->st_shrink_drop++;
            }
            c.free.erase(std::remove_if(c.free.begin(), c.free.end(), [base, &took](uint32_t s) { return s >= base || (s < took.size() && took[s]); }), c.free.end());
            c.owner.resize(base);
            c.left.resize(base);
            if (c.t_in.size() > base) { c.t_in.resize(base); }
            c.n_slots -= k;
            p->pool_bytes -= (uint64_t) k * c.size;
            gone.push_back(c.chunks.back());
            c.chunks.pop_back();
            c.chunk_n.pop_back();
            freed += (size_t) k * c.size;
            if (lend) { c.lent += (uint64_t) k * c.size; }
          }
        }
        // a class's file reads are the resize's measure since the last resize (rp_pressure): only the resize ends that window (rp_grow, rp_resize_give), and the
        // prompt pass's loan (the repay counts what it lent instead). A door ask (the host pin hook: 30 MiB of driver mappings settled right before the resize),
        // the floor guard or the bells' room zeroed it too: the resize then saw no pressure and added 0 of 0.79 GiB, the pool stayed 1.9 GiB short and decode
        // read from the SSD (rel_ergo_t26 Qwen4 8 GB 12k: second request 57.7 o/s against 85.7, bug-log 46)
        if (lend) { for (auto & c : p->cls) { c.cold = 0; } }
    }
    for (char * m : gone) { free_chunk(m, p->ud); }   // outside the lock: an unpin syncs the driver
    return freed;
}
GGML_API size_t ggml_rampool_shrink_fork(size_t bytes, void (*free_chunk)(void * chunk, void * ud)) { return rp_shrink(bytes, free_chunk, false); }   // declared where used
// the resize's own give-back (RAM under the floor between requests): it ends the measuring window as a grow does
GGML_API size_t ggml_rampool_resize_give_fork(size_t bytes, void (*free_chunk)(void * chunk, void * ud)) {   // declared where used, no header edit
    const size_t freed = rp_shrink(bytes, free_chunk, false);
    if (rp_pool * p = g_rp) { std::lock_guard<std::mutex> lk(p->mu); for (auto & c : p->cls) { c.cold = 0; } }
    return freed;
}
// a shrink for a prompt pass's host buffer (llama-moecache-fork.cpp rp_give): each class keeps what it lent, the repay at decode start gives it back there
GGML_API size_t ggml_rampool_lend_fork(size_t bytes, void (*free_chunk)(void * chunk, void * ud)) { return rp_shrink(bytes, free_chunk, true); }
// between calls (no graph runs): the last two graphs' blocks may go too, only held ones stay (the RAM floor guard: a decode touches a block of every chunk)
GGML_API size_t ggml_rampool_shrink_now_fork(size_t bytes, void (*free_chunk)(void * chunk, void * ud)) { return rp_shrink(bytes, free_chunk, false, true); }
// after the fill, before any graph (llama-moecache-fork.cpp rp_setup): the reserve's trim, every block may move
GGML_API size_t ggml_rampool_trim_idle_fork(size_t bytes, void (*free_chunk)(void * chunk, void * ud)) { return rp_shrink(bytes, free_chunk, false, true, true); }
// what shrinks did to the experts in their chunks: moved down into free blocks, dropped (none while the class has free blocks below)
// the hook rp_need runs while it waits (llama-moecache-fork.cpp: evict_drain, the card -> RAM copies' put_end)
GGML_API void ggml_rampool_wait_hook_fork(void (*f)(void)) { g_rp_wait_hook = f; }
// The pool heap grows into the pool's lowest blocks (ggml-malloc-track-fork.cpp ph_grow; user 2026-12-05: "grow from mini heap ... by eating from pool
// start", the fill put the coldest there). Called under the heap's lock with a malloc in flight: only try_lock here (a thread that holds the pool's lock
// and allocates gets 0 and glibc serves it), and no allocation. Each block's expert moves into a free block above it, else it is dropped (the coldest).
// Returns the bytes given from `at` on (whole blocks, contiguous), 0 when `at` is not a block start or the first block is being read.
static size_t rp_heap_take(char * at, size_t want, int * why) {   // why: outside::why of a stop (ggml-outside-fork.h): 4 lock busy, 5 a block a graph reads, 6 the heap's already, 7 not a block start
    rp_pool * p = g_rp;
    if (p == nullptr) { return 0; }
    std::unique_lock<std::mutex> lk(p->mu, std::try_to_lock);
    if (!lk.owns_lock()) { if (why) { *why = 4; } return 0; }
    for (auto & c : p->cls) {
        for (size_t k = 0; k < c.chunks.size(); ++k) {
            char * b = c.chunks[k];
            const size_t n = (size_t) c.chunk_n[k] * c.size;
            if (at < b || at >= b + n) { continue; }
            if ((size_t) (at - b) % c.size) { if (why) { *why = 7; } return 0; }
            uint32_t s = (uint32_t) (k * c.per_chunk + (size_t) (at - b) / c.size);
            const uint32_t end = (uint32_t) (k * c.per_chunk + c.chunk_n[k]);
            size_t got = 0;
            for (; got < want && s < end; ++s, got += c.size) {
                const rp_owner o = c.owner[s];
                if (o.t == RP_HEAP) { if (why && got == 0) { *why = 6; } break; }
                if (o.t >= 0) {
                    rp_tensor & t = *p->tensors[o.t];
                    rp_rec & r = t.rec[o.e];
                    if (!rp_evictable(p, r, false)) { if (why && got == 0) { *why = 5; } break; }
                    size_t fi = SIZE_MAX;
                    for (size_t i = 0; i < c.free.size(); ++i) { if (c.free[i] > s && (fi == SIZE_MAX || c.free[i] < c.free[fi])) { fi = i; } }
                    if (fi != SIZE_MAX) {   // a free block above: the expert moves there
                        const uint32_t f = c.free[fi];
                        c.free[fi] = c.free.back(); c.free.pop_back();
                        memcpy(c.at(f), c.at(s), c.size);
                        c.owner[f] = o;
                        if (f < c.left.size() && s < c.left.size()) { c.left[f] = c.left[s]; }
                        if (f < c.t_in.size() && s < c.t_in.size()) { c.t_in[f] = c.t_in[s]; }
                        if (r.prob) { for (auto & q : c.prob) { if (q == s) { q = f; } } }
                        r.slot = (int32_t) f;
                        t.ptr[o.e].store(c.at(f), std::memory_order_release);
                        p->st_shrink_moved++;
                    } else {
                        t.ptr[o.e].store(nullptr, std::memory_order_release);
                        r.slot = -1; r.state = RP_OUT;
                        p->st_evicted++; p->st_shrink_drop++;
                    }
                } else {
                    for (size_t i = 0; i < c.free.size(); ++i) { if (c.free[i] == s) { c.free[i] = c.free.back(); c.free.pop_back(); break; } }
                }
                c.owner[s] = { RP_HEAP, RP_HEAP };
            }
            p->pool_bytes -= got;
            p->st_heap_b += got;
            return got;
        }
    }
    return 0;
}
GGML_API size_t ggml_rampool_block_max_fork(void) {   // the largest block of any class (an expert slice of this model), 0: no pool
    rp_pool * p = g_rp;
    if (p == nullptr) { return 0; }
    std::lock_guard<std::mutex> lk(p->mu);
    size_t m = 0;
    for (const auto & c : p->cls) { m = std::max(m, c.size); }
    return m;
}
GGML_API size_t ggml_rampool_block_of_fork(const void * chunk) {   // the block size of the class that owns this chunk, 0: none
    rp_pool * p = g_rp;
    if (p == nullptr) { return 0; }
    std::lock_guard<std::mutex> lk(p->mu);
    for (const auto & c : p->cls) { for (char * b : c.chunks) { if (b == chunk) { return c.size; } } }
    return 0;
}
static std::atomic<size_t> g_rp_block_min{0};   // ggml_rampool_block_min_fork
GGML_FORK_API void ggml_pheap_outside_on_fork(size_t min_bytes);   // ggml-malloc-track-fork.cpp: the ledger of memory outside the pool counts from here
GGML_API void ggml_rampool_heap_on_fork(void) {   // after the fill: the heap may take blocks; allocations of a block or more that it does not serve are kept outside
    ggml_pheap_take_fn_fork(rp_heap_take);
    size_t mn = 0;
    if (rp_pool * p = g_rp) { std::lock_guard<std::mutex> lk(p->mu); for (const auto & c : p->cls) { if (c.size && (mn == 0 || c.size < mn)) { mn = c.size; } } }
    g_rp_block_min.store(mn);
    ggml_pheap_outside_on_fork(mn);
}
// the pool's smallest block from its fill on (0 before): a host buffer of at least this asks the pool first (ggml_backend_buft_alloc_buffer). No lock: the
// caller may be the pool's own chunk allocation under its lock
GGML_API size_t ggml_rampool_block_min_fork(void) { return g_rp_block_min.load(std::memory_order_relaxed); }
GGML_API uint64_t ggml_rampool_heap_bytes_fork(void) { return g_rp ? g_rp->st_heap_b.load() : 0; }
GGML_API void ggml_rampool_shrink_stats_fork(uint64_t * moved, uint64_t * dropped, bool reset) {
    *moved = *dropped = 0;
    if (!g_rp) { return; }
    *moved   = reset ? g_rp->st_shrink_moved.exchange(0) : g_rp->st_shrink_moved.load();
    *dropped = reset ? g_rp->st_shrink_drop.exchange(0)  : g_rp->st_shrink_drop.load();
}

void ggml_rampool_epoch_fork(void) {
    if (rp_pool * p = g_rp) {
        uint32_t e = p->ep.fetch_add(1, std::memory_order_relaxed) + 1;
        if ((uint16_t) e == 0) { p->ep.fetch_add(1, std::memory_order_relaxed); }   // 0 marks a record never read
    }
}

uint64_t ggml_rampool_wait_us_fork(void) {
    return g_rp ? g_rp->wait_total_us.load(std::memory_order_relaxed) : 0;
}

// the live map (run.py): bytes of blocks holding the element that came in first and never left (the hot set the pool keeps), and of blocks on probation
GGML_FORK_API void ggml_rampool_map_fork(uint64_t * kept, uint64_t * prob) {
    *kept = *prob = 0;
    rp_pool * p = g_rp;
    if (p == nullptr) { return; }
    std::lock_guard<std::mutex> lk(p->mu);
    for (const auto & c : p->cls) {
        for (size_t s = 0; s < c.owner.size(); ++s) {
            const rp_owner o = c.owner[s];
            if (o.t < 0) { continue; }
            if (p->tensors[o.t]->rec[o.e].prob) { *prob += c.size; } else if (s < c.left.size() && !c.left[s]) { *kept += c.size; }
        }
    }
}

// the live map (GET /moe/stats, user 2026-11-11: "rampool how many are being swapped frequently and how many stick around longer"): the pool's blocks class by
// class as n cells, each the kind of most of its bytes: K kept (the element that came in first, never left), E there churn_us or longer, e newer (the churn),
// p probation, f free. parts: bytes of K E e p f and the pool; rd: bytes served since open by source (kept hits, all hits, file reads, prompt misses to the SSD path).
GGML_FORK_API void ggml_rampool_live_fork(char * cells, int n, uint64_t * parts, uint64_t * rd, int64_t churn_us) {
    for (int i = 0; i < 6; ++i) { parts[i] = 0; }
    for (int i = 0; i < 4; ++i) { rd[i] = 0; }
    for (int i = 0; i < n; ++i) { cells[i] = 'f'; }
    rp_pool * p = g_rp;
    if (p == nullptr || n <= 0) { return; }
    rd[0] = p->rd_kept_b; rd[1] = p->rd_hit_b; rd[2] = p->rd_cold_b; rd[3] = p->rd_ppmiss_b;
    static const char kind[5] = { 'K', 'E', 'e', 'p', 'f' };
    std::lock_guard<std::mutex> lk(p->mu);
    const int64_t now = rp_now_us();
    uint64_t total = 0;
    for (const auto & c : p->cls) { total += (uint64_t) c.n_slots * c.size; }
    if (total == 0) { return; }
    std::vector<double> cb((size_t) n * 5, 0.0);
    uint64_t at = 0;
    for (const auto & c : p->cls) {
        for (uint32_t s = 0; s < c.n_slots; ++s, at += c.size) {
            const rp_owner o = s < c.owner.size() ? c.owner[s] : rp_owner();
            int k = 4;
            if (o.t >= 0) {
                if (p->tensors[o.t]->rec[o.e].prob) { k = 3; }
                else if (s < c.left.size() && !c.left[s]) { k = 0; }
                else { k = s < c.t_in.size() && now - c.t_in[s] < churn_us ? 2 : 1; }
            }
            parts[k] += c.size;
            for (uint64_t lo = at, hi = at + c.size; lo < hi; ) {   // the block's bytes over the cells it covers
                const uint64_t ci = std::min<uint64_t>((uint64_t) n - 1, lo * (uint64_t) n / total), end = std::min<uint64_t>(hi, (ci + 1) * total / (uint64_t) n);
                cb[ci * 5 + k] += (double) (end > lo ? end - lo : hi - lo);
                lo = end > lo ? end : hi;
            }
        }
    }
    parts[5] = total;
    for (int i = 0; i < n; ++i) {
        int best = 4;
        for (int k = 0; k < 5; ++k) { if (cb[(size_t) i * 5 + k] > cb[(size_t) i * 5 + best]) { best = k; } }
        cells[i] = kind[best];
    }
}

void ggml_rampool_stats_fork(struct ggml_rampool_stats * s, bool reset) {
    memset(s, 0, sizeof(*s));
    rp_pool * p = g_rp;
    if (p == nullptr) { return; }
    s->asked = p->st_asked; s->hit = p->st_hit; s->cold = p->st_cold; s->refused = p->st_refused; s->evicted = p->st_evicted;
    s->churn_bytes = p->st_churn_b;
    for (int i = 0; i < 4; ++i) { s->rev_n[i] = p->st_rev_n[i + 1]; s->rev_bytes[i] = p->st_rev_b[i + 1]; }
    s->cold_bytes = p->st_cold_b; s->wait_us = p->st_wait_us; s->pp_hit = p->st_pp_hit; s->pp_miss = p->st_pp_miss;
    s->bytes = p->pool_bytes; s->classes = (int) p->cls.size();
    {
        std::lock_guard<std::mutex> lk(p->mu);
        for (const auto & c : p->cls) { s->used += (uint64_t) (c.n_slots - c.free.size()) * c.size; }
    }
    if (reset) {
        if (const std::string d = sr_drive_bytes(); !d.empty()) {   // after the fill, at each request's end and at exit: the split so far (--multissd)
            GGML_LOG_WARN("rampool: read by drive since the pool opened: %s\n", d.c_str());
        }
        for (int i = 0; i < RP_LEFT_N; ++i) { p->st_rev_n[i] = 0; p->st_rev_b[i] = 0; } p->st_asked = 0; p->st_hit = 0; p->st_cold = 0; p->st_refused = 0; p->st_evicted = 0; p->st_cold_b = 0; p->st_churn_b = 0; p->st_wait_us = 0; p->st_pp_hit = 0; p->st_pp_miss = 0;
    }
}

// bytes read from the file on demand for the tensor of this key (the per-layer SSD line of llama-moecache-fork.cpp); reset: start counting again
GGML_API uint64_t ggml_rampool_key_read_fork(const void * key, bool reset) {
    rp_pool * p = g_rp;
    if (p == nullptr) { return 0; }
    std::lock_guard<std::mutex> lk(p->mu);
    const auto it = p->by_key.find(key);
    if (it == p->by_key.end()) { return 0; }
    const uint64_t b = it->second->rd_b;
    if (reset) { it->second->rd_b = 0; }
    return b;
}

} // extern "C"

// ---- rows of lazy row tables (PLE, Engram) as pool entries (user 2026-11-14) ----
// A row is 90-144 bytes at a hashed place of a 27-103 GiB table, a 12k pass needs 90k-310k of them. Through the mapping each cost a 4 KiB page of page cache; read
// straight from the file at every pass they cost 0.3-1.5 s of seek reads before layer 0 (qni4 / DS). Here a row read once can stay: an entry per row with its three
// last-10 histories (ggml-hist-fork.h), kept for cold rows too, and a row-sized block for the ones in RAM. A free block takes anyone; else the newcomer must expect
// more reads per stay than the victim (of 64 sampled residents the one expected to serve fewest). The caller seek-reads the misses itself (one batch of async page
// reads) and hands them in (rows_put). Capacity: the ring length times the most rows one call recalled (a row recalled within about the last 10 calls can be in
// RAM), entries twice that (the cold rows' histories). The clock counts rows recalled, so a prompt pass and a decode step weigh by their rows.
namespace {
struct rp_row_ent {
    int32_t row  = -1;
    int32_t slot = -1;   // its block, -1: out
    hist10  h;
};
struct rp_rows {
    size_t rs = 0;                                  // row bytes
    std::unordered_map<int32_t, uint32_t> idx;      // row -> entry
    std::vector<rp_row_ent> ents;
    std::vector<uint32_t>   ent_free;
    std::vector<char *>     chunks;
    uint32_t per_chunk = 0, n_slots = 0;            // blocks per chunk, blocks that exist
    std::vector<int32_t>    slot_ent;               // block -> entry, -1: free
    std::vector<uint32_t>   slot_free;
    uint64_t cap_slots = 0, cap_ents = 0;
    uint32_t clock = 0, sample = 0, esample = 0;
    double   dec_adm = 0, dec_rows = 0;             // admissions and rows recalled, fading over the last ~capacity rows recalled (a 16-row decode step weighs 16 rows, not one call)
    uint64_t st_hit = 0, st_miss = 0, st_adm = 0, st_dec = 0, st_evict = 0, st_forget = 0;
    char * at(int32_t s) const { return chunks[(size_t) s / per_chunk] + (size_t) (s % per_chunk) * rs; }
    ~rp_rows() { for (char * c : chunks) { free(c); } }
};
std::mutex g_rows_mu;
std::unordered_map<const void *, std::unique_ptr<rp_rows>> g_rows;

rp_rows * rows_find(const void * key) {
    const auto it = g_rows.find(key);
    return it == g_rows.end() ? nullptr : it->second.get();
}

// rows recalled while a resident stays: the capacity over admissions per row recalled lately (none measured yet: one admission a row)
double rows_turnover(const rp_rows & t) { return (double) t.cap_slots / std::max(t.dec_rows > 0 ? t.dec_adm / t.dec_rows : 1.0, 1e-3); }

// a free block, a new chunk when the last one is full and the capacity allows; -1: none
// shortcut: chunks come from malloc beside the pinned pool and are counted only in the rows' line, not in rp_resize's floor; fold them into the floor when small-RAM rows show pressure
int32_t rows_slot(rp_rows & t) {
    if (!t.slot_free.empty()) { const uint32_t s = t.slot_free.back(); t.slot_free.pop_back(); return (int32_t) s; }
    if (t.n_slots >= t.cap_slots) { return -1; }
    if (t.n_slots % t.per_chunk == 0) {
        char * m = (char *) malloc((size_t) t.per_chunk * t.rs);
        if (m == nullptr) { return -1; }
        t.chunks.push_back(m);
    }
    t.slot_ent.push_back(-1);
    return (int32_t) t.n_slots++;
}

uint32_t rows_newest(const hist10 & h) { return h.n_recall ? h.recall[(h.h_recall + hist10::N - 1) % hist10::N] : 0; }

// the entry of row r, made when new; a full table forgets the cold entry recalled longest ago of 64 sampled ones. UINT32_MAX: none (r is served without a history)
uint32_t rows_ent(rp_rows & t, int32_t r) {
    const auto it = t.idx.find(r);
    if (it != t.idx.end()) { return it->second; }
    uint32_t e = UINT32_MAX;
    if (!t.ent_free.empty()) {
        e = t.ent_free.back();
        t.ent_free.pop_back();
    } else if (t.ents.size() < t.cap_ents) {
        e = (uint32_t) t.ents.size();
        t.ents.emplace_back();
    } else {
        const uint32_t n = (uint32_t) t.ents.size();
        uint32_t best = UINT32_MAX, age = 0;
        for (uint32_t i = 0, seen = 0; i < n && seen < 64; ++i) {
            const uint32_t q = (t.esample + i * 7919u) % n;
            const rp_row_ent & x = t.ents[q];
            if (x.slot >= 0 || x.row < 0) { continue; }
            seen++;
            const uint32_t a = t.clock - rows_newest(x.h);
            if (best == UINT32_MAX || a > age) { best = q; age = a; }
        }
        t.esample = (t.esample + 1) % n;
        if (best == UINT32_MAX) { return UINT32_MAX; }
        t.idx.erase(t.ents[best].row);
        t.st_forget++;
        e = best;
    }
    t.ents[e] = rp_row_ent();
    t.ents[e].row = r;
    t.idx[r] = e;
    return e;
}
}

extern "C" {

// a lazy row table of rs-byte rows (its tensor as the key)
GGML_API void ggml_rampool_rows_add_fork(const void * key, size_t rs) {
    std::lock_guard<std::mutex> lk(g_rows_mu);
    auto & t = g_rows[key];
    if (t) { return; }
    t = std::make_unique<rp_rows>();
    t->rs = rs;
    t->per_chunk = (uint32_t) std::max<size_t>(1, ((size_t) 64 << 20) / rs);   // 64 MiB chunks
}

// a call recalls rows (sorted, distinct): the ones in RAM are copied to dst + k*rs and hit[k] = 1; returns the hits. The capacity follows the call's size.
GGML_API size_t ggml_rampool_rows_get_fork(const void * key, const int32_t * rows, size_t n, uint8_t * dst, uint8_t * hit) {
    // the entry table's growth is asked of the pool's door before the table's lock (the ask shrinks the pool under its own lock), and this call's
    // allocations carry the mark (bug-log 63: a growth of 14.5 MiB lived outside the pool's account)
    size_t grow = 0;
    {
        std::lock_guard<std::mutex> lk(g_rows_mu);
        if (rp_rows * t = rows_find(key); t && t->ents.size() + n > t->ents.capacity()) { grow = std::max(2 * t->ents.capacity(), t->ents.size() + n); }
    }
    const bool asked = grow && ggml_backend_host_ask_fork(grow * sizeof(rp_row_ent));
    struct lent_end { bool on; ~lent_end() { if (on) { ggml_pheap_lent_fork(false); } } } lent_guard{asked};
    std::lock_guard<std::mutex> lk(g_rows_mu);
    rp_rows * t = rows_find(key);
    memset(hit, 0, n);
    if (t == nullptr) { return 0; }
    if (grow > t->ents.capacity()) { t->ents.reserve(grow); }
    t->cap_slots = std::max<uint64_t>(t->cap_slots, (uint64_t) hist10::N * n);
    t->cap_ents  = 2 * t->cap_slots;
    const uint32_t clock = t->clock;
    size_t nh = 0;
    for (size_t k = 0; k < n; ++k) {
        const uint32_t e = rows_ent(*t, rows[k]);
        if (e == UINT32_MAX) { continue; }
        rp_row_ent & x = t->ents[e];
        hist_recall(x.h, clock);
        if (x.slot >= 0) {
            memcpy(dst + k * t->rs, t->at(x.slot), t->rs);
            hit[k] = 1;
            nh++;
        }
    }
    t->clock += (uint32_t) n;
    const double d = std::exp(-(double) n / (double) std::max<uint64_t>(t->cap_slots, 1));
    t->dec_adm  = t->dec_adm * d;
    t->dec_rows = t->dec_rows * d + (double) n;
    t->st_hit += nh;
    t->st_miss += n - nh;
    return nh;
}

// rows the caller read from the file after a get (its misses): each is admitted by its history or only remembered
GGML_API void ggml_rampool_rows_put_fork(const void * key, const int32_t * rows, size_t n, const uint8_t * src) {
    std::lock_guard<std::mutex> lk(g_rows_mu);
    rp_rows * t = rows_find(key);
    if (t == nullptr) { return; }
    const double turnover = rows_turnover(*t);
    const uint32_t clock = t->clock;
    size_t adm = 0;
    for (size_t k = 0; k < n; ++k) {
        const auto it = t->idx.find(rows[k]);
        if (it == t->idx.end()) { continue; }   // forgotten: served by seek reads
        rp_row_ent & x = t->ents[it->second];
        if (x.slot >= 0) { continue; }
        int32_t s = rows_slot(*t);
        if (s < 0) {
            int32_t v = -1;
            double ev = 1e300;
            for (uint32_t i = 0, seen = 0; i < t->n_slots && seen < 64; ++i) {
                const uint32_t q = (t->sample + i * 7919u) % t->n_slots;
                const int32_t ve = t->slot_ent[q];
                if (ve < 0) { continue; }
                seen++;
                const double qe = hist_expect(t->ents[ve].h, clock, turnover);
                if (qe < ev) { ev = qe; v = (int32_t) q; }
            }
            t->sample = (t->sample + 1) % std::max<uint32_t>(t->n_slots, 1);
            if (v < 0 || !hist_admit_ok(x.h, clock, turnover, ev)) { t->st_dec++; continue; }
            rp_row_ent & y = t->ents[t->slot_ent[v]];
            hist_evict(y.h, clock);
            y.slot = -1;
            t->st_evict++;
            s = v;
        }
        x.slot = s;
        t->slot_ent[s] = (int32_t) it->second;
        hist_admit(x.h);
        memcpy(t->at(s), src + k * t->rs, t->rs);
        adm++;
        t->st_adm++;
    }
    t->dec_adm += (double) adm;
}

// which rows are in RAM now, nothing recorded (a read-ahead skips them)
GGML_API void ggml_rampool_rows_has_fork(const void * key, const int32_t * rows, size_t n, uint8_t * in) {
    std::lock_guard<std::mutex> lk(g_rows_mu);
    memset(in, 0, n);
    rp_rows * t = rows_find(key);
    if (t == nullptr) { return; }
    for (size_t k = 0; k < n; ++k) {
        const auto it = t->idx.find(rows[k]);
        in[k] = it != t->idx.end() && t->ents[it->second].slot >= 0;
    }
}

// v[0..9]: in RAM, entries, capacity (rows), hits, misses, admitted, declined, evicted, forgotten, bytes held; *turnover: rows recalled while a resident stays
GGML_API void ggml_rampool_rows_stats_fork(const void * key, uint64_t * v, double * turnover) {
    std::lock_guard<std::mutex> lk(g_rows_mu);
    memset(v, 0, 10 * sizeof(uint64_t));
    *turnover = 0.0;
    rp_rows * t = rows_find(key);
    if (t == nullptr) { return; }
    v[0] = t->n_slots - t->slot_free.size();
    v[1] = t->ents.size() - t->ent_free.size();
    v[2] = t->cap_slots;
    v[3] = t->st_hit; v[4] = t->st_miss; v[5] = t->st_adm; v[6] = t->st_dec; v[7] = t->st_evict; v[8] = t->st_forget;
    v[9] = (uint64_t) t->n_slots * t->rs + t->ents.capacity() * sizeof(rp_row_ent) + t->idx.size() * 48;   // blocks touched (a chunk's pages come on first write), 48: a map node, about
    *turnover = rows_turnover(*t);
}

} // extern "C"

void ggml_read_shape_set_fork(size_t blk, size_t gap, int qd, size_t hole) { g_sr_blk = blk; g_sr_gap = gap; g_sr_qd = qd; g_sr_hole = hole; }
void ggml_rampool_drive_gbs_fork(double gbs) { g_rp_drive_gbs.store(gbs, std::memory_order_relaxed); }

GGML_FORK_API void ggml_rampool_take_stats_fork(uint64_t * out8, bool reset) { rp_take_stats(out8, reset); }   // declared where it is used, no header edit (outside the anonymous namespace: dllexport)
GGML_FORK_API void ggml_rampool_ahead_wait_fork(bool on) { g_ahead_wait.store(on, std::memory_order_relaxed); }   // --moe rp-ahead-wait=0
GGML_FORK_API void ggml_rampool_ahead_nores_fork(bool on) { g_ahead_nores.store(on, std::memory_order_relaxed); }
// expert e of the tensor `key` is in RAM now (the overlap hot set's decode-start line, llama-moecache-fork.cpp)
GGML_FORK_API bool ggml_rampool_has_fork(const void * key, int64_t e) {
    rp_pool * p = g_rp;
    rp_tensor * t = p ? rp_find(key) : nullptr;
    if (t == nullptr || e < 0 || e >= t->n) { return false; }
    std::lock_guard<std::mutex> lk(p->mu);
    return t->rec[e].state == RP_IN;
}
GGML_FORK_API void ggml_rampool_ahead_qcap_fork(bool on) { g_ahead_qcap.store(on, std::memory_order_relaxed); }
