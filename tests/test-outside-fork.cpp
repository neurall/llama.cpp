// the ledger of memory outside the RAM pool (ggml/src/ggml-outside-fork.h, bug-log 30): sites by call stack, live and peak bytes, lent allocations kept
// apart, frees found, stale entries replaced, full tables counted. The bug-30 case: 8 carried-row resizes of 873 MiB by one caller, glibc-served.
#include "../ggml/src/ggml-outside-fork.h"

#include <cstdio>
#include <random>
#include <unordered_map>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

static outside::ledger L;   // large: static storage, as in the hooks

int main() {
    void * carry[3] = { (void *) 0x1000, (void *) 0x2000, (void *) 0x3000 };   // one call stack
    void * other[3] = { (void *) 0x1000, (void *) 0x2000, (void *) 0x4000 };
    const size_t MiB = (size_t) 1 << 20, row = 873 * MiB;
    bool fresh = false;
    // the 8 carried rows (K3.1 32k): one site, named once
    int named = 0;
    for (int k = 0; k < 8; ++k) {
        const int s = outside::add(L, (void *) (uintptr_t) (0x7f0000000000ull + (uint64_t) k * row), row, carry, 3, outside::W_LOCK, false, &fresh);
        CHECK(s == 0);
        named += fresh;
    }
    CHECK(named == 1);
    CHECK(L.n_sites == 1 && L.live_n == 8 && L.live_b == 8 * row && outside::outside_live(L) == 8 * row);
    CHECK(L.sites[0].by_why[outside::W_LOCK] == 8);
    // a lent allocation (the pool gave its bytes first) is live but inside the account
    void * lp = (void *) 0x7e0000000000ull;
    CHECK(outside::add(L, lp, 100 * MiB, other, 3, outside::W_ROOM, true, &fresh) == 1 && fresh);
    CHECK(L.live_b == 8 * row + 100 * MiB && outside::outside_live(L) == 8 * row);
    CHECK(outside::top_site(L) == 0);   // the carried rows: the most outside the account
    // frees: found, the live bytes go, the peak stays
    size_t n = 0;
    CHECK(outside::del(L, (void *) (uintptr_t) 0x7f0000000000ull, &n) && n == row);
    CHECK(!outside::del(L, (void *) 0x12345, &n));   // not one of them
    CHECK(L.live_n == 8 && L.sites[0].live_n == 7 && L.sites[0].peak_b == 8 * row);
    CHECK(outside::del(L, lp, &n) && n == 100 * MiB && L.lent_live_b == 0 && L.sites[1].lent_live_b == 0);
    // a request's peak starts at what is live
    outside::new_request(L);
    CHECK(L.req_peak_b == 7 * row && L.sites[0].req_peak_b == 7 * row);
    // a stale pointer (its free not seen) added again: replaced, not counted twice
    void * p1 = (void *) (uintptr_t) (0x7f0000000000ull + row);
    CHECK(outside::add(L, p1, row, carry, 3, outside::W_LOCK, false, &fresh) == 0 && !fresh);
    CHECK(L.live_n == 7 && L.sites[0].live_b == 7 * row);
    // random churn against a reference map: live bytes always equal
    std::mt19937_64 rng(3);
    std::unordered_map<uintptr_t, size_t> ref;
    for (int k = 1; k < 8; ++k) { ref[0x7f0000000000ull + (uint64_t) k * row] = row; }
    std::vector<uintptr_t> keys;
    for (int it = 0; it < 200000; ++it) {
        if (ref.size() < 3000 && (ref.empty() || rng() % 2)) {
            const uintptr_t p = 0x100000000ull + (rng() % 50000) * 4096;
            const size_t sz = (size_t) (rng() % 64 + 1) * MiB;
            void * st[2] = { (void *) (uintptr_t) (rng() % 40 + 1), nullptr };
            outside::add(L, (void *) p, sz, st, 1, outside::W_INUSE, false, nullptr);
            ref[p] = sz;
        } else {
            auto it2 = ref.begin(); std::advance(it2, (long) (rng() % ref.size()));
            size_t got = 0;
            if (!outside::del(L, (void *) it2->first, &got) || got != it2->second) { CHECK(false); break; }
            ref.erase(it2);
        }
        if (it % 9973 == 0) {
            size_t t = 0; for (auto & kv : ref) { t += kv.second; }
            CHECK(L.live_b == t && L.live_n == ref.size());
            size_t ts = 0; for (int i = 0; i < L.n_sites; ++i) { ts += L.sites[i].live_b; }
            CHECK(ts == t);
        }
    }
    // full pointer table: counted, never a crash
    static outside::ledger F;
    void * st1[1] = { (void *) 1 };
    for (size_t k = 0; k < outside::NPTR + 10; ++k) { outside::add(F, (void *) (uintptr_t) (0x10000 + k * 16), 1, st1, 1, outside::W_LOCK, false, nullptr); }
    CHECK(F.live_n == outside::NPTR && F.lost_n == 10);
    // mappings unmapped in parts (ggml-cuda's registered host buffer: a range rounded up by 1 GiB, its head and tail cut off, huge pages mapped over a piece
    // of it, then the rest unmapped): the bytes still mapped, always; the record goes with its last byte; a range unmapped twice stops at zero
    {
        static outside::ledger M;
        void * st[1] = { (void *) 7 };
        const uintptr_t raw = 0x7a0000000000ull, G = (uintptr_t) 1 << 30, sz = 3 * G + 12345;
        outside::add(M, (void *) raw, sz + G, st, 1, outside::W_MMAP, false, nullptr);
        CHECK(M.live_b == sz + G && M.live_n == 1);
        const uintptr_t ptr = raw + 777 * 4096;                                         // the aligned start
        CHECK(outside::unmap(M, (void *) raw, ptr - raw) == ptr - raw);                 // the head
        CHECK(outside::unmap(M, (void *) (ptr + sz), raw + sz + G - (ptr + sz)) == raw + sz + G - (ptr + sz));   // the tail
        CHECK(M.live_b == sz && M.live_n == 1 && M.sites[0].live_b == sz);
        void * st2[1] = { (void *) 8 };
        CHECK(outside::unmap(M, (void *) (ptr + G), 2 * 1048576) == 2 * 1048576);      // MAP_FIXED over a piece: the old record loses it ...
        outside::add(M, (void *) (ptr + G), 2 * 1048576, st2, 1, outside::W_MMAP, false, nullptr);   // ... the new mapping is its own
        CHECK(M.live_b == sz && M.live_n == 2);
        CHECK(outside::unmap(M, (void *) ptr, sz) == sz);                               // the whole range: both go
        CHECK(M.live_b == 0 && M.live_n == 0 && M.sites[0].live_b == 0 && M.sites[0].live_n == 0 && M.sites[1].live_n == 0);
        // a hole in the middle, then the two ends; a range unmapped twice takes nothing more
        outside::add(M, (void *) raw, 10 * 4096, st, 1, outside::W_MMAP, true, nullptr);
        CHECK(M.lent_live_b == 10 * 4096 && outside::outside_live(M) == 0);
        CHECK(outside::unmap(M, (void *) (raw + 4 * 4096), 2 * 4096) == 2 * 4096 && M.live_b == 8 * 4096 && M.lent_live_b == 8 * 4096);
        CHECK(outside::unmap(M, (void *) raw, 4 * 4096) == 4 * 4096 && M.live_n == 1);
        CHECK(outside::unmap(M, (void *) (raw + 6 * 4096), 4 * 4096) == 4 * 4096 && M.live_n == 0 && M.live_b == 0 && M.lent_live_b == 0);
        CHECK(outside::unmap(M, (void *) raw, 10 * 4096) == 0);
        // a malloc'd record goes by its pointer (free), not by a range of someone else's munmap beside it
        outside::add(M, (void *) (raw + 100 * 4096), 4096, st, 1, outside::W_LOCK, false, nullptr);
        CHECK(outside::unmap(M, (void *) (raw + 101 * 4096), 4096) == 0 && M.live_n == 1);
        CHECK(outside::del(M, (void *) (raw + 100 * 4096)) && M.live_n == 0 && M.live_b == 0);
    }
    // bug-log 40 (t25 Qwen4 8 GB): at a request's end the GPU driver's own memory is settled (inside the account), every other site stays outside
    {
        static outside::ledger R;
        void * drv[2] = { (void *) 0xd1, (void *) 0xd2 }, * ours[2] = { (void *) 0xa1, (void *) 0xa2 };
        const int sd = outside::add(R, (void *) 0x10000000, 8 * MiB, drv, 2, outside::W_INUSE, false, nullptr);
        outside::add(R, (void *) 0x20000000, 7 * MiB, drv, 2, outside::W_INUSE, false, nullptr);
        const int so = outside::add(R, (void *) 0x30000000, 3750 * MiB, ours, 2, outside::W_INUSE, false, nullptr);   // bug 41's output_reserve: one of ours
        CHECK(outside::settle(R, sd) == 15 * MiB && outside::outside_live(R) == 3750 * MiB && R.sites[sd].lent_live_b == 15 * MiB);
        CHECK(outside::settle(R, sd) == 0);   // settled once
        CHECK(outside::settle(R, -1) == 0 && outside::settle(R, 99) == 0);
        CHECK(outside::del(R, (void *) 0x10000000) && R.lent_live_b == 7 * MiB && outside::outside_live(R) == 3750 * MiB);
        CHECK(R.sites[so].lent_live_b == 0);
        // bug-log 40, t30: an allocation the pool heap refused only because its lock was busy is settled at the request's end; one refused for any other
        // reason stays outside, even from the same caller (a site holds allocations of mixed reasons)
        {
            static outside::ledger B;
            void * st2[2] = { (void *) 0xb1, (void *) 0xb2 };
            const int sb = outside::add(B, (void *) 0x40000000, 4 * MiB, st2, 2, outside::W_LOCK, false, nullptr);
            outside::add(B, (void *) 0x50000000, 2 * MiB, st2, 2, outside::W_ROOM, false, nullptr);
            outside::add(B, (void *) 0x60000000, 1 * MiB, st2, 2, 99, false, nullptr);   // an unknown reason
            outside::add(B, (void *) 0x70000000, 8 * MiB, st2, 2, outside::W_LOCK, true, nullptr);   // lent already: not counted twice
            CHECK(outside::settle_why(B, outside::W_LOCK) == 4 * MiB);
            CHECK(outside::outside_live(B) == 3 * MiB && B.sites[sb].lent_live_b == 12 * MiB);
            CHECK(outside::settle_why(B, outside::W_LOCK) == 0);   // settled once
            CHECK(outside::del(B, (void *) 0x40000000) && outside::outside_live(B) == 3 * MiB && B.lent_live_b == 8 * MiB);
            outside::add(B, (void *) 0x40000000, 4 * MiB, st2, 2, outside::W_ROOM, false, nullptr);   // the same address again, refused for room: outside
            CHECK(outside::settle_why(B, outside::W_LOCK) == 0 && outside::outside_live(B) == 7 * MiB);
        }
        // which sites are the driver's: every frame in a vendor runtime library, none a pinned allocation (that is our request, it asks the pool itself)
        const char * lm[3] = { "libcuda.so.1", "libcuda.so.1", "libcublasLt.so.13" }, * sm[3] = { nullptr, "cuLibraryLoadData", nullptr };
        CHECK(outside::driver_site(lm, sm, 3));
        const char * lp[2] = { "libcuda.so.1", "libcuda.so.1" }, * sp[2] = { nullptr, "cuMemHostAlloc" };
        CHECK(!outside::driver_site(lp, sp, 2));                       // pinned memory: not settled
        const char * lo[3] = { "libcuda.so.1", "libggml-cuda.so", "libllama.so.1" }, * so3[3] = { nullptr, nullptr, nullptr };
        CHECK(outside::driver_site(lo, so3, 3));                       // the driver's own memory while serving our call (a kernel module loaded lazily)
        const char * lq[3] = { "libggml-base.so.1", "libcuda.so.1", "libllama.so.1" };
        CHECK(!outside::driver_site(lq, so3, 3));                      // our allocation (first frame ours): stays outside, fails the check
        const char * lr[3] = { "libcuda.so.1", "libcuda.so.1", "libggml-cuda.so" }, * sr[3] = { nullptr, "cuMemHostAlloc", "ggml_cuda_x" };
        CHECK(!outside::driver_site(lr, sr, 3));                       // the driver's mapping inside our pinned allocation: ours
        const char * ls[4] = { "libcuda.so.1", "libcuda.so.1", "libcuda.so.1", "libggml-cuda.so" }, * ss[4] = { nullptr, "cuMemHostAlloc", "cuMemcpyHtoDAsync_v2", "ggml_cuda_up" };
        CHECK(outside::driver_site(ls, ss, 4));                        // the driver's staging for a pageable copy (entry: a copy), a pin name inside it
        // a deep stack whose first 10 frames are the driver's: kept from its last frame before ours (t26: 14 mappings named only libcuda)
        bool v[20] = {}; for (int f = 0; f < 13; ++f) { v[f] = true; }
        CHECK(outside::keep_from(v, 20, outside::D) == 12);
        bool w[20] = {}; w[0] = w[1] = true;
        CHECK(outside::keep_from(w, 20, outside::D) == 0);          // ours within the first D: as captured
        bool x[12]; for (bool & b2 : x) { b2 = true; }
        CHECK(outside::keep_from(x, 12, outside::D) == 0);          // all the driver's: as captured
        const char * lu[2] = { "libcuda.so.1", nullptr }, * su[2] = { nullptr, nullptr };
        CHECK(!outside::driver_site(lu, su, 2));                       // an unknown frame: not the driver's
        CHECK(!outside::driver_site(lu, su, 0));
    }
    if (g_fail == 0) { printf("test-outside-fork: all passed\n"); }
    return g_fail == 0 ? 0 : 1;
}
