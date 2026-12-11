// How many cells a decode graph reads (src/llama-kvpad-fork.h). Standalone: clang++ -std=c++17 -O1 -I src tests/test-kvpad-fork.cpp -o tkp && ./tkp
#include "llama-kvpad-fork.h"

#include <cstdio>
#include <cstdlib>
#include <set>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static uint32_t pad256(uint32_t n) { return (n + 255) / 256 * 256; }

int main() {
    // the pad from what a rebuild costs against a token: rebuilds stay under half a percent of the decode time
    CHECK(llama_kv_decode_pad_fork(0.0, 12900.0) == 256);            // nothing measured yet: the old rule
    CHECK(llama_kv_decode_pad_fork(51000.0, 0.0) == 256);
    CHECK(llama_kv_decode_pad_fork(51000.0, 12900.0) == 1024);       // Qwen3.8 one card, 2026-11-19: 51 ms a rebuild, 12.9 ms a token: one per 791 tokens at most
    CHECK(llama_kv_decode_pad_fork(62000.0, 12900.0) == 1024);
    CHECK(llama_kv_decode_pad_fork(100000.0, 55000.0) == 512);       // a slow model: a rebuild is a small share already
    CHECK(llama_kv_decode_pad_fork(300000.0, 166000.0) == 512);
    CHECK(llama_kv_decode_pad_fork(15000.0, 3000.0) == 1024);
    CHECK(llama_kv_decode_pad_fork(900.0, 12900.0) == 256);          // a cheap rebuild: no wider
    CHECK(llama_kv_decode_pad_fork(5e6, 3000.0) == 2048);            // never past the cap

    // after a measurement: the start value stays unless rebuilds are cheap against a token
    CHECK(llama_kv_decode_pad_next_fork(1024, 62000.0, 11500.0) == 1024);    // would be 2048: not worth one more rebuild
    CHECK(llama_kv_decode_pad_next_fork(1024, 100000.0, 55000.0) == 1024);   // would be 512: the same
    CHECK(llama_kv_decode_pad_next_fork(1024, 8000.0, 120000.0) == 256);     // CPU decode: a rebuild is a fraction of a token
    CHECK(llama_kv_decode_pad_next_fork(1024, 0.0, 12900.0) == 256);
    CHECK(llama_kv_decode_pad_next_fork(256, 62000.0, 11500.0) == 256);      // switched off (LLAMA_KV_DECODE_PAD=0) stays off
    // the cost of a cell known (2026-12-10): OLMoE 4.3 ms a rebuild, 2.25 ms a token, 0.17 us a cell (16 layers x 0.0107): 256, not the 1024 kept above
    CHECK(llama_kv_decode_pad_next_fork(1024, 4300.0, 2250.0) == 1024);           // the old rule: kept
    CHECK(llama_kv_decode_pad_next_fork(1024, 4300.0, 2250.0, 0.17) == 256);      // the new rule: 16.8 us a token against ~70 at 1024
    CHECK(llama_kv_decode_pad_cost_fork(62000.0, 12900.0, 0.1) == 1024);          // a 62 ms rebuild, a cheap cell: the wide read
    CHECK(llama_kv_decode_pad_cost_fork(62000.0, 12900.0, 0.3) == 512);           // the same at 0.3 us a cell: 159 us a token against 176 at 1024
    CHECK(llama_kv_decode_pad_cost_fork(62000.0, 12900.0, 0.0) == llama_kv_decode_pad_fork(62000.0, 12900.0));   // no cell cost: the old rule

    const uint64_t all = (uint64_t) -1;
    // pad 256 (or nothing measured) is the old rule exactly
    for (uint32_t base = 256; base <= 8192; base += 256) {
        CHECK(llama_kv_n_kv_decode_fork(base, 65536, 256, all) == base);
        CHECK(llama_kv_n_kv_decode_fork(base, 65536, 0, all) == base);
    }
    // a walk of 6000 decode tokens from 12300 cells, every row backed: the graph's cells change once per pad, never below the cells in use, never past the cache
    for (uint32_t P : { 512u, 1024u, 2048u }) {
        std::set<uint32_t> seen;
        uint32_t prev = 0;
        for (uint32_t used = 12301; used <= 18300; ++used) {
            const uint32_t n = llama_kv_n_kv_decode_fork(pad256(used), 65536, P, all);
            CHECK(n >= used && n >= pad256(used) && n % 256 == 0 && n < used + P + 256);
            CHECK(n >= prev);   // it only grows as cells are added
            prev = n;
            seen.insert(n);
            // the mask: from a multiple of 256 at or before the token's cell, the same for every token of a window, P cells wide
            const uint32_t first = used - 1, k0 = llama_kv_decode_k0_fork(first / 256 * 256, n, P);
            CHECK(k0 % 256 == 0 && k0 <= first && n - k0 == P);
        }
        CHECK(seen.size() <= 6000 / P + 2);
    }
    // only rows the zone backs: the horizon stops the wide count, the old rule is the floor (the zone grows before the pass, as before)
    CHECK(llama_kv_n_kv_decode_fork(12544, 65536, 1024, 13000) == 12800);   // 13312 wanted, 13000 rows backed: whole pads of 256 below it
    CHECK(llama_kv_n_kv_decode_fork(12544, 65536, 1024, 12544) == 12544);
    CHECK(llama_kv_n_kv_decode_fork(12544, 65536, 1024, 12000) == 12544);   // fewer rows backed than the old rule reads: the old rule, the zone code grows it
    CHECK(llama_kv_n_kv_decode_fork(12544, 13000, 1024, all) == 13000);     // the cache's size is the last limit
    CHECK(llama_kv_n_kv_decode_fork(4096, 4096, 2048, all) == 4096);
    // the mask of a horizon-bound or short count still starts at or before the token's cell
    CHECK(llama_kv_decode_k0_fork(12288, 12800, 1024) == 11776);
    CHECK(llama_kv_decode_k0_fork(0, 256, 1024) == 0);
    CHECK(llama_kv_decode_k0_fork(768, 1024, 1024) == 0);
    CHECK(llama_kv_decode_k0_fork(12288, 12544, 256) == 12288);             // pad 256: the old start
    CHECK(llama_kv_decode_k0_fork(12032, 13312, 1024) == 12032);            // a tie moved the first cell back: never past it
    // a relative bias in the scores: the mask starts at k0 only when the attention kernel adds the bias itself (the folded per-head mask would lose it)
    CHECK(llama_kq_mask_trim_ok_fork(false, false));    // Qwen, GLM, DeepSeek: as before
    CHECK(llama_kq_mask_trim_ok_fork(false, true));
    CHECK(!llama_kq_mask_trim_ok_fork(true, false));    // Inkling 2, the fork's folded mask: the whole mask
    CHECK(llama_kq_mask_trim_ok_fork(true, true));      // Inkling 2 with --moe ink-fa-bias=1: the kernel reads table and distances for every key
    {   // a sliding-window ring sized on its own (768 rows laid out) inside a zone whose growing part backs 4096 cells (2026-12-04): its one-token graph read
        // 1024 rows with the zone's backed count (256 rows of the next region as K/V); with its own laid rows as the cap it reads no row past them
        const uint32_t ring_base = 768, ring_size = 16896;
        CHECK(llama_kv_n_kv_decode_fork(ring_base, ring_size, 1024, 4096) == 1024);   // the old cap: past the ring's 768 rows
        CHECK(llama_kv_n_kv_decode_fork(ring_base, ring_size, 1024, 768) == 768);     // the ring's own laid rows: none past them
        CHECK(llama_kv_n_kv_decode_fork(ring_base, ring_size, 1024, 768) <= 768);
    }
    {   // the cells a block of queries reads: every cell one of its queries can see is inside, the ends are on the 256 stride and inside the graph's cells
        int n = 0;
        for (int64_t h : {0, 1, 255, 256, 3000, 12000}) {
            for (int64_t n_tok : {300, 1000, 4000}) {
                for (int64_t n_swa : {0, 64, 1024}) {
                    for (int older = 0; older < 2; ++older) {
                        const int64_t n_kv = (h + n_tok + 255) / 256 * 256;
                        for (int64_t nt : {64, 128}) {
                            for (int64_t t0 = 0; t0 < n_tok; t0 += nt) {
                                const int64_t nb = std::min<int64_t>(nt, n_tok - t0);
                                int64_t c0 = -1, c1 = -1;
                                llama_kv_block_cells_fork(h, t0, nb, n_kv, n_swa, older != 0, 256, c0, c1);
                                CHECK(c0 >= 0 && c0 < c1 && c1 <= n_kv && c0 % 256 == 0 && (c1 % 256 == 0 || c1 == n_kv));
                                // the first and last cell any query of the block sees: cells before h are older positions (older) or unknown ones (all visible)
                                const int64_t q_first = t0, q_last = t0 + nb - 1;
                                int64_t lo = h + std::max<int64_t>(0, n_swa > 0 ? q_first - n_swa + 1 : 0);
                                if (h > 0 && (n_swa == 0 || !older || q_first - n_swa + 1 <= 0)) { lo = 0; }
                                const int64_t hi = h + q_last;
                                CHECK(c0 <= lo && hi < c1);
                                n++;
                            }
                        }
                    }
                }
            }
        }
        CHECK(n > 1000);
        int64_t c0, c1;
        llama_kv_block_cells_fork(12000, 4096, 128, 24064, 1024, true, 256, c0, c1);   // Inkling 2 Mini, second pass of 12000, a window layer: 1536 of 24064 cells
        CHECK(c0 == 14848 && c1 == 16384);
        llama_kv_block_cells_fork(12000, 4096, 128, 24064, 0, true, 256, c0, c1);      // a full layer: up to the block's end
        CHECK(c0 == 0 && c1 == 16384);
        llama_kv_block_cells_fork(12000, 4096, 128, 24064, 1024, false, 256, c0, c1);  // cells before the pass may hold any position: from cell 0
        CHECK(c0 == 0 && c1 == 16384);
    }
    printf("ok: decode pad, cells of a decode graph, mask start, mask start under a relative bias\n");
    return 0;
}
