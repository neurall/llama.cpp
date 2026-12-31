// How many cells a decode graph reads (src/llama-kvpad-fork.h). Standalone: clang++ -std=c++17 -O1 -I src tests/test-kvpad-fork.cpp -o tkp && ./tkp
#include "../src/llama-kvpad-fork.h"
#include "../src/llama-kvzone-fork.h"
#include "../src/llama-kv-cells.h"
#include "../src/llama-touch-fork.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static uint32_t pad256(uint32_t n) { return (n + 255) / 256 * 256; }

int main() {
    // the pad from what a rebuild costs against a token: rebuilds stay under half a percent of the decode time
    CHECK(llama_kv_decode_pad_fork(0.0, 12900.0) == 256);            // nothing measured yet: the old rule
    CHECK(llama_kv_decode_pad_fork(51000.0, 0.0) == 256);
    CHECK(llama_kv_decode_pad_fork(51000.0, 12900.0) == 1024);       // Qwen3.8 one card: 51 ms a rebuild, 12.9 ms a token: one per 791 tokens at most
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
    // the cost of a cell known: OLMoE 4.3 ms a rebuild, 2.25 ms a token, 0.17 us a cell (16 layers x 0.0107): 256, not the 1024 kept above
    CHECK(llama_kv_decode_pad_next_fork(1024, 4300.0, 2250.0) == 1024);           // the old rule: kept
    CHECK(llama_kv_decode_pad_next_fork(1024, 4300.0, 2250.0, 0.17) == 256);      // the new rule: 16.8 us a token against ~70 at 1024
    CHECK(llama_kv_decode_pad_cost_fork(62000.0, 12900.0, 0.1) == 1024);          // a 62 ms rebuild, a cheap cell: the wide read
    CHECK(llama_kv_decode_pad_cost_fork(62000.0, 12900.0, 0.3) == 512);           // the same at 0.3 us a cell: 159 us a token against 176 at 1024
    CHECK(llama_kv_decode_pad_cost_fork(62000.0, 12900.0, 0.0) == llama_kv_decode_pad_fork(62000.0, 12900.0));   // no cell cost: the old rule
    // unknown and zero are different inputs. GLM 5.3 Flash: 226.1 ms a rebuild, 282.32 ms a token, no probe on its MLA layout
    CHECK(llama_kv_decode_pad_cost_fork(226100.0, 282320.0, 0.0) == 256);                // unknown: the rebuild share alone, 0.88 ms a token for rebuilds
    CHECK(llama_kv_decode_pad_cost_fork(226100.0, 282320.0, 0.0, true) == 2048);         // known to cost nothing: the fewest rebuilds
    CHECK(llama_kv_decode_pad_next_fork(1024, 226100.0, 282320.0, 0.0) == 256);          // the bug: 1024 given up for the costliest size
    CHECK(llama_kv_decode_pad_next_fork(1024, 226100.0, 282320.0, 0.0, true) == 1024);   // the start value stays
    CHECK(llama_kv_decode_pad_cost_fork(226100.0, 282320.0, 0.1, true) == 2048);         // measured: 2048 below 0.216 us a cell, 1024 below 0.86, 512 below 3.45
    CHECK(llama_kv_decode_pad_cost_fork(226100.0, 282320.0, 0.5, true) == 1024);
    CHECK(llama_kv_decode_pad_cost_fork(226100.0, 282320.0, 2.0, true) == 512);
    CHECK(llama_kv_decode_pad_cost_fork(226100.0, 282320.0, 4.0, true) == 256);
    CHECK(llama_kv_decode_pad_next_fork(1024, 226100.0, 282320.0, 2.0, true) == 1024);   // 512 is not a quarter of 1024: kept
    CHECK(llama_kv_decode_pad_next_fork(1024, 185100.0, 326690.0, 0.5, true) == 1024);   // ERNIE 5.5: 185.1 ms a rebuild, 326.69 ms a token
    CHECK(llama_kv_decode_pad_next_fork(1024, 185100.0, 326690.0, 0.0) == 256);          // and its old pick
    // a known positive cost picks the same with and without the flag (DeepSeek V4 Flash's probe: (98 - 45) us / 6144 cells = 0.0086 us a cell for one layer)
    for (double reb : { 4300.0, 62000.0, 226100.0 }) {
        for (double tok : { 2250.0, 12900.0, 282320.0 }) {
            for (double cell : { 0.0086, 0.17, 0.3, 0.37, 1.0, 5.0 }) {
                CHECK(llama_kv_decode_pad_cost_fork(reb, tok, cell, true) == llama_kv_decode_pad_cost_fork(reb, tok, cell));
                CHECK(llama_kv_decode_pad_next_fork(1024, reb, tok, cell, true) == llama_kv_decode_pad_next_fork(1024, reb, tok, cell));
            }
        }
    }
    CHECK(llama_kv_decode_pad_cost_fork(0.0, 282320.0, 0.0, true) == 256);               // no rebuild measured: nothing to weigh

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
    CHECK(llama_kv_n_kv_decode_fork(12544, 65536, 1024, 13000) == 12544);   // 13312 wanted, 13000 rows backed: the whole pad or none of it
    CHECK(llama_kv_n_kv_decode_fork(12544, 65536, 1024, 13000, false, false) == 12800);   // earlier: as far as the zone happened to reach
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
    // decode-sized calls: one token and a draft window's verify call; a prompt pass is not
    CHECK(llama_kv_decode_sized_fork(1) && llama_kv_decode_sized_fork(2) && llama_kv_decode_sized_fork(9) && llama_kv_decode_sized_fork(32));
    CHECK(!llama_kv_decode_sized_fork(0) && !llama_kv_decode_sized_fork(33) && !llama_kv_decode_sized_fork(512));
    // a walk of verify calls (a window of 2 to 9 tokens, some of its cells given back when the draft's tokens are refused) over 6000 cells, every row backed:
    // the graph's cells and its mask start change together and once per pad, whatever side of a step a call's first cell lies on. `sized`: the rule under
    // test; false = the rule earlier (a call of several tokens reads the cells in use rounded up to 256, its mask starts at its first cell's step)
    const auto walk = [&](uint32_t P, bool sized) {
        std::set<std::pair<uint32_t, uint32_t>> seen;
        uint32_t used = 12301, rnd = 12345;
        const auto next = [&rnd] { rnd = rnd * 1664525u + 1013904223u; return rnd >> 16; };
        while (used <= 18300) {
            const uint32_t T = 2 + next() % 8, first = used, after = used + T;
            const bool dec = sized && llama_kv_decode_sized_fork(T);
            const uint32_t n  = dec ? llama_kv_n_kv_decode_fork(pad256(after), 65536, P, all) : pad256(after);
            const uint32_t k0 = dec ? llama_kv_decode_k0_n_fork(first / 256 * 256, n, P, T) : first / 256 * 256;
            CHECK(n >= after && n % 256 == 0 && k0 % 256 == 0 && k0 <= first);   // every cell of the call is read, the cells before the mask are before the call
            if (dec) { CHECK(n - k0 == P + 256); }
            seen.insert({ n, k0 });
            used = first + 1 + next() % T;   // the token sampled after the accepted ones stays, the refused ones leave
        }
        return seen.size();
    };
    for (uint32_t P : { 512u, 1024u, 2048u }) {
        CHECK(walk(P, true) <= 6000 / P + 2);
        CHECK(walk(P, false) > 6000 / 256);   // the old rule: a graph per 256 cells at least, more where a call lay on both sides of a step
    }
    CHECK(llama_kv_decode_k0_n_fork(13568, 14336, 1024, 1) == 13312);   // one token: as before
    CHECK(llama_kv_decode_k0_n_fork(13568, 14336, 1024, 2) == 13056);   // cells 13823 and 13824: the cells read grew to 14336, the mask start stays for the call after
    CHECK(llama_kv_decode_k0_n_fork(13824, 14336, 1024, 2) == 13056);
    CHECK(llama_kv_decode_k0_n_fork(13568, 13824, 256, 2) == 13568);    // pad 256 (switched off): the old start
    CHECK(llama_kv_decode_k0_n_fork(256, 1024, 1024, 4) == 0);          // a short cache: from the first cell
    // a relative bias in the scores: the mask starts at k0 only when the attention kernel adds the bias itself (the folded per-head mask would lose it)
    CHECK(llama_kq_mask_trim_ok_fork(false, false));    // Qwen, GLM, DeepSeek: as before
    CHECK(llama_kq_mask_trim_ok_fork(false, true));
    CHECK(!llama_kq_mask_trim_ok_fork(true, false));    // Inkling 2, the fork's folded mask: the whole mask
    CHECK(llama_kq_mask_trim_ok_fork(true, true));      // Inkling 2 with --moe ink-fa-bias=1: the kernel reads table and distances for every key
    {   // a sliding-window ring sized on its own (768 rows laid out) inside a zone whose growing part backs 4096 cells: its one-token graph read
        // 1024 rows with the zone's backed count (256 rows of the next region as K/V); with its own laid rows as the cap it reads no row past them
        const uint32_t ring_base = 768, ring_size = 16896;
        CHECK(llama_kv_n_kv_decode_fork(ring_base, ring_size, 1024, 4096) == 1024);   // the old cap: past the ring's 768 rows
        CHECK(llama_kv_n_kv_decode_fork(ring_base, ring_size, 1024, 768) == 768);     // the ring's own laid rows: none past them
        CHECK(llama_kv_n_kv_decode_fork(ring_base, ring_size, 1024, 768) <= 768);
        // a draft on the target's rows (Gemma 4) is another cache object: the pool finds the ring only by the target's
        const int target = 0, draft = 0;
        auto backed = [&](const int * owner) { return (uint64_t) (owner == &target ? 768 : 4096); };
        CHECK(llama_kv_n_kv_decode_fork(ring_base, ring_size, 1024, backed(&draft)) == 1024);   // the old rule: its own address
        CHECK(llama_kv_n_kv_decode_fork(ring_base, ring_size, 1024, backed(llama_kv_rows_owner_fork(&draft, &target))) == 768);
        CHECK(llama_kv_rows_owner_fork<int>(&target, nullptr) == &target);
    }
    {   // a ring that stays near its window (llama_kv_cache::ring_low_fork) does not grow: a one-token pass reads its cells in use and no further, for
        // every model's window (attention.sliding_window of its GGUF; the windows of the models in the run logs). The ring holds the window and the
        // largest pass; after the prompt's last pass of 512 tokens the highest cell in use is window - 1 + 512 (it takes the lowest free cells and
        // clears what left the window: Gemma 4 31B logged 1535 of 5120 on two cards and of 3840 on one)
        const auto pad256 = [](uint32_t n) { return (n + 255) / 256 * 256; };
        const uint64_t all = ~0ull;
        struct { const char * model; uint32_t window, largest_pass; } m[] = {
            { "MiMo-V2.6 Flash (39 window layers)",        128, 16384 },
            { "a model with a window of 512",              512,  4096 },
            { "Gemma 4 31B on two cards (50 window layers)", 1024, 4096 },
            { "Gemma 4 31B on one card",                  1024,  2784 },
            { "a model with a window of 2048",            2048,  4096 },
            { "a model with a window of 8192",            8192,  4096 },
        };
        for (const auto & c : m) {
            const uint32_t ring = pad256(c.window + c.largest_pass), base = pad256(c.window - 1 + 512);
            for (const uint32_t pad : { 256u, 512u, 1024u, 2048u }) {
                CHECK(llama_kv_n_kv_decode_fork(base, ring, pad, all, true) == base);                      // the ring: its cells in use, whatever the pad
                CHECK(llama_kv_n_kv_decode_fork(base, ring, pad, all, true) <= pad256(c.window + 512));    // never more than the stock path's ring (window + 512)
                CHECK(llama_kv_n_kv_decode_fork(base, ring, pad, all, false) >= base);                     // a growing cache keeps its wider read
            }
        }
        // the old rule on the measured cases: 2048 cells read by each of Gemma's 50 window layers where the stock ring held 1536 (50 against 42 us a layer and
        // token, 2.7% of the answer speed on two cards), and 1024 instead of 768 for a window of 128
        CHECK(llama_kv_n_kv_decode_fork(1536, 5120, 1024, all) == 2048);
        CHECK(llama_kv_n_kv_decode_fork(1536, 5120, 1024, all, true) == 1536);
        CHECK(llama_kv_n_kv_decode_fork(768, 16640, 1024, all) == 1024);
        CHECK(llama_kv_n_kv_decode_fork(768, 16640, 1024, all, true) == 768);
        // a cache that grows (full attention; a ring outside the pool that walks its whole size) keeps the wider read: one graph per pad tokens
        CHECK(llama_kv_n_kv_decode_fork(15872, 262144, 1024, all, false) == 16384);
    }
    {   // the stride between two cells of a KV record: whole units, an odd number of them; the measured rows (Gemma 4 31B)
        CHECK(llama_kv_row_stride_fork(393216, 256) == 393472);          // the second card's 24 window layers: 51.8 us a layer, with this stride 42.8
        CHECK(llama_kv_row_stride_fork(425984, 256) == 426240);          // the first card's 26: 41.3 -> 40.3
        CHECK(llama_kv_row_stride_fork(40960, 256) == 41216);            // 5 full-attention layers of a card
        CHECK(llama_kv_row_stride_fork(819200, 256) == 819456);          // one card, 50 window layers
        CHECK(llama_kv_row_stride_fork(393472, 256) == 393472);          // already odd: unchanged
        CHECK(llama_kv_row_stride_fork(393216, 256, false) == 393216);   // --moe kv-row-odd=0: as before
        CHECK(llama_kv_row_stride_fork(393217, 256, false) == 393472 && llama_kv_row_stride_fork(0, 256, false) == 256 && llama_kv_row_stride_fork(0, 256) == 256);
        for (const size_t unit : { (size_t) 256, (size_t) 272, (size_t) 16, (size_t) 4352 }) {   // float rows, q8_0 rows, 4-bit rows, both mixed (lcm)
            size_t pow2 = 1; while (unit % (pow2 * 2) == 0) { pow2 *= 2; }                   // the unit's own power of two
            for (size_t layers = 1; layers <= 64; ++layers) {
                for (const size_t per_layer : { (size_t) 2176, (size_t) 4096, (size_t) 8192, (size_t) 16384, (size_t) 32768, (size_t) 5000 }) {
                    const size_t bytes = layers * per_layer, s = llama_kv_row_stride_fork(bytes, unit);
                    CHECK(s >= bytes && s % unit == 0 && s < bytes + 2 * unit);   // every row fits; at most one unit beyond whole units
                    CHECK((s / unit) % 2 == 1);
                    CHECK(s % (pow2 * 2) != 0);   // no power of two above the unit's own divides the stride: consecutive cells never repeat a place in such a block
                }
            }
        }
    }
    {   // the ring along a whole request (a model of llama_kv_cache::find_slot and ring_trim_fork for a ring in the pool: a pass takes the lowest cells that
        // are empty or out of the window of its first token, a pass longer than the window by llama_kv_ring_place_fork; the cells out of the window are
        // cleared after the prompt and after every answer token). During an answer the cells read grow only while the ring still fills up to its window
        // (a prompt shorter than the window) and end at the window: a new token always finds a free cell below the window's count. So above the window each
        // change of the read is a step down: one graph built again (2.3 ms for Gemma 4 31B) and fewer cells read by every later token. Measured (Gemma 4 31B, 15795 prompt tokens in passes of 512, an answer of 1282 tokens, two cards):
        // 1536 cells for about 600 tokens, then 1024: 29.03 and then 28.56 ms a token; the last release (a ring of 1536 cells, all read) 28.80 and 28.90.
        const auto pad256 = [](uint32_t n) { return (n + 255) / 256 * 256; };
        const uint64_t all = ~0ull;
        struct ring_walk { uint32_t steps = 0, at = 0, first = 0, last = 0, most = 0; bool grew = false; };
        const auto walk_ring = [&](uint32_t window, uint32_t largest, uint32_t pass, uint32_t prompt, uint32_t answer, bool ring_rule) {
            const uint32_t size = pad256(window + largest);   // the ring holds the window and the largest pass; `pass`: the passes this prompt runs in
            std::vector<int64_t> pos(size, -1);
            int64_t next = 0;
            const auto place = [&](uint32_t T) {
                std::vector<bool> usable(size);
                for (uint32_t i = 0; i < size; ++i) { usable[i] = pos[i] < 0 || next - pos[i] >= (int64_t) window; }
                uint32_t hb = 0, ht = 0;
                if (T > window && llama_kv_ring_place_fork(usable, T, window, hb, ht)) {
                    for (uint32_t i = 0; i < T - window; ++i) { pos[hb + i] = next++; }
                    for (uint32_t i = 0; i < window; ++i)     { pos[ht + i] = next++; }
                    return;
                }
                for (uint32_t i = 0, t = 0; t < T; ++i) { CHECK(i < size); if (usable[i]) { pos[i] = next++; t++; } }
            };
            const auto trim = [&] { for (auto & p : pos) { if (p >= 0 && next - p >= (int64_t) window) { p = -1; } } };
            const auto top  = [&] { uint32_t n = 0; for (uint32_t i = 0; i < size; ++i) { if (pos[i] >= 0) { n = i + 1; } } return n; };
            for (uint32_t done = 0; done < prompt; ) { const uint32_t T = std::min(pass, prompt - done); place(T); done += T; }
            trim();
            ring_walk w;
            for (uint32_t t = 0; t < answer; ++t) {
                place(1);
                const uint32_t n = llama_kv_n_kv_decode_fork(pad256(top()), size, 1024, all, ring_rule);
                CHECK(n >= top());   // every cell in use is read
                if (t == 0) { w.first = n; } else if (n != w.last) { w.steps++; w.at = t; w.grew = w.grew || (n > w.last && n > pad256(window)); }
                w.last = n; w.most = std::max(w.most, n);
                trim();
            }
            return w;
        };
        struct { uint32_t window, pass, prompt; } m[] = { { 1024, 512, 15795 }, { 1024, 512, 3000 }, { 1024, 512, 700 }, { 128, 512, 12000 }, { 512, 512, 12000 },
                                                          { 2048, 512, 12000 }, { 8192, 4096, 32000 }, { 1024, 2784, 12000 }, { 2048, 4096, 12000 },
                                                          { 128, 16384, 60000 } };
        for (const auto & c : m) {
            const uint32_t answer = 3 * c.window + 2048;
            const ring_walk w = walk_ring(c.window, c.pass, c.pass, c.prompt, answer, true);
            CHECK(!w.grew);                                                           // above the window the cells read only go down during an answer
            CHECK(w.last == pad256(c.window));                                        // and end at the window
            CHECK(w.most <= pad256(c.window + c.pass));                               // never more than the ring holds
            CHECK(w.steps <= pad256(c.window + c.pass) / 256);                        // at most a graph built again per 256 cells filled or given up
        }
        const ring_walk fix = walk_ring(1024, 4096, 512, 15795, 1282, true), old = walk_ring(1024, 4096, 512, 15795, 1282, false);   // the two-card ring of 5120 cells
        CHECK(fix.first == 1536 && fix.last == 1024 && fix.steps == 1);               // the measured run: one step down,
        CHECK(fix.at >= 580 && fix.at <= 600);                                        // when the last whole pass of 512 has left the window (1024 - 435 tokens)
        CHECK(old.first == 2048 && old.most == 2048);                                 // the old rule: 2048 cells, more than the stock ring's 1536
    }
    {   // a ring under a draft: verify calls of T tokens, some rejected. Whatever is taken back, every position the next token's window holds still has its cell
        const auto misses = [](uint32_t window, uint32_t T, bool keep) {
            std::vector<int64_t> pos(window + 512, -1);
            int64_t next = 0;
            uint32_t missed = 0;
            for (uint32_t call = 0; call < 3000; ++call) {
                for (uint32_t i = 0, t = 0; t < T; ++i) { if (pos[i] < 0 || next - pos[i] >= (int64_t) window) { pos[i] = next + t++; } }   // find_slot: masked against the position before the call
                next += T;
                const uint32_t back = keep ? llama_kv_take_back_fork(T) : 0;
                for (auto & p : pos) { if (p >= 0 && next - back - p >= (int64_t) window) { p = -1; } }   // the trim after the call
                const uint32_t rejected = call * 7 % T;
                next -= rejected;
                for (auto & p : pos) { if (p >= next) { p = -1; } }
                std::vector<bool> have(window, false);
                for (const auto p : pos) { if (p >= 0 && next - p < (int64_t) window) { have[next - p] = true; } }
                for (uint32_t d = 1; d < window && (int64_t) d <= next; ++d) { if (!have[d]) { missed++; } }
            }
            return missed;
        };
        for (uint32_t T : { 1u, 4u, 17u, 32u }) { CHECK(misses(128, T, true) == 0); CHECK(misses(1024, T, true) == 0); }
        CHECK(misses(128, 4, false) > 0);   // the old rule: the far end of the window was gone after a rejection
        CHECK(llama_kv_take_back_fork(1) == 0 && llama_kv_take_back_fork(5) == 4 && llama_kv_take_back_fork(2048) == 0);
    }
    {   // the pages of a state buffer (src/llama-touch-fork.h): every page of a tensor's part is touched, no byte outside the parts
        struct part { size_t data_offset, size; };
        std::vector<part> parts;
        size_t at = 100;
        for (int i = 0; i < 400; ++i) { const size_t size = 1 + (size_t) i * i * 37 % 90000; parts.push_back({ at, size }); at += size + 1 + i % 24; }   // cells' data between the parts
        const size_t bytes = at, page = 4096;
        for (size_t k : { 1, 2, 7, 64 }) {
            std::vector<char> hit(bytes / page + 1, 0);
            for (size_t i = 0; i < k; ++i) {
                llama_touch_points_fork(parts, bytes * i / k, bytes * (i + 1) / k, page, [&](size_t o) {
                    bool in = false;
                    for (const part & p : parts) { in = in || (o >= p.data_offset && o < p.data_offset + p.size); }
                    CHECK(in);
                    hit[o / page] = 1;
                });
            }
            for (const part & p : parts) { for (size_t o = p.data_offset; o < p.data_offset + p.size; ++o) { CHECK(hit[o / page]); } }
        }
        std::vector<unsigned char> buf(64u << 20, 7);   // through the threads: the bytes between the parts stay
        std::vector<part> two = { { 5000, (30u << 20) }, { (40u << 20) + 13, (24u << 20) - 13 } };
        llama_touch_pages_fork(buf.data(), buf.size(), two);
        CHECK(buf[4999] == 7 && buf[5000] == 0 && buf[5000 + (30u << 20)] == 7 && buf[(40u << 20) + 12] == 7 && buf[(40u << 20) + 13] == 0);
    }
    {   // the cells a block of queries reads, against a cache laid out cell by cell: every cell one of its queries can see is inside [c0, c1)
        struct lay { int64_t n_kv, h, n1, h2, n_tok, n_old; bool old_after; };
        int n = 0, cut = 0, two = 0;
        for (const lay & L : { lay{ 4096,     0,  3000,     0,  3000,    0, false },     // a first pass
                               lay{24064, 12000, 11983,     0, 11983, 12000, false },    // a second pass behind the first (full layers)
                               lay{13056,     0, 10976, 12000, 11983,  1024, true  },    // a sliding-window ring: from cell 0 again, over the live window at 10976 .. 11999
                               lay{ 4096,   300,   500,  1500,  1200,  300,  false },    // two runs, older cells before them
                               lay{ 4096,  1000,   700,     0,  1000,  200,  true  } }) {// the second run before the first, older cells past both
            for (int64_t n_swa : {0, 64, 1024}) {
                for (int stale = 0; stale < 2; ++stale) {   // stale: one cell outside the pass holds a position that is not older (no window cut then)
                    const int64_t pos0 = 50000;
                    std::vector<int64_t> pos(L.n_kv, -1);   // -1: empty
                    llama_kv_run_fork run;
                    run.h = L.h; run.n1 = L.n1; run.h2 = L.h2; run.older = true;
                    for (int64_t j = 0; j < L.n_tok; ++j) { pos[j < L.n1 ? L.h + j : L.h2 + (j - L.n1)] = pos0 + j; }
                    for (int64_t i = 0, c = L.old_after ? L.n_kv - 1 : 0; i < L.n_old; c += L.old_after ? -1 : 1) {   // the older cells: the free ones from one end
                        if (pos[c] < 0) { pos[c] = pos0 - 1 - i; ++i; if (L.old_after && run.out_max_p1 == 0) { run.out_max_p1 = c + 1; } if (!L.old_after) { run.out_max_p1 = c + 1; } }
                    }
                    if (L.old_after && L.n_old > 0) {   // the ring's shape: the window right behind the first run
                        std::fill(pos.begin(), pos.end(), -1);
                        for (int64_t j = 0; j < L.n_tok; ++j) { pos[j < L.n1 ? L.h + j : L.h2 + (j - L.n1)] = pos0 + j; }
                        int64_t c = L.h + L.n1, i = 0; run.out_max_p1 = 0;
                        for (; i < L.n_old && c < L.n_kv; ++c) { if (pos[c] < 0) { pos[c] = pos0 - L.n_old + i; ++i; run.out_max_p1 = c + 1; } }
                    }
                    if (stale && run.out_max_p1 > 0) { pos[run.out_max_p1 - 1] = pos0; run.older = false; }
                    for (int64_t nt : {128, 256}) {
                        for (int64_t t0 = 0; t0 < L.n_tok; t0 += nt) {
                            const int64_t nb = std::min<int64_t>(nt, L.n_tok - t0);
                            int64_t c0 = -1, c1 = -1;
                            llama_kv_block_cells_fork(run, t0, nb, L.n_kv, n_swa, 256, c0, c1);
                            CHECK(c0 >= 0 && c0 < c1 && c1 <= L.n_kv && c0 % 256 == 0 && (c1 % 256 == 0 || c1 == L.n_kv));
                            for (int64_t c = 0; c < L.n_kv; ++c) {
                                if (pos[c] < 0 || (c >= c0 && c < c1)) { continue; }
                                // outside the range: no query of the block may see the cell (causal, and inside the window when there is one)
                                const int64_t q_lo = pos0 + t0, q_hi = pos0 + t0 + nb - 1;
                                const bool seen = pos[c] <= q_hi && (n_swa == 0 || std::max(q_lo, pos[c]) - pos[c] < n_swa);
                                CHECK(!seen);
                            }
                            n++; cut += c1 - c0 < L.n_kv;
                            // the same cells as runs: nothing a query of the block may see lies outside them, and never more cells than the one range
                            const llama_kv_runs_fork c = llama_kv_block_runs_fork(run, t0, nb, L.n_kv, n_swa, 256);
                            CHECK(c.a0 >= c0 && c.a1 <= c1 && c.a1 > c.a0 && c.size() <= c1 - c0 && (c.b1 == c.b0 || (c.b0 > c.a1 && c.b1 > c.b0 && c.b1 <= c1)));
                            for (int64_t x = 0; x < L.n_kv; ++x) {
                                if (pos[x] < 0 || (x >= c.a0 && x < c.a1) || (x >= c.b0 && x < c.b1)) { continue; }
                                const int64_t q_lo = pos0 + t0, q_hi = pos0 + t0 + nb - 1;
                                CHECK(!(pos[x] <= q_hi && (n_swa == 0 || std::max(q_lo, pos[x]) - pos[x] < n_swa)));
                            }
                            two += c.b1 > c.b0;
                            // inside the runs of a longer stretch of tokens around the block (a dense split's token range): the columns there hold the same cells
                            for (int64_t s0 : { t0, t0 / 512 * 512, (int64_t) 0 }) for (int64_t s1 : { t0 + nb, std::min(L.n_tok, t0 + 2*nb), L.n_tok }) {
                                const llama_kv_runs_fork w = llama_kv_block_runs_fork(run, s0, s1 - s0, L.n_kv, n_swa, 256), in = llama_kv_runs_in_fork(w, c);
                                std::vector<int64_t> held;
                                for (int64_t x = w.a0; x < w.a1; ++x) { held.push_back(x); }
                                for (int64_t x = w.b0; x < w.b1; ++x) { held.push_back(x); }
                                CHECK(in.size() == c.size() && in.a0 >= 0 && in.a1 <= (int64_t) held.size() && in.b1 <= (int64_t) held.size());
                                for (int64_t x = c.a0; x < c.a1; ++x) { CHECK(held[in.a0 + x - c.a0] == x); }
                                for (int64_t x = c.b0; x < c.b1; ++x) { CHECK(held[in.b0 + x - c.b0] == x); }
                            }
                        }
                    }
                }
            }
        }
        CHECK(n > 1000 && cut > n / 2 && two > 0);
        {   // ERNIE 5.5 Flash, a pass of 11484 tokens in a ring of 128: the last block read all 11520 cells, now 256 before the jump and 256 behind it
            llama_kv_run_fork e; e.h = 128; e.n1 = 11356; e.h2 = 0; e.older = true;
            const llama_kv_runs_fork c = llama_kv_block_runs_fork(e, 11264, 220, 11520, 128, 256);
            CHECK(c.a0 == 0 && c.a1 == 256 && c.b0 == 11264 && c.b1 == 11520);
            const llama_kv_runs_fork d = llama_kv_block_runs_fork(e, 11008, 256, 11520, 128, 256);   // the block before it: one run
            CHECK(d.a0 == 11008 && d.a1 == 11520 && d.b0 == d.b1);
        }
        llama_kv_run_fork r2; r2.h = 12000; r2.n1 = 11983; r2.out_max_p1 = 12000; r2.older = true;   // Inkling 2 Mini, second pass of 12000, base cache
        int64_t c0, c1;
        llama_kv_block_cells_fork(r2, 4096, 128, 24064, 0, 256, c0, c1);      // a full layer: up to the block's end
        CHECK(c0 == 0 && c1 == 16384);
        llama_kv_run_fork rr; rr.h = 0; rr.n1 = 10976; rr.h2 = 12000; rr.out_max_p1 = 12000; rr.older = true;   // the same pass in the sliding-window ring
        llama_kv_block_cells_fork(rr, 4096, 128, 13056, 1024, 256, c0, c1);   // 1280 of 13056 cells
        CHECK(c0 == 3072 && c1 == 4352);
        llama_kv_block_cells_fork(rr, 0, 128, 13056, 1024, 256, c0, c1);      // the first queries still see the window of the pass before
        CHECK(c0 == 0 && c1 == 12032);
        llama_kv_block_cells_fork(rr, 11008, 128, 13056, 1024, 256, c0, c1);  // over the jump: both ends of it
        CHECK(c0 == 9984 && c1 == 12288);
        rr.older = false;
        llama_kv_block_cells_fork(rr, 4096, 128, 13056, 1024, 256, c0, c1);   // another cell may hold any position: from cell 0, past every used cell
        CHECK(c0 == 0 && c1 == 12032);
    }
    {   // a pass in a sliding-window ring: its last window in the lowest free run, the tokens before it in the lowest run of the rest
        uint32_t hb = 0, ht = 0;
        std::vector<bool> u(13056, true);
        CHECK(llama_kv_ring_place_fork(u, 12000, 1024, hb, ht) && ht == 0 && hb == 1024);          // an empty ring
        for (uint32_t c = 0; c < 1024; ++c) { u[c] = false; }                                      // the window of the pass before in cells 0 .. 1023
        CHECK(llama_kv_ring_place_fork(u, 11983, 1024, hb, ht) && ht == 1024 && hb == 2048);       // the second pass: above it, 2048 + 10959 <= 13056
        std::fill(u.begin(), u.end(), true);
        for (uint32_t c = 300; c < 1324; ++c) { u[c] = false; }                                    // an answer left the window in cells 300 .. 1323
        CHECK(llama_kv_ring_place_fork(u, 5000, 1024, hb, ht) && ht == 1324 && hb == 2348);        // 300 free cells below it hold neither run
        CHECK(llama_kv_ring_place_fork(u, 1200, 1024, hb, ht) && ht == 1324 && hb == 0);           // 176 tokens before the window fit below
        CHECK(!llama_kv_ring_place_fork(u, 1024, 1024, hb, ht));                                    // no longer than the window: the caller's search
        CHECK(!llama_kv_ring_place_fork(u, 13000, 1024, hb, ht));                                   // no room for two runs
        // the runs never share a cell and stay inside the ring
        for (uint32_t n : {1025u, 2048u, 6000u, 11000u}) {
            if (llama_kv_ring_place_fork(u, n, 1024, hb, ht)) {
                CHECK(ht + 1024 <= u.size() && hb + (n - 1024) <= u.size());
                CHECK(hb + (n - 1024) <= ht || ht + 1024 <= hb);
                for (uint32_t c = ht; c < ht + 1024; ++c) { CHECK(u[c]); }
                for (uint32_t c = hb; c < hb + n - 1024; ++c) { CHECK(u[c]); }
            }
        }
    }
    // queries per block of a window layer: the op's fixed cost against a cell's, a power of two from the pad up; no measurement, no blocks
    CHECK(llama_kv_block_size_fork(0.0, 0.0006, 256) == 0);
    CHECK(llama_kv_block_size_fork(118.8, 0.0, 256) == 0);
    CHECK(llama_kv_block_size_fork(-3.0, 0.0006, 256) == 0);
    CHECK(llama_kv_block_size_fork(118.8, 0.30986 / 512, 256) == 512);    // MiMo-V2 on CUDA0: sqrt = 443
    CHECK(llama_kv_block_size_fork(33.6, 0.34694 / 512, 256) == 256);     // the same model on CUDA1: sqrt = 223
    CHECK(llama_kv_block_size_fork(28.4, 0.12508 / 512, 256) == 256);     // Inkling 2 Mini: sqrt = 341
    CHECK(llama_kv_block_size_fork(1.0, 1.0, 256) == 256);                // never under the pad: the ranges are rounded to it
    CHECK(llama_kv_block_size_fork(4000.0, 0.0005, 256) == 2048);         // sqrt = 2828: 2048 is nearer than 4096
    {   // the pick is the cheapest power of two for the cost it models (within the two neighbours)
        const double F = 118.8, a = 0.30986 / 512;
        const int64_t b = llama_kv_block_size_fork(F, a, 256);
        const auto cost = [&](double x) { return F / x + a * x; };
        CHECK(cost((double) b) <= cost(b * 2.0) && cost((double) b) <= cost(b / 2.0));
    }
    {   // the decode pad's samples. Gemma 4 31B on two RTX 3090: 31 prompt passes of 512 tokens over 9 s, then an answer token every 29 ms. The
        // graph is built again at the first answer token (2.3 ms slower: no valid window, the time before it is the prompt) and at answer token 588 (the 4
        // passes from it together 2.3 ms slower): that window is measured
        struct pass_t { uint32_t n; int64_t end; bool rebuilt, other; };
        std::vector<pass_t> seq;
        int64_t t = 1000000;   // the request starts here
        for (int i = 0; i < 31; ++i) { t += 9000000 / 31; seq.push_back({512, t, i == 0, true}); }
        for (int i = 0; i < 700; ++i) {
            t += 29000 + (i == 0 ? 2300 : i == 588 ? 1500 : i == 589 ? 800 : 0);
            seq.push_back({1, t, i == 0 || i == 588, false});
        }
        llama_kv_pad_sampler_fork s;
        double reb = 0.0, tok = 0.0;
        int n_told = 0, told_at = -1;
        for (size_t i = 0; i < seq.size(); ++i) { if (s.pass(seq[i].n, seq[i].end, seq[i].rebuilt, seq[i].other, reb, tok)) { n_told++; told_at = (int) i - 31; } }
        CHECK(n_told == 1 && told_at == 588 + 32);
        CHECK(std::fabs(reb - 2300.0) < 1.0 && std::fabs(tok - 29000.0) < 1.0);
        CHECK(llama_kv_decode_pad_cost_fork(reb, tok, 0.107) == 256);            // 9.0 us a token at 256 against 4.5 + 13.7 at 512
        CHECK(llama_kv_decode_pad_next_fork(1024, reb, tok, 0.107) == 256);
        // the rule before, on the same passes: one-token passes only, each timed from the one-token pass before it, the first one from the request's start
        // (the context's g_st_m[0]). Its first window holds the prompt: seconds for a rebuild, and the pad stays at 1024 as in the log
        {
            double tok_us = 0.0, win_us = 0.0, old_reb = -1.0;
            int n_since = 1 << 30;
            bool win_open = false, decided = false;
            int64_t prev_end = 1000000;
            for (const pass_t & p : seq) {
                if (p.n != 1) { continue; }
                const double t_call = (double) (p.end - prev_end);
                prev_end = p.end;
                if (p.rebuilt) { n_since = 0; win_us = 0.0; win_open = !decided; }
                if (n_since < 4) { win_us += t_call; } else if (n_since >= 8) { tok_us = tok_us > 0.0 ? 0.9 * tok_us + 0.1 * t_call : t_call; }
                if (win_open && n_since == 32) { win_open = false; decided = true; old_reb = std::max(0.0, win_us - 4.0 * tok_us); }
                if (n_since < (1 << 30)) { n_since++; }
            }
            CHECK(old_reb > 9.0e6 && old_reb < 9.1e6 && std::fabs(tok_us - 29000.0) < 1.0);
            CHECK(llama_kv_decode_pad_next_fork(1024, old_reb, tok_us, 0.107) == 1024);
        }
        // a second request after 60 s idle whose prompt is in the cache: its first pass is a one-token pass with the graph built again. No sample from the
        // gap, neither a window nor a token's time; the rebuild 300 tokens later is the one measured
        llama_kv_pad_sampler_fork s2;
        n_told = 0;
        for (int i = 0; i < 31 + 20; ++i) { n_told += s2.pass(seq[i].n, seq[i].end, seq[i].rebuilt, seq[i].other, reb, tok); }   // request 1: 20 answer tokens
        t = seq[31 + 19].end + 60000000;
        for (int i = 0; i < 300; ++i) { t += 29000 + (i == 0 ? 2300 : 0); n_told += s2.pass(1, t, i == 0, i == 0, reb, tok); }
        CHECK(n_told == 0 && std::fabs(s2.tok_us - 29000.0) < 1.0);
        for (int i = 0; i < 33; ++i) { t += 29000 + (i == 0 ? 2300 : 0); n_told += s2.pass(1, t, i == 0, false, reb, tok); }
        CHECK(n_told == 1 && std::fabs(reb - 2300.0) < 1.0 && std::fabs(tok - 29000.0) < 1.0);
        // a pass of more tokens inside the window (a draft's verify call) voids it
        llama_kv_pad_sampler_fork s3;
        n_told = 0; t = 1000000;
        for (int i = 0; i < 80; ++i) { t += 29000; n_told += s3.pass(i == 50 ? 2 : 1, t, i == 40, false, reb, tok); }
        CHECK(n_told == 0);
    }
    {   // a prompt asked twice reads the same cells at every answer token, wherever the first request left the KV zone. Qwen3.8 27B on two RTX 3090: the
        // zone held 14336 cells after the prompt of request 1 and grew by 256 a step under its answer, request 2 found it at 14848: the texts part at the first
        // token whose width differs. The zone, the plan of a call and the read as the engine puts them together (kv_tail_plan, llama_kv_cache_context::get_n_kv)
        const size_t row = 196608, rings = 0, lend = (size_t) 600 << 20, floor = (size_t) 9000 << 20;
        const auto widths = [&](size_t h, bool whole, uint32_t pad2) {   // h: where the zone stands when the answer starts; pad2: the pad from token 40 on
            std::vector<uint32_t> w;
            for (uint32_t t = 0; t < 1024; ++t) {
                const uint32_t pad = t < 40 ? 1024 : pad2, used = 14330 + t, need = pad256(used);
                h = kvz_zone_cells(h, whole ? kvz_answer_cells(need, kvz_read_cells(used, pad), floor, lend, rings, row) : need, 262144, (floor - lend - rings) / row);
                w.push_back(llama_kv_n_kv_decode_fork(need, 262144, pad, h, false, whole));
                CHECK(w.back() >= used && w.back() <= h);   // every cell in use is read, none the zone does not back
            }
            return w;
        };
        CHECK(widths(14336, true, 1024) == widths(16384, true, 1024));    // whole pads: the same reads after any history
        CHECK(widths(14336, true, 1024) == widths(0, true, 1024));
        CHECK(widths(14336, false, 1024) != widths(16384, false, 1024));   // the old rule: two histories, two widths
        CHECK(widths(16384, true, 256) != widths(16384, true, 1024));     // a pad changed inside request 1: request 2 reads another width from its first token on
        CHECK(kvz_answer_cells(14592, 15360, lend + rings + 15360 * row, lend, rings, row) == 14592);       // no room for the whole pad: the call's own cells
        CHECK(kvz_answer_cells(14592, 15360, lend + rings + 15360 * row + 1, lend, rings, row) == 15360);
        // several users in one store: B's 200 cells sit behind A's freed 500; a call of 300 fits into them, one of 700 adds 200 rows, the search finds them from cell 0
        CHECK(kvz_users_ok(1, false) && kvz_users_ok(8, true) && !kvz_users_ok(2, false));
        CHECK(kvz_call_end(700, 200, 300) == 700 && kvz_call_end(700, 200, 700) == 900 && kvz_call_end(700, 700, 1) == 701);
        CHECK(kvz_search_from(700, 200) == 0 && kvz_search_from(700, 700) == 700 && kvz_search_from(0, 0) == 0);
        // which contexts grow: one user with any store, several only with one store; never without flash attention, with K and V of two types or with the KV in RAM
        CHECK(kvz_grows(false, 1, false, true, true) && kvz_grows(false, 4, true, true, true) && !kvz_grows(false, 4, false, true, true));
        CHECK(!kvz_grows(true, 1, true, true, true) && !kvz_grows(false, 1, true, false, true) && !kvz_grows(false, 1, true, true, false));
        // the store without -c: one user the model's maximum whatever fits; OLMoE's 4 users 4096 each, not 4096 together; else what fits, never less than one maximum
        CHECK(kvz_store_cells(262144, 1, 0) == 262144 && kvz_store_cells(262144, 1, 2330000) == 262144);
        CHECK(kvz_beside(true, false, false, 2489) && !kvz_beside(false, false, false, 2489) && !kvz_beside(true, true, false, 2489) && !kvz_beside(true, false, true, 2489) && !kvz_beside(true, false, false, 0));   // the second stage of a song
        CHECK(kvz_store_cells(4096, 4, 5000000) == 16384 && kvz_store_cells(262144, 2, 299008) == 299008 && kvz_store_cells(262144, 2, 0) == 262144);
        CHECK(kvz_store_cells(10485760, 1000, UINT64_MAX) == UINT32_MAX / 256 * 256);
        {   // the bound holds for any mix of users: cells taken lowest first never pass kvz_call_end
            std::vector<int> own(4096, -1); unsigned rnd = 1; bool ok = true;
            for (int step = 0; step < 4000; ++step) {
                rnd = rnd * 1103515245u + 12345u; const int u = (rnd >> 16) % 5, n = 1 + (rnd >> 20) % 200;
                size_t end = 0, used = 0; for (size_t c = 0; c < own.size(); ++c) { if (own[c] >= 0) { end = c + 1; ++used; } }
                if ((rnd >> 8) % 3 == 0 || used + n > own.size()) { for (auto & o : own) { if (o == u) { o = -1; } } continue; }
                size_t top = 0, left = n; for (size_t c = kvz_search_from((uint32_t) end, (uint32_t) used); left > 0 && c < own.size(); ++c) { if (own[c] < 0) { own[c] = u; top = c + 1; --left; } }
                ok = ok && left == 0 && top <= kvz_call_end(end, used, n);
            }
            CHECK(ok);
        }
        CHECK(kvz_answer_cells(14592, 0, floor, lend, rings, row) == 14592);                               // a prompt call has no wide count
    }
    {   // the pad decided at the start (measured: a rebuild, a token, a cell; ms, ms, us)
        struct { const char * model; double reb, tok, cell; bool known; int tokens; uint32_t pad; } m[] = {
            { "Gemma 4 31B, two cards",            6.1,  28.52, 0.093, false,  5, 1024 },   // the pick went to 256 in the middle of request 1 for 0.1% of a token
            { "Qwen3.8 27B, two cards",            7.8,  22.42, 0.074, false,  5, 1024 },
            { "Muse Glimmer 1.5 30B",             23.3,  15.06, 0.0,   true,   5, 1024 },
            { "MiMo-V2.6 Flash",                  20.0,  20.80, 0.029, false,  5, 1024 },
            { "DeepSeek V4 Flash",                85.4,  34.88, 0.0,   true,   5, 1024 },
            { "GLM 5.3 Flash on an 8 GB card",   226.1, 282.32, 0.5,   true,   5, 1024 },
            { "GLM 5.3 Flash, two cards",        733.2,  32.90, 0.098, true,  16, 2048 },   // a rebuild as long as 22 tokens: every 2048 tokens
            { "OLMoE on one card",                 4.3,   2.25, 0.17,  false, 16,  256 },
            { "no cost of a cell known",           6.1,  28.52, 0.0,   false,  0, 1024 },
        };
        uint32_t rnd = 12345;
        for (const auto & c : m) {
            for (int start = 0; start < 200; ++start) {   // 200 starts, each token up to 8% off: one pick for a model
                std::vector<double> us;
                uint32_t pad = 0;
                int want = llama_kv_decode_pad_start_fork(us.data(), 0, c.cell, c.known, pad);
                while (want > (int) us.size()) {
                    while ((int) us.size() < want) {
                        rnd = rnd * 1664525u + 1013904223u;
                        const double off = 1.0 + ((double) (rnd >> 16) / 65536.0 - 0.5) * 0.16, reb = us.empty() ? 0.7 : us.size() == 1 ? 0.3 : 0.0;
                        us.push_back((c.tok * off + c.reb * reb) * 1000.0);
                    }
                    want = llama_kv_decode_pad_start_fork(us.data(), (int) us.size(), c.cell, c.known, pad);
                }
                if ((int) us.size() != c.tokens || pad != c.pad) { fprintf(stderr, "%s: %d tokens, pad %u, expected %d and %u\n", c.model, (int) us.size(), pad, c.tokens, c.pad); return 1; }
            }
        }
    }
    // the cells of a query's window (ERNIE's index mask marks them): the walk finds what the rule of a window finds cell by cell, with holes, a ring's order
    // of cells, two cells at one position and a query older than the newest cell
    {
        uint32_t rnd = 7;
        const auto next = [&](uint32_t n) { rnd = rnd * 1664525u + 1013904223u; return (rnd >> 16) % n; };
        for (int round = 0; round < 200; ++round) {
            const uint32_t n_cells = 1 + next(300), n_window = 1 + next(40);
            std::vector<int32_t> pos(n_cells);
            std::set<std::pair<int32_t, uint32_t>> at;
            for (uint32_t c = 0; c < n_cells; ++c) {
                pos[c] = next(5) == 0 ? -1 : (int32_t) ((c * 7 + round) % n_cells);   // -1: an empty cell
                if (next(20) == 0 && c > 0) { pos[c] = pos[c - 1]; }
                if (pos[c] >= 0) { at.insert({ pos[c], c }); }
            }
            for (int32_t p = 0; p < (int32_t) n_cells + 3; p += 1 + (int32_t) next(4)) {
                std::set<uint32_t> want, got;
                for (uint32_t c = 0; c < n_cells; ++c) { if (pos[c] >= 0 && pos[c] <= p && p - pos[c] < (int32_t) n_window) { want.insert(c); } }
                llama_kv_window_cells_fork(at, p, n_window, [&](uint32_t c) { CHECK(got.insert(c).second); });
                CHECK(want == got);
            }
        }
    }
    // the pools of a sparse layer's graph: one shape as long as the graph reads the same cells (Qwen4, 4 cells a pool, answers read 1024 cells at a step)
    {
        std::set<uint32_t> shapes;
        for (uint32_t used = 1; used <= 1024; ++used) { shapes.insert(llama_kpool_graph_fork(used / 4, 1024, 4)); }
        CHECK(shapes.size() == 1);
        CHECK(llama_kpool_graph_fork(256, 1024, 4) > 256);     // one pool spare: the padding pool
        CHECK(llama_kpool_graph_fork(255, 1024, 4) == llama_kpool_graph_fork(0, 1024, 4));
        CHECK(llama_kpool_graph_fork(63, 0, 4) == 64 && llama_kpool_graph_fork(64, 0, 4) == 128);   // the pools in use alone
        CHECK(llama_kpool_graph_fork(700, 1024, 4) == 704);    // two sequences sharing cells: more pools than the cells hold once
    }
    {   // two users share the first 100 tokens in a cache with a window of 16: a shared cell is free once it is behind both windows, and the ring's size holds
        const uint32_t nsw = 16, pass = 8, size = 2 * (nsw + 1) + pass;
        const auto masked = [&](llama_pos p0, llama_pos p1) { return p1 - p0 >= (llama_pos) nsw; };
        llama_kv_cells cells; cells.resize(size);
        const auto put = [&](llama_seq_id s, llama_pos from) {   // one pass of user s
            uint32_t n = 0;
            for (uint32_t i = 0; i < size && n < pass; ++i) {
                if (!cells.is_empty(i)) { if (!kvz_behind_windows(cells, i, 4, 0, masked)) { continue; } cells.rm(i); }
                cells.pos_set(i, from + (llama_pos) n++); cells.seq_add(i, s);
            }
            return n == pass;
        };
        const auto window_whole = [&](llama_seq_id s) {
            uint32_t n = 0;
            for (uint32_t i = 0; i < size; ++i) { n += !cells.is_empty(i) && cells.seq_has(i, s) && !masked(cells.pos_get(i), cells.seq_pos_max(s) + 1); }
            return n >= nsw - 1;
        };
        for (llama_pos p = 0; p < 96; p += pass) { CHECK(put(0, p)); }
        for (uint32_t i = 0; i < size; ++i) { if (!cells.is_empty(i)) { cells.seq_add(i, 1); } }   // user 1 takes over the shared start
        for (llama_pos p = 96; p < 200; p += pass) { CHECK(put(0, p)); CHECK(window_whole(1)); CHECK(window_whole(0)); }   // user 0 runs ahead: user 1's window stays
        for (llama_pos p = 96; p < 400; p += pass) { CHECK(put(1, p)); CHECK(window_whole(0)); CHECK(window_whole(1)); }   // user 1 follows: the shared cells come free
    }
    printf("ok: a query's window cells, pools of a sparse layer, decode pad, cells of a decode graph, mask start, mask start under a relative bias, decode pad samples\n");
    return 0;
}
