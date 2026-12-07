// Unit test of the layer-major carry (src/llama-lmcarry-fork.h): rows a later layer group reads from an earlier group's graph. No GPU.
// build: cmake --build <dir> --target test-lmcarry-fork;  run: ctest -R test-lmcarry-fork
#include "../src/llama-lmcarry-fork.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

int main() {
    lm_carry_store_fork st;
    CHECK(st.rows("sel", 16, true) == nullptr);   // no call
    st.begin(10);
    CHECK(st.rows("sel", 16, false) == nullptr);   // read before any write
    uint8_t * p0 = st.rows("sel", 16, true);
    CHECK(p0 != nullptr);
    memset(p0, 7, 4 * 16);                         // pass 0: tokens 0..3
    st.t0 = 4;
    uint8_t * p1 = st.rows("sel", 16, true);
    CHECK(p1 == p0 + 4 * 16);                      // pass 1 at token 4
    memset(p1, 9, 6 * 12);                         // a pass may write fewer bytes a token, packed from its offset
    CHECK(st.rows("sel", 8, true) == nullptr);     // another width in the same call
    st.t0 = 10;
    CHECK(st.rows("sel", 16, false) == nullptr);   // past the call
    st.t0 = 0;
    const uint8_t * r0 = st.rows("sel", 16, false);
    CHECK(r0 == p0 && r0[0] == 7 && r0[4 * 16 - 1] == 7);
    st.t0 = 4;
    const uint8_t * r1 = st.rows("sel", 16, false);
    CHECK(r1 == p1 && r1[0] == 9 && r1[6 * 12 - 1] == 9);
    st.t0 = 0;
    CHECK(st.rows("other", 4, false) == nullptr);  // another name: its own slot, not written
    CHECK(st.rows("other", 4, true) != nullptr && st.rows("other", 4, true) != st.rows("sel", 16, true));
    st.begin(20);                                  // the next call: nothing written yet, the width is free again
    CHECK(st.rows("sel", 16, false) == nullptr);
    CHECK(st.rows("sel", 32, true) != nullptr);
    st.begin(0);
    CHECK(st.rows("sel", 32, true) == nullptr);

    // pinned rows through the hooks (a fake allocator): a grow frees the old block, a smaller call keeps it, a failed allocation falls back to the vector,
    // unpin frees every block
    {
        static int n_alloc = 0, n_free = 0, n_live = 0;
        static bool fail = false;
        lm_carry_store_fork ps;
        ps.pin_alloc = [](size_t b, void ** h) -> void * { if (fail) { *h = nullptr; return nullptr; } n_alloc++; n_live++; void * p = malloc(b); *h = p; return p; };
        ps.pin_free  = [](void * h) { n_free++; n_live--; free(h); };
        ps.begin(10);
        uint8_t * a = ps.rows("ck", 8, true);
        CHECK(a != nullptr && n_alloc == 1 && ps.slots[0].pin == a && ps.slots[0].rows.empty());
        ps.t0 = 4;
        CHECK(ps.rows("ck", 8, true) == a + 4 * 8);
        ps.t0 = 0;
        CHECK(ps.rows("ck", 8, false) == a);          // a reader of the same call: the same rows
        ps.begin(20);                                  // a bigger call: the old block freed first, a new one
        uint8_t * b = ps.rows("ck", 8, true);
        CHECK(b != nullptr && n_alloc == 2 && n_free == 1 && n_live == 1 && ps.slots[0].pin_b == 20 * 8);
        ps.begin(5);                                   // a smaller call keeps it
        CHECK(ps.rows("ck", 8, true) == b && n_alloc == 2);
        fail = true;
        ps.begin(40);                                  // no pinned memory for a bigger call: the old block freed, the vector
        uint8_t * c = ps.rows("ck", 8, true);
        CHECK(c != nullptr && c == ps.slots[0].rows.data() && ps.slots[0].rows.size() == 40 * 8 && ps.slots[0].pin == nullptr && n_live == 0);
        fail = false;
        ps.begin(30);                                  // pinned again: the vector's memory goes
        CHECK(ps.rows("ck", 8, true) == ps.slots[0].pin && ps.slots[0].rows.capacity() == 0 && n_live == 1);
        CHECK(ps.rows("ck2", 4, true) != nullptr && n_live == 2);
        ps.unpin();
        CHECK(n_live == 0 && n_free == n_alloc && ps.slots[0].pin == nullptr && ps.slots[1].pin == nullptr);
        ps.begin(30);                                  // after unpin: a fresh block at the next write
        CHECK(ps.rows("ck", 8, true) != nullptr && n_live == 1);
        ps.unpin();
    }

    // GLM5-Next layout: 0 KDA, 1 full, 2 KDA, 3 shared, 4 shared, 5 full, 6 shared
    const std::vector<int> src = { -1, 1, -1, 1, 1, 5, 5 };
    CHECK(!lm_carry_in_fork(src, 0, 2));
    CHECK(lm_carry_out_fork(src, 1, 2));           // layers 3, 4 read layer 1
    CHECK(!lm_carry_out_fork(src, 1, 5));          // nothing from 5 on reads layer 1
    CHECK(lm_carry_in_fork(src, 3, 4));            // a one-layer group of a shared layer
    CHECK(!lm_carry_in_fork(src, 1, 5));           // its full layer is in the group
    CHECK(lm_carry_in_fork(src, 2, 5) && lm_carry_in_fork(src, 6, 7));
    CHECK(!lm_carry_in_fork(src, 5, 7) && !lm_carry_out_fork(src, 5, 7));
    CHECK(!lm_carry_in_fork(src, 7, 7));           // the head group

    // residual checkpoints (Kimi K3.1, 93 layers, a bank every 12): against counting the banks one by one
    for (int bs : { 1, 5, 12 }) {
        int banked = 0;
        for (int il = 0; il <= 93; ++il) {
            CHECK(lm_ckpt_before_fork(il, bs) == banked);   // the attention mix of il: the banks of the layers before it
            banked += il < 93 && il % bs == 0;
        }
    }
    CHECK(lm_ckpt_before_fork(0, 12) == 0 && lm_ckpt_before_fork(1, 12) == 1);    // layer 0's attention reads none, its FFN the token embeddings
    CHECK(lm_ckpt_before_fork(12, 12) == 1 && lm_ckpt_before_fork(13, 12) == 2);  // layer 12 banks its input: its FFN mix reads it, its attention mix not
    CHECK(lm_ckpt_before_fork(93, 12) == 8);       // the head: banks of layers 0, 12, .., 84
    CHECK(lm_ckpt_before_fork(50, 0) == 0);        // no checkpoints

    // bug-log 30 (class pool-owner host side): every new block asks the RAM pool first, with the bytes it allocates, and ask_end follows; a block the call fits
    // in asks nothing; release frees every kind of block and the next call asks again. The bug: Kimi K3.1 32k's 8 checkpoint slots (873 MiB each) were vector
    // resizes nobody was asked for, kept for the context's life
    {
        static size_t asked = 0, n_ask = 0, n_end = 0, mem_live = 0;
        lm_carry_store_fork cs;
        cs.ask = [](size_t b, const char *) -> size_t { asked += b; n_ask++; return 0; };
        cs.ask_end = [] { n_end++; };
        cs.begin(100);
        CHECK(cs.rows("ck0", 16, true) != nullptr && asked == 1600 && n_ask == 1 && n_end == 1);   // the vector path asks too
        CHECK(cs.rows("ck1", 16, true) != nullptr && asked == 3200 && n_ask == 2);                 // each slot its own block
        cs.begin(50);
        CHECK(cs.rows("ck0", 16, true) != nullptr && n_ask == 2);                                   // fits in the block it has: no ask
        cs.begin(200);
        CHECK(cs.rows("ck0", 16, true) != nullptr && n_ask == 3 && asked == 3200 + 3200);           // a bigger call: the new block's bytes
        const size_t freed = cs.release();
        CHECK(freed >= 3200 + 1600 && cs.slots[0].rows.capacity() == 0 && cs.slots[1].rows.capacity() == 0);
        cs.begin(10);
        CHECK(cs.rows("ck0", 16, true) != nullptr && n_ask == 4);                                   // after a release the next call asks again
        // the owner's pageable allocator: used when set, freed with its size on release
        lm_carry_store_fork ms;
        ms.ask = cs.ask; ms.ask_end = cs.ask_end;
        ms.mem_alloc = [](size_t b, void ** h) -> void * { mem_live += b; void * p = malloc(b); *h = p; return p; };
        ms.mem_free  = [](void * h, size_t b) { mem_live -= b; free(h); };
        ms.begin(64);
        uint8_t * m0 = ms.rows("ck", 8, true);
        CHECK(m0 != nullptr && ms.slots[0].mem == m0 && ms.slots[0].rows.empty() && mem_live == 512);
        ms.begin(128);
        CHECK(ms.rows("ck", 8, true) != nullptr && mem_live == 1024);                               // the old block went first
        CHECK(ms.release() == 1024 && mem_live == 0);
    }

    if (g_fail) { fprintf(stderr, "%d failures\n", g_fail); return 1; }
    printf("ok\n");
    return 0;
}
