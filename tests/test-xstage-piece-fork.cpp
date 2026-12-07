// bug-log #470: the staging a ring of cross-card copies pins stays within the RAM over the floor, whatever the order and size of the hand-offs
// (a 4 MiB first hand-off must not shrink later pieces to it; a later 924 MiB one must not pin 924 MiB a slot beside a full RAM pool); no pool: as before.
#include "../ggml/src/ggml-cuda/xstage-piece-fork.h"
#include <cstdio>
#include <random>
#include <vector>
static int bad = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); bad++; } } while (0)
int main() {
    const size_t M = 1 << 20, slots = 8, unit = 8 * M;
    CHECK(xstage_piece(924 * M, 0, 0, 1000 * M, slots) == 924 * M);              // no pool: whole tensor
    CHECK(xstage_piece(4 * M, 0, unit, 200000 * M, slots) == 4 * M);             // load-time hand-off with RAM free: whole
    CHECK(xstage_piece(924 * M, 4 * M, unit, 1200 * M, slots) == 150 * M);       // pool full, 1.2 GiB over the floor: 150 MiB pieces, not 4
    CHECK(xstage_piece(924 * M, 4 * M, unit, 0, slots) == unit);                 // no room at all: the pool's block
    CHECK(xstage_piece(500 * M, 924 * M, unit, 0, slots) == 500 * M);            // fits a block pinned before: no split
    // random sequences: the bytes newly pinned (a slot pins when its piece exceeds every block held) stay within room + slots blocks of the larger of unit
    // and what was pinned while the RAM was free; with a pool and a room that only falls, no new pin exceeds room / slots or unit
    std::mt19937 rng(5);
    for (int t = 0; t < 20000; ++t) {
        size_t ring_max = 0, room = (size_t) (rng() % 4000) * M;
        for (int k = 0; k < 40; ++k) {
            const size_t n = (size_t) (1 + rng() % 2000) * M;
            const size_t p = xstage_piece(n, ring_max, unit, room, slots);
            if (p == 0 || p > n) { bad++; break; }
            if (p > ring_max) {   // a new pin of p bytes
                if (p > std::max(unit, room / slots) && p > ring_max) { printf("pin %zu MiB over room/slots %zu MiB\n", p / M, room / slots / M); bad++; break; }
                ring_max = p;
            }
            room = room > n / 4 ? room - n / 4 : 0;   // the RAM over the floor only falls (the pool and the request take it)
        }
    }
    printf("%s\n", bad ? "FAILED" : "test-xstage-piece-fork: all passed");
    return bad ? 1 : 0;
}
