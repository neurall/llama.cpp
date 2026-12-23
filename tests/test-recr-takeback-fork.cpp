#undef NDEBUG   // a release build keeps the asserts
#include "../src/llama-recr-takeback-fork.h"
#include <cassert>
#include <cstdio>

int main() {
    // a verify pass of 6 kept 2 rows pending; the next 1-token pass was refused: find_slot had set rs_rep 2, rs_pend 0 (a 1-token pass keeps none)
    uint32_t pend = 0, max = 0;
    llama_recr_take_back_fork(pend, max, 2);
    assert(pend == 2 && max == 0);   // the retry replays the 2 rows written before (the old rule left 0: the 2 tokens never reached the state)
    // a refused 2-token pass after nothing pending: find_slot had set rs_rep 0, rs_pend 2 (rows never written)
    pend = 2; max = 1;
    llama_recr_take_back_fork(pend, max, 0);
    assert(pend == 0 && max == 0);   // the retry replays nothing (the old rule replayed 2 unwritten rows: NaN)
    printf("test-recr-takeback-fork: ok\n");
    return 0;
}
